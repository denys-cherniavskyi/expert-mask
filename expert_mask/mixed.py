"""Two precisions for MoE experts: chosen ("hot") experts keep more bits, the rest get fewer.

MLX stores one bit width per expert table (`QuantizedSwitchLinear` holds all experts of a
projection), so a layer with two widths is two tables, here called banks. `TwoBankExperts`
takes the same `(x, indices)` call as `SwitchGLU` / `SwitchMLP` and gives each slot exactly
the output of the bank that owns its expert. For few rows (generation) one Metal kernel per
projection computes each slot in its own bank (`two_bank_kernel`); otherwise both banks run
over every slot, with one shared sort, and each slot keeps its own bank's output.

Pruning (cold width 0): `KeptExperts` holds only the hot experts, and `mask_routers` adds
-inf to the router scores of the others, so the router picks among the kept experts only and
their work moves to them (renormalized as the model normally does).

Every variant is made from one quantized checkpoint. At the source width the experts are
sliced as they are (bit-exact); at another width they are dequantized and rounded again with
the MLX affine method and the source group size. Experts that are not quantized (a bf16
checkpoint, SwitchLinear) are rounded once, to each bank's width, with groups of 64: the
weights mlx-lm's convert would give them at that width.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwitchLinear, SwitchMLP

from expert_mask import two_bank_kernel
from expert_mask.record import ROUTER_LAYERS, ROUTER_NAMES, _layer_number

PROJECTIONS = ((SwitchGLU, ("gate_proj", "up_proj", "down_proj")), (SwitchMLP, ("fc1", "fc2")))


def _kind(module: nn.Module) -> tuple[type, tuple[str, ...]]:
    for cls, names in PROJECTIONS:
        if isinstance(module, cls):
            return cls, names
    raise TypeError(f"not an expert layer: {type(module).__name__}")


def _linear(weight, scales, biases, bias, group_size: int, bits: int) -> QuantizedSwitchLinear:
    layer = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
    nn.Module.__init__(layer)
    layer.group_size = group_size
    layer.bits = bits
    layer.mode = "affine"
    layer.global_scale = None
    layer.weight = weight
    layer.scales = scales
    layer.biases = biases
    if bias is not None:
        layer.bias = bias
    layer.freeze()
    return layer


DENSE_GROUP = 64  # group size when rounding experts that are not quantized (as mlx-lm's convert and oQ)


def _select(layer: QuantizedSwitchLinear | SwitchLinear, experts: Sequence[int], bits: int) -> QuantizedSwitchLinear:
    """Experts `experts` of one projection, at `bits`."""
    if isinstance(layer, SwitchLinear):  # bf16 experts: rounded once, as convert would round the whole table
        rows = mx.array(list(experts), dtype=mx.uint32)
        weight, scales, biases = mx.quantize(layer.weight[rows], group_size=DENSE_GROUP, bits=bits)
        bias = layer["bias"][rows] if "bias" in layer else None
        mx.eval(weight, scales, biases, *([] if bias is None else [bias]))
        return _linear(weight, scales, biases, bias, DENSE_GROUP, bits)
    if not isinstance(layer, QuantizedSwitchLinear) or layer.mode != "affine" or layer.global_scale is not None:
        raise ValueError("expected affine QuantizedSwitchLinear experts")
    rows = mx.array(list(experts), dtype=mx.uint32)
    weight, scales, biases = layer.weight[rows], layer.scales[rows], layer.biases[rows]
    bias = layer["bias"][rows] if "bias" in layer else None
    if bits != layer.bits:
        dense = mx.dequantize(weight, scales, biases, group_size=layer.group_size, bits=layer.bits)
        weight, scales, biases = mx.quantize(dense, group_size=layer.group_size, bits=bits)
    mx.eval(weight, scales, biases, *([] if bias is None else [bias]))  # nothing lazy left for mx.compile
    return _linear(weight, scales, biases, bias, layer.group_size, bits)


def bank(source: nn.Module, experts: Sequence[int], bits: int) -> nn.Module:
    """A plain SwitchGLU / SwitchMLP holding only `experts` of `source`, at `bits`."""
    cls, names = _kind(source)
    out = cls.__new__(cls)
    nn.Module.__init__(out)
    for name in names:
        setattr(out, name, _select(source[name], experts, bits))
    out.activation = source.activation
    out.freeze()
    return out


def num_experts(source: nn.Module) -> int:
    _, names = _kind(source)
    return source[names[0]].num_experts


# SwitchGLU / SwitchMLP sort the slots by expert from this many (indices.size) on.
SORT_FROM = 64


def _run_bank(module: nn.Module, x: mx.array, rows: mx.array, sorted_rows: bool) -> mx.array:
    """The body of SwitchGLU / SwitchMLP.__call__ between its sort and its unsort."""
    if isinstance(module, SwitchGLU):
        up = module.up_proj(x, rows, sorted_indices=sorted_rows)
        gate = module.gate_proj(x, rows, sorted_indices=sorted_rows)
        return module.down_proj(module.activation(up, gate), rows, sorted_indices=sorted_rows)
    hidden = module.activation(module.fc1(x, rows, sorted_indices=sorted_rows))
    return module.fc2(hidden, rows, sorted_indices=sorted_rows)


def _two_bank_forward(hot: nn.Module, cold: nn.Module, rows: mx.array, key: mx.array, fused: bool) -> Callable:
    """The call of a TwoBankExperts layer (a closure over its banks, not the layer: no cycle).

    Every way gives each slot exactly the output its bank's SwitchGLU / SwitchMLP gives it:
    - fused: when gather_qmm would run every row of both banks through its matrix-vector kernel
      (gather_qmv), one Metal kernel per projection computes each slot once, in its own bank;
    - sorted (from SORT_FROM slots on, as SwitchGLU): one sort serves both banks; a bank that
      gather_qmm would still run through gather_qmv goes through the kernel, on its own slots only;
    - unsorted (no kernel): the same rows as the two-call layer, from one table lookup.
    """
    n_hot, n_cold = num_experts(hot), num_experts(cold)
    _, names = _kind(hot)
    glu = isinstance(hot, SwitchGLU)
    dtype = hot[names[0]].scales.dtype
    # By sort key (see run_sorted): the slot's row in one bank only, -1 for the other bank, so
    # the kernel computes one bank's slots and skips the rest.
    ids = np.arange(n_hot + n_cold)
    none = np.full_like(ids, -1)
    only_hot = mx.array(np.stack([np.where(ids >= n_cold, ids - n_cold, -1), none], axis=-1).astype(np.int32))
    only_cold = mx.array(np.stack([none, np.where(ids < n_cold, ids, -1)], axis=-1).astype(np.int32))

    def kernel(x: mx.array, idx: mx.array, table: mx.array, x_per_slot: int) -> mx.array:
        """[n, out]: the expert layer for each slot of idx, in the bank `table` gives it."""
        qmv = two_bank_kernel.two_bank_qmv
        if glu:
            up, gate = qmv(x, idx, table, [(hot.up_proj, cold.up_proj), (hot.gate_proj, cold.gate_proj)], x_per_slot)
            return qmv(hot.activation(up, gate), idx, table, [(hot.down_proj, cold.down_proj)], 0)[0]
        hidden = qmv(x, idx, table, [(hot.fc1, cold.fc1)], x_per_slot)[0]
        return qmv(hot.activation(hidden), idx, table, [(hot.fc2, cold.fc2)], 0)[0]

    def run_fused(x: mx.array, indices: mx.array) -> mx.array:
        out = kernel(x.reshape(-1, x.shape[-1]), indices.flatten(), rows, indices.shape[-1])
        return out.reshape(*indices.shape, out.shape[-1])

    def run_sorted(x: mx.array, indices: mx.array, by_kernel: str | None) -> mx.array:
        # Sort once by a key that keeps both banks' rows in order: cold experts first by cold
        # row, then hot experts by hot row. A slot the bank does not own reads the bank's first
        # (hot) or last (cold) row, which keeps the order.
        k = indices.shape[-1]
        keys = key[indices].flatten()
        order = mx.argsort(keys)
        inv_order = mx.argsort(order)
        keys = keys[order]
        x = mx.expand_dims(x, (-2, -3)).flatten(0, -3)[order // k]
        if by_kernel == "hot":
            hot_out = kernel(x.reshape(-1, x.shape[-1]), keys, only_hot, 0)[:, None]
        else:
            hot_out = _run_bank(hot, x, mx.maximum(keys, n_cold) - n_cold, True)
        if by_kernel == "cold":
            cold_out = kernel(x.reshape(-1, x.shape[-1]), keys, only_cold, 0)[:, None]
        else:
            cold_out = _run_bank(cold, x, mx.minimum(keys, n_cold - 1), True)
        out = mx.where((keys >= n_cold)[:, None, None], hot_out, cold_out)
        return mx.unflatten(out[inv_order], 0, indices.shape).squeeze(-2)

    def run_unsorted(x: mx.array, indices: mx.array) -> mx.array:
        # The same rows as the two-call layer: a slot the bank does not own reads an expert the
        # bank already reads for the same token, or row 0. Written so that mx.compile fuses each
        # index array into one kernel.
        both = rows[indices]  # [..., k, 2]: hot row, cold row; -1 where the bank lacks the expert
        fill = mx.max(both, axis=-2, keepdims=True)
        hot_rows = mx.where(both[..., 0] >= 0, both[..., 0], mx.maximum(fill[..., 0], 0)).astype(mx.uint32)
        cold_rows = mx.where(both[..., 1] >= 0, both[..., 1], mx.maximum(fill[..., 1], 0)).astype(mx.uint32)
        x = mx.expand_dims(x, (-2, -3))
        out = mx.where((both[..., 1] < 0)[..., None, None], _run_bank(hot, x, hot_rows, False), _run_bank(cold, x, cold_rows, False))
        return out.squeeze(-2)

    def path(x: mx.array, indices: mx.array) -> str:
        n = indices.size
        sort = n >= SORT_FROM
        hot_qmv = two_bank_kernel.uses_qmv(n, n_hot, sort)
        cold_qmv = two_bank_kernel.uses_qmv(n, n_cold, sort)
        if fused and x.dtype == dtype:
            if hot_qmv and cold_qmv:
                return "fused"
            if hot_qmv or cold_qmv:
                return "hot" if hot_qmv else "cold"
        return "sorted" if sort else "unsorted"

    def forward(x: mx.array, indices: mx.array) -> mx.array:
        way = path(x, indices)
        if way == "fused":
            return run_fused(x, indices)
        if way == "unsorted":
            return run_unsorted(x, indices)
        return run_sorted(x, indices, None if way == "sorted" else way)

    compiled = mx.compile(forward)

    def call(x: mx.array, indices: mx.array) -> mx.array:
        # mx.compile traces once per input shape. Generation repeats a few shapes; prefill chunks
        # (both banks in gather_qmm_rhs) bring a new one each time, where tracing costs more
        # than it saves, so they run uncompiled.
        return forward(x, indices) if path(x, indices) == "sorted" else compiled(x, indices)

    return call


class TwoBankExperts(nn.Module):
    """Hot experts at hot_bits, the rest at cold_bits; each slot takes the output of its bank.

    The output is exactly that of running both banks as plain SwitchGLU / SwitchMLP layers and
    picking per slot (tests/reference_two_bank.py), with fewer GPU kernels (_two_bank_forward).
    fused=False keeps to stock mlx ops (no custom Metal kernel).
    """

    def __init__(self, source: nn.Module, hot: Iterable[int], hot_bits: int, cold_bits: int, *, fused: bool = True):
        super().__init__()
        total = num_experts(source)
        hot = sorted(set(int(e) for e in hot))
        if not hot or len(hot) == total:
            raise ValueError("two banks need at least one hot and one cold expert; use bank() instead")
        cold = [e for e in range(total) if e not in set(hot)]
        self.hot = bank(source, hot, hot_bits)
        self.cold = bank(source, cold, cold_bits)
        rows = np.full((total, 2), -1, dtype=np.int32)
        rows[hot, 0] = np.arange(len(hot))
        rows[cold, 1] = np.arange(len(cold))
        key = np.empty(total, dtype=np.uint32)
        key[cold] = np.arange(len(cold))
        key[hot] = len(cold) + np.arange(len(hot))
        # Leading underscore: not a parameter, so it is left out of sizes and updates.
        self._rows = mx.array(rows)
        self._key = mx.array(key)
        _, names = _kind(source)
        projections = [m[name] for m in (self.hot, self.cold) for name in names]
        self.fused = fused and two_bank_kernel.available() and two_bank_kernel.supported(projections)
        self._forward = _two_bank_forward(self.hot, self.cold, self._rows, self._key, self.fused)
        self.hot_experts = hot
        self.hot_bits = hot_bits
        self.cold_bits = cold_bits

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        return self._forward(x, indices)


class KeptExperts(nn.Module):
    """Only the experts in `kept`, at `bits`. The router must never pick another (mask_routers)."""

    def __init__(self, source: nn.Module, kept: Iterable[int], bits: int):
        super().__init__()
        total = num_experts(source)
        kept = sorted(set(int(e) for e in kept))
        if not kept:
            raise ValueError("keep at least one expert")
        self.bank = bank(source, kept, bits)
        row = np.zeros(total, dtype=np.uint32)  # gather_qmm's index type: no cast per call
        row[kept] = np.arange(len(kept))
        self._row = mx.array(row)
        self.kept_experts = kept
        self.total_experts = total

    def pruned_weights(self) -> int:
        _, names = _kind(self.bank)
        per_expert = sum(self.bank[name].output_dims * self.bank[name].input_dims for name in names)
        return (self.total_experts - len(self.kept_experts)) * per_expert

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        return self.bank(x, self._row[indices])


class MaskedRouter(nn.Module):
    """A router whose scores for experts outside `kept` are -inf."""

    def __init__(self, inner: nn.Module, kept: Iterable[int], total: int):
        super().__init__()
        self.inner = inner
        penalty = np.full(total, -np.inf, dtype=np.float32)
        penalty[sorted(set(int(e) for e in kept))] = 0.0
        self._penalty = mx.array(penalty)

    def __call__(self, x: mx.array) -> mx.array:
        out = self.inner(x)
        return out + self._penalty.astype(out.dtype)


def mixed_experts(source: nn.Module, hot: Iterable[int], hot_bits: int, cold_bits: int) -> nn.Module:
    """Two banks, or one bank when every expert (or none) is hot; cold_bits 0 keeps only the hot."""
    hot = sorted(set(int(e) for e in hot))
    total = num_experts(source)
    if cold_bits == 0:
        return KeptExperts(source, hot, hot_bits)
    if len(hot) == total:
        return bank(source, range(total), hot_bits)
    if not hot:
        return bank(source, range(total), cold_bits)
    return TwoBankExperts(source, hot, hot_bits, cold_bits)


def expert_layers(model: nn.Module) -> list[tuple[int, str, nn.Module]]:
    """(layer number, path, module) of every top-level expert layer, by layer number."""
    found = []
    for path, module in model.named_modules():
        if isinstance(module, (SwitchGLU, SwitchMLP)) and not path.endswith((".hot", ".cold", ".bank", ".inner")):
            found.append((_layer_number(path), path, module))
    return sorted(found, key=lambda item: item[0])


def _at(model: nn.Module, path: str):
    node = model
    for part in path.split("."):
        node = node[int(part)] if isinstance(node, list) else getattr(node, part)
    return node


def swap_experts(model: nn.Module, make: Callable[[int, nn.Module], nn.Module], keep: bool = True) -> Callable[[], None]:
    """Replace every expert layer with `make(layer, module)`; return a function that puts them back.

    With keep=False the originals are not kept: each one is dropped as soon as its layer is
    replaced, so memory never holds the whole model twice (needed for models near the RAM size).
    The returned function then does nothing.
    """
    targets = [(layer, path) for layer, path, _ in expert_layers(model)]
    replaced = []
    for layer, path in targets:
        parent_path, name = path.rsplit(".", 1)
        parent = _at(model, parent_path)
        module = getattr(parent, name)
        setattr(parent, name, make(layer, module))
        if keep:
            replaced.append((parent, name, module))
        else:
            del module
            mx.clear_cache()

    def restore() -> None:
        for parent, name, module in replaced:
            setattr(parent, name, module)
        replaced.clear()  # hold no modules once undone, so a dropped model can be freed

    return restore


def mask_routers(model: nn.Module, kept: dict[int, Iterable[int]]) -> Callable[[], None]:
    """Make the router of every expert layer pick only among `kept[layer]`; return an undo."""
    replaced = []
    for layer, path, module in expert_layers(model):
        parent = _at(model, path.rsplit(".", 1)[0])
        name = next((n for n in ROUTER_NAMES if isinstance(parent.get(n), ROUTER_LAYERS)), None)
        if name is None:
            raise ValueError(f"no linear router next to {path!r}")
        total = module.total_experts if isinstance(module, KeptExperts) else num_experts(module)
        router = parent[name]
        setattr(parent, name, MaskedRouter(router, kept[layer], total))
        replaced.append((parent, name, router))

    def restore() -> None:
        for parent, name, router in replaced:
            setattr(parent, name, router)
        replaced.clear()  # the parents hold the variant's experts

    return restore


def apply_variant(model: nn.Module, hot: dict[int, Iterable[int]], hot_bits: int, cold_bits: int, keep: bool = True) -> Callable[[], None]:
    """Swap every expert layer for its variant (cold_bits 0: prune the cold experts); return an undo."""
    # Routers first: expert_layers only finds the original SwitchGLU / SwitchMLP layers.
    undo_routers = mask_routers(model, hot) if cold_bits == 0 else (lambda: None)
    undo_experts = swap_experts(model, lambda layer, m: mixed_experts(m, hot[layer], hot_bits, cold_bits), keep=keep)

    def restore() -> None:
        undo_routers()
        undo_experts()

    return restore


def expert_size(model: nn.Module) -> dict:
    """Bytes and weights of all quantized expert tables (banks included) and bits per weight.

    Pruned experts count as weights stored at 0 bits, so bits per weight stays comparable.
    """
    nbytes = 0
    weights = 0
    for _, module in model.named_modules():
        if isinstance(module, KeptExperts):
            weights += module.pruned_weights()
        if isinstance(module, QuantizedSwitchLinear):
            for key in ("weight", "scales", "biases", "bias"):
                if key in module and module[key] is not None:
                    nbytes += module[key].nbytes
            weights += module.num_experts * module.output_dims * module.input_dims
    return {"bytes": nbytes, "weights": weights, "bits_per_weight": 8 * nbytes / weights if weights else 0.0}


def top_experts(counts: np.ndarray, budget: int) -> list[list[int]]:
    """[layers, experts] usage counts -> per layer the `budget` most used experts (ties: lower index)."""
    order = np.argsort(-counts, axis=-1, kind="stable")[:, :budget]
    return [sorted(int(e) for e in row) for row in order]


def random_experts(layers: int, total: int, budget: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [sorted(int(e) for e in rng.choice(total, size=budget, replace=False)) for _ in range(layers)]
