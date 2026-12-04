"""Expert-mask experiments on Inkling 2, the looped MoE of oMLX: recording, two precisions, answer log-probs.

Inkling 2 exists only in oMLX (`omlx/patches/inkling2`), so this module runs in an environment that has oMLX and its
pinned mlx-lm (here `secretary/.venv-omlx`), with this repository on `sys.path`. oMLX is used read-only.

Looped layers. Layers core_start .. core_end - 1 run num_passes times per token, every time through the same
`Inkling2MoE` (one router, one expert table). A trace column is one layer visit, in execution order
(`TextArgs.layer_schedule()`); `moe_layers` repeats a core layer's number once per pass and
`loop_analysis.passes` recovers the pass. Inkling 2 Mini: 6 + 12 x 3 + 6 = 48 columns over 24 layers.

Compiled forwards. Inputs of up to 16 tokens (decode) run a layer's post-attention stage, MoE included, through
`mx.compile`, and a compiled trace keeps the expert weights it was traced with as constants: swapping
`layer.mlp.experts` after a decode step would leave later decode steps on the old experts, and a tap inside the trace
records nothing. `eager_moe` therefore runs the MoE between the two compiled halves of that stage, as oMLX's expert
offload does (`moe_offload._post_with_eager_moe`); tests/test_inkling.py checks that this gives the same logits bit
for bit. The recorder and the variants both use it; undoing it installs fresh compiled stages, never the old ones.

Two precisions (`MixedExperts`). The hot experts are rows of the source table, bit for bit, in the source format
(NVFP4, MXFP8 or affine); the cold experts are the source weights dequantized (NVFP4 with its per-expert tensor
scale) and rounded again to `cold_bits`-bit affine. Each slot gets the output of its own bank. Both banks run over
every slot and each slot keeps its own bank's result (a two-call layer: twice the expert work, correctness first),
with the kernel choice of the whole source table (oMLX's in `routes`, MLX's in `gather_qmm` as
`two_bank_kernel.uses_qmv` restates it), so the output is exactly that of the two whole tables picked per slot
(tests/test_inkling.py). One `MixedExperts` per layer serves all passes of that layer: masks are per layer.
"""

from __future__ import annotations

import weakref
from typing import Callable, Iterable, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from omlx.patches.inkling2 import apply_inkling2_patch
from omlx.patches.inkling2 import model as ink

from expert_mask.loop_analysis import passes
from expert_mask.two_bank_kernel import uses_qmv

NVFP4_DENOMINATOR = 448.0 * 6.0  # ExpertProj applies global_scale / this after the matmul (oMLX model.py)
COLD_GROUP = 64  # group size of the requantized cold experts (the checkpoint's affine default)
ROUTES_SORT_FROM = 64  # Inkling2Experts.routes sorts the slots by expert from this many on (oMLX model.py)


def load_inkling(path_or_repo: str, revision: str | None = None, lazy: bool = False):
    """(model, tokenizer) through mlx-lm with oMLX's Inkling 2 registered, as oMLX itself loads it."""
    import mlx_lm

    if not apply_inkling2_patch():
        raise RuntimeError("oMLX could not register Inkling 2 with mlx-lm")
    return mlx_lm.load(path_or_repo, revision=revision, lazy=lazy)


def layers(model) -> list:
    return list(model.model.layers)


def schedule(model) -> list[tuple[int, int]]:
    """(layer, pass) of every layer visit in execution order: the trace columns."""
    if model.model._reference_visits:
        raise ValueError("loop contrastive decoding (enable_loopcd) adds visits; run without it")
    return [(int(layer), int(p)) for layer, p in model.args.text.layer_schedule()]


# --- MoE outside mx.compile ---------------------------------------------------------------------------------------


def _eager_post(layer) -> Callable:
    proxy = weakref.proxy(layer)  # as oMLX: a bound method would make the layer a reference cycle
    attn = mx.compile(lambda *a: ink.Inkling2Layer._post_attn(proxy, *a))
    mlp = mx.compile(lambda *a: ink.Inkling2Layer._post_mlp(proxy, *a))

    def post(out, gate, h, mlp_blocks, s2, s3, messages=None):
        residual, x, x32, s2 = attn(out, gate, h, mlp_blocks, s2, messages)
        z, zw = proxy.mlp.unreduced(x, x32)
        h, s3 = mlp(residual, z, zw, s3, h)
        return h, s2, s3

    return post


def _compiled_post(layer) -> Callable:
    """A fresh compiled post-attention stage, as `Inkling2Layer.__init__` builds it."""
    proxy = weakref.proxy(layer)
    return mx.compile(lambda *a: ink.Inkling2Layer._post(proxy, *a))


def eager_moe(model) -> Callable[[], None]:
    """Run every layer's MoE outside mx.compile (see the module doc); return an undo. Nested uses are counted."""
    held = layers(model)
    for layer in held:
        count = layer.__dict__.get("_em_eager", 0)
        if count == 0:
            layer._post_compiled = _eager_post(layer)
            layer._post_exact = _eager_post(layer)
        object.__setattr__(layer, "_em_eager", count + 1)

    def undo() -> None:
        for layer in held:
            count = layer.__dict__["_em_eager"] - 1
            object.__setattr__(layer, "_em_eager", count)
            if count == 0:
                layer._post_compiled = _compiled_post(layer)
                layer._post_exact = _compiled_post(layer)
        held.clear()

    return undo


def is_eager(model) -> bool:
    return all(layer.__dict__.get("_em_eager", 0) > 0 for layer in layers(model))


# --- recording -----------------------------------------------------------------------------------------------------

_tapped_classes: dict[type, type] = {}


def _tapped(cls: type) -> type:
    if cls not in _tapped_classes:

        def route(self, x, x32=None):
            inds, weights = cls.route(self, x, x32)
            self._tap_recorder._add(self._tap_layer, inds)
            return inds, weights

        _tapped_classes[cls] = type(f"Tapped{cls.__name__}", (cls,), {"route": route})
    return _tapped_classes[cls]


class InklingRecorder:
    """Records the experts every visit of every Inkling 2 layer routes each token to.

    Used like `record.Recorder` (`record.generate_traced` takes either): one column per layer visit
    (`moe_layers`, `moe_passes`), rows are the tokens fed in. The tap is on `Inkling2MoE.route`, so the record is
    the model's own routing (top-k of sigmoid score + bias). Router logits are not kept (`logits` is False).
    """

    logits = False

    def __init__(self, model):
        self.model = model
        self.schedule = schedule(model)
        self.moe_layers = [layer for layer, _ in self.schedule]
        self.moe_passes = passes(self.moe_layers).tolist()
        self.top_k: int | None = None
        self._column = {visit: column for column, visit in enumerate(self.schedule)}
        self._visits = {layer: self.moe_layers.count(layer) for layer in set(self.moe_layers)}
        self._pending: dict[int, list[mx.array]] = {}
        self._rows: dict[int, list[np.ndarray]] = {}
        self._taps: list[tuple[nn.Module, type]] = []
        self._undo_eager = eager_moe(model)
        for layer in layers(model):
            moe = layer.mlp
            original = type(moe)
            moe.__class__ = _tapped(original)
            moe._tap_recorder = self
            moe._tap_layer = layer.layer_idx
            self._taps.append((moe, original))

    def close(self) -> None:
        """Remove the taps; the model computes as before."""
        for moe, original in self._taps:
            moe.__class__ = original
            del moe._tap_recorder
            del moe._tap_layer
        if self._taps:
            self._undo_eager()
        self._taps.clear()

    def __enter__(self) -> "InklingRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def reset(self) -> None:
        self._pending.clear()
        self._rows.clear()

    def _add(self, layer: int, inds: mx.array) -> None:
        self._pending.setdefault(layer, []).append(inds.reshape(-1, inds.shape[-1]))

    def flush(self) -> None:
        """Evaluate what the last forward pass(es) recorded and move it to host memory."""
        if not self._pending:
            return
        mx.eval([a for items in self._pending.values() for a in items])
        for layer, items in self._pending.items():
            visits = self._visits[layer]
            if len(items) % visits:
                raise RuntimeError(f"layer {layer} routed {len(items)} times, not a multiple of its {visits} visits")
            for call, inds in enumerate(items):
                rows = np.sort(np.array(inds), axis=-1).astype(np.uint16)
                self._rows.setdefault(self._column[(layer, call % visits)], []).append(rows)
                self.top_k = rows.shape[-1]
        self._pending.clear()

    def take(self) -> tuple[np.ndarray, None]:
        """Everything recorded since the last call as [tokens, columns, k], and reset."""
        self.flush()
        per_column = [np.concatenate(self._rows[column]) for column in range(len(self.schedule))]
        if len({len(rows) for rows in per_column}) != 1:
            raise RuntimeError("layer visits recorded different numbers of rows")
        self._rows.clear()
        return np.stack(per_column, axis=1), None


# --- two precisions ------------------------------------------------------------------------------------------------


def _proj(mode: str, bits: int, group_size: int, weight, scales, biases=None, global_scale=None) -> ink.ExpertProj:
    proj = ink.ExpertProj.__new__(ink.ExpertProj)
    nn.Module.__init__(proj)
    proj.mode, proj.bits, proj.group_size = mode, bits, group_size
    proj.weight = weight
    proj.scales = scales
    if biases is not None:
        proj.biases = biases
    if global_scale is not None:
        proj.global_scale = global_scale
    proj.freeze()
    return proj


def slice_proj(proj: ink.ExpertProj, experts: Sequence[int]) -> ink.ExpertProj:
    """Rows `experts` of a stacked expert projection, bit for bit, in its own format."""
    rows = mx.array(list(experts), dtype=mx.uint32)
    biases = proj.get("biases")
    scale = proj.get("global_scale")
    out = _proj(
        proj.mode, proj.bits, proj.group_size, proj.weight[rows], proj.scales[rows],
        None if biases is None else biases[rows], None if scale is None else scale[rows],
    )
    mx.eval(out.parameters())  # nothing lazy left: the source may be dropped next
    return out


def dense(proj: ink.ExpertProj, experts: Sequence[int]) -> mx.array:
    """The real float32 weights [experts, out, in] of rows `experts` (NVFP4: times the tensor scale / 2688)."""
    rows = mx.array(list(experts), dtype=mx.uint32)
    biases = proj.get("biases")
    w = mx.dequantize(
        proj.weight[rows], proj.scales[rows], None if biases is None else biases[rows],
        group_size=proj.group_size, bits=proj.bits, mode=proj.mode, dtype=mx.float32,
    )
    if proj.mode == "nvfp4":
        w = w * (proj.global_scale[rows] * (1.0 / NVFP4_DENOMINATOR))[:, None, None]
    return w


def requantize_proj(proj: ink.ExpertProj, experts: Sequence[int], bits: int, group_size: int = COLD_GROUP, dtype=mx.bfloat16, chunk: int = 8) -> ink.ExpertProj:
    """Rows `experts` dequantized and rounded again to `bits`-bit affine (MLX method), `chunk` experts at a time."""
    parts = []
    experts = list(experts)
    for start in range(0, len(experts), chunk):
        part = mx.quantize(dense(proj, experts[start : start + chunk]).astype(dtype), group_size=group_size, bits=bits)
        mx.eval(*part)
        parts.append(part)
    weight, scales, biases = (mx.concatenate([p[i] for p in parts]) for i in range(3))
    return _proj("affine", bits, group_size, weight, scales, biases)


def _experts(source: ink.Inkling2Experts, w13: ink.ExpertProj, w2: ink.ExpertProj) -> ink.Inkling2Experts:
    """An Inkling2Experts with these projections and the source's activation caps."""
    out = ink.Inkling2Experts.__new__(ink.Inkling2Experts)
    nn.Module.__init__(out)
    out.w13, out.w2 = w13, w2
    out._gcap, out._ucap = source._gcap, source._ucap
    return out


def num_experts(module) -> int:
    if isinstance(module, MixedExperts):
        return module.total_experts
    return int(module.w13.weight.shape[0])


def _post_scale(proj: ink.ExpertProj, idx: mx.array, dtype) -> mx.array:
    scale = proj.post_scale(idx, dtype)
    return mx.ones(idx.shape, dtype=mx.float32) if scale is None else scale


class MixedExperts(nn.Module):
    """Hot experts in the source format, the rest at `cold_bits`-bit affine; each slot takes its own bank's output.

    The same call as `Inkling2Experts` (`unreduced`, `__call__`). `cold_bits=None` keeps the cold experts in the
    source format too (two banks of the same bits: the source model, for tests). No hot experts: one cold bank (a
    uniform low-bit layer); no cold: one hot bank. See the module doc for how the banks run.
    """

    def __init__(self, source: ink.Inkling2Experts, hot: Iterable[int], cold_bits: int | None, cold_group: int = COLD_GROUP):
        super().__init__()
        total = num_experts(source)
        hot = sorted(set(int(e) for e in hot))
        if any(e < 0 or e >= total for e in hot):
            raise ValueError(f"hot experts must be in 0..{total - 1}")
        cold = [e for e in range(total) if e not in set(hot)]
        dtype = source.w13.scales.dtype if source.w13.mode == "affine" else mx.bfloat16
        if hot:
            self.hot = _experts(source, slice_proj(source.w13, hot), slice_proj(source.w2, hot))
        if cold and cold_bits is None:
            self.cold = _experts(source, slice_proj(source.w13, cold), slice_proj(source.w2, cold))
        elif cold:
            self.cold = _experts(
                source,
                requantize_proj(source.w13, cold, cold_bits, cold_group, dtype),
                requantize_proj(source.w2, cold, cold_bits, cold_group, dtype),
            )
        is_hot = np.zeros(total, dtype=bool)
        is_hot[hot] = True
        row = np.zeros(total, dtype=np.uint32)  # gather_qmm's index type
        row[hot] = np.arange(len(hot))
        row[cold] = np.arange(len(cold))
        # Leading underscore: not parameters, so they stay out of sizes and updates.
        self._is_hot = mx.array(is_hot)
        self._row = mx.array(row)
        self.total_experts = total
        self.hot_experts = hot
        self.cold_bits = cold_bits
        self.cold_group = cold_group

    def unreduced(self, x: mx.array, inds: mx.array, weights: mx.array):
        """Expert outputs [N, K, H] and their FP32 weights [N, K] (NVFP4 tensor scale included), as Inkling2Experts."""
        # Inkling2Experts.routes picks its kernel from (slots, rows, experts): the whole table's, for both banks.
        # gather_qmm then runs sorted slots through gather_qmv or through its matmul by the experts of the table it
        # gets, and a bank is a smaller table: where the whole table would take gather_qmv, the bank's slots stay
        # unsorted, which is gather_qmv too (affine tables round differently in the matmul).
        call = (inds.size, inds.shape[0], self.total_experts)
        if inds.size >= ROUTES_SORT_FROM and uses_qmv(inds.size, self.total_experts, True):
            call = (ROUTES_SORT_FROM - 1, inds.shape[0], self.total_experts)
        row = self._row[inds]
        hot, cold = self.get("hot"), self.get("cold")
        if cold is None or hot is None:
            bank = hot if cold is None else cold
            z = bank.routes(x, row, call)
            return z, weights * _post_scale(bank.w2, row, z.dtype)
        is_hot = self._is_hot[inds]
        hot_rows = mx.where(is_hot, row, 0)
        cold_rows = mx.where(is_hot, 0, row)
        z_hot, z_cold = hot.routes(x, hot_rows, call), cold.routes(x, cold_rows, call)
        # Each bank's own output dtype decides whether its NVFP4 tensor scale is already in the matmul (float16).
        scale = mx.where(is_hot, _post_scale(hot.w2, hot_rows, z_hot.dtype), _post_scale(cold.w2, cold_rows, z_cold.dtype))
        return mx.where(is_hot[..., None], z_hot, z_cold), weights * scale

    def __call__(self, x: mx.array, inds: mx.array, weights: mx.array) -> mx.array:
        return ink.moe_sum(*self.unreduced(x, inds, weights))


def apply_variant(model, hot: dict[int, Iterable[int]], cold_bits: int | None, cold_group: int = COLD_GROUP, keep: bool = True) -> Callable[[], None]:
    """Give every layer `MixedExperts` with its hot experts `hot[layer]` (shared by all passes); return an undo.

    keep=False drops each layer's source experts as soon as it is replaced, so memory never holds the experts
    twice (as mixed.swap_experts); the undo then does nothing and the MoE stays outside mx.compile.
    """
    undo_eager = eager_moe(model)
    replaced = []
    for layer in layers(model):
        source = layer.mlp.experts
        layer.mlp.experts = MixedExperts(source, hot[layer.layer_idx], cold_bits, cold_group)
        if keep:
            replaced.append((layer.mlp, source))
        del source
        if not keep:
            mx.clear_cache()

    def restore() -> None:
        if not replaced:
            return
        for moe, source in replaced:
            moe.experts = source
        replaced.clear()  # hold no modules once undone, so a dropped model can be freed
        undo_eager()

    return restore


def expert_size(model) -> dict:
    """Bytes and weights of all expert tables (banks included) and bits per weight (scales and tensor scales in)."""
    nbytes = weights = 0
    for _, module in model.named_modules():
        if isinstance(module, ink.ExpertProj):
            for key in ("weight", "scales", "biases", "global_scale"):
                if key in module:
                    nbytes += module[key].nbytes
            experts, out, packed = module.weight.shape
            weights += experts * out * packed * 32 // module.bits
    return {"bytes": nbytes, "weights": weights, "bits_per_weight": 8 * nbytes / weights if weights else 0.0}


# --- answer log-probabilities ---------------------------------------------------------------------------------------


def answer_logprobs(model, trace) -> mx.array:
    """Log-probabilities [answer tokens, vocab] at the answer positions of a recorded request, as
    scripts/kl_eval.py `answer_logprobs` (the output head runs on those positions only). Inkling's head has a final
    softcap and -inf on the padded vocabulary (`logits_from_hidden`); those entries stay -inf."""
    if model.model._reference_visits:
        raise ValueError("loop contrastive decoding (enable_loopcd) changes the logits; run without it")
    tokens = mx.array(trace.tokens[None, :-1].astype(np.int32))
    start = trace.prompt_len - 1
    hidden = model.model(tokens, None, None, {})
    logits = model.logits_from_hidden(hidden[:, start:])[0].astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)
