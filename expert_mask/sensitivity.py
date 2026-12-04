"""How much each expert loses from a lower precision, weighted by the inputs it actually sees.

Following DuoRate (arXiv 2610.13328, eq. 4 with the output weight A = 1), the distortion of
expert e at `bits` is

    d_e = sum_j X_e,j * sum_i (W'_ij - W_ij)^2

over each of its projections, where W is the expert's weight as stored (here 4 bits), W' the
same weight requantized to `bits`, and X_e,j the summed square of input j over the tokens routed
to e. Summed (not averaged) over tokens, d_e is the expected damage per workload token times
the number of tokens, so it already includes the expert's frequency: ranking by it is
"frequency x sensitivity"; dividing by the expert's token count gives sensitivity alone.

gate_proj and up_proj see the token's hidden state; down_proj sees activation(up, gate).
Only SwitchGLU expert layers with affine-quantized projections are supported.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU


def weight_error(layer: QuantizedSwitchLinear, bits: int, chunk: int = 16) -> mx.array:
    """float32 [experts, input dims]: sum over output rows of the squared requantization error."""
    out = []
    for start in range(0, layer.num_experts, chunk):
        rows = slice(start, start + chunk)
        w = mx.dequantize(layer.weight[rows], layer.scales[rows], layer.biases[rows], group_size=layer.group_size, bits=layer.bits)
        q = mx.quantize(w, group_size=layer.group_size, bits=bits)
        w2 = mx.dequantize(*q, group_size=layer.group_size, bits=bits)
        err = ((w2.astype(mx.float32) - w.astype(mx.float32)) ** 2).sum(axis=-2)
        mx.eval(err)
        out.append(err)
    return mx.concatenate(out, axis=0)


class InputStats(nn.Module):
    """Wraps a SwitchGLU and sums the squared inputs each expert sees on the rows that count."""

    def __init__(self, inner: SwitchGLU, owner: "StatsCollector"):
        super().__init__()
        self.inner = inner
        self._owner = owner
        total = inner.gate_proj.num_experts
        self.x_in = mx.zeros((total, inner.gate_proj.input_dims), dtype=mx.float32)
        self.x_mid = mx.zeros((total, inner.down_proj.input_dims), dtype=mx.float32)
        self.count = mx.zeros((total,), dtype=mx.float32)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        out = self.inner(x, indices)
        weight = self._owner.row_weight
        flat = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        idx = indices.reshape(-1, indices.shape[-1])
        k = idx.shape[-1]
        x2 = flat**2 * weight[:, None]
        expanded = mx.expand_dims(x.reshape(-1, x.shape[-1]), (-2, -3))
        hidden = self.inner.activation(self.inner.up_proj(expanded, idx), self.inner.gate_proj(expanded, idx)).squeeze(-2)
        h2 = hidden.astype(mx.float32) ** 2 * weight[:, None, None]
        x_in, x_mid = self.x_in, self.x_mid
        for slot in range(k):
            x_in = x_in.at[idx[:, slot]].add(x2)
            x_mid = x_mid.at[idx[:, slot]].add(h2[:, slot])
        self.x_in, self.x_mid = x_in, x_mid
        self.count = self.count.at[idx.reshape(-1)].add(mx.repeat(weight, k))
        mx.eval(self.x_in, self.x_mid, self.count)
        return out


class StatsCollector:
    """Puts InputStats around every expert layer of `model`; `row_weight` picks the rows to count."""

    def __init__(self, model: nn.Module):
        from expert_mask.mixed import _at, expert_layers

        self.model = model
        self.row_weight = None
        self.layers: dict[int, InputStats] = {}
        self._places = []
        for layer, path, module in expert_layers(model):
            if not isinstance(module, SwitchGLU):
                raise ValueError(f"{path}: only SwitchGLU expert layers are supported")
            parent_path, name = path.rsplit(".", 1)
            parent = _at(model, parent_path)
            wrapper = InputStats(module, self)
            setattr(parent, name, wrapper)
            self.layers[layer] = wrapper
            self._places.append((parent, name, module))

    def feed(self, tokens: mx.array, row_weight: mx.array) -> None:
        """One forward pass over tokens [1, T]; row_weight [T] (1 = count the row, 0 = skip)."""
        self.row_weight = row_weight.astype(mx.float32)
        mx.eval(self.model(tokens))

    def reset(self) -> None:
        for stats in self.layers.values():
            stats.x_in = mx.zeros_like(stats.x_in)
            stats.x_mid = mx.zeros_like(stats.x_mid)
            stats.count = mx.zeros_like(stats.count)

    def close(self) -> None:
        for parent, name, module in self._places:
            setattr(parent, name, module)


def distortion(source: SwitchGLU, x_in: mx.array, x_mid: mx.array, bits: int) -> mx.array:
    """float32 [experts]: summed damage of each expert at `bits` given its summed squared inputs."""
    total = (weight_error(source.gate_proj, bits) * x_in).sum(axis=-1)
    total = total + (weight_error(source.up_proj, bits) * x_in).sum(axis=-1)
    total = total + (weight_error(source.down_proj, bits) * x_mid).sum(axis=-1)
    return total
