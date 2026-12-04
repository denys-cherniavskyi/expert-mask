"""expert_mask/mixed.py on experts that are not quantized (a bf16 checkpoint): each bank is rounded once, exactly as
mlx-lm's convert rounds the whole table, so a mask variant made from bf16 equals slicing a converted checkpoint."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

from expert_mask.mixed import TwoBankExperts, bank, expert_size, mixed_experts


def dense_layer(seed=0, experts=8):
    mx.random.seed(seed)
    layer = SwitchGLU(128, 64, experts)
    layer.update({k: {"weight": (mx.random.normal(v["weight"].shape) * 0.02).astype(mx.bfloat16)} for k, v in layer.children().items()
                  if isinstance(v, nn.Module) and "weight" in v})
    mx.eval(layer.parameters())
    return layer


def test_a_bank_of_bf16_experts_is_the_converted_table_sliced():
    layer = dense_layer()
    for bits in (2, 3, 4):
        made = bank(layer, [1, 4, 6], bits)
        for name in ("gate_proj", "up_proj", "down_proj"):
            whole = layer[name].to_quantized(group_size=64, bits=bits)
            part = made[name]
            assert isinstance(part, QuantizedSwitchLinear) and part.bits == bits and part.group_size == 64
            rows = mx.array([1, 4, 6])
            for key in ("weight", "scales", "biases"):
                assert mx.array_equal(part[key], whole[key][rows]).item()


def test_two_banks_from_bf16_run_each_slot_in_its_own_bank():
    layer = dense_layer(1)
    hot = [0, 3, 5]
    mixed = mixed_experts(layer, hot, 4, 2)
    assert isinstance(mixed, TwoBankExperts)
    four = SwitchGLU(128, 64, 8)
    two = SwitchGLU(128, 64, 8)
    for target, bits in ((four, 4), (two, 2)):
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(target, name, layer[name].to_quantized(group_size=64, bits=bits))
    x = mx.random.normal((5, 128)).astype(mx.bfloat16)
    idx = mx.array(np.random.default_rng(0).integers(0, 8, size=(5, 2)), dtype=mx.uint32)
    out = mixed(x, idx)
    want_four, want_two = four(x, idx), two(x, idx)
    is_hot = mx.array(np.isin(np.array(idx), hot))[..., None]
    want = mx.where(is_hot, want_four, want_two)
    assert mx.allclose(out.astype(mx.float32), want.astype(mx.float32), atol=1e-2).item()


def test_size_counts_the_banks():
    layer = dense_layer(2)

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = mixed_experts(layer, [0, 1, 2, 3], 4, 2)

    size = expert_size(Holder())
    assert abs(size["bits_per_weight"] - (4.5 + 2.5) / 2) < 1e-9
