"""Checks for per-expert input statistics and distortion on tiny quantized MoE models (no downloads)."""

import mlx.core as mx
import numpy as np
import pytest

from expert_mask.mixed import expert_layers, num_experts
from expert_mask.sensitivity import InputStats, StatsCollector, distortion, weight_error
from tests.test_mixed import routed, tokens
from tests.test_record import quantized, tiny_olmoe, tiny_qwen3_moe

MODELS = [quantized(tiny_olmoe), quantized(tiny_qwen3_moe)]


@pytest.fixture(params=MODELS, ids=lambda b: b.__name__)
def model(request):
    mx.random.seed(0)
    model = request.param()
    mx.eval(model.parameters())
    return model


class Owner:
    row_weight = None


def test_input_sums_match_a_plain_loop(model):
    _, _, module = expert_layers(model)[0]
    x, indices = routed(module, 40)
    owner = Owner()
    weight = np.random.default_rng(5).integers(0, 2, size=40).astype(np.float32)
    owner.row_weight = mx.array(weight)
    stats = InputStats(module, owner)
    assert mx.array_equal(stats(x, indices), module(x, indices))

    xs, idx = np.array(x, dtype=np.float32), np.array(indices)
    total = num_experts(module)
    x_in = np.zeros((total, xs.shape[1]), dtype=np.float32)
    count = np.zeros(total, dtype=np.float32)
    for row in range(40):
        for e in idx[row]:
            x_in[e] += weight[row] * xs[row] ** 2
            count[e] += weight[row]
    np.testing.assert_allclose(np.array(stats.x_in), x_in, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.array(stats.count), count)

    expanded = mx.expand_dims(x, (-2, -3))
    hidden = np.array(module.activation(module.up_proj(expanded, indices), module.gate_proj(expanded, indices)).squeeze(-2), dtype=np.float32)
    x_mid = np.zeros((total, hidden.shape[-1]), dtype=np.float32)
    for row in range(40):
        for slot, e in enumerate(idx[row]):
            x_mid[e] += weight[row] * hidden[row, slot] ** 2
    np.testing.assert_allclose(np.array(stats.x_mid), x_mid, rtol=1e-4, atol=1e-6)


def test_collector_leaves_the_model_unchanged_and_counts_only_weighted_rows(model):
    x = tokens(10)
    reference = model(x)
    collector = StatsCollector(model)
    collector.feed(x, mx.zeros((10,)))
    assert all(float(s.count.sum()) == 0 for s in collector.layers.values())
    collector.feed(x, mx.array([0.0] * 4 + [1.0] * 6))
    k = int(collector.layers[next(iter(collector.layers))].count.sum()) // 6
    assert all(float(s.count.sum()) == 6 * k for s in collector.layers.values())
    collector.reset()
    assert all(float(s.count.sum()) == 0 for s in collector.layers.values())
    collector.close()
    assert mx.array_equal(reference, model(x))
    assert len(expert_layers(model)) == len(collector.layers)


def test_fewer_bits_mean_more_weight_error_and_distortion(model):
    _, _, module = expert_layers(model)[0]
    two, three = weight_error(module.gate_proj, 2), weight_error(module.gate_proj, 3)
    assert two.shape == (module.gate_proj.num_experts, module.gate_proj.input_dims)
    assert float(two.sum()) > float(three.sum()) > 0
    ones_in = mx.ones((module.gate_proj.num_experts, module.gate_proj.input_dims))
    ones_mid = mx.ones((module.down_proj.num_experts, module.down_proj.input_dims))
    d2, d3 = distortion(module, ones_in, ones_mid, 2), distortion(module, ones_in, ones_mid, 3)
    assert bool(mx.all(d2 > d3))
    zero = distortion(module, mx.zeros_like(ones_in), mx.zeros_like(ones_mid), 2)
    assert float(mx.abs(zero).max()) == 0
