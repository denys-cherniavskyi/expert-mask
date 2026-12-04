"""Checks for the squeeze-and-drop layer (expert_mask/tiers.py) on tiny random quantized MoE models (no downloads)."""

import mlx.core as mx
import numpy as np
import pytest

from expert_mask.mixed import apply_variant, expert_layers, expert_size, mask_routers, num_experts
from expert_mask.tiers import TieredExperts, apply_tiers, tier_masks
from tests.test_mixed import hot_sets, model, tokens  # noqa: F401  (fixture)


def split(model, hot_n, warm_n, seed=0):
    """Per layer: hot_n random experts, the next warm_n of a random order, the rest dropped."""
    layers = expert_layers(model)
    total = num_experts(layers[0][2])
    rng = np.random.default_rng(seed)
    hot, warm = {}, {}
    for layer, _, _ in layers:
        order = [int(e) for e in rng.permutation(total)]
        hot[layer], warm[layer] = order[:hot_n], order[hot_n : hot_n + warm_n]
    return hot, warm


def test_every_kept_expert_hot_is_pruning(model):
    x = tokens(12)
    hot, _ = split(model, 5, 0)
    undo = apply_variant(model, hot, 4, 0)
    pruned = model(x)
    undo()
    apply_tiers(model, hot, {layer: [] for layer in hot})
    assert mx.array_equal(pruned, model(x))


def test_nothing_dropped_is_the_two_bank_layer(model):
    x = tokens(12)
    total = num_experts(expert_layers(model)[0][2])
    hot, warm = split(model, 3, total - 3)
    undo = apply_variant(model, hot, 4, 2)
    squeezed = model(x)
    undo()
    apply_tiers(model, hot, warm)
    assert mx.array_equal(squeezed, model(x))


@pytest.mark.parametrize("length", [3, 40])
def test_squeeze_and_drop_is_the_two_bank_layer_behind_the_same_masked_router(model, length):
    x = tokens(length)
    hot, warm = split(model, 2, 3)
    undo_router = mask_routers(model, {layer: hot[layer] + warm[layer] for layer in hot})
    undo = apply_variant(model, hot, 4, 2)  # the dropped experts sit in the 2-bit bank but are never routed
    expected = model(x)
    undo()
    undo_router()
    apply_tiers(model, hot, warm)
    np.testing.assert_allclose(np.array(model(x)), np.array(expected), rtol=1e-5, atol=1e-5)


def test_undo_restores_the_model(model):
    x = tokens(12)
    reference = model(x)
    undo = apply_tiers(model, *split(model, 2, 3))
    assert not mx.array_equal(reference, model(x))
    undo()
    assert mx.array_equal(reference, model(x))


def test_size_counts_hot_at_4_bits_warm_at_2_and_dropped_at_0(model):
    total = num_experts(expert_layers(model)[0][2])
    four = expert_size(model)["bits_per_weight"]
    undo = apply_variant(model, {layer: [] for layer, _, _ in expert_layers(model)}, 2, 2)
    two = expert_size(model)["bits_per_weight"]
    undo()
    hot, warm = split(model, 2, 3)
    apply_tiers(model, hot, warm)
    size = expert_size(model)
    assert size["bits_per_weight"] == pytest.approx(four * 2 / total + two * 3 / total)
    assert any(isinstance(m, TieredExperts) for _, m in model.named_modules())


def test_tier_masks_take_the_most_used_then_the_next_and_add_kept_experts_to_hot():
    counts = np.array([[5, 1, 9, 9, 0, 3], [0, 0, 0, 0, 0, 1]], dtype=float)
    hot, warm = tier_masks(counts, 2, 2, keep={1: [4]})
    assert hot == [[2, 3], [0, 4, 5]]  # ties by index; layer 1 keeps expert 4 at the hot bits
    assert warm == [[0, 5], [1, 2]]
