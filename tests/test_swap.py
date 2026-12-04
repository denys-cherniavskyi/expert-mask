"""Checks for changing the hot experts of a two-bank layer in place (expert_mask/swap.py), on tiny random models."""

import json

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from expert_mask.mixed import TwoBankExperts, apply_variant, expert_layers, num_experts, random_experts
from expert_mask.swap import CheckpointRows, hot_experts, set_hot, two_bank_layers
from tests.test_mixed import FUSED, LAYERS, MODELS, TOKENS, _built, call_args, hot_sets, tokens


def from_module(module):
    """fetch for set_hot that reads the source layer itself (as the checkpoint would)."""

    def get(projection, experts):
        layer = module[projection]
        rows = mx.array(experts, dtype=mx.uint32)
        return {name: layer[name][rows] for name in ("weight", "scales", "biases", "bias") if name in layer}

    return get


@pytest.mark.parametrize("cold_bits", [2, 3])
@pytest.mark.parametrize("name,build,k", LAYERS, ids=[name for name, _, _ in LAYERS])
def test_a_swapped_layer_is_the_layer_built_for_the_new_hot_set(name, build, k, cold_bits):
    module = build()
    total = num_experts(module)
    budget = max(1, total // 4)
    sets = [random_experts(1, total, budget, seed)[0] for seed in range(4)]
    for fused in FUSED:
        layer = TwoBankExperts(module, sets[0], 4, cold_bits, fused=fused)
        for hot in sets[1:] + [sets[0]]:  # several swaps in a row, and back to the start
            set_hot(layer, hot, from_module(module))
            assert hot_experts(layer) == sorted(hot)
            fresh = TwoBankExperts(module, hot, 4, cold_bits, fused=fused)
            for n in TOKENS:
                for qwen_like in (False, True):
                    x, indices = call_args(module, n, k, qwen_like, seed=n)
                    assert mx.array_equal(layer(x, indices), fresh(x, indices)), (fused, hot, n, qwen_like)


def test_the_same_hot_set_changes_nothing():
    _, build, _ = LAYERS[3]
    module = build()
    layer = TwoBankExperts(module, [1, 5, 9], 4, 2)
    before = [np.array(layer.hot.up_proj.weight), np.array(layer.cold.up_proj.weight)]
    assert set_hot(layer, [9, 1, 5], from_module(module)) == 0
    assert np.array_equal(before[0], np.array(layer.hot.up_proj.weight)) and np.array_equal(before[1], np.array(layer.cold.up_proj.weight))


def test_the_hot_set_must_keep_its_size():
    _, build, _ = LAYERS[3]
    module = build()
    layer = TwoBankExperts(module, [1, 5, 9], 4, 2)
    with pytest.raises(ValueError):
        set_hot(layer, [1, 5], from_module(module))


def save_split(model, folder):
    """The model's weights in two safetensors files with an index, as large checkpoints are stored."""
    weights = dict(tree_flatten(model.parameters()))
    keys = sorted(weights)
    halves = [keys[: len(keys) // 2], keys[len(keys) // 2 :]]
    weight_map = {}
    for i, part in enumerate(halves, 1):
        name = f"model-{i:05d}-of-00002.safetensors"
        mx.save_safetensors(str(folder / name), {k: weights[k] for k in part})
        weight_map.update({k: name for k in part})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


@pytest.mark.parametrize("build", MODELS, ids=lambda b: b.__name__)
def test_checkpoint_rows_are_the_source_rows(build, tmp_path):
    model = _built(build)
    save_split(model, tmp_path)
    rows = CheckpointRows(tmp_path)
    for _, path, module in expert_layers(model):
        got = rows.fetch(path)("down_proj" if "down_proj" in module else "fc2", [5, 0, 3])
        layer = module["down_proj" if "down_proj" in module else "fc2"]
        for name, value in got.items():
            assert value.dtype == layer[name].dtype
            assert mx.array_equal(value, layer[name][mx.array([5, 0, 3])])


@pytest.mark.parametrize("build", MODELS, ids=lambda b: b.__name__)
def test_a_whole_model_swapped_from_the_checkpoint_is_the_model_built_for_the_new_masks(build, tmp_path):
    model = _built(build)
    save_split(model, tmp_path)
    first, second = hot_sets(model, seed=0), hot_sets(model, seed=1)
    x = tokens(12)
    apply_variant(model, second, 4, 2)
    expected = model(x)

    swapped = _built(build)
    apply_variant(swapped, first, 4, 2, keep=False)
    rows = CheckpointRows(tmp_path)
    entered = sum(set_hot(module, second[layer], rows.fetch(path)) for layer, path, module in two_bank_layers(swapped))
    assert entered > 0
    assert mx.array_equal(swapped(x), expected)
