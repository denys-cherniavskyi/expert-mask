"""Checks for two-precision expert layers on tiny random quantized MoE models (no downloads)."""

import gc
import io
import weakref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.switch_layers import SwitchGLU, SwitchMLP

from expert_mask import two_bank_kernel
from expert_mask.mixed import (
    TwoBankExperts,
    bank,
    expert_layers,
    expert_size,
    mixed_experts,
    num_experts,
    random_experts,
    swap_experts,
    top_experts,
)
from tests.reference_two_bank import ReferenceTwoBankExperts
from tests.test_record import VOCAB, quantized, tiny_gpt_oss, tiny_olmoe, tiny_qwen3_moe

MODELS = [quantized(tiny_olmoe), quantized(tiny_qwen3_moe), quantized(tiny_gpt_oss)]
HOT = 3  # of 8 experts


@pytest.fixture(params=MODELS, ids=lambda b: b.__name__)
def model(request):
    mx.random.seed(0)
    model = request.param()
    mx.eval(model.parameters())
    return model


def tokens(length, seed=1):
    return mx.array(np.random.default_rng(seed).integers(1, VOCAB, size=(1, length)))


def hot_sets(model, budget=HOT, seed=0):
    layers = expert_layers(model)
    picks = random_experts(len(layers), num_experts(layers[0][2]), budget, seed)
    return {layer: pick for (layer, _, _), pick in zip(layers, picks)}


def routed(module, length, k=2, seed=3):
    """Random input and distinct top-k expert indices for one expert layer."""
    rng = np.random.default_rng(seed)
    total = num_experts(module)
    dims = module["down_proj" if "down_proj" in module else "fc2"].output_dims
    x = mx.array(rng.standard_normal((length, dims)).astype(np.float32))
    indices = np.stack([rng.choice(total, size=k, replace=False) for _ in range(length)])
    return x, mx.array(indices.astype(np.uint32))


# 5 tokens x 2 experts stays below SwitchGLU's sort threshold (64 slots); 40 x 2 goes above it.
@pytest.mark.parametrize("length", [5, 40])
def test_each_slot_takes_the_output_of_its_bank(model, length):
    _, _, module = expert_layers(model)[0]
    x, indices = routed(module, length)
    hot = [1, 4, 6]
    four = module(x, indices)
    two = bank(module, range(num_experts(module)), 2)(x, indices)
    mixed = TwoBankExperts(module, hot, 4, 2)(x, indices)
    is_hot = mx.array(np.isin(np.array(indices), hot))
    assert mx.array_equal(mixed, mx.where(is_hot[..., None], four, two))
    assert not mx.array_equal(four, two)


@pytest.mark.parametrize("length", [5, 33])
def test_same_bits_in_both_banks_gives_the_same_model(model, length):
    x = tokens(length)
    reference = model(x)
    paths = [path for _, path, _ in expert_layers(model)]
    hot = hot_sets(model)
    restore = swap_experts(model, lambda layer, m: mixed_experts(m, hot[layer], 4, 4))
    modules = dict(model.named_modules())
    assert all(isinstance(modules[path], TwoBankExperts) for path in paths)
    out = model(x)
    restore()
    assert mx.array_equal(reference, out)


def test_all_hot_or_all_cold_is_one_bank(model):
    _, _, module = expert_layers(model)[0]
    total = num_experts(module)
    assert not isinstance(mixed_experts(module, range(total), 4, 2), TwoBankExperts)
    cold = mixed_experts(module, [], 4, 2)
    assert not isinstance(cold, TwoBankExperts)
    x, indices = routed(module, 7)
    assert mx.array_equal(cold(x, indices), bank(module, range(total), 2)(x, indices))
    assert mx.array_equal(mixed_experts(module, range(total), 4, 2)(x, indices), module(x, indices))


def test_restore_puts_the_original_experts_back(model):
    x = tokens(9)
    reference = model(x)
    hot = hot_sets(model)
    restore = swap_experts(model, lambda layer, m: mixed_experts(m, hot[layer], 4, 2))
    changed = model(x)
    restore()
    assert not mx.array_equal(reference, changed)
    assert mx.array_equal(reference, model(x))


def test_swap_without_keeping_drops_the_originals_and_builds_the_same_model(model):
    import gc
    import weakref

    x = tokens(9)
    hot = hot_sets(model)
    restore = swap_experts(model, lambda layer, m: mixed_experts(m, hot[layer], 4, 2))
    kept = model(x)
    restore()
    del restore  # it holds the originals of the first swap
    originals =[weakref.ref(module) for _, _, module in expert_layers(model)]
    swap_experts(model, lambda layer, m: mixed_experts(m, hot[layer], 4, 2), keep=False)
    gc.collect()
    assert all(ref() is None for ref in originals)
    assert mx.array_equal(kept, model(x))


def test_size_is_the_hot_share_at_4_bits_plus_the_cold_share_at_2(model):
    total = num_experts(expert_layers(model)[0][2])
    four = expert_size(model)
    restore = swap_experts(model, lambda layer, m: bank(m, range(total), 2))
    two = expert_size(model)
    restore()
    hot = hot_sets(model)
    restore = swap_experts(model, lambda layer, m: mixed_experts(m, hot[layer], 4, 2))
    mixed = expert_size(model)
    restore()
    assert mixed["weights"] == four["weights"] == two["weights"]
    assert mixed["bytes"] * total == four["bytes"] * HOT + two["bytes"] * (total - HOT)
    assert two["bits_per_weight"] < mixed["bits_per_weight"] < four["bits_per_weight"]


def test_decoding_with_a_cache_matches_a_full_forward(model):
    hot = hot_sets(model)
    restore = swap_experts(model, lambda layer, m: mixed_experts(m, hot[layer], 4, 2))
    x = tokens(40)
    full = model(x)[:, -1]
    cache = make_prompt_cache(model)
    model(x[:, :-1], cache=cache)
    step = model(x[:, -1:], cache=cache)[:, -1]
    restore()
    assert mx.allclose(full, step, atol=1e-4, rtol=1e-4)


def test_top_experts_takes_the_most_used_and_breaks_ties_by_index():
    counts = np.array([[5, 1, 5, 0, 9], [0, 0, 0, 0, 0]])
    assert top_experts(counts, 2) == [[0, 4], [0, 1]]
    assert top_experts(counts, 3) == [[0, 2, 4], [0, 1, 2]]


def test_pruning_matches_the_original_experts_behind_the_same_masked_router(model):
    from expert_mask.mixed import apply_variant, mask_routers

    x = tokens(12)
    kept = hot_sets(model, budget=5)
    undo = mask_routers(model, kept)
    masked = model(x)
    undo()
    assert not mx.array_equal(masked, model(x))  # the mask changes routing
    apply_variant(model, kept, 4, 0)
    assert mx.array_equal(masked, model(x))  # keeping only the routable experts changes nothing else


def test_a_router_mask_that_keeps_every_expert_changes_nothing(model):
    from expert_mask.mixed import mask_routers

    x = tokens(12)
    reference = model(x)
    total = num_experts(expert_layers(model)[0][2])
    mask_routers(model, {layer: range(total) for layer, _, _ in expert_layers(model)})
    assert mx.array_equal(reference, model(x))


def test_pruned_experts_count_as_zero_bits(model):
    from expert_mask.mixed import apply_variant

    before = expert_size(model)
    kept = hot_sets(model, budget=2)
    apply_variant(model, kept, 4, 0)
    after = expert_size(model)
    assert after["weights"] == before["weights"]
    assert after["bits_per_weight"] == pytest.approx(before["bits_per_weight"] * 2 / 8)


def test_undo_of_pruning_restores_routers_and_experts(model):
    from expert_mask.mixed import apply_variant

    x = tokens(12)
    reference = model(x)
    undo = apply_variant(model, hot_sets(model, budget=3), 4, 0)
    undo()
    assert mx.array_equal(reference, model(x))


@pytest.mark.parametrize("build", MODELS, ids=lambda b: b.__name__)
def test_an_undone_variant_holds_no_modules_so_a_dropped_model_is_freed(build):
    import gc
    import weakref

    from expert_mask.mixed import apply_variant

    model = build()  # not the fixture: pytest keeps a reference to that
    undo = apply_variant(model, hot_sets(model, budget=3), 4, 0, keep=False)
    undo()
    # Modules with weights only: mlx_lm shares one default activation module between layers.
    held = [weakref.ref(module) for _, module in model.named_modules() if "weight" in module]
    del model
    gc.collect()
    assert held and all(ref() is None for ref in held)  # even though `undo` is still alive


@pytest.mark.parametrize("cold_bits", [2, 0])
@pytest.mark.parametrize("build", MODELS, ids=lambda b: b.__name__)
def test_a_variant_of_a_lazily_loaded_model_matches_the_same_variant_built_in_memory(build, tmp_path, cold_bits):
    from expert_mask.mixed import apply_variant

    mx.random.seed(0)
    model = build()
    mx.eval(model.parameters())
    path = tmp_path / "weights.safetensors"
    model.save_weights(str(path))
    mx.random.seed(7)
    lazy = build()  # other random weights, replaced below
    lazy.load_weights(str(path))  # mx.load is lazy: nothing is read until it is needed
    hot = hot_sets(model, budget=3)
    apply_variant(model, hot, 4, cold_bits, keep=False)
    apply_variant(lazy, hot, 4, cold_bits, keep=False)
    x = tokens(12)
    assert mx.array_equal(model(x), lazy(x))


# --- The faster two-bank layer gives exactly the output of the two-call layer it replaced ---

FUSED = [True, False] if two_bank_kernel.available() else [False]


def synthetic(cls, dims, hidden, experts, dtype, group_size=32, seed=0):
    """A 4-bit SwitchGLU / SwitchMLP with random weights, in `dtype`."""
    mx.random.seed(seed)
    layer = cls(dims, hidden, experts)
    layer.set_dtype(dtype)
    nn.quantize(layer, group_size=group_size, bits=4)
    mx.eval(layer.parameters())
    return layer


# (name, build, top-k). Tiny models: 8 experts, top-2. Synthetic: 64 experts, top-8 like OLMoE
# and Qwen3-30B-A3B, so that some batches above the sort threshold still go through gather_qmv.
LAYERS = [
    *[(b.__name__, lambda b=b: expert_layers(_built(b))[0][2], 2) for b in MODELS],
    ("glu64_bf16", lambda: synthetic(SwitchGLU, 64, 32, 64, mx.bfloat16), 8),
    ("glu64_f16", lambda: synthetic(SwitchGLU, 64, 32, 64, mx.float16), 8),
    # K a multiple of 512: gather_qmv_fast (the real models' kernel), group size 64 as theirs.
    ("glu32_fast_bf16", lambda: synthetic(SwitchGLU, 512, 512, 32, mx.bfloat16, group_size=64), 8),
    ("mlp16_f32", lambda: synthetic(SwitchMLP, 64, 32, 16, mx.float32), 4),
]


def _built(build):
    mx.random.seed(0)
    model = build()
    mx.eval(model.parameters())
    return model


def call_args(module, tokens, k, qwen_like, seed):
    """Input and distinct top-k indices: [tokens, D] like OLMoE, or [tokens, 1, D] like Qwen3."""
    rng = np.random.default_rng(seed)
    total = num_experts(module)
    dims = module["down_proj" if "down_proj" in module else "fc2"].output_dims
    shape = (tokens, 1) if qwen_like else (tokens,)
    dtype = module["down_proj" if "down_proj" in module else "fc2"].scales.dtype
    x = mx.array(rng.standard_normal((*shape, dims)).astype(np.float32)).astype(dtype)
    indices = np.stack([rng.choice(total, size=k, replace=False) for _ in range(tokens)]).reshape(*shape, k)
    return x, mx.array(indices.astype(np.uint32))


# Tokens: 1 and 7 stay below the sort threshold with top-8; 8, 15 and 16 go above it (16 x 8 = 128
# rows reach gather_qmm_rhs in a 32-expert bank); 40 is a short prefill.
TOKENS = [1, 2, 7, 8, 15, 16, 40]


@pytest.mark.parametrize("cold_bits", [2, 3])
@pytest.mark.parametrize("name,build,k", LAYERS, ids=[name for name, _, _ in LAYERS])
def test_the_two_bank_layer_matches_the_reference_bit_for_bit(name, build, k, cold_bits):
    module = build()
    total = num_experts(module)
    for hot in [[3], random_experts(1, total, total // 4, 1)[0], random_experts(1, total, total // 2, 2)[0], list(range(1, total))]:
        reference = ReferenceTwoBankExperts(module, hot, 4, cold_bits)
        layers = {fused: TwoBankExperts(module, hot, 4, cold_bits, fused=fused) for fused in FUSED}
        for tokens in TOKENS:
            for qwen_like in [False, True]:
                x, indices = call_args(module, tokens, k, qwen_like, seed=tokens)
                expected = reference(x, indices)
                for fused, layer in layers.items():
                    out = layer(x, indices)
                    assert out.dtype == expected.dtype and out.shape == expected.shape
                    assert mx.array_equal(out, expected), (name, len(hot), tokens, qwen_like, fused)


@pytest.mark.parametrize("fused", FUSED)
def test_the_kernel_follows_the_router_indices_even_when_they_are_a_strided_slice(fused):
    # Models take top-k as a slice of argpartition, so the indices are not contiguous.
    module = synthetic(SwitchGLU, 64, 32, 64, mx.bfloat16)
    hot = random_experts(1, 64, 16, 0)[0]
    x, wide = call_args(module, 5, 16, False, seed=0)
    indices = wide[:, 3:11]
    assert mx.array_equal(TwoBankExperts(module, hot, 4, 2, fused=fused)(x, indices), ReferenceTwoBankExperts(module, hot, 4, 2)(x, indices))


def kernels(out):
    f = io.StringIO()
    mx.export_to_dot(f, out)
    return f.getvalue()


@pytest.mark.skipif(not two_bank_kernel.available(), reason="needs Metal")
def test_each_batch_size_takes_the_expected_path():
    module = synthetic(SwitchGLU, 64, 32, 64, mx.bfloat16)
    layer = TwoBankExperts(module, random_experts(1, 64, 16, 0)[0], 4, 2)  # 16 hot, 48 cold

    def graph(tokens, qwen_like=False, which=layer):
        return kernels(which(*call_args(module, tokens, 8, qwen_like, seed=0)))

    # Up to 7 tokens x 8 slots: no sort, both banks through the kernel only.
    assert "CustomKernel" in graph(1, True) and "GatherQMM" not in graph(1, True)
    assert "CustomKernel" in graph(7) and "ArgSort" not in graph(7)
    # 8 tokens: 64 rows, 4 per hot expert, so the hot bank goes to gather_qmm_rhs and the cold
    # bank (1 row per expert) through the kernel.
    assert all(op in graph(8) for op in ("CustomKernel", "GatherQMM", "ArgSort"))
    # 40 tokens: 320 rows, both banks go to gather_qmm_rhs.
    assert "CustomKernel" not in graph(40) and "GatherQMM" in graph(40)
    stock = TwoBankExperts(module, layer.hot_experts, 4, 2, fused=False)
    assert "CustomKernel" not in graph(1, True, stock)


@pytest.mark.skipif(not two_bank_kernel.available(), reason="needs Metal")
def test_uses_qmv_restates_when_gather_qmm_takes_the_sorted_rows_kernel():
    # gather_qmm_rhs (tiled matmul) and gather_qmv round differently; where uses_qmv says qmv,
    # marking the indices sorted must change nothing.
    rng = np.random.default_rng(0)
    for experts in [2, 4, 16]:
        module = synthetic(SwitchGLU, 512, 64, experts, mx.float32)
        proj = module.up_proj
        for rows in [15, 16, 4 * experts - 1, 4 * experts, 64, 100]:
            indices = mx.array(np.sort(rng.integers(0, experts, rows)).astype(np.uint32))
            x = mx.array(rng.standard_normal((rows, 1, 512)).astype(np.float32))
            same = mx.array_equal(proj(x, indices, sorted_indices=True), proj(x, indices, sorted_indices=False))
            assert bool(same) == two_bank_kernel.uses_qmv(rows, experts, True), (experts, rows)


@pytest.mark.parametrize("fused", FUSED)
@pytest.mark.parametrize("cold_bits", [2, 3])
@pytest.mark.parametrize("build", MODELS, ids=lambda b: b.__name__)
def test_a_whole_model_with_the_new_layers_matches_the_reference_in_prefill_and_decoding(build, cold_bits, fused):
    hot = None
    outputs = {}
    for make in ("reference", "new"):
        model = _built(build)
        hot = hot or hot_sets(model)
        if make == "reference":
            swap_experts(model, lambda layer, m: ReferenceTwoBankExperts(m, hot[layer], 4, cold_bits), keep=False)
        else:
            swap_experts(model, lambda layer, m: TwoBankExperts(m, hot[layer], 4, cold_bits, fused=fused), keep=False)
        steps = []
        for batch in (1, 3):
            x = mx.array(np.random.default_rng(batch).integers(1, VOCAB, size=(batch, 12)))
            cache = make_prompt_cache(model)
            steps.append(model(x, cache=cache))
            token = mx.argmax(steps[-1][:, -1], axis=-1)
            for _ in range(4):  # greedy decoding, one token per sequence per step
                steps.append(model(token[:, None], cache=cache))
                token = mx.argmax(steps[-1][:, -1], axis=-1)
        outputs[make] = steps
    assert all(mx.array_equal(a, b) for a, b in zip(outputs["reference"], outputs["new"]))


@pytest.mark.parametrize("build", MODELS, ids=lambda b: b.__name__)
def test_hot_sets_of_none_or_all_still_give_one_plain_bank(build):
    model = _built(build)
    _, _, module = expert_layers(model)[0]
    total = num_experts(module)
    x, indices = call_args(module, 9, 2, False, seed=0)
    assert type(mixed_experts(module, [], 4, 2)) is type(module)
    assert mx.array_equal(mixed_experts(module, [], 4, 2)(x, indices), bank(module, range(total), 2)(x, indices))
    assert mx.array_equal(mixed_experts(module, range(total), 4, 3)(x, indices), module(x, indices))


@pytest.mark.parametrize("build", MODELS, ids=lambda b: b.__name__)
def test_removal_decodes_like_the_original_experts_behind_the_same_masked_router(build):
    from expert_mask.mixed import apply_variant, mask_routers

    kept = hot_sets(_built(build), budget=5)
    outputs = []
    for removed in (False, True):
        model = _built(build)
        if removed:
            apply_variant(model, kept, 4, 0, keep=False)
        else:
            mask_routers(model, kept)
        x = tokens(12)
        cache = make_prompt_cache(model)
        steps = [model(x, cache=cache)]
        token = mx.argmax(steps[-1][:, -1], axis=-1)
        for _ in range(4):
            steps.append(model(token[:, None], cache=cache))
            token = mx.argmax(steps[-1][:, -1], axis=-1)
        outputs.append(steps)
    assert all(mx.array_equal(a, b) for a, b in zip(*outputs))


def test_a_dropped_two_bank_layer_frees_its_banks_without_the_garbage_collector():
    # The compiled call holds the banks, not the layer, so dropping the layer frees everything
    # at once (a cycle would keep a 17 GB model's banks until the next collection).
    module = synthetic(SwitchGLU, 64, 32, 64, mx.bfloat16)
    layer = TwoBankExperts(module, range(16), 4, 2)
    for tokens_ in (1, 40):
        mx.eval(layer(*call_args(module, tokens_, 8, False, seed=0)))
    banks = [weakref.ref(layer.hot), weakref.ref(layer.cold)]
    gc.disable()
    try:
        del layer
        assert all(ref() is None for ref in banks)
    finally:
        gc.enable()
