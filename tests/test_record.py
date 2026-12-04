"""Checks for the expert recorder on tiny randomly initialised MoE models (no downloads)."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import gpt_oss, olmoe, qwen3_moe

from expert_mask.record import Recorder, generate_traced, load_trace, save_trace

VOCAB = 97


def tiny_olmoe():
    args = olmoe.ModelArgs(
        model_type="olmoe",
        hidden_size=64,
        num_hidden_layers=3,
        intermediate_size=32,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        num_experts=8,
        num_experts_per_tok=2,
    )
    return olmoe.Model(args)


def tiny_qwen3_moe():
    # Layer 1 is dense, so only layers 0 and 2 have experts.
    args = qwen3_moe.ModelArgs(
        model_type="qwen3_moe",
        hidden_size=64,
        num_hidden_layers=3,
        intermediate_size=64,
        num_attention_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[1],
        moe_intermediate_size=32,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        num_key_value_heads=2,
        head_dim=16,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        max_position_embeddings=512,
        norm_topk_prob=True,
    )
    return qwen3_moe.Model(args)


def tiny_gpt_oss():
    args = gpt_oss.ModelArgs(
        num_hidden_layers=2,
        num_local_experts=8,
        num_experts_per_tok=2,
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=32,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
    )
    return gpt_oss.Model(args)


def quantized(build):
    def make():
        model = build()
        nn.quantize(model, group_size=32, bits=4)
        return model

    make.__name__ = f"quantized_{build.__name__}"
    return make


BUILDERS = [tiny_olmoe, tiny_qwen3_moe, tiny_gpt_oss, quantized(tiny_olmoe)]
MOE_LAYERS = {"tiny_olmoe": [0, 1, 2], "tiny_qwen3_moe": [0, 2], "tiny_gpt_oss": [0, 1], "quantized_tiny_olmoe": [0, 1, 2]}


@pytest.fixture(params=BUILDERS, ids=lambda b: b.__name__)
def model_and_name(request):
    mx.random.seed(0)
    model = request.param()
    mx.eval(model.parameters())
    return model, request.param.__name__


def prompt(length=21, seed=1):
    return np.random.default_rng(seed).integers(1, VOCAB, size=length).tolist()


def test_finds_every_moe_layer(model_and_name):
    model, name = model_and_name
    with Recorder(model) as recorder:
        assert recorder.moe_layers == MOE_LAYERS[name]


def test_taps_do_not_change_outputs(model_and_name):
    model, _ = model_and_name
    x = mx.array(prompt())[None]
    before = model(x)
    classes = {path: type(m) for path, m in model.named_modules()}
    with Recorder(model, logits=True):
        during = model(x)
    after = model(x)
    assert mx.array_equal(before, during) and mx.array_equal(before, after)
    assert {path: type(m) for path, m in model.named_modules()} == classes


def test_rows_match_tokens_fed_in(model_and_name):
    model, _ = model_and_name
    p = prompt()
    with Recorder(model) as recorder:
        trace = generate_traced(model, recorder, p, max_tokens=9)
    assert trace.prompt_len == len(p)
    assert trace.stop == "length" and len(trace.generated) == 9
    assert trace.experts.shape == (len(p) + 9 - 1, len(recorder.moe_layers), 2)
    assert trace.experts.dtype == np.uint16
    # Sorted per row, distinct experts, in range.
    assert (np.diff(trace.experts.astype(int), axis=-1) > 0).all()
    assert trace.experts.max() < 8


def test_experts_are_router_top_k(model_and_name):
    model, _ = model_and_name
    with Recorder(model, logits=True) as recorder:
        trace = generate_traced(model, recorder, prompt(), max_tokens=6)
    assert trace.logits.shape[:2] == trace.experts.shape[:2] and trace.logits.shape[2] == 8
    top = np.sort(np.argsort(-trace.logits.astype(np.float32), axis=-1)[..., :2], axis=-1)
    assert np.array_equal(top, trace.experts)


def test_greedy_output_same_with_and_without_recorder(model_and_name):
    model, _ = model_and_name
    p = prompt()
    with Recorder(model) as recorder:
        recorded = generate_traced(model, recorder, p, max_tokens=8)
    # Plain greedy loop on the untapped model.
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    logits = model(mx.array(p)[None], cache=cache)
    out = [mx.argmax(logits[0, -1]).item()]
    while len(out) < 8:
        logits = model(mx.array([[out[-1]]]), cache=cache)
        out.append(mx.argmax(logits[0, -1]).item())
    assert recorded.generated.tolist() == out


def test_chunked_prefill_records_the_same(model_and_name):
    model, _ = model_and_name
    p = prompt(length=23)
    with Recorder(model) as recorder:
        whole = generate_traced(model, recorder, p, max_tokens=4, prefill_step=512)
        chunked = generate_traced(model, recorder, p, max_tokens=4, prefill_step=5)
    assert np.array_equal(whole.experts, chunked.experts)


def test_stops_on_eos(model_and_name):
    model, _ = model_and_name
    p = prompt()
    with Recorder(model) as recorder:
        free = generate_traced(model, recorder, p, max_tokens=6)
        eos = int(free.generated[2])
        stopped = generate_traced(model, recorder, p, max_tokens=6, eos_ids={eos})
    first = free.generated.tolist().index(eos)
    assert stopped.stop == "eos"
    assert stopped.generated.tolist() == free.generated.tolist()[: first + 1]
    assert len(stopped.experts) == len(stopped.tokens) - 1


def test_save_and_load(tmp_path, model_and_name):
    model, _ = model_and_name
    with Recorder(model, logits=True) as recorder:
        trace = generate_traced(model, recorder, prompt(), max_tokens=5)
    save_trace(tmp_path / "t.npz", trace)
    loaded = load_trace(tmp_path / "t.npz")
    for field in ("tokens", "experts", "moe_layers", "logits"):
        assert np.array_equal(getattr(loaded, field), getattr(trace, field))
    assert (loaded.prompt_len, loaded.stop) == (trace.prompt_len, trace.stop)
