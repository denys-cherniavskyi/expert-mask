"""Checks for the Inkling 2 recorder, two-precision experts and answer log-probs on tiny random looped models.

Needs the oMLX environment (Inkling 2 lives in oMLX); elsewhere the module is skipped:

    nice -n 10 ../secretary/.venv-omlx/bin/python -m pytest -q tests/test_inkling.py

The tiny model has the real model's parts at small sizes: 6 layers in attention-residual blocks of 2, a core of
layers 2-3 run 3 times (10 visits per token), sliding and full attention, a softcapped head over a padded
vocabulary, and expert tables in all three formats an Inkling 2 checkpoint uses: NVFP4 with a per-expert tensor
scale (layers 0, 2, 3, as layers 0-19 of Inkling 2 Mini), affine 4-bit group 64 (layers 1, 5, as Mini's 20-23) and
MXFP8 (layer 4, the source checkpoint's last layers). No downloads.
"""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("omlx.patches.inkling2.model")

import mlx.core as mx  # noqa: E402

from expert_mask import inkling  # noqa: E402
from expert_mask.inkling import InklingRecorder, MixedExperts, apply_variant, expert_size, ink  # noqa: E402
from expert_mask.loop_analysis import passes  # noqa: E402
from expert_mask.record import generate_traced  # noqa: E402

VOCAB, UNPADDED = 320, 300
NVFP4 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
MXFP8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
FORMATS = {0: NVFP4, 2: NVFP4, 3: NVFP4, 4: MXFP8}  # layers 1 and 5 keep the affine default
VISITS = [0, 1, 2, 3, 2, 3, 2, 3, 4, 5]


def tiny_inkling(experts=8, top_k=2, num_passes=3, dtype=mx.bfloat16, seed=0):
    """A random Inkling 2 with a loop, mixed expert formats and real quantized expert codes (see the module doc)."""
    from mlx.utils import tree_flatten

    quant = {"group_size": 64, "bits": 4, "mode": "affine"}
    for layer, spec in FORMATS.items():
        for which in ("w13", "w2"):
            quant[f"model.layers.{layer}.mlp.experts.{which}"] = dict(spec)
    text = dict(
        hidden_size=128, num_hidden_layers=6, vocab_size=VOCAB, unpadded_vocab_size=UNPADDED,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=32,
        sliding_window_size=8, rel_extent=8, d_rel=8, local_layer_ids=[0, 2, 4], n_layers_per_attn_res_block=2,
        n_routed_experts=experts, num_experts_per_tok=top_k, intermediate_size=64, route_scale=8.0,
        loop_config=dict(core_start=2, core_end=4, num_passes=num_passes, gate_rank=8),
    )
    model = ink.Model(ink.ModelArgs(model_type="inkling2_loop", text_config=text, quantization=quant))
    rng = np.random.default_rng(seed)
    keep_fp32 = model.cast_predicate  # False for the tensors a checkpoint ships in float32
    weights = []
    for name, value in tree_flatten(model.parameters()):
        if ".mlp.experts." in name:
            continue
        noise = rng.standard_normal(value.shape).astype(np.float32) * 0.05
        if name.endswith("norm.weight"):
            noise += 1.0
        elif name.endswith("router_weight"):
            noise *= 10  # routing that depends on the token
        elif name.endswith("router_bias"):
            noise *= 0.2
        array = mx.array(noise)
        if name.endswith(("loop_down", "loop_gain_forget")):
            array = array.astype(mx.bfloat16).astype(mx.float32)  # bf16 values in float32, as checkpoints ship them
        elif keep_fp32(name):
            array = array.astype(dtype)
        weights.append((name, array))
    model.load_weights(weights, strict=False)
    for layer in model.model.layers:
        for proj in (layer.mlp.experts.w13, layer.mlp.experts.w2):
            count, out, packed = proj.weight.shape
            w = mx.array(rng.standard_normal((count, out, packed * 32 // proj.bits)).astype(np.float32) * 0.08)
            if proj.mode == "nvfp4":
                amax = [mx.abs(w[e]).max() for e in range(count)]
                codes = [mx.quantize(w[e], mode="nvfp4", global_scale=amax[e]) for e in range(count)]
                proj.weight = mx.stack([c[0] for c in codes])
                proj.scales = mx.stack([c[1] for c in codes])
                proj.global_scale = mx.stack(amax).astype(mx.float32)
            elif proj.mode == "mxfp8":
                proj.weight, proj.scales = mx.quantize(w.astype(dtype), mode="mxfp8")
            else:
                proj.weight, proj.scales, proj.biases = mx.quantize(w.astype(dtype), group_size=proj.group_size, bits=proj.bits)
    mx.eval(model.parameters())
    return model


def prompt(length=21, seed=1):
    return np.random.default_rng(seed).integers(1, UNPADDED, size=length).tolist()


def run(model, ids, prefill=20, steps=6):
    """Logits of an eager prefill (> 16 tokens) and `steps` compiled one-token decode steps, [1, prefill + steps, V]."""
    ids = mx.array(ids)[None]
    cache = model.make_cache()
    out = [model(ids[:, :prefill], cache=cache)]
    for t in range(prefill, prefill + steps):
        out.append(model(ids[:, t : t + 1], cache=cache))
    out = mx.concatenate(out, axis=1)
    mx.eval(out)
    return out


@pytest.fixture(params=[(8, 2), (32, 4)], ids=["8x2-fallback-router", "32x4-metal-router"])
def model(request):
    # oMLX routes with its Metal kernel when the expert count is a multiple of 32, otherwise with mlx ops.
    experts, top_k = request.param
    return tiny_inkling(experts, top_k)


def hot_sets(model, budget=3, seed=0):
    rng = np.random.default_rng(seed)
    total = inkling.num_experts(model.model.layers[0].mlp.experts)
    return {layer.layer_idx: sorted(rng.choice(total, size=budget, replace=False).tolist()) for layer in model.model.layers}


# --- recording -----------------------------------------------------------------------------------------------------


def test_columns_are_layer_visits_in_execution_order(model):
    with InklingRecorder(model) as recorder:
        assert recorder.moe_layers == VISITS
        assert recorder.moe_passes == [0, 0, 0, 0, 1, 1, 2, 2, 0, 0] == passes(VISITS).tolist()


def test_recorder_keeps_outputs_and_puts_the_model_back(model):
    ids = prompt(26)
    before = run(model, ids)
    classes = {path: type(m) for path, m in model.named_modules()}
    with InklingRecorder(model):
        assert inkling.is_eager(model)
        during = run(model, ids)
    after = run(model, ids)
    assert mx.array_equal(before, during) and mx.array_equal(before, after)
    assert {path: type(m) for path, m in model.named_modules()} == classes
    assert not any(layer.__dict__.get("_em_eager") for layer in model.model.layers)


def test_rows_match_tokens_fed_in(model):
    p = prompt()
    with InklingRecorder(model) as recorder:
        trace = generate_traced(model, recorder, p, max_tokens=9)
    top_k = model.args.text.num_experts_per_tok
    assert trace.prompt_len == len(p) and trace.stop == "length" and len(trace.generated) == 9
    assert trace.experts.shape == (len(p) + 9 - 1, len(VISITS), top_k) and trace.experts.dtype == np.uint16
    assert (np.diff(trace.experts.astype(int), axis=-1) > 0).all()  # sorted, distinct
    assert trace.experts.max() < model.args.text.n_routed_experts
    assert trace.moe_layers.tolist() == VISITS


def test_columns_hold_the_experts_each_visit_ran(model, monkeypatch):
    """An independent tap on the experts (every call, in call order) sees what the recorder files under (layer, pass)."""
    calls = []
    unreduced = ink.Inkling2Experts.unreduced

    def spy(self, x, inds, weights):
        calls.append(inds)
        return unreduced(self, x, inds, weights)

    monkeypatch.setattr(ink.Inkling2Experts, "unreduced", spy)
    p = prompt(19)
    with InklingRecorder(model) as recorder:
        trace = generate_traced(model, recorder, p, max_tokens=5)
    forwards = [calls[i : i + len(VISITS)] for i in range(0, len(calls), len(VISITS))]
    assert len(forwards) == 1 + 4 and all(len(f) == len(VISITS) for f in forwards)
    for column in range(len(VISITS)):
        seen = np.concatenate([np.sort(np.array(f[column]).reshape(-1, f[column].shape[-1]), axis=-1) for f in forwards])
        assert np.array_equal(seen, trace.experts[:, column])


def test_greedy_tokens_same_with_and_without_recorder(model):
    p = prompt()
    with InklingRecorder(model) as recorder:
        recorded = generate_traced(model, recorder, p, max_tokens=8)
    cache = model.make_cache()
    logits = model(mx.array(p)[None], cache=cache)
    out = [mx.argmax(logits[0, -1]).item()]
    while len(out) < 8:
        logits = model(mx.array([[out[-1]]]), cache=cache)
        out.append(mx.argmax(logits[0, -1]).item())
    assert recorded.generated.tolist() == out


def test_passes_of_a_core_layer_are_separate_calls(model):
    with InklingRecorder(model) as recorder:
        trace = generate_traced(model, recorder, prompt(), max_tokens=6)
    first, second, third = (trace.experts[:, c] for c in (2, 4, 6))  # layer 2, passes 0-2
    assert not np.array_equal(first, second) and not np.array_equal(second, third)


def test_loop_contrastive_decoding_is_refused():
    model = tiny_inkling()
    assert model.enable_loopcd(False)
    with pytest.raises(ValueError, match="enable_loopcd"):
        InklingRecorder(model)


# --- two precisions ------------------------------------------------------------------------------------------------


def test_same_format_in_both_banks_is_the_source_model(model):
    ids = prompt(26)
    reference = run(model, ids)
    restore = apply_variant(model, hot_sets(model), cold_bits=None)
    assert all(isinstance(layer.mlp.experts, MixedExperts) for layer in model.model.layers)
    assert mx.array_equal(reference, run(model, ids))
    restore()


def test_all_experts_hot_is_the_source_model(model):
    ids = prompt(26)
    reference = run(model, ids)
    total = model.args.text.n_routed_experts
    restore = apply_variant(model, {layer.layer_idx: range(total) for layer in model.model.layers}, cold_bits=2)
    assert all("cold" not in layer.mlp.experts for layer in model.model.layers)
    assert mx.array_equal(reference, run(model, ids))
    restore()


def routed(experts, top_k, rows, dtype, seed=3):
    rng = np.random.default_rng(seed)
    x = mx.array(rng.standard_normal((rows, 128)).astype(np.float32)).astype(dtype)
    inds = mx.array(np.stack([rng.choice(experts, size=top_k, replace=False) for _ in range(rows)]).astype(np.uint32))
    weights = mx.array(rng.random((rows, top_k)).astype(np.float32))
    return x, inds, weights


# 1 row: a decode step (NVFP4: oMLX's per-pair kernel); few slots: gather_qmm unsorted; from 64 slots sorted, where the
# whole table of 32 experts takes gather_qmv below 4 slots per expert (20 x 4) and its matmul above (40 x 4), while a
# bank's smaller table would take the matmul in both.
@pytest.mark.parametrize("rows", [1, 5, 20, 40])
@pytest.mark.parametrize("experts", [8, 32])
@pytest.mark.parametrize("layer", [0, 1, 4], ids=["nvfp4", "affine", "mxfp8"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_each_slot_takes_the_output_of_its_bank(layer, experts, rows, dtype):
    top_k = 2 if experts == 8 else 4
    model = tiny_inkling(experts, top_k)
    source = model.model.layers[layer].mlp.experts
    x, inds, weights = routed(experts, top_k, rows, dtype)
    hot = [1, 4, 6]
    z, w = MixedExperts(source, hot, 2).unreduced(x, inds, weights)
    z4, w4 = source.unreduced(x, inds, weights)  # the whole source table
    z2, w2 = MixedExperts(source, [], 2).unreduced(x, inds, weights)  # the whole table at 2 bits
    is_hot = mx.array(np.isin(np.array(inds), hot))
    assert mx.array_equal(z, mx.where(is_hot[..., None], z4, z2))
    assert mx.array_equal(w, mx.where(is_hot, w4, w2))
    assert not mx.array_equal(z4, z2)


@pytest.mark.parametrize("layer", [0, 1, 4], ids=["nvfp4", "affine", "mxfp8"])
def test_cold_experts_are_the_source_weights_at_2_bits(layer):
    model = tiny_inkling()
    source = model.model.layers[layer].mlp.experts
    cold = MixedExperts(source, [0, 5], 2).cold
    for name in ("w13", "w2"):
        src, low = source[name], cold[name]
        assert (low.mode, low.bits, low.group_size) == ("affine", 2, 64)
        rows = [1, 2, 3, 4, 6, 7]
        if src.mode == "nvfp4":  # MLX's own dequantization with the tensor scale, one expert at a time
            true = mx.stack([
                mx.dequantize(src.weight[r], src.scales[r], group_size=16, bits=4, mode="nvfp4", global_scale=src.global_scale[r], dtype=mx.float32)
                for r in rows
            ])
        else:
            index = mx.array(rows)
            biases = src.biases[index] if "biases" in src else None
            true = mx.dequantize(src.weight[index], src.scales[index], biases, group_size=src.group_size, bits=src.bits, mode=src.mode, dtype=mx.float32)
        back = mx.dequantize(low.weight, low.scales, low.biases, group_size=64, bits=2, dtype=mx.float32)
        want = mx.dequantize(*mx.quantize(true.astype(mx.bfloat16), group_size=64, bits=2), group_size=64, bits=2, dtype=mx.float32)
        # NVFP4: MLX applies the tensor scale in another order than the model does (a float32 step apart), which can
        # move a rare value across a bf16 rounding boundary.
        assert (back == want).mean().item() > (0.99 if src.mode == "nvfp4" else 1.0 - 1e-9)


def test_variant_runs_prefill_and_decode(model):
    ids = prompt(26)
    reference = run(model, ids)
    restore = apply_variant(model, hot_sets(model), cold_bits=2)
    out = run(model, ids)
    full = model(mx.array(ids)[None])
    assert mx.isfinite(out[..., :UNPADDED]).all().item()
    assert (out[..., UNPADDED:] == -mx.inf).all().item()
    assert not mx.array_equal(reference, out)
    # Cached decode against one forward over all tokens: the source model itself differs here by a few bf16 steps
    # of its logits (up to 0.008 on these prompts), from the different kernels of the two paths.
    assert mx.abs(out[..., :UNPADDED] - full[..., :UNPADDED]).max().item() < 0.05
    restore()


def test_swap_after_decode_reaches_the_compiled_decode_steps():
    """Compiled decode stages keep the experts they were traced with; the variant must reach them anyway."""
    ids = prompt(26)
    used = tiny_inkling()
    reference = run(used, ids)  # traces the compiled stages with the source experts
    restore = apply_variant(used, hot_sets(used), cold_bits=2)
    after = run(used, ids)
    fresh = tiny_inkling()
    apply_variant(fresh, hot_sets(fresh), cold_bits=2)
    assert mx.array_equal(after, run(fresh, ids))
    assert not mx.array_equal(after[:, 20:], reference[:, 20:])
    restore()
    assert mx.array_equal(run(used, ids), reference)
    assert not any(layer.__dict__.get("_em_eager") for layer in used.model.layers)


def test_without_keeping_the_source_experts_are_dropped():
    ids = prompt(26)
    kept = tiny_inkling()
    apply_variant(kept, hot_sets(kept), cold_bits=2)
    model = tiny_inkling()
    run(model, ids)
    originals = [weakref.ref(layer.mlp.experts) for layer in model.model.layers]
    restore = apply_variant(model, hot_sets(model), cold_bits=2, keep=False)
    gc.collect()
    assert all(ref() is None for ref in originals)
    assert mx.array_equal(run(model, ids), run(kept, ids))
    restore()  # nothing to put back
    assert all(isinstance(layer.mlp.experts, MixedExperts) for layer in model.model.layers)


def test_size_is_the_hot_share_in_the_source_format_plus_the_cold_share_at_2_bits(model):
    total = model.args.text.n_routed_experts
    source = expert_size(model)
    restore = apply_variant(model, {layer.layer_idx: [] for layer in model.model.layers}, cold_bits=2)
    two = expert_size(model)
    restore()
    restore = apply_variant(model, hot_sets(model), cold_bits=2)
    mixed = expert_size(model)
    restore()
    assert mixed["weights"] == source["weights"] == two["weights"]
    assert mixed["bytes"] * total == source["bytes"] * 3 + two["bytes"] * (total - 3)
    assert two["bits_per_weight"] == pytest.approx(2.5)  # 2 bits + a bf16 scale and bias per 64
    assert two["bits_per_weight"] < mixed["bits_per_weight"] < source["bits_per_weight"]


# --- answer log-probabilities ---------------------------------------------------------------------------------------


def test_answer_logprobs_match_a_full_forward(model):
    tokens = np.array(prompt(30), dtype=np.int32)
    trace = SimpleNamespace(tokens=tokens, prompt_len=12)
    got = inkling.answer_logprobs(model, trace)
    full = model(mx.array(tokens[None, :-1]))[0, 11:].astype(mx.float32)
    expected = full - mx.logsumexp(full, axis=-1, keepdims=True)
    assert got.shape == (30 - 12, VOCAB)
    assert mx.allclose(got[:, :UNPADDED], expected[:, :UNPADDED], atol=1e-4)
    assert (got[:, UNPADDED:] == -mx.inf).all().item()


# --- scripts, end to end ---------------------------------------------------------------------------------------------
# The scripts load the model by name through mlx_lm.load; here it builds a tiny model instead.

import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import mlx_lm  # noqa: E402

from expert_mask.record import load_trace, save_trace  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETS = ("chat", "humaneval", "mbpp", "gsm8k", "agent")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    eos_token_ids = []

    def __init__(self):
        self.template_kwargs = []

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kwargs):
        self.template_kwargs.append(kwargs)
        return [1 + ord(c) % (UNPADDED - 1) for m in messages for c in m["content"]]

    def encode(self, text):
        return [1 + ord(c) % (UNPADDED - 1) for c in text]

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def test_record_script(tmp_path, monkeypatch):
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (tiny_inkling(), tokenizer))
    prompts = tmp_path / "p.jsonl"
    prompts.write_text(
        json.dumps({"id": "chat/0", "messages": [{"role": "user", "content": "hello there, loop"}]}) + "\n"
        + json.dumps({"id": "chat/1", "text": "plain text prompt"}) + "\n"
    )
    out = tmp_path / "run"
    script("record_inkling").main(["--model", "tiny", "--prompts", str(prompts), "--out", str(out), "--max-tokens", "5"])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["moe_layers"] == VISITS and meta["moe_passes"] == passes(VISITS).tolist()
    assert meta["num_experts"] == 8 and meta["reasoning_effort"] == "none"
    assert tokenizer.template_kwargs == [{"reasoning_effort": "none"}]
    lines = [json.loads(line) for line in (out / "outputs.jsonl").read_text().splitlines()]
    assert [line["id"] for line in lines] == ["chat/0", "chat/1"]
    trace = load_trace(out / "traces" / "chat__0.npz")
    assert trace.experts.shape == (len(trace.tokens) - 1, len(VISITS), 2) and len(trace.generated) == 5


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    model = tiny_inkling()
    rng = np.random.default_rng(0)
    out = tmp_path / "run"
    (out / "traces").mkdir(parents=True)
    lines = []
    with InklingRecorder(model) as recorder:
        for name in SETS:
            for i in range(4):
                p = rng.integers(1, UNPADDED, size=int(rng.integers(5, 12))).tolist()
                trace = generate_traced(model, recorder, p, max_tokens=int(rng.integers(6, 14)))
                save_trace(out / "traces" / f"{name}__{i}.npz", trace)
                lines.append(json.dumps({"id": f"{name}/{i}"}))
        moe_layers = recorder.moe_layers
    (out / "outputs.jsonl").write_text("\n".join(lines) + "\n")
    meta = {"model": "tiny", "revision": "none", "moe_layers": moe_layers, "num_experts": 8}
    (out / "meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (tiny_inkling(), None))
    return out


@pytest.mark.parametrize("reload", [False, True], ids=["in-place", "reload"])
def test_kl_script(fake_run, tmp_path, reload):
    out = tmp_path / "kl"
    argv = [str(fake_run), "--out", str(out), "--budgets", "3", "--topk", "16"] + (["--reload"] if reload else [])
    script("kl_eval_inkling").main(argv)
    results = {json.loads(line)["variant"]: json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()}
    masks = ["set:" + name for name in SETS] + ["all-sets", "random"]
    assert sorted(results) == sorted(["4-bit", "all-3bit", "all-2bit"] + [f"4/2 hot=3 mask={m}" for m in masks])
    assert all(row["kl"] == 0.0 for row in results["4-bit"]["requests"].values())
    assert len(results["all-2bit"]["requests"]) == 5 * 2  # the second half of every set
    assert all(row["kl"] >= 0 for row in results["all-2bit"]["requests"].values())
    assert np.mean([row["kl"] for row in results["all-2bit"]["requests"].values()]) > 0
    assert results["4/2 hot=3 mask=all-sets"]["bits_per_weight"] < results["4-bit"]["bits_per_weight"]
    meta = json.loads((out / "meta.json").read_text())
    assert all(len(mask) == 6 and all(len(row) == 3 for row in mask) for mask in meta["masks"].values())
    assert (out / "report.md").exists()


def test_kl_script_scores_what_the_module_computes(fake_run, tmp_path):
    """One variant's KL in results.jsonl equals answer_logprobs + kl_eval.score done by hand on the same masks."""
    out = tmp_path / "kl"
    script("kl_eval_inkling").main([str(fake_run), "--out", str(out), "--budgets", "3", "--topk", "16", "--only", "4/2 hot=3 mask=all-sets", "--no-uniform"])
    kl_eval = script("kl_eval")
    meta = json.loads((out / "meta.json").read_text())
    line = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()][-1]
    request = meta["evaluate"][0]
    trace = load_trace(fake_run / "traces" / (request.replace("/", "__") + ".npz"))
    model = tiny_inkling()
    reference = inkling.answer_logprobs(model, trace)
    values, indices = kl_eval.top_tokens(reference, 16)
    apply_variant(model, dict(zip(range(6), meta["masks"]["4/2 hot=3 mask=all-sets"])), 2)
    answer = mx.array(trace.tokens[trace.prompt_len :].astype(np.int32))
    expected = kl_eval.score(values, indices, inkling.answer_logprobs(model, trace), answer)
    assert line["requests"][request] == pytest.approx(expected)


def test_h5_script(fake_run):
    script("inkling_h5").main([str(fake_run), "--budgets", "2", "4"])
    result = json.loads((fake_run / "h5.json").read_text())
    assert set(result["decode"]) == {"2", "3"} and set(result["recall"]) == {"2", "4"}
    for phase in ("decode", "prefill"):
        for v in result[phase].values():
            assert set(v["pairs"]) == {"0-1", "0-2", "1-2"} and all(0 <= x <= 1 for x in v["pairs"].values())
            assert 1 <= v["distinct"] <= 3
    for budget in result["recall"].values():
        for v in budget.values():
            assert all(0 <= x <= 1 for kind in ("shared", "own", "first") for x in v[kind])
    assert "## Token overlap between passes" in (fake_run / "h5.md").read_text()
