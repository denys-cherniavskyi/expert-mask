"""Checks for the top-k KL of scripts/kl_eval.py on random distributions and tiny models (no downloads)."""

import importlib.util
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from types import SimpleNamespace
from tests.test_record import VOCAB, quantized, tiny_olmoe, tiny_qwen3_moe

spec = importlib.util.spec_from_file_location("kl_eval", Path(__file__).resolve().parents[1] / "scripts" / "kl_eval.py")
kl_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kl_eval)


def log_softmax(x):
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def exact_kl(ref, var):
    return (mx.exp(ref) * (ref - var)).sum(axis=-1).mean().item()


@pytest.fixture
def pair():
    mx.random.seed(0)
    ref = log_softmax(3 * mx.random.normal((40, 200)))
    var = log_softmax(ref + 0.5 * mx.random.normal((40, 200)))
    answer = mx.argmax(ref, axis=-1).astype(mx.int32)
    return ref, var, answer


def test_top_k_over_the_whole_vocabulary_is_the_exact_kl(pair):
    ref, var, answer = pair
    values, indices = kl_eval.top_tokens(ref, 200)
    got = kl_eval.score(values, indices, var, answer)
    assert got["kl"] == pytest.approx(exact_kl(ref, var), rel=2e-3)
    assert got["top1"] == pytest.approx((mx.argmax(ref, -1) == mx.argmax(var, -1)).mean().item())


@pytest.mark.parametrize("k", [1, 8, 64])
def test_top_k_kl_is_a_lower_bound_of_the_exact_kl(pair, k):
    ref, var, answer = pair
    values, indices = kl_eval.top_tokens(ref, k)
    got = kl_eval.score(values, indices, var, answer)["kl"]
    assert 0 <= got <= exact_kl(ref, var) + 1e-4


@pytest.mark.parametrize("build", [quantized(tiny_olmoe), quantized(tiny_qwen3_moe)], ids=lambda b: b.__name__)
def test_head_on_answer_positions_only_matches_a_full_forward(build):
    mx.random.seed(0)
    model = build()
    mx.eval(model.parameters())
    tokens = np.random.default_rng(0).integers(0, VOCAB, 30).astype(np.int32)
    trace = SimpleNamespace(tokens=tokens, prompt_len=12)
    full = model(mx.array(tokens[None, :-1]))[0, 11:].astype(mx.float32)
    assert mx.allclose(kl_eval.answer_logprobs(model, trace), log_softmax(full), atol=1e-4)


def test_kept_experts_join_every_mask_and_the_name_still_names_its_set():
    rng = np.random.default_rng(0)
    pick = []
    for name in kl_eval.SETS:
        for i in range(2):
            experts = rng.integers(0, 16, size=(30, 4, 2)).astype(np.uint16)
            pick.append({"id": f"{name}/{i}", "set": name, "trace": SimpleNamespace(experts=experts, prompt_len=10)})
    keep = kl_eval.parse_keep(["1:3", "2:5", "2:6"])
    assert keep == {1: [3], 2: [5, 6]}
    plain = {n: m for n, _, _, m in kl_eval.variants(pick, [4], 16, 4, 0, ("set", "random"), (0,), False)}
    kept = {n: m for n, _, _, m in kl_eval.variants(pick, [4], 16, 4, 0, ("set", "random"), (0,), True, keep=keep, keep_label="se")}
    assert sorted(kept) == sorted(n.replace("mask=" + n.split("mask=")[1], "mask=" + n.split("mask=")[1] + "+se") for n in plain)
    for name, mask in plain.items():
        rows = kept[name.replace(name.split("mask=")[1], name.split("mask=")[1] + "+se")]
        assert rows[0] == mask[0] and rows[3] == mask[3]
        assert set(rows[1]) == set(mask[1]) | {3} and set(rows[2]) == set(mask[2]) | {5, 6}
    assert kl_eval.own_set("4/0 hot=4 mask=set:gsm8k+se") == "gsm8k"
    assert kl_eval.own_set("4/0 hot=4 mask=random+se") is None


def test_pick_sets_how_many_requests_pick_the_masks():
    ke = kl_eval
    requests = [{"id": f"{s}/{i}", "set": s} for s in ("gsm8k", "chat") for i in range(8)]
    pick, evaluate = ke.split(requests)
    assert [r["id"] for r in pick] == [f"chat/{i}" for i in range(4)] + [f"gsm8k/{i}" for i in range(4)]
    assert ke.split(requests, 4) == (pick, evaluate)  # half, as without --pick
    pick, evaluate = ke.split(requests, 2)
    assert [r["id"] for r in pick] == ["chat/0", "chat/1", "gsm8k/0", "gsm8k/1"]
    assert len(evaluate) == 12 and {r["id"] for r in evaluate}.isdisjoint(r["id"] for r in pick)
    with pytest.raises(SystemExit):
        ke.split(requests, 8)


@pytest.mark.parametrize("build", [quantized(tiny_olmoe), quantized(tiny_qwen3_moe)], ids=lambda b: b.__name__)
def test_long_sequences_in_pieces_give_the_whole_pass(build):
    # kl_eval.hidden_states (2.12.2026): sequences longer than CHUNK run in pieces with a KV cache, as MLX's CUDA backend
    # fails on the quantized expert matmul above 65,535 (token, expert) slots; shorter ones take the whole pass as before
    mx.random.seed(0)
    model = build()
    mx.eval(model.parameters())
    tokens = mx.array([np.random.default_rng(0).integers(1, VOCAB, size=300).tolist()])
    whole = model.model(tokens)
    assert mx.allclose(kl_eval.hidden_states(model.model, tokens, chunk=64), whole, atol=1e-5).item()
    assert mx.array_equal(kl_eval.hidden_states(model.model, tokens, chunk=300), whole).item()
