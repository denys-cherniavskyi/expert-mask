"""Pieces of scripts/e4_estimate.py that must agree with the scripts it stands beside."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

spec = importlib.util.spec_from_file_location("e4_estimate", Path(__file__).resolve().parents[1] / "scripts" / "e4_estimate.py")
e4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e4)


def test_mean_of_shares_is_kl_eval_usage_over_its_size():
    rng = np.random.default_rng(0)
    traces = [SimpleNamespace(experts=rng.integers(0, 16, size=(rng.integers(5, 30), 3, 2)), prompt_len=4) for _ in range(5)]
    usage = e4.kl.usage([{"trace": t} for t in traces], 16)
    mine = sum(e4.shares(e4.an.counts(t.experts[t.prompt_len :], 16)) for t in traces)
    assert np.allclose(usage, mine)


def test_top_set_breaks_ties_to_the_lower_index_like_mixed_top_experts():
    scores = np.array([[1.0, 3.0, 3.0, 3.0, 0.0]])
    assert e4.top_set(scores, 2)[0].tolist() == [False, True, True, False, False]
    # mixed.top_experts: np.argsort(-counts, kind="stable")[:, :budget]
    assert sorted(np.argsort(-scores, axis=-1, kind="stable")[0, :2].tolist()) == [1, 2]


def test_blend_with_lambda_zero_is_the_own_mask():
    rng = np.random.default_rng(2)
    own, prefill = rng.random((4, 16)), rng.random((4, 16))
    assert (e4.top_set(e4.blend_scores(own, prefill, 0.0), 5) == e4.top_set(own, 5)).all()


def test_coverage_counts_choices_in_the_hot_set():
    decode = np.array([[3, 1, 0, 0], [0, 0, 2, 2]])
    mask = np.array([[True, False, False, False], [False, False, True, False]])
    assert e4.coverage(mask, decode) == 5 / 8


def test_nearest_centroid_and_text_vectors():
    cents = {"math": e4.text_vector("solve for x: 2x + 3 = 7"), "code": e4.text_vector("def f(x):\n    return x + 1")}
    assert e4.nearest(e4.text_vector("solve for y: 3y - 1 = 8"), cents) == "math"
    assert e4.nearest(e4.text_vector("def g(y):\n    return y * 2"), cents) == "code"
    assert np.isclose(np.linalg.norm(e4.text_vector("abcdef")), 1.0)


def test_report_parser_reads_h2_and_stops_before_h3(tmp_path):
    report = tmp_path / "report.md"
    report.write_text(
        "## H2. Recall\n\n### Budget 32 of 128 experts per layer (random: 25.0%)\n\n"
        "| Set | prefill-prob | prefill-count | set-global | all-global | LRU | oracle |\n|---|---|---|---|---|---|---|\n"
        "| agent | — | 66.5% ± 3.5% | 75.1% ± 3.4% | 59.7% ± 2.5% | 77.5% ± 1.4% | 77.9% ± 2.4% |\n\n"
        "## H3. Drift\n\n| Set | tokens 0–128 |\n|---|---|\n| agent | 10.0% ± 1.0% |\n"
    )
    out = e4.report_numbers(report)
    assert np.isclose(out[32]["agent"]["set-global"], 0.751) and np.isclose(out[32]["agent"]["oracle"], 0.779)
    assert out[32]["agent"]["prefill-prob"] is None and list(out) == [32]
