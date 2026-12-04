"""End-to-end runs of scripts/sensitivity.py and scripts/kl_eval.py on a tiny model and a fake run.

The real scripts load a model by name; here mlx_lm.load is replaced by a builder of a tiny
quantized Qwen3-MoE, and the run directory is recorded from that model on random prompts.
"""

import importlib.util
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np
import pytest

from expert_mask.record import Recorder, generate_traced, save_trace
from tests.test_record import VOCAB, quantized, tiny_qwen3_moe

ROOT = Path(__file__).resolve().parents[1]
SETS = ("chat", "humaneval", "mbpp", "gsm8k", "agent")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build():
    mx.random.seed(0)
    model = quantized(tiny_qwen3_moe)()
    mx.eval(model.parameters())
    return model


@pytest.fixture
def run(tmp_path, monkeypatch):
    model = build()
    recorder = Recorder(model)
    rng = np.random.default_rng(0)
    out = tmp_path / "run"
    (out / "traces").mkdir(parents=True)
    lines = []
    for name in SETS:
        for i in range(4):
            prompt = rng.integers(1, VOCAB, size=int(rng.integers(5, 12))).tolist()
            trace = generate_traced(model, recorder, prompt, max_tokens=int(rng.integers(6, 14)))
            request_id = f"{name}/{i}"
            save_trace(out / "traces" / f"{name}__{i}.npz", trace)
            lines.append(json.dumps({"id": request_id}))
    recorder.close()
    (out / "outputs.jsonl").write_text("\n".join(lines) + "\n")
    (out / "meta.json").write_text(json.dumps({"model": "tiny", "revision": "none"}))
    monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (build(), None))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return out


def test_sensitivity_then_kl_with_every_new_variant_kind(run, tmp_path, monkeypatch):
    sens_path = tmp_path / "sens.npz"
    monkeypatch.setattr(sys, "argv", ["sensitivity.py", str(run), "--out", str(sens_path)])
    script("sensitivity").main()
    data = np.load(sens_path)
    assert data["damage"].shape == data["count"].shape == (5, len(data["layers"]), 8)
    assert (data["damage"] >= 0).all() and data["count"].sum() > 0

    kl_out = tmp_path / "kl"
    base = ["kl_eval.py", str(run), "--out", str(kl_out), "--reload"]
    monkeypatch.setattr(sys, "argv", base + ["--budgets", "3", "--kinds", "set", "random"])
    script("kl_eval").main()
    first = [json.loads(l)["variant"] for l in (kl_out / "results.jsonl").read_text().splitlines()]
    assert first[:3] == ["4-bit", "all-3bit", "all-2bit"]

    monkeypatch.setattr(
        sys,
        "argv",
        base
        + ["--budgets", "3", "--kinds", "fs", "s", "--cold-bits", "2", "3", "0", "--no-uniform", "--own-only", "--sensitivity", str(sens_path)],
    )
    script("kl_eval").main()
    rows = {json.loads(l)["variant"]: json.loads(l) for l in (kl_out / "results.jsonl").read_text().splitlines()}
    assert "4/0 hot=3 mask=fs:gsm8k" in rows and "4/3 hot=3 mask=s:chat" in rows
    assert set(k.split("/")[0] for k in rows["4/2 hot=3 mask=fs:agent"]["requests"]) == {"agent"}  # own-only
    pruned = rows["4/0 hot=3 mask=fs:gsm8k"]
    assert pruned["bits_per_weight"] == pytest.approx(rows["4-bit"]["bits_per_weight"] * 3 / 8)
    assert all(np.isfinite(v["kl"]) and v["kl"] >= -1e-6 for v in pruned["requests"].values())

    monkeypatch.setattr(sys, "argv", base + ["--budgets", "4", "--kinds", "set", "--cold-bits", "0", "--no-uniform", "--mask-sets", "gsm8k", "--eval-sets", "gsm8k"])
    script("kl_eval").main()
    meta = json.loads((kl_out / "meta.json").read_text())
    assert {"4/2 hot=3 mask=set:chat", "4/0 hot=3 mask=fs:gsm8k", "4/0 hot=4 mask=set:gsm8k"} <= set(meta["masks"])  # masks accumulate
    rows = {json.loads(l)["variant"]: json.loads(l) for l in (kl_out / "results.jsonl").read_text().splitlines()}
    assert set(k.split("/")[0] for k in rows["4/0 hot=4 mask=set:gsm8k"]["requests"]) == {"gsm8k"}
    report = (kl_out / "report.md").read_text()
    assert "4/2 hot=3 mask=set:chat" in report and "4/0 hot=4 mask=set:gsm8k" in report


def record_run(out, ids, seed, meta=None):
    """A run folder recorded from the tiny model: one random prompt per id."""
    model = build()
    recorder = Recorder(model)
    rng = np.random.default_rng(seed)
    (out / "traces").mkdir(parents=True)
    for request_id in ids:
        prompt = rng.integers(1, VOCAB, size=int(rng.integers(5, 12))).tolist()
        trace = generate_traced(model, recorder, prompt, max_tokens=int(rng.integers(6, 14)))
        save_trace(out / "traces" / (request_id.replace("/", "__") + ".npz"), trace)
    recorder.close()
    (out / "outputs.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
    (out / "meta.json").write_text(json.dumps(meta or {"model": "tiny", "revision": "none"}))
    return out


def test_kl_scores_masks_of_one_run_on_requests_of_another(run, tmp_path, monkeypatch):
    kl_eval = script("kl_eval")
    math_ids = [f"math/{subject}/{row}" for subject, row in [("algebra", 3), ("geometry", 7), ("algebra", 9), ("precalculus", 1)]]
    math_run = record_run(tmp_path / "math_run", math_ids, seed=1)
    assert kl_eval.set_names([{"set": s} for s in ["math", "gsm8k", "chat", "math", "zeta"]]) == ["chat", "gsm8k", "math", "zeta"]

    out = tmp_path / "kl_math"
    argv = ["kl_eval.py", str(run), str(math_run), "--sets", "gsm8k", "math", "--out", str(out), "--reload", "--budgets", "3"]
    monkeypatch.setattr(sys, "argv", argv + ["--kinds", "set", "all-sets", "random", "--cold-bits", "2", "0", "--eval-sets", "math"])
    kl_eval.main()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["run"] == [str(run), str(math_run)]
    assert meta["pick"] == [f"gsm8k/{i}" for i in range(2)] + math_ids[:2]
    assert meta["evaluate"] == math_ids[2:]
    rows = {json.loads(l)["variant"]: json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()}
    expected = {"4-bit", "all-3bit", "all-2bit"} | {f"4/{c} hot=3 mask={m}" for c in (2, 0) for m in ("set:gsm8k", "set:math", "all-sets", "random")}
    assert set(rows) == expected
    assert all(set(r["requests"]) == set(math_ids[2:]) for r in rows.values())

    requests = kl_eval.load_requests([run, math_run], ["gsm8k", "math"])
    pick, _ = kl_eval.split(requests)
    from expert_mask.mixed import top_experts

    assert meta["masks"]["4/2 hot=3 mask=all-sets"] == top_experts(kl_eval.usage(pick, 8), 3)  # all-sets = gsm8k and math only
    assert meta["masks"]["4/2 hot=3 mask=set:math"] == top_experts(kl_eval.usage([r for r in pick if r["set"] == "math"], 8), 3)
    report = (out / "report.md").read_text()
    assert "| variant | bits/weight | math |" in report

    # removal with kept experts, added to the same folder
    monkeypatch.setattr(sys, "argv", argv + ["--kinds", "set", "random", "--cold-bits", "0", "--no-uniform", "--eval-sets", "math", "--keep", "0:1", "--keep-label", "se"])
    kl_eval.main()
    meta = json.loads((out / "meta.json").read_text())
    assert 1 in meta["masks"]["4/0 hot=3 mask=set:gsm8k+se"][0]
    assert "4/0 hot=3 mask=random+se" in {json.loads(l)["variant"] for l in (out / "results.jsonl").read_text().splitlines()}


def test_kl_refuses_mixed_models_duplicate_ids_and_missing_sets(run, tmp_path, monkeypatch):
    kl_eval = script("kl_eval")
    other = record_run(tmp_path / "other", ["math/algebra/1", "math/algebra/2"], seed=2, meta={"model": "tiny", "revision": "other"})
    monkeypatch.setattr(sys, "argv", ["kl_eval.py", str(run), str(other), "--out", str(tmp_path / "a")])
    with pytest.raises(SystemExit, match="different models"):
        kl_eval.main()
    with pytest.raises(SystemExit, match="more than one run"):
        kl_eval.load_requests([run, run])
    monkeypatch.setattr(sys, "argv", ["kl_eval.py", str(run), "--sets", "gsm8k", "--eval-sets", "math", "--out", str(tmp_path / "b")])
    with pytest.raises(SystemExit, match="no requests of"):
        kl_eval.main()


def test_extra_masks_score_like_the_masks_they_copy_and_eval_skip_drops_the_first(run, tmp_path, monkeypatch):
    # scripts/kl_eval.py --extra-masks and --eval-skip (prereg/mask_bootstrap.md): a mask passed in scores exactly as the
    # same mask picked by kl_eval.py, counts as its set's mask for --own-only, and --eval-skip 1 keeps one of two
    first = tmp_path / "kl_first"
    monkeypatch.setattr(sys, "argv", ["kl_eval.py", str(run), "--out", str(first), "--reload", "--budgets", "3", "--kinds", "set", "--no-uniform", "--own-only"])
    script("kl_eval").main()
    mask = json.loads((first / "meta.json").read_text())["masks"]["4/2 hot=3 mask=set:gsm8k"]
    extra = tmp_path / "masks.json"
    extra.write_text(json.dumps({"copy:gsm8k": mask}))
    out = tmp_path / "kl_extra"
    monkeypatch.setattr(sys, "argv", ["kl_eval.py", str(run), "--out", str(out), "--reload", "--budgets", "3", "--kinds", "set",
                                      "--mask-sets", "gsm8k", "--no-uniform", "--own-only", "--eval-skip", "1", "--extra-masks", str(extra),
                                      "--only", "4/2 hot=3 mask=set:gsm8k", "4/2 hot=3 mask=copy"])
    script("kl_eval").main()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["evaluate"] == [f"{s}/3" for s in SETS]  # 4 per set: 2 pick, 2 evaluated, the first of them skipped
    rows = {json.loads(l)["variant"]: json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()}
    assert set(rows) == {"4-bit", "4/2 hot=3 mask=set:gsm8k", "4/2 hot=3 mask=copy:gsm8k"}
    assert rows["4/2 hot=3 mask=copy:gsm8k"]["requests"] == rows["4/2 hot=3 mask=set:gsm8k"]["requests"]
    assert list(rows["4/2 hot=3 mask=copy:gsm8k"]["requests"]) == ["gsm8k/3"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"short:gsm8k": mask[:-1]}))
    monkeypatch.setattr(sys, "argv", ["kl_eval.py", str(run), "--out", str(tmp_path / "kl_bad"), "--budgets", "3", "--kinds", "set", "--extra-masks", str(bad)])
    with pytest.raises(SystemExit):
        script("kl_eval").main()
