"""End-to-end runs of scripts/gsm8k_eval.py on the tiny quantized Qwen3-MoE with a stand-in tokenizer.

GSM8K output must keep the file names, row fields and summary fields of the first runs
(runs/2026-11-26_qwen_e3_gsm8k); MATH rows add the cut flag and score boxed answers.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx_lm
import pytest

from tests.test_record import VOCAB
from tests.test_scripts import build, script

ROOT = Path(__file__).resolve().parents[1]
GSM8K_ROW = ["id", "gold", "answer", "correct", "generated", "text"]
SUMMARY = ["variant", "problems", "first", "accuracy", "bits_per_weight", "seconds", "generated_tokens", "hit_max_tokens", "generation_tps", "peak_memory_gb", "batch"]


class Tokenizer:
    """Enough of a tokenizer for record.encode and batch_generate: bytes in, numbers out."""

    eos_token_ids = {0}

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True):
        text = "".join(m["content"] for m in messages)
        return [1 + b % (VOCAB - 1) for b in text.encode()][:20]

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (build(), Tokenizer()))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    masks = tmp_path / "meta.json"
    masks.write_text(json.dumps({"model": "tiny", "revision": "none", "masks": {"4/2 hot=3 mask=set:gsm8k": [[0, 1, 2], [3, 4, 5]]}}))

    def data(name, rows):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    return tmp_path, masks, data


def run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["gsm8k_eval.py"] + argv)
    script("gsm8k_eval").main()


def test_gsm8k_output_keeps_its_names_and_fields(setup, monkeypatch, capsys):
    tmp_path, masks, data = setup
    problems = data("gsm8k", [{"id": f"gsm8k/{i}", "gold": str(i), "messages": [{"role": "user", "content": f"Question {i} " * 3}]} for i in range(4)])
    out = tmp_path / "out"
    argv = ["--masks", str(masks), "--out", str(out), "--problems", str(problems), "--start", "0", "--end", "4", "--max-tokens", "6", "--batch", "2", "--reload"]
    run(monkeypatch, argv + ["--variants", "4-bit", "all-2bit", "4/2 hot=3 mask=set:gsm8k"])
    assert sorted(p.name for p in out.iterdir()) == ["4-2_hot3_maskset-gsm8k.jsonl", "4-bit.jsonl", "all-2bit.jsonl", "summary.jsonl"]
    gsm8k_eval = script("gsm8k_eval")
    for path in out.glob("*bit*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [r["id"] for r in rows] == [f"gsm8k/{i}" for i in range(4)]
        for row in rows:
            assert list(row) == GSM8K_ROW
            assert row["answer"] == gsm8k_eval.extract(row["text"]) and row["correct"] == gsm8k_eval.correct(row["text"], row["gold"])
            assert 0 < row["generated"] <= 6
    summaries = [json.loads(line) for line in (out / "summary.jsonl").read_text().splitlines()]
    assert [list(s) for s in summaries] == [SUMMARY] * 3
    assert [s["variant"] for s in summaries] == ["4-bit", "all-2bit", "4/2 hot=3 mask=set:gsm8k"]
    assert "cut at" not in capsys.readouterr().out
    run(monkeypatch, argv + ["--variants", "4-bit"])  # resumable: done variants are skipped
    assert "done before, skipped" in capsys.readouterr().out
    assert len((out / "summary.jsonl").read_text().splitlines()) == 3


def test_math_rows_score_boxed_answers_and_record_cut_answers(setup, monkeypatch):
    tmp_path, masks, data = setup
    golds = ["\\frac{1}{2}", "(1,2)", "7", "\\text{Friday}"]
    texts = ["so \\boxed{\\dfrac12}", "\\boxed{\\left(1, 2\\right)}", "a long answer that never ends", "\\boxed{\\text{Monday}}"]
    problems = data("math", [{"id": f"math/algebra/{i}", "gold": g, "messages": [{"role": "user", "content": "Problem"}]} for i, g in enumerate(golds)])
    seen = {}

    def fake_generate(model, tokenizer, prompts, max_tokens, **kwargs):
        seen["max_tokens"] = max_tokens
        lengths = [40, 50, max_tokens, 30]
        return SimpleNamespace(texts=texts, token_ids=[[1] * n for n in lengths], stats=SimpleNamespace(generation_tps=1.0, peak_memory=0.1))

    monkeypatch.setattr(mlx_lm, "batch_generate", fake_generate)
    out = tmp_path / "out"
    run(monkeypatch, ["--task", "math", "--masks", str(masks), "--out", str(out), "--data", str(problems), "--variants", "4-bit"])
    assert seen["max_tokens"] == 1024  # the MATH default
    rows = [json.loads(line) for line in (out / "4-bit.jsonl").read_text().splitlines()]
    assert [r["correct"] for r in rows] == [True, True, False, False]
    assert [r["answer"] for r in rows] == ["\\dfrac12", "\\left(1, 2\\right)", None, "\\text{Monday}"]
    assert [r["hit_max_tokens"] for r in rows] == [False, False, True, False]
    assert list(rows[0]) == ["id", "gold", "answer", "correct", "generated", "hit_max_tokens", "text"]
    summary = json.loads((out / "summary.jsonl").read_text())
    assert list(summary) == SUMMARY + ["task", "max_tokens", "no_answer"]
    assert (summary["accuracy"], summary["hit_max_tokens"], summary["no_answer"], summary["max_tokens"]) == (0.5, 1, 1, 1024)

    numbers = data("numbers", [{"id": f"gsm8k/{i}", "gold": "7", "messages": [{"role": "user", "content": "Problem"}]} for i in range(4)])
    run(monkeypatch, ["--masks", str(masks), "--out", str(tmp_path / "g"), "--problems", str(numbers), "--start", "0", "--variants", "4-bit"])
    assert seen["max_tokens"] == 512  # the GSM8K default is unchanged


def test_math_on_the_tiny_model_end_to_end(setup, monkeypatch):
    tmp_path, masks, data = setup
    problems = data("math", [{"id": f"math/geometry/{i}", "gold": "3", "messages": [{"role": "user", "content": f"Problem {i}"}]} for i in range(3)])
    out = tmp_path / "out"
    run(monkeypatch, ["--task", "math", "--masks", str(masks), "--out", str(out), "--data", str(problems), "--max-tokens", "5", "--batch", "2", "--variants", "4-bit", "all-3bit"])
    for name in ("4-bit", "all-3bit"):
        rows = [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]
        assert len(rows) == 3 and all(r["hit_max_tokens"] == (r["generated"] >= 5) for r in rows)
