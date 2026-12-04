"""scripts/math_continue.py (prereg/math4096.md) on the tiny quantized Qwen3-MoE with a stand-in tokenizer, written
before any answer was continued: a cut answer continued from its text ends as one run with the larger cap ends,
answers that were not cut stay as they were, and the rows keep the fields math_summary-style readers expect."""

import json
import re
import sys
from pathlib import Path

import mlx_lm
import pytest

from tests.test_record import VOCAB
from tests.test_scripts import build, script

ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    """Bytes in, numbers out, and back: decode(a) + decode(b) == decode(a + b), as for a byte-level BPE."""

    eos_token_ids = {0}

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True):
        text = "".join(m["content"] for m in messages)
        return [1 + b % (VOCAB - 1) for b in text.encode()][:12]

    def decode(self, ids):
        return "".join(f"<{i}>" for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [int(i) for i in re.findall(r"<(\d+)>", text)]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (build(), Tokenizer()))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    masks = tmp_path / "meta.json"
    masks.write_text(json.dumps({"model": "tiny", "revision": "none", "masks": {}}))
    problems = tmp_path / "math.jsonl"
    problems.write_text("".join(json.dumps({"id": f"math/p/{i}", "gold": "1", "messages": [{"role": "user", "content": f"Problem {i} " * 2}]}) + "\n"
                                for i in range(5)))
    return tmp_path, masks, problems


def gsm8k_eval(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["gsm8k_eval.py"] + argv)
    script("gsm8k_eval").main()


def test_continued_answers_end_as_one_longer_run(setup, monkeypatch, capsys):
    tmp_path, masks, problems = setup
    common = ["--task", "math", "--masks", str(masks), "--problems", str(problems), "--start", "0", "--end", "5", "--batch", "1"]
    gsm8k_eval(monkeypatch, common + ["--out", str(tmp_path / "short"), "--max-tokens", "4", "--variants", "4-bit", "all-2bit"])
    gsm8k_eval(monkeypatch, common + ["--out", str(tmp_path / "long"), "--max-tokens", "8", "--variants", "4-bit", "all-2bit"])
    # the short run in two folders, as the 2048-token run is in two chunks
    short = [json.loads(line) for line in (tmp_path / "short" / "4-bit.jsonl").read_text().splitlines()]
    assert sum(r["hit_max_tokens"] for r in short) >= 2  # random tiny model: most answers run to the cap
    for name in ("4-bit", "all-2bit"):
        rows = (tmp_path / "short" / f"{name}.jsonl").read_text().splitlines()
        for part, chunk in (("a", rows[:3]), ("b", rows[3:])):
            (tmp_path / part).mkdir(exist_ok=True)
            (tmp_path / part / f"{name}.jsonl").write_text("\n".join(chunk) + "\n")
    out = tmp_path / "cont"
    argv = ["math_continue.py", "--from", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(out), "--masks", str(masks),
            "--problems", str(problems), "--old-cap", "4", "--extra-tokens", "4", "--batch", "1", "--reload", "--variants", "4-bit", "all-2bit"]
    monkeypatch.setattr(sys, "argv", argv)
    script("math_continue").main()
    for name in ("4-bit", "all-2bit"):
        old = [json.loads(line) for line in (tmp_path / "short" / f"{name}.jsonl").read_text().splitlines()]
        long = [json.loads(line) for line in (tmp_path / "long" / f"{name}.jsonl").read_text().splitlines()]
        new = [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]
        assert [r["id"] for r in new] == [r["id"] for r in old]
        for o, l, n in zip(old, long, new):
            assert n["continued"] == o["hit_max_tokens"]
            if not o["hit_max_tokens"]:
                assert {k: v for k, v in n.items() if k != "continued"} == o
                continue
            assert n["prefix_tokens"] == 4 and n["text"] == l["text"] and n["generated"] == l["generated"]
            assert n["hit_max_tokens"] == l["hit_max_tokens"] and n["correct"] == l["correct"]
    summary = [json.loads(line) for line in (out / "summary.jsonl").read_text().splitlines()]
    assert [s["variant"] for s in summary] == ["4-bit", "all-2bit"]
    assert summary[0]["max_tokens"] == 8 and summary[0]["continued"] == sum(r["hit_max_tokens"] for r in short)
    assert summary[0]["prefix_not_old_cap"] == 0
    script("math_continue").main()  # resumable
    assert "done before, skipped" in capsys.readouterr().out
