"""scripts/agent_latency_confirm.py (prereg/agent_latency.md) on made-up data, written before the run."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("agent_latency_confirm", ROOT / "scripts" / "agent_latency_confirm.py")
al = importlib.util.module_from_spec(spec)
spec.loader.exec_module(al)

IDS = [f"agent/issue-{i}" for i in range(25)]


def made_up(mask_prefill=1.5, mask_decode=1.0, again=1.0):
    rng = np.random.default_rng(0)
    lengths = rng.integers(1100, 2300, size=25)

    def line(name, prefill_scale=1.0, decode_scale=1.0):
        rows = []
        for i, n in zip(IDS, lengths):
            pre = n / 275 * prefill_scale * (1 + 0.02 * rng.standard_normal())
            dec = 359 / 43 * decode_scale * (1 + 0.02 * rng.standard_normal())
            rows.append({"id": i, "prompt": int(n), "prefill_tps": n / pre, "decode_tps": 359 / dec, "prefill_s": pre, "decode_s": dec})
        return {"variant": name, "masks_file": al.MASKS_FILE, "bits_per_weight": 3.5, "weights_gb": 14.0, "peak_gb": 15.0,
                "decode_tokens": 360, "prompts": rows}

    return [line("4-bit"), line(al.MASK, mask_prefill, mask_decode), line("all-3bit"), line("4-bit", again, again)], list(IDS)


def test_three_tests_in_the_registered_direction():
    out = al.analyse(*made_up())
    assert out["m"] == 3 and not out["disaster"], out["problems"]
    assert [t["verdict"] for t in out["tests"]] == ["confirmed"] * 3
    assert out["tests"][0]["relative"] > 0.4
    out = al.analyse(*made_up(mask_prefill=0.8, mask_decode=0.8))
    assert [t["verdict"] for t in out["tests"]] == ["reversed"] * 3
    out = al.analyse(*made_up(mask_prefill=1.0, mask_decode=1.0))
    assert "confirmed" not in {t["verdict"] for t in out["tests"]}


def test_disasters():
    assert al.analyse(*made_up(again=1.2))["disaster"]
    lines, ids = made_up()
    assert al.analyse(lines[:3], ids)["disaster"]
    lines, ids = made_up()
    lines[1], lines[2] = lines[2], lines[1]
    assert al.analyse(lines, ids)["disaster"]
    lines, ids = made_up()
    lines[2] = copy.deepcopy(lines[2])
    lines[2]["masks_file"] = "runs/2026-11-26_qwen_e3_kl/meta.json"
    assert al.analyse(lines, ids)["disaster"]
    lines, ids = made_up()
    assert al.analyse(lines, ids[::-1])["disaster"]


def test_the_expected_prompts_are_the_evaluated_agent_requests():
    ids = al.expected()
    assert len(ids) == 25 and all(i.startswith("agent/") for i in ids)
