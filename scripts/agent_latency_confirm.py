"""The pre-registered test of prereg/agent_latency.md: time to the first token and to a whole answer on agent prompts.

    osaudit run --prereg prereg/agent_latency.md --input runs/2026-12-01_qwen_agent_latency \
        -o results/agent_latency_confirm.json -- python scripts/agent_latency_confirm.py

Written on 1.12.2026 before the run, and run once on the data. JSON on stdout: from <run>/speed.jsonl
(scripts/speed_eval.py, four passes in the registered order: 4-bit, the agent mask at 64 hot, uniform 3 bits, 4-bit
again), per prompt the time to the first token (prefill_s) and to a whole answer of 360 tokens (prefill_s + decode_s).
L1: agent mask against the first 4-bit pass, time to the first token; L2: against uniform 3 bits, same; L3: against the
first 4-bit pass, whole answer. Mean paired difference mask - other in seconds, two-sided sign-flip p
(scripts/window2_summary.py sign_flip_p), Holm over the three, alpha 0.05; the mask predicted slower in all three.
Then the disaster check: a pass or prompt missing, the prompts not the 25 evaluated agent requests of runs/2026-11-26_qwen
in their order, the masks not from runs/2026-11-28_qwen_kl100, or the two 4-bit passes more than 10% apart in mean
time to the first token or to a whole answer.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("window2_summary", ROOT / "scripts" / "window2_summary.py")
w2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w2)

MASK, FOUR, THREE = "4/2 hot=64 mask=set:agent", "4-bit", "all-3bit"
ORDER = [FOUR, MASK, THREE, FOUR]
MASKS_FILE = "runs/2026-11-28_qwen_kl100/meta.json"
TOKENS, PROMPTS, ALPHA, DRIFT = 360, 25, 0.05, 0.10
# (hypothesis, other pass index in ORDER, measure)
TESTS = [("L1", 0, "first_token"), ("L2", 2, "first_token"), ("L3", 0, "whole_answer")]


def times(line: dict) -> dict[str, np.ndarray]:
    rows = line["prompts"]
    first = np.array([r["prefill_s"] for r in rows])
    return {"first_token": first, "whole_answer": first + np.array([r["decode_s"] for r in rows])}


def summary(line: dict) -> dict:
    t = times(line)
    rows = line["prompts"]
    return {"variant": line["variant"], "first_token_s": float(t["first_token"].mean()), "whole_answer_s": float(t["whole_answer"].mean()),
            "prefill_tps": float(np.mean([r["prefill_tps"] for r in rows])), "decode_tps": float(np.mean([r["decode_tps"] for r in rows])),
            "weights_gb": line["weights_gb"], "peak_gb": line["peak_gb"], "bits_per_weight": line["bits_per_weight"]}


def analyse(lines: list[dict], expected_ids: list[str]) -> dict:
    problems, tests = [], []
    names = [line["variant"] for line in lines]
    if names != ORDER:
        problems.append(f"passes {names}, registered {ORDER}")
    for line in lines:
        ids = [r["id"] for r in line["prompts"]]
        if ids != expected_ids:
            problems.append(f"{line['variant']}: prompts are not the {PROMPTS} evaluated agent requests in their order")
        if line.get("masks_file") != MASKS_FILE:
            problems.append(f"{line['variant']}: masks from {line.get('masks_file')}, registered {MASKS_FILE}")
        if line.get("decode_tokens") != TOKENS:
            problems.append(f"{line['variant']}: {line.get('decode_tokens')} tokens per answer, registered {TOKENS}")
    passes = [summary(line) for line in lines]
    if not problems:
        first, again = times(lines[0]), times(lines[3])
        for measure in ("first_token", "whole_answer"):
            a, b = first[measure].mean(), again[measure].mean()
            if abs(b - a) / a > DRIFT:
                problems.append(f"4-bit {measure}: {a:.2f} s first, {b:.2f} s again")
        mask = times(lines[1])
        for hyp, other, measure in TESTS:
            o = times(lines[other])[measure]
            d = mask[measure] - o
            tests.append({"hypothesis": hyp, "measure": measure, "mask": MASK, "other": ORDER[other], "prompts": len(d),
                          "mask_s": float(mask[measure].mean()), "other_s": float(o.mean()), "mean_difference_s": float(d.mean()),
                          "relative": float(d.mean() / o.mean()), "mask_slower_in": int((d > 0).sum()),
                          "p": float(w2.sign_flip_p(d)), "predicted": "mask slower"})
        for t, p in zip(tests, w2.holm([t["p"] for t in tests])):
            t["p_holm"] = float(p)
            t["verdict"] = ("confirmed" if t["mean_difference_s"] > 0 else "reversed") if p < ALPHA else "not confirmed"
    return {"prereg": "prereg/agent_latency.md", "alpha": ALPHA, "m": len(tests), "correction": "holm", "passes": passes,
            "disaster": bool(problems), "problems": problems, "tests": tests}


def expected() -> list[str]:
    rows = [json.loads(line) for line in (ROOT / "runs/2026-11-26_qwen/outputs.jsonl").read_text().splitlines()]
    return [r["id"] for r in rows if r["id"].startswith("agent/")][PROMPTS:]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=ROOT / "runs/2026-12-01_qwen_agent_latency")
    args = parser.parse_args()
    lines = [json.loads(line) for line in (args.run / "speed.jsonl").read_text().splitlines()]
    print(json.dumps(analyse(lines, expected()), indent=1))


if __name__ == "__main__":
    main()
