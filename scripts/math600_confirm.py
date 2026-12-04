"""The pre-registered test of prereg/math600.md: accuracy of the mixed points on MATH problems 200-599.

    osaudit run --prereg prereg/math600.md --input runs/2026-11-27_qwen_math_more -o results/math600_confirm.json \
        -- python scripts/math600_confirm.py

Written on 28.11.2026 before stage 50 had scored any problem of 200-599, as the registration says. JSON on stdout:
per variant the problems solved of the 400; H1 (uniform 3 bits worse than 4 bits, exact one-sided McNemar), H4
(88:21 against uniform 3 bits) and H5 (MATH mask against GSM8K mask at 64 hot), exact two-sided McNemar, Holm over
these three (scripts/window2_summary.py mcnemar, holm); H2 and H3: the paired difference in accuracy against 4 bits,
d = (b - c) / n, with the Wald interval d +- 1.96 sqrt(b + c - (b - c)^2 / n) / n, non-inferior when its lower end
is above -0.05. Then the disaster check: every variant is there for both chunks, and the share 4 bits solve on
200-599 is within 15 points of its share on 0-199.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("window2_summary", ROOT / "scripts" / "window2_summary.py")
w2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w2)

CHUNKS = ("200-399", "400-599")
FILES = {
    "4-bit": "4-bit.jsonl",
    "all-3bit": "all-3bit.jsonl",
    "math mask 64 hot": "4-2_hot64_maskset-math.jsonl",
    "gsm8k mask 64 hot": "4-2_hot64_maskset-gsm8k.jsonl",
    "72:24": "4-2-0_hot72_warm24_maskset-math+se.jsonl",
    "88:21": "4-2-0_hot88_warm21_maskset-math+se.jsonl",
}
ALPHA, MARGIN, Z = 0.05, 0.05, 1.96
EXPECTED = 400


def solved(folder: Path, name: str) -> dict[str, bool] | None:
    out = {}
    for chunk in CHUNKS:
        path = folder / chunk / FILES[name]
        if not path.exists():
            return None
        out.update({r["id"]: bool(r["correct"]) for r in map(json.loads, path.read_text().splitlines())})
    return out


def discordant(first: dict, second: dict) -> tuple[int, int]:
    ids = sorted(first)
    return sum(first[i] and not second[i] for i in ids), sum(second[i] and not first[i] for i in ids)


def analyse(runs: dict[str, dict | None], share_0_199: float | None) -> dict:
    missing = [n for n, r in runs.items() if r is None or len(r) != EXPECTED]
    out = {"prereg": "prereg/math600.md", "alpha": ALPHA, "m": 3, "correction": "holm", "missing": missing}
    if missing:
        out["disaster"] = True
        return out
    ids = set(runs["4-bit"])
    if any(set(r) != ids for r in runs.values()):
        out.update(disaster=True, missing=["the variants were scored on different problems"])
        return out
    out["solved"] = {n: sum(r.values()) for n, r in runs.items()}
    share = out["solved"]["4-bit"] / EXPECTED
    out["four_bit_share"] = {"200-599": share, "0-199": share_0_199}
    out["disaster"] = share_0_199 is None or abs(share - share_0_199) > 0.15
    tests = []
    for hyp, first, second, one_sided, predicted in (("H1", "all-3bit", "4-bit", True, "first fewer"),
                                                      ("H4", "88:21", "all-3bit", False, "first more"),
                                                      ("H5", "math mask 64 hot", "gsm8k mask 64 hot", False, "first more")):
        b, c = discordant(runs[first], runs[second])
        tests.append({"hypothesis": hyp, "first": first, "second": second, "b": b, "c": c,
                      "sided": "one" if one_sided else "two", "p": w2.mcnemar(b, c, one_sided=one_sided), "predicted": predicted})
    for t, p in zip(tests, w2.holm([t["p"] for t in tests])):
        t["p_holm"] = p
        right_way = t["b"] < t["c"] if t["predicted"] == "first fewer" else t["b"] > t["c"]
        t["verdict"] = "confirmed" if p < ALPHA and right_way else ("reversed" if p < ALPHA else "not confirmed")
    out["tests"] = tests
    noninf = []
    for hyp, name in (("H2", "88:21"), ("H3", "72:24")):
        b, c = discordant(runs[name], runs["4-bit"])
        n = EXPECTED
        d = (b - c) / n
        se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0.0)) / n
        low, high = d - Z * se, d + Z * se
        noninf.append({"hypothesis": hyp, "variant": name, "b": b, "c": c, "difference": d, "ci95": [low, high],
                       "margin": -MARGIN, "verdict": "confirmed" if low > -MARGIN else "not confirmed"})
    out["non_inferiority"] = noninf
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=ROOT / "runs/2026-11-27_qwen_math_more")
    parser.add_argument("--first-200", type=Path, default=ROOT / "runs/2026-11-27_qwen_math_acc2048/4-bit.jsonl")
    args = parser.parse_args()
    runs = {name: solved(args.folder, name) for name in FILES}
    share = None
    if args.first_200.exists():
        rows = [json.loads(line) for line in args.first_200.read_text().splitlines()]
        share = sum(bool(r["correct"]) for r in rows) / len(rows)
    print(json.dumps(analyse(runs, share), indent=1))


if __name__ == "__main__":
    main()
