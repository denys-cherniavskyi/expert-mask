"""The pre-registered test of prereg/math4096.md: the MATH claims of prereg/math600.md at a cap of 4096 tokens.

    osaudit run --prereg prereg/math4096.md --input runs/2026-11-27_qwen_math_more --input runs/2026-12-01_qwen_math4096 \
        -o results/math4096_confirm.json -- python scripts/math4096_confirm.py

Written on 1.12.2026 before any answer was continued, and run once on the data. JSON on stdout: per variant the
problems solved of the 400 (200-599) at 2048 and at 4096 tokens (scripts/math_continue.py continued every answer cut
at 2048), H1 (uniform 3 bits worse than 4 bits, exact one-sided McNemar) and H4 (88:21 against uniform 3 bits, exact
two-sided McNemar), Holm over these two (scripts/window2_summary.py mcnemar, holm); H2 and H3: the paired difference
in accuracy against 4 bits, d = (b - c) / n, with the Wald interval d +- 1.96 sqrt(b + c - (b - c)^2 / n) / n,
non-inferior when its lower end is above -0.05 (as scripts/math600_confirm.py). Then the disaster check: a variant or
problem missing; a row not cut at 2048 changed or continued; a cut row not continued; more than 1% of the continued
answers re-tokenized to other than 2048 tokens.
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
    "88:21": "4-2-0_hot88_warm21_maskset-math+se.jsonl",
    "72:24": "4-2-0_hot72_warm24_maskset-math+se.jsonl",
}
ALPHA, MARGIN, Z, EXPECTED, OLD_CAP, PREFIX_TOL = 0.05, 0.05, 1.96, 400, 2048, 0.01


def rows_of(paths: list[Path]) -> list[dict] | None:
    out = []
    for path in paths:
        if not path.exists():
            return None
        out += [json.loads(line) for line in path.read_text().splitlines()]
    return out


def discordant(first: dict, second: dict) -> tuple[int, int]:
    ids = sorted(first)
    return sum(first[i] and not second[i] for i in ids), sum(second[i] and not first[i] for i in ids)


def check(name: str, old: list[dict], new: list[dict], problems: list[str]) -> dict:
    """Disaster checks of one variant; returns what the paper reports beside the tests."""
    if [r["id"] for r in new] != [r["id"] for r in old]:
        problems.append(f"{name}: not the problems of the 2048-token run, in order")
        return {}
    continued = [n for o, n in zip(old, new) if o["hit_max_tokens"]]
    for o, n in zip(old, new):
        if n.get("continued") != bool(o["hit_max_tokens"]):
            problems.append(f"{name} {o['id']}: cut at {OLD_CAP} is {o['hit_max_tokens']}, continued is {n.get('continued')}")
        elif not o["hit_max_tokens"] and {k: v for k, v in n.items() if k != "continued"} != o:
            problems.append(f"{name} {o['id']}: an answer that was not cut changed")
    off = sum(n.get("prefix_tokens") != OLD_CAP for n in continued)
    if continued and off / len(continued) > PREFIX_TOL:
        problems.append(f"{name}: {off} of {len(continued)} continued answers re-tokenized to other than {OLD_CAP} tokens")
    return {"solved_2048": sum(bool(r["correct"]) for r in old), "solved_4096": sum(bool(r["correct"]) for r in new),
            "cut_2048": len(continued), "cut_4096": sum(bool(r["hit_max_tokens"]) for r in new),
            "continued_became_right": sum(bool(n["correct"]) and not o["correct"] for o, n in zip(old, new) if o["hit_max_tokens"]),
            "continued_became_wrong": sum(o["correct"] and not bool(n["correct"]) for o, n in zip(old, new) if o["hit_max_tokens"]),
            "prefix_not_2048": off, "new_tokens_mean": (sum(n["new_tokens"] for n in continued) / len(continued)) if continued else 0.0}


def analyse(old: dict[str, list | None], new: dict[str, list | None]) -> dict:
    missing = [n for n in FILES if old.get(n) is None or new.get(n) is None or len(new[n]) != EXPECTED or len(old[n]) != EXPECTED]
    out = {"prereg": "prereg/math4096.md", "alpha": ALPHA, "m": 2, "correction": "holm", "missing": missing, "problems": []}
    if missing:
        out["disaster"] = True
        return out
    out["variants"] = {n: check(n, old[n], new[n], out["problems"]) for n in FILES}
    out["disaster"] = bool(out["problems"])
    if out["disaster"]:
        return out
    runs = {n: {r["id"]: bool(r["correct"]) for r in new[n]} for n in FILES}
    tests = []
    for hyp, first, second, one_sided, predicted in (("H1", "all-3bit", "4-bit", True, "first fewer"),
                                                      ("H4", "88:21", "all-3bit", False, "first more")):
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
    parser.add_argument("--old", type=Path, default=ROOT / "runs/2026-11-27_qwen_math_more")
    parser.add_argument("--new", type=Path, default=ROOT / "runs/2026-12-01_qwen_math4096")
    args = parser.parse_args()
    old = {n: rows_of([args.old / c / f for c in CHUNKS]) for n, f in FILES.items()}
    new = {n: rows_of([args.new / f]) for n, f in FILES.items()}
    print(json.dumps(analyse(old, new), indent=1))


if __name__ == "__main__":
    main()
