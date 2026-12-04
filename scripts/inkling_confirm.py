"""The pre-registered test of prereg/inkling.md: do the mask comparisons of OLMoE and Qwen hold on Inkling 2 Mini?

    osaudit run --prereg prereg/inkling.md --input runs/2026-11-29_inkling_e3_kl -o results/inkling_confirm.json \
        -- python scripts/inkling_confirm.py

Written on 29.11.2026 before Inkling 2 Mini was downloaded, as the registration says, and run once on the data. JSON
on stdout: KL per request at 32 of 128 experts hot (4/2, the rest at 2 bits), on the 10 evaluated requests of each
workload. I1: the own-workload mask against a random mask, pooled over all 50 requests; I2: the own mask against
one mask of all workloads, pooled over the chat, GSM8K and agent requests (30). Mean paired difference own - other,
two-sided sign-flip p (scripts/window2_summary.py sign_flip_p: 100,000 flips, seed 0), Holm over the two tests,
alpha 0.05; own predicted lower in both. The same differences per workload are reported and test nothing. Then
the disaster check: a variant or request missing, other than 10 requests on a workload, or the own mask at 32 hot
drifting more than all experts at 2 bits on some workload (the variant keeps the 32 hot experts of every layer in
the source format and stores the rest as all-2bit does, so it cannot drift more unless the masks are not applied).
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

SETS = ("chat", "humaneval", "mbpp", "gsm8k", "agent")
OWN = "4/2 hot=32 mask=set:{s}"
# (hypothesis, other variant, workloads pooled); prereg/inkling.md
TESTS = [("I1", "4/2 hot=32 mask=random", SETS), ("I2", "4/2 hot=32 mask=all-sets", ("chat", "gsm8k", "agent"))]
ALPHA, PER_SET = 0.05, 10


def load(folder: Path) -> dict:
    path = folder / "results.jsonl"
    if not path.exists():
        return {}
    return {item["variant"]: item for item in map(json.loads, path.read_text().splitlines())}


def pairs(kl: dict, other: str, sets, evaluate: list[str], missing: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per evaluated request of sets: (own KL, other KL, set)."""
    own, oth, where = [], [], []
    for s in sets:
        for i in sorted(r for r in evaluate if r.startswith(s + "/")):
            first, second = OWN.format(s=s), other
            if any(v not in kl or i not in kl[v]["requests"] for v in (first, second)):
                missing.append(f"{i}: {first} or {second}")
                continue
            own.append(kl[first]["requests"][i]["kl"])
            oth.append(kl[second]["requests"][i]["kl"])
            where.append(s)
    return np.array(own), np.array(oth), where


def analyse(kl: dict, evaluate: list[str]) -> dict:
    missing, problems = [], []
    counts = {s: sum(r.startswith(s + "/") for r in evaluate) for s in SETS}
    problems += [f"{s}: {n} evaluated requests instead of {PER_SET}" for s, n in counts.items() if n != PER_SET]
    tests, per_set = [], []
    for hyp, other, sets in TESTS:
        a, b, where = pairs(kl, other, sets, evaluate, missing)
        if len(a) == 0:
            continue
        d = a - b
        tests.append({"hypothesis": hyp, "own": OWN, "other": other, "sets": list(sets), "requests": len(d),
                      "kl_own": float(a.mean()), "kl_other": float(b.mean()), "mean_difference": float(d.mean()),
                      "own_lower_in": int((d < 0).sum()), "p": float(w2.sign_flip_p(d)), "predicted": "own lower"})
        for s in sets:
            ds = d[[k for k, w in enumerate(where) if w == s]]
            if len(ds):
                per_set.append({"hypothesis": hyp, "set": s, "requests": len(ds), "mean_difference": float(ds.mean()),
                                "own_lower_in": int((ds < 0).sum()), "p_unadjusted": float(w2.sign_flip_p(ds))})
    for t, p in zip(tests, w2.holm([t["p"] for t in tests])):
        t["p_holm"] = float(p)
        t["verdict"] = ("confirmed" if t["mean_difference"] < 0 else "reversed") if p < ALPHA else "not confirmed"
    sane = {}
    for s in SETS:
        ids = [i for i in evaluate if i.startswith(s + "/")]
        own, low = OWN.format(s=s), "all-2bit"
        if all(v in kl and all(i in kl[v]["requests"] for i in ids) for v in (own, low)) and ids:
            sane[s] = {"own": float(np.mean([kl[own]["requests"][i]["kl"] for i in ids])),
                       "all-2bit": float(np.mean([kl[low]["requests"][i]["kl"] for i in ids]))}
            if sane[s]["own"] >= sane[s]["all-2bit"]:
                problems.append(f"{s}: the own mask drifts {sane[s]['own']:.4f}, all-2bit {sane[s]['all-2bit']:.4f}")
        else:
            missing.append(f"{s}: {own} or {low}")
    if len(tests) != len(TESTS):
        problems.append(f"{len(tests)} tests instead of {len(TESTS)}")
    return {"prereg": "prereg/inkling.md", "alpha": ALPHA, "m": len(tests), "correction": "holm",
            "evaluated_per_set": counts, "own_against_all_2bit": sane, "missing": missing,
            "disaster": bool(missing or problems), "problems": problems, "tests": tests, "per_set": per_set}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-11-29_inkling_e3_kl")
    args = parser.parse_args()
    evaluate = json.loads((args.kl / "meta.json").read_text())["evaluate"]
    print(json.dumps(analyse(load(args.kl), evaluate), indent=1))


if __name__ == "__main__":
    main()
