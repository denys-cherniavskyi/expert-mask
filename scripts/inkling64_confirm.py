"""The pre-registered test of prereg/inkling64.md: on Inkling 2 Mini at equal memory, own mask at 64 hot vs uniform 3 bits.

    osaudit run --prereg prereg/inkling64.md --input runs/2026-12-01_inkling_64hot_kl -o results/inkling64_confirm.json \
        -- python scripts/inkling64_confirm.py

Written on 1.12.2026 before any variant with 64 hot experts ran on Inkling, and run once on the data. JSON on stdout:
per workload (J1..J5) the KL per request of the own mask at 64 of 128 hot (4/2, the rest at 2 bits) and of uniform 3
bits on the workload's 25 evaluated requests, the mean paired difference own - uniform, two-sided sign-flip p
(scripts/window2_summary.py sign_flip_p: 100,000 flips, seed 0), Holm over the five tests, alpha 0.05; own predicted
lower on every workload. Then the disaster check of the registration: a variant or request missing; an own mask's
bits per expert weight off uniform 3 bits' by more than 0.01; uniform 3 bits on the first 10 evaluated requests of a
workload off the 32-hot run's KL by more than 1e-4 relative; the own mask at 64 hot drifting more than at 32 hot on
those 10 requests.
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
HYP = dict(zip(SETS, ("J1", "J2", "J3", "J4", "J5")))
OWN, OWN32, UNIFORM = "4/2 hot=64 mask=set:{s}", "4/2 hot=32 mask=set:{s}", "all-3bit"
ALPHA, PER_SET, FIRST, BITS_TOL, SAME_TOL = 0.05, 25, 10, 0.01, 1e-4


def load(folder: Path) -> dict:
    path = folder / "results.jsonl"
    if not path.exists():
        return {}
    return {item["variant"]: item for item in map(json.loads, path.read_text().splitlines())}


def analyse(kl: dict, evaluate: list[str], earlier: dict, earlier_evaluate: list[str]) -> dict:
    missing, problems, tests, per_set = [], [], [], {}
    for s in SETS:
        ids = [i for i in evaluate if i.startswith(s + "/")]
        if len(ids) != PER_SET:
            problems.append(f"{s}: {len(ids)} evaluated requests instead of {PER_SET}")
        own = OWN.format(s=s)
        gone = [f"{v}: {i}" for v in (own, UNIFORM) for i in ids if v not in kl or i not in kl[v]["requests"]]
        if gone:
            missing += gone
            continue
        if abs(kl[own]["bits_per_weight"] - kl[UNIFORM]["bits_per_weight"]) > BITS_TOL:
            problems.append(f"{s}: {own} at {kl[own]['bits_per_weight']:.4f} bits per weight, uniform 3 bits at {kl[UNIFORM]['bits_per_weight']:.4f}")
        a = np.array([kl[own]["requests"][i]["kl"] for i in ids])
        b = np.array([kl[UNIFORM]["requests"][i]["kl"] for i in ids])
        d = a - b
        tests.append({"hypothesis": HYP[s], "set": s, "own": own, "other": UNIFORM, "requests": len(d),
                      "kl_own": float(a.mean()), "kl_other": float(b.mean()), "ratio_other_to_own": float(b.mean() / a.mean()),
                      "mean_difference": float(d.mean()), "own_lower_in": int((d < 0).sum()), "p": float(w2.sign_flip_p(d)),
                      "predicted": "own lower"})
        # the disaster checks on the first 10 requests, which the 32-hot run scored
        first = [i for i in earlier_evaluate if i.startswith(s + "/")][:FIRST]
        if first != ids[:FIRST]:
            problems.append(f"{s}: the first {FIRST} evaluated requests are not those of the 32-hot run")
            continue
        old = earlier.get(UNIFORM, {}).get("requests", {})
        own32 = earlier.get(OWN32.format(s=s), {}).get("requests", {})
        if any(i not in old or i not in own32 for i in first):
            missing.append(f"{s}: the 32-hot run lacks uniform 3 bits or {OWN32.format(s=s)} on its first {FIRST}")
            continue
        drift = max(abs(kl[UNIFORM]["requests"][i]["kl"] - old[i]["kl"]) / max(abs(old[i]["kl"]), 1e-12) for i in first)
        if drift > SAME_TOL:
            problems.append(f"{s}: uniform 3 bits off the 32-hot run by {drift:.2e} relative")
        m64 = float(np.mean([kl[own]["requests"][i]["kl"] for i in first]))
        m32 = float(np.mean([own32[i]["kl"] for i in first]))
        per_set[s] = {"first": FIRST, "own_64": m64, "own_32": m32, "uniform_3": float(np.mean([old[i]["kl"] for i in first])),
                      "uniform_3_largest_relative_change": float(drift)}
        if m64 >= m32:
            problems.append(f"{s}: the own mask drifts {m64:.4f} at 64 hot and {m32:.4f} at 32 hot")
    for t, p in zip(tests, w2.holm([t["p"] for t in tests])):
        t["p_holm"] = float(p)
        t["verdict"] = ("confirmed" if t["mean_difference"] < 0 else "reversed") if p < ALPHA else "not confirmed"
    if len(tests) != len(SETS):
        problems.append(f"{len(tests)} tests instead of {len(SETS)}")
    return {"prereg": "prereg/inkling64.md", "alpha": ALPHA, "m": len(tests), "correction": "holm",
            "first_requests_against_32_hot": per_set, "missing": missing, "disaster": bool(missing or problems),
            "problems": problems, "tests": tests,
            "confirmed_on": [t["set"] for t in tests if t["verdict"] == "confirmed"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-12-01_inkling_64hot_kl")
    parser.add_argument("--earlier", type=Path, default=ROOT / "runs/2026-11-29_inkling_e3_kl")
    args = parser.parse_args()
    evaluate = json.loads((args.kl / "meta.json").read_text())["evaluate"]
    earlier_evaluate = json.loads((args.earlier / "meta.json").read_text())["evaluate"]
    print(json.dumps(analyse(load(args.kl), evaluate, load(args.earlier), earlier_evaluate), indent=1))


if __name__ == "__main__":
    main()
