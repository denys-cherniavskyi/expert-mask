"""The pre-registered test of prereg/oq_calib.md: oQ calibrated on a workload, and oQ against a mask of all workloads.

    osaudit run --prereg prereg/oq_calib.md --input runs/2026-12-01_olmoe_oq_calib_kl \
        -o results/oq_calib_confirm.json -- python scripts/oq_calib_confirm.py

Written on 1.12.2026 before any oQ checkpoint calibrated on a workload existed, and run once on the data. KL to the
bf16 model on OLMoE, per request, on the 25 evaluated requests of each workload (24 on chat: the request in oQe's
built-in calibration texts is left out of every test, as in prereg/oq_olmoe.md); per pair and workload the mean paired
difference first - second, two-sided sign-flip p (scripts/window2_summary.py: 100,000 flips, seed 0), Holm over every
test run, alpha 0.05:
- C1 oQ3e calibrated on the workload against oQ3e with oMLX's built-in calibration, C2 the same for oQ2.5e: the
  workload's calibration predicted lower;
- C3 oQ3e against our mask of all workloads at 40 hot, C4 oQ2.5e against it at 16 hot (one calibration on each side),
  no direction;
- C5 oQ3e calibrated on the workload against our own mask at 40 hot, C6 the same for oQ2.5e at 16 hot (the same 25
  picking requests on each side), no direction;
- C7 oQ2.5e at the memory of uniform 3 bits against our own mask at 32 hot, no direction.
An oQ checkpoint whose size misses its partner's memory by more than 1% after the one registered retry is not
tested: its tests are left out, listed under "not_tested", and Holm runs over the rest (35 tests when every
checkpoint lands).
The disaster check (no test is read): the run's reference not the bf16 model at the pinned revision; the 4-bit source,
our own masks or oQ with the built-in calibration scoring other KL than in runs/2026-12-01_olmoe_bf16_kl (same reference, same masks: relative difference
above 1e-4 on some request); our own masks not those of that run; a calibrated checkpoint whose draws did not all come
from its workload or lack the imatrix (rows of 512) or the sensitivity (rows of 256) draw; a variant or a request of a
tested pair missing.
Reported: sizes, the mean KL to bf16 of every variant per workload.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("oq_olmoe_confirm", ROOT / "scripts" / "oq_olmoe_confirm.py")
oc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc)

SETS, IN_CALIBRATION, ALPHA = oc.SETS, oc.IN_CALIBRATION, oc.ALPHA
REFERENCE = {"model": "allenai/OLMoE-1B-7B-0125-Instruct", "revision": "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e"}
PAIRS = [("C1", "oQ3e cal:{s}", "oQ3e", "first lower"),
         ("C2", "oQ2.5e cal:{s}", "oQ2.5e", "first lower"),
         ("C3", "oQ3e", "4/2 hot=40 mask=all-sets", None),
         ("C4", "oQ2.5e", "4/2 hot=16 mask=all-sets", None),
         ("C5", "oQ3e cal:{s}", "4/2 hot=40 mask=set:{s}", None),
         ("C6", "oQ2.5e cal:{s}", "4/2 hot=16 mask=set:{s}", None),
         ("C7", "oQ2.5e-u3", "4/2 hot=32 mask=set:{s}", None)]
TESTS = 35
SAME_TOLERANCE = 1e-4
GENERIC = {"oQ3e", "oQ2.5e"}  # sized in runs/2026-11-29_olmoe_oq_kl/sizes.jsonl and passed there


def oq_variants(sizes: list[dict]) -> tuple[set[str], list[str]]:
    """(oQ variants that landed at their partner's memory, notes on those that did not). A sizes line carries the
    variant name it is scored under ("variant"); the last line of a variant decides (a retry follows a miss)."""
    last = {}
    for line in sizes:
        if "variant" in line:
            last[line["variant"]] = line
    landed = {v for v, line in last.items() if line.get("matches")}
    missed = [f"{v}: {line['ratio']:.4f} of its partner's memory" for v, line in sorted(last.items()) if not line.get("matches")]
    return landed | GENERIC, missed


def analyse(kl: dict, meta: dict, sizes: list[dict], calibration: dict, earlier_kl: dict, earlier_meta: dict) -> dict:
    problems = []
    if meta.get("reference") != REFERENCE:
        problems.append(f"reference is {meta.get('reference')}, not {REFERENCE}")
    for name, mask in meta.get("masks", {}).items():
        if name in earlier_meta.get("masks", {}) and earlier_meta["masks"][name] != mask:
            problems.append(f"mask {name} differs from runs/2026-12-01_olmoe_bf16_kl")
    for name, earlier in earlier_kl.items():
        if not (name == "4-bit" or name.startswith("4/2 ") or name in GENERIC) or name not in kl:
            continue
        for i, row in earlier["requests"].items():
            new = kl[name]["requests"].get(i)
            if new is None or abs(new["kl"] - row["kl"]) > SAME_TOLERANCE * max(abs(row["kl"]), 1e-12):
                problems.append(f"{name} {i}: KL {None if new is None else new['kl']} against {row['kl']} in the bf16 run")
                break
    landed, missed = oq_variants(sizes)
    for s in SETS:
        for level in ("oQ3e", "oQ2.5e"):
            v = f"{level} cal:{s}"
            if v not in landed:
                continue
            log = calibration.get(v)
            lengths = {c["seq_length"] for c in (log or {}).get("calls", [])}
            if not log or any(c.get("workload") != s or c.get("rows_served", 0) < 1 for c in log["calls"]) \
                    or not {256, 512} <= lengths:
                problems.append(f"{v}: calibration draws not all from {s}'s picking requests, or the imatrix or "
                                f"sensitivity draw missing ({sorted(lengths)})")
    evaluate = meta.get("evaluate", [])
    tests, not_tested = [], []
    for test, first_t, second_t, predicted in PAIRS:
        for s in SETS:
            first, second = first_t.format(s=s), second_t.format(s=s)
            if any(v.startswith("oQ") and v not in landed for v in (first, second)):
                not_tested.append(f"{test} {s}: {first} not at its partner's memory")
                continue
            ids = sorted(i for i in evaluate if i.startswith(s + "/") and i not in IN_CALIBRATION)
            if first not in kl or second not in kl or not ids or any(i not in kl[v]["requests"] for v in (first, second) for i in ids):
                problems.append(f"{test} {s}: {first} or {second} missing")
                continue
            a = np.array([kl[first]["requests"][i]["kl"] for i in ids])
            b = np.array([kl[second]["requests"][i]["kl"] for i in ids])
            d = a - b
            tests.append({"test": test, "set": s, "first": first, "second": second, "requests": len(ids),
                          "kl_first": float(a.mean()), "kl_second": float(b.mean()), "mean_difference": float(d.mean()),
                          "first_lower_in": int((d < 0).sum()), "p": float(oc.w2.sign_flip_p(d)), "predicted": predicted})
    for t, p in zip(tests, oc.w2.holm([t["p"] for t in tests])):
        t["p_holm"] = float(p)
        t["verdict"] = oc.verdict(p, t["mean_difference"] < 0, t["predicted"])
    if len(tests) + len(not_tested) != TESTS:
        problems.append(f"{len(tests)} tests and {len(not_tested)} not tested instead of {TESTS}")
    reported = {}
    for name, item in kl.items():
        for s in SETS:
            values = [row["kl"] for i, row in item["requests"].items() if i.startswith(s + "/")]
            if values:
                reported[f"{name} | {s}"] = float(np.mean(values))
    return {"prereg": "prereg/oq_calib.md", "alpha": ALPHA, "m": len(tests), "correction": "holm",
            "reference": meta.get("reference"), "disaster": bool(problems), "problems": problems,
            "not_tested": not_tested, "missed_memory": missed, "tests": tests, "kl_to_bf16": reported,
            "sizes": [line for line in sizes if "variant" in line]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-12-01_olmoe_oq_calib_kl")
    parser.add_argument("--earlier", type=Path, default=ROOT / "runs/2026-12-01_olmoe_bf16_kl")
    args = parser.parse_args()
    meta = json.loads((args.kl / "meta.json").read_text())
    sizes = [json.loads(l) for l in (args.kl / "sizes.jsonl").read_text().splitlines() if l.strip()]
    calibration = {}
    for path in sorted((args.kl / "calibration").glob("*.json")):
        log = json.loads(path.read_text())
        calibration[log["variant"]] = log
    earlier_meta = json.loads((args.earlier / "meta.json").read_text())
    print(json.dumps(analyse(oc.load_kl(args.kl), meta, sizes, calibration, oc.load_kl(args.earlier), earlier_meta), indent=1))


if __name__ == "__main__":
    main()
