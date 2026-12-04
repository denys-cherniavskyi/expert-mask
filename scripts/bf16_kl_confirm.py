"""The pre-registered test of prereg/olmoe_bf16_kl.md: oQe against our two-precision variants on OLMoE, KL to bf16.

    osaudit run --prereg prereg/olmoe_bf16_kl.md --input runs/2026-12-01_olmoe_bf16_kl \
        -o results/olmoe_bf16_kl_confirm.json -- python scripts/bf16_kl_confirm.py

Written on 1.12.2026 before any KL to the bf16 model existed, and run once on the data. JSON on stdout:
- 15 tests, Holm over all of them, alpha 0.05; per pair and workload the mean paired difference first - second of
  KL(bf16 || variant) over the 25 evaluated requests (24 on chat: the request in oQe's calibration texts is left out,
  as in prereg/oq_olmoe.md), two-sided sign-flip p (scripts/window2_summary.py: 100,000 flips, seed 0): B1 oQ3e
  against our own mask at 40 hot, B2 oQ2.5e against our own mask at 16 hot, no predicted direction; B3 oQ3e against
  uniform 3 bits, oQ predicted lower;
- the disaster check: a variant or request missing; the run's reference not the bf16 model at the pinned revision;
  our masks not those of runs/2026-11-29_olmoe_oq_kl; the 4-bit source at KL 0 on every request;
- reported: the mean KL to bf16 of every variant per workload.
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
PAIRS = [("B1", "oQ3e", "4/2 hot=40 mask=set:{s}", None),
         ("B2", "oQ2.5e", "4/2 hot=16 mask=set:{s}", None),
         ("B3", "oQ3e", "all-3bit", "first lower")]
TESTS = 15


def analyse(kl: dict, meta: dict, earlier_masks: dict) -> dict:
    problems = []
    if meta.get("reference") != REFERENCE:
        problems.append(f"reference is {meta.get('reference')}, not {REFERENCE}")
    for name, mask in meta.get("masks", {}).items():
        if name in earlier_masks and earlier_masks[name] != mask:
            problems.append(f"mask {name} differs from runs/2026-11-29_olmoe_oq_kl")
    source = kl.get("4-bit")
    if source is None or all(row["kl"] == 0 for row in source["requests"].values()):
        problems.append("the 4-bit source is missing or at KL 0 everywhere: the reference is not the bf16 model")
    evaluate = meta.get("evaluate", [])
    tests = []
    for test, first_t, second_t, predicted in PAIRS:
        for s in SETS:
            first, second = first_t.format(s=s), second_t.format(s=s)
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
    if len(tests) != TESTS:
        problems.append(f"{len(tests)} tests instead of {TESTS}")
    reported = {}
    for name, item in kl.items():
        for s in SETS:
            values = [row["kl"] for i, row in item["requests"].items() if i.startswith(s + "/")]
            if values:
                reported[f"{name} | {s}"] = float(np.mean(values))
    return {"prereg": "prereg/olmoe_bf16_kl.md", "alpha": ALPHA, "m": len(tests), "correction": "holm",
            "reference": meta.get("reference"), "disaster": bool(problems), "problems": problems, "tests": tests,
            "kl_to_bf16": reported}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-12-01_olmoe_bf16_kl")
    parser.add_argument("--earlier", type=Path, default=ROOT / "runs/2026-11-29_olmoe_oq_kl")
    args = parser.parse_args()
    meta = json.loads((args.kl / "meta.json").read_text())
    earlier = json.loads((args.earlier / "meta.json").read_text()).get("masks", {})
    print(json.dumps(analyse(oc.load_kl(args.kl), meta, earlier), indent=1))


if __name__ == "__main__":
    main()
