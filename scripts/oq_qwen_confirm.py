"""The pre-registered test of prereg/oq_qwen.md (v0.9): oQe on Qwen3-30B-A3B against our variants at equal memory.

    osaudit run --prereg prereg/oq_qwen.md --input runs/2026-12-01_qwen_bf16_kl100 --input runs/2026-12-01_qwen_oq_math_masks \
        --input runs/2026-12-01_qwen_oq_math -o results/oq_qwen_confirm.json -- python scripts/oq_qwen_confirm.py

Written on 1.12.2026 before any oQ checkpoint of Qwen existed, and run once on the data. The two oQ checkpoints are
paired with our own masks at the hot count whose memory is closest to theirs (scripts/checkpoint_size.py
--closest-hot 128, in sizes.jsonl before any KL). 17 tests, Holm over all, alpha 0.05:
- KL to the bf16 model per request on the 75 new requests per workload (the reference of prereg/qwen_bf16.md), mean
  paired difference first - second, two-sided sign-flip p (scripts/window2_summary.py: 100,000 flips, seed 0):
  V1 oQ3e against our own mask at its hot count, V2 oQ2.5e the same, no direction; V3 oQ3e against uniform 3 bits made
  from bf16 ("3-bit from bf16"), oQ predicted lower;
- MATH accuracy on problems 200-599 (2048 tokens, as prereg/math600.md), exact two-sided McNemar: A1 oQ3e against our
  MATH mask at its hot count, A2 oQ2.5e the same, no direction.
The disaster check: the reference not the bf16 model at the pinned revision; a size line missing or outside 1%; the
own masks at 64 and 32 hot not those of runs/2026-11-28_qwen_kl100; the MATH answers not on the same 400 problems for
both sides; a variant or a request missing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qb, oc = module("qwen_bf16_confirm"), module("oq_olmoe_confirm")
SETS, ALPHA, w2 = qb.SETS, qb.ALPHA, qb.w2
OQ = ("oQ3e", "oQ2.5e")
PROBLEMS = 400
TESTS = 17


def analyse(kl: dict, meta: dict, earlier_masks: dict, sizes: list[dict], new_ids: set[str], acc: dict) -> dict:
    problems = []
    if meta.get("reference") != qb.REFERENCE:
        problems.append(f"reference is {meta.get('reference')}, not {qb.REFERENCE}")
    for name, mask in meta.get("masks", {}).items():
        if name in earlier_masks and earlier_masks[name] != mask:
            problems.append(f"mask {name} differs from runs/2026-11-28_qwen_kl100")
    hot = {}
    for v in OQ:
        line = next((l for l in sizes if l.get("variant") == v), None)
        if line is None or not line.get("matches") or "hot" not in line:
            problems.append(f"size of {v}: {'missing' if line is None else line.get('ratio')}")
        else:
            hot[v] = line["hot"]
    pairs = [("V1", "oQ3e", "4/2 hot={h} mask=set:{s}", None), ("V2", "oQ2.5e", "4/2 hot={h} mask=set:{s}", None),
             ("V3", "oQ3e", qb.FROM_BF16, "first lower")]
    tests = []
    for test, first, second_t, predicted in pairs:
        if first not in hot:
            continue
        for s in SETS:
            second = second_t.format(h=hot[first], s=s)
            ids = sorted(i for i in new_ids if i.startswith(s + "/"))
            if first not in kl or second not in kl or not ids or any(i not in kl[v]["requests"] for v in (first, second) for i in ids):
                problems.append(f"{test} {s}: {first} or {second} missing")
                continue
            a = np.array([kl[first]["requests"][i]["kl"] for i in ids])
            b = np.array([kl[second]["requests"][i]["kl"] for i in ids])
            d = a - b
            tests.append({"test": test, "set": s, "first": first, "second": second, "requests": len(ids),
                          "kl_first": float(a.mean()), "kl_second": float(b.mean()), "mean_difference": float(d.mean()),
                          "first_lower_in": int((d < 0).sum()), "p": float(w2.sign_flip_p(d)), "predicted": predicted})
    for test, first in (("A1", "oQ3e"), ("A2", "oQ2.5e")):
        if first not in hot:
            continue
        second = f"4/2 hot={hot[first]} mask=set:math"
        x, y = acc.get(first), acc.get(second)
        if x is None or y is None or len(x) != PROBLEMS or set(x) != set(y):
            problems.append(f"{test}: {first} or {second} missing or on other problems")
            continue
        b = sum(x[i] and not y[i] for i in x)
        c = sum(y[i] and not x[i] for i in x)
        tests.append({"test": test, "set": "MATH accuracy", "first": first, "second": second, "problems": PROBLEMS,
                      "solved_first": sum(x.values()), "solved_second": sum(y.values()), "b": b, "c": c,
                      "p": float(w2.mcnemar(b, c)), "predicted": None})
    for t, p in zip(tests, w2.holm([t["p"] for t in tests])):
        t["p_holm"] = float(p)
        first_better = t["mean_difference"] < 0 if "mean_difference" in t else t["b"] > t["c"]
        t["verdict"] = oc.verdict(p, first_better, t["predicted"])
    if len(tests) != TESTS:
        problems.append(f"{len(tests)} tests instead of {TESTS}")
    return {"prereg": "prereg/oq_qwen.md", "alpha": ALPHA, "m": len(tests), "correction": "holm", "hot": hot,
            "disaster": bool(problems), "problems": problems, "tests": tests,
            "sizes": [l for l in sizes if l.get("variant") in OQ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kl", default="runs/2026-12-01_qwen_bf16_kl100")
    parser.add_argument("--math", default="runs/2026-12-01_qwen_oq_math")
    parser.add_argument("--earlier", default="runs/2026-11-28_qwen_kl100")
    parser.add_argument("--new-run", default="runs/2026-11-28_qwen_more")
    args = parser.parse_args()
    new_ids = {json.loads(line)["id"] for line in (ROOT / args.new_run / "outputs.jsonl").read_text().splitlines()}
    meta = json.loads((ROOT / args.kl / "meta.json").read_text())
    earlier = json.loads((ROOT / args.earlier / "meta.json").read_text()).get("masks", {})
    sizes = [json.loads(l) for l in (ROOT / args.kl / "sizes.jsonl").read_text().splitlines() if l.strip()]
    hot = {l["variant"]: l.get("hot") for l in sizes if l.get("variant") in OQ}
    variants = list(OQ) + [f"4/2 hot={h} mask=set:math" for h in hot.values() if h is not None]
    acc = oc.load_acc(ROOT / args.math, variants)
    print(json.dumps(analyse(qb.k1.load([args.kl]), meta, earlier, sizes, new_ids, acc), indent=1))


if __name__ == "__main__":
    main()
