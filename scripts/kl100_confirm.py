"""The pre-registered test of prereg/kl100.md: the paper's KL comparisons on the 75 new requests per workload.

    osaudit run --prereg prereg/kl100.md --input runs/2026-11-28_qwen_kl100 --input runs/2026-11-28_qwen_tiers_kl100 \
        --input runs/2026-11-28_qwen_more -o results/kl100_confirm.json -- python scripts/kl100_confirm.py

Written on 28.11.2026 before any KL of the new requests existed, as the registration says, and run once on them. JSON
on stdout: per test (pair x workload) the mean paired difference first - second over the new requests, the
two-sided sign-flip p (scripts/window2_summary.py sign_flip_p: 100,000 flips, seed 0), Holm over all 25 tests, the
predicted sign (or none) and the verdict; then the disaster check (the 25 old requests reproduce their earlier KL
within 1e-6; every variant is there for every workload) and, per hypothesis, whether it is confirmed on its
predicted workloads. A test without a prediction is reported and confirms nothing.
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


w2 = module("window2_summary")
SETS = ("chat", "humaneval", "mbpp", "gsm8k", "agent")
OLD = ("runs/2026-11-26_qwen_e3_kl", "runs/2026-11-27_qwen_equal_bytes", "runs/2026-11-27_qwen_tiers_kl")
# (hypothesis, first, second, workloads where the first is predicted to drift less); prereg/kl100.md, table of tests
PAIRS = [
    ("H1", "4/2 hot=64 mask=set:{s}", "all-3bit", SETS),
    ("H2", "4/2 hot=64 mask=set:{s}", "4/2 hot=64 mask=all-sets", ("chat", "gsm8k", "agent")),
    ("H3", "4/2/0 hot=88 warm=21 mask=set:{s}+se", "4/2 hot=64 mask=set:{s}", ("humaneval", "mbpp", "gsm8k", "agent")),
    ("H4", "4/2/0 hot=72 warm=24 mask=set:{s}+se", "4/2 hot=32 mask=set:{s}", ("humaneval", "mbpp", "gsm8k", "agent")),
    ("H5", "4/2/0 hot=72 warm=24 mask=set:{s}+se", "4/2/0 hot=85 warm=0 mask=set:{s}+se", ("chat", "agent")),
]
ALPHA = 0.05


def load(dirs) -> dict:
    out = {}
    for d in dirs:
        path = ROOT / d / "results.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                item = json.loads(line)
                out[item["variant"]] = item
    return out


def old_name(variant: str) -> str:
    return "4/0 hot=85 " + variant.split(" ", 3)[3] if variant.startswith("4/2/0 hot=85 warm=0 ") else variant


def analyse(new: dict, old: dict, new_ids: set[str], old_ids: set[str]) -> dict:
    tests, missing, worst = [], [], 0.0
    for hyp, first_t, second_t, predicted in PAIRS:
        for s in SETS:
            first, second = first_t.format(s=s), second_t.format(s=s)
            ids = sorted(i for i in new_ids if i.startswith(s + "/"))
            if first not in new or second not in new or not ids or any(i not in new[v]["requests"] for v in (first, second) for i in ids):
                missing.append(f"{hyp} {s}: {first} or {second}")
                continue
            a = np.array([new[first]["requests"][i]["kl"] for i in ids])
            b = np.array([new[second]["requests"][i]["kl"] for i in ids])
            d = a - b
            tests.append({"hypothesis": hyp, "set": s, "first": first, "second": second, "requests": len(ids),
                          "kl_first": float(a.mean()), "kl_second": float(b.mean()), "mean_difference": float(d.mean()),
                          "first_less_in": int((d < 0).sum()), "p": float(w2.sign_flip_p(d)),
                          "predicted": "first lower" if s in predicted else "none"})
    for item, p in zip(tests, w2.holm([t["p"] for t in tests])):
        item["p_holm"] = float(p)
        if item["predicted"] == "none":
            item["verdict"] = "no prediction"
        elif p < ALPHA and item["mean_difference"] < 0:
            item["verdict"] = "confirmed"
        elif p < ALPHA:
            item["verdict"] = "reversed"
        else:
            item["verdict"] = "not confirmed"
    for variant, item in new.items():
        earlier = old.get(old_name(variant))
        if earlier is None:
            continue
        for rid in old_ids & set(item["requests"]) & set(earlier["requests"]):
            worst = max(worst, abs(item["requests"][rid]["kl"] - earlier["requests"][rid]["kl"]))
    disaster = bool(missing) or worst > 1e-6 or len(tests) != 25
    hypotheses = {}
    for hyp, _, _, predicted in PAIRS:
        verdicts = {t["set"]: t["verdict"] for t in tests if t["hypothesis"] == hyp and t["predicted"] != "none"}
        hypotheses[hyp] = {"predicted_on": list(predicted), "confirmed_on": [s for s, v in verdicts.items() if v == "confirmed"],
                           "not_confirmed_on": [s for s, v in verdicts.items() if v != "confirmed"]}
    return {"prereg": "prereg/kl100.md", "alpha": ALPHA, "m": len(tests), "correction": "holm",
            "old_requests_largest_difference": worst, "missing": missing, "disaster": disaster,
            "tests": tests, "hypotheses": hypotheses}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--new", nargs="+", default=["runs/2026-11-28_qwen_kl100", "runs/2026-11-28_qwen_tiers_kl100"])
    parser.add_argument("--new-run", default="runs/2026-11-28_qwen_more")
    parser.add_argument("--old-meta", default="runs/2026-11-26_qwen_e3_kl/meta.json")
    args = parser.parse_args()
    new_ids = {json.loads(line)["id"] for line in (ROOT / args.new_run / "outputs.jsonl").read_text().splitlines()}
    old_ids = set(json.loads((ROOT / args.old_meta).read_text())["evaluate"])
    print(json.dumps(analyse(load(args.new), load(OLD), new_ids, old_ids), indent=1))


if __name__ == "__main__":
    main()
