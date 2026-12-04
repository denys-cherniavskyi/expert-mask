"""The pre-registered test of prereg/oq_olmoe.md: oQe against our two-precision variants on OLMoE at equal memory.

    osaudit run --prereg prereg/oq_olmoe.md --input runs/2026-11-29_olmoe_oq_kl --input runs/2026-11-29_olmoe_oq_gsm8k \
        -o results/oq_olmoe_confirm.json -- python scripts/oq_olmoe_confirm.py

Written on 29.11.2026 before any oQ checkpoint of OLMoE existed, as the registration says, and run once on the data.
Amended on 1.12.2026 with the registration, before any KL or accuracy existed: Q1 and Q4 pair oQ3e with our variant
at 40 hot (the size check showed oQ level 3 cannot reach the memory of 32 hot); GSM8K counts are compared with the
earlier run only for variants that have one there.
JSON on stdout:
- the sizes of the two oQ checkpoints against the memory of their partner variants (runs/.../sizes.jsonl, written by
  scripts/checkpoint_size.py before any KL);
- 17 tests, Holm over all of them, alpha 0.05. KL per request (mean paired difference oQ - ours over the 25
  evaluated requests of a workload, 24 on chat: one evaluated chat request is in oQe's calibration texts and is left
  out of the tests, runs/2026-11-29_oqe_calib_overlap.txt; two-sided sign-flip p of scripts/window2_summary.py: 100,000 flips, seed 0):
  Q1 oQ3e against our own mask at 40 hot, Q2 oQ2.5e against our own mask at 16 hot, five workloads each, no predicted
  direction; H3 oQ3e against uniform 3 bits, five workloads, oQ predicted lower. GSM8K on 300 problems (exact
  two-sided McNemar): Q4 oQ3e against the GSM8K mask at 40 hot, Q5 oQ2.5e against it at 16 hot, no predicted
  direction;
- the disaster check: a size outside 1%, a variant or request missing, our variants' KL more than 5% off their
  earlier exact KL (runs/2026-11-26_e3_kl; the new run's top-128 KL was 0.5% below the exact one on average,
  runs/2026-11-26_e3_kl_topk_check), or their GSM8K counts off the earlier ones (runs/2026-11-26_e3_gsm8k) by more
  than 3 problems at 4 bits or 6 for a variant (variants never run there, 40 hot, are not compared).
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
OQ = {"oQ3e": "oq3e-t3.569", "oQ2.5e": "oq25e-t3.103"}  # variant -> name in sizes.jsonl
# (test, first, second, predicted: "first lower" or None); prereg/oq_olmoe.md, table of tests
KL_PAIRS = [("Q1", "oQ3e", "4/2 hot=40 mask=set:{s}", None),
            ("Q2", "oQ2.5e", "4/2 hot=16 mask=set:{s}", None),
            ("H3", "oQ3e", "all-3bit", "first lower")]
ACC_PAIRS = [("Q4", "oQ3e", "4/2 hot=40 mask=set:gsm8k"), ("Q5", "oQ2.5e", "4/2 hot=16 mask=set:gsm8k")]
OURS_ACC = ("4-bit", "all-3bit", "4/2 hot=40 mask=set:gsm8k", "4/2 hot=32 mask=set:gsm8k", "4/2 hot=16 mask=set:gsm8k")
NEW_ACC = {"4/2 hot=40 mask=set:gsm8k"}  # never run on OLMoE before: no earlier count to compare
ALPHA, SIZE_TOLERANCE, KL_TOLERANCE, PROBLEMS = 0.05, 0.01, 0.05, 300
# evaluated requests found in oQe's calibration texts (runs/2026-11-29_oqe_calib_overlap.txt): not tested
IN_CALIBRATION = {"chat/1d46e985-6a5a-4072-bf0d-a9628eea212e"}
COUNT_TOLERANCE = {"4-bit": 3}  # problems; 6 for every other variant of ours


def file_name(variant: str) -> str:
    """The accuracy file of a variant, as scripts/gsm8k_eval.py names it."""
    return variant.replace("/", "-").replace(" ", "_").replace(":", "-").replace("=", "") + ".jsonl"


def load_kl(folder: Path) -> dict:
    path = folder / "results.jsonl"
    if not path.exists():
        return {}
    return {item["variant"]: item for item in map(json.loads, path.read_text().splitlines())}


def load_acc(folder: Path, variants) -> dict[str, dict[str, bool] | None]:
    out = {}
    for v in variants:
        path = folder / file_name(v)
        out[v] = {r["id"]: bool(r["correct"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else None
    return out


def verdict(p_holm: float, first_better: bool, predicted: str | None) -> str:
    if predicted is None:
        return ("oQ better" if first_better else "ours better") if p_holm < ALPHA else "no difference shown"
    return ("confirmed" if first_better else "reversed") if p_holm < ALPHA else "not confirmed"


def analyse(kl: dict, acc: dict, sizes: list[dict], evaluate: list[str], old_kl: dict, old_counts: dict) -> dict:
    problems = []
    by_name = {line.get("name"): line for line in sizes}
    for variant, name in OQ.items():
        line = by_name.get(name)
        if line is None or not line.get("matches"):
            problems.append(f"size of {variant}: {'missing' if line is None else round(line['ratio'], 4)} of its partner")
    tests = []
    for test, first_t, second_t, predicted in KL_PAIRS:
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
                          "first_lower_in": int((d < 0).sum()), "p": float(w2.sign_flip_p(d)), "predicted": predicted})
    for test, first, second in ACC_PAIRS:
        x, y = acc.get(first), acc.get(second)
        if x is None or y is None or len(x) != PROBLEMS or set(x) != set(y):
            problems.append(f"{test}: {first} or {second} missing or on other problems")
            continue
        b = sum(x[i] and not y[i] for i in x)
        c = sum(y[i] and not x[i] for i in x)
        tests.append({"test": test, "set": "gsm8k accuracy", "first": first, "second": second, "problems": PROBLEMS,
                      "solved_first": sum(x.values()), "solved_second": sum(y.values()), "b": b, "c": c,
                      "p": float(w2.mcnemar(b, c)), "predicted": None})
    for t, p in zip(tests, w2.holm([t["p"] for t in tests])):
        t["p_holm"] = float(p)
        first_better = t["mean_difference"] < 0 if "mean_difference" in t else t["b"] > t["c"]
        t["verdict"] = verdict(p, first_better, t["predicted"])
    # our side against the earlier runs: the same variants, the same requests and problems
    drift = {}
    for name in [v for v in kl if v not in OQ and v != "4-bit"]:
        earlier = old_kl.get(name)
        if earlier is None:
            continue
        for s in SETS:
            ids = [i for i in evaluate if i.startswith(s + "/") and i in kl[name]["requests"] and i in earlier["requests"]]
            if ids:
                new = np.mean([kl[name]["requests"][i]["kl"] for i in ids])
                old = np.mean([earlier["requests"][i]["kl"] for i in ids])
                drift[f"{name} {s}"] = float(new / old - 1) if old > 0 else 0.0
    problems += [f"KL of {k} off the earlier run by {v:+.1%}" for k, v in drift.items() if abs(v) > KL_TOLERANCE]
    counts = {}
    for name in OURS_ACC:
        rows = acc.get(name)
        if rows is None or len(rows) != PROBLEMS:
            problems.append(f"accuracy of {name} missing")
            continue
        counts[name] = {"solved": sum(rows.values()), "earlier": old_counts.get(name)}
        if name in NEW_ACC:
            continue
        if old_counts.get(name) is None or abs(counts[name]["solved"] - old_counts[name]) > COUNT_TOLERANCE.get(name, 6):
            problems.append(f"GSM8K of {name}: {counts[name]['solved']} against {old_counts.get(name)} before")
    if len(tests) != 17:
        problems.append(f"{len(tests)} tests instead of 17")
    return {"prereg": "prereg/oq_olmoe.md", "alpha": ALPHA, "m": len(tests), "correction": "holm",
            "sizes": sizes, "kl_against_earlier": drift, "our_gsm8k": counts,
            "disaster": bool(problems), "problems": problems, "tests": tests}


def old_gsm8k(folder: Path) -> dict[str, int]:
    out = {}
    for name in OURS_ACC:
        path = folder / file_name(name)
        if path.exists():
            out[name] = sum(bool(r["correct"]) for r in map(json.loads, path.read_text().splitlines()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-11-29_olmoe_oq_kl")
    parser.add_argument("--acc", type=Path, default=ROOT / "runs/2026-11-29_olmoe_oq_gsm8k")
    parser.add_argument("--old-kl", type=Path, default=ROOT / "runs/2026-11-26_e3_kl")
    parser.add_argument("--old-acc", type=Path, default=ROOT / "runs/2026-11-26_e3_gsm8k")
    args = parser.parse_args()
    sizes_path = args.kl / "sizes.jsonl"
    sizes = [json.loads(line) for line in sizes_path.read_text().splitlines()] if sizes_path.exists() else []
    meta = json.loads((args.kl / "meta.json").read_text())
    acc = load_acc(args.acc, list(OURS_ACC) + list(OQ))
    print(json.dumps(analyse(load_kl(args.kl), acc, sizes, meta["evaluate"], load_kl(args.old_kl), old_gsm8k(args.old_acc)), indent=1))


if __name__ == "__main__":
    main()
