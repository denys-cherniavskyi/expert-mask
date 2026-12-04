"""The pre-registered test of prereg/mask_bf16.md: workload masks built from bf16 in oQ's layout, against oQ.

    osaudit run --prereg prereg/mask_bf16.md --input runs/2026-12-01_qwen_mask_bf16_kl --input runs/2026-12-01_qwen_mask_bf16 \
        -o results/mask_bf16_confirm.json -- python scripts/mask_bf16_confirm.py

Written on 1.12.2026 before the second rental, and run once on the data. KL to the bf16 model per request on the 75 new
requests per workload of prereg/kl100.md; per pair and workload the mean paired difference first - second, two-sided
sign-flip p (scripts/window2_summary.py: 100,000 flips, seed 0), Holm over the 15 tests, alpha 0.05:
- M1: the own mask from bf16 at 64 hot against every expert at 3 bits in the same layout, first predicted lower on
  MBPP, GSM8K and the agent prompts, no direction on chat and HumanEval;
- M2: the own mask from bf16 at 64 hot against oQ3e; M3: at 20 hot against oQ2.5e; no direction.
The disaster check (no test is read): the reference not the bf16 model at the pinned revision; the 64-hot masks not
those of runs/2026-11-28_qwen_kl100; total bytes off oQ3e's by more than 0.1% (own mask at 64 hot, uniform 3 bits) or
off oQ2.5e's by more than 0.5% (own mask at 20 hot); a rebuilt oQ checkpoint's pooled KL more than 10% away from the
first rental's on the same requests; the two runs on different requests; a variant or a request missing.
Reported: every variant's mean KL per workload, the 4-bit-file mask at 64 hot beside the one from bf16, oQ3e beside
uniform 3 bits in its layout, the rebuilt oQ beside the first rental's.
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
REFERENCE = {"model": "Qwen/Qwen3-30B-A3B-Instruct-2507", "revision": "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"}
OWN64, OWN20, UNI = "bf16 4/2 hot=64 mask=set:{s}", "bf16 4/2 hot=20 mask=set:{s}", "bf16 all-3bit"
PAIRS = [("M1", OWN64, UNI, ("mbpp", "gsm8k", "agent")), ("M2", OWN64, "oQ3e", ()), ("M3", OWN20, "oQ2.5e", ())]
EQUAL = [(OWN64, "oQ3e", 0.001), (UNI, "oQ3e", 0.001), (OWN20, "oQ2.5e", 0.005)]
ALPHA, NEW, REBUILT_TOL, TESTS = 0.05, 75, 0.10, 15


def load(folder: Path) -> dict:
    path = folder / "results.jsonl"
    return {item["variant"]: item for item in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def analyse(kl: dict, kl_meta: dict, sizes: list[dict], bf: dict, bf_meta: dict, paper_masks: dict, first_rental: dict) -> dict:
    problems, missing = [], []
    runs = {**kl, **bf}
    if kl_meta.get("reference") != REFERENCE:
        problems.append(f"reference is {kl_meta.get('reference')}, not {REFERENCE}")
    for name, mask in bf_meta.get("masks", {}).items():
        if " hot=64 " in name and paper_masks.get(name.removeprefix("bf16 ")) != mask:
            problems.append(f"{name} is not the mask of runs/2026-11-28_qwen_kl100")
    evaluate = bf_meta.get("evaluate", [])
    if sorted(evaluate) != sorted(kl_meta.get("evaluate", [])):
        problems.append("the two runs were scored on different requests")
    ids = {s: [i for i in evaluate if i.startswith(s + "/")] for s in SETS}
    for s, found in ids.items():
        if len(found) != NEW:
            problems.append(f"{s}: {len(found)} evaluated requests instead of {NEW}")
    total = {line["variant"]: line["bytes"] for line in sizes if "variant" in line}
    equal = []
    for first_t, second, tol in EQUAL:
        for s in SETS if "{s}" in first_t else (None,):
            first = first_t.format(s=s)
            if first not in bf or second not in total:
                missing.append(f"bytes of {first} or {second}")
                continue
            ratio = bf[first]["total_bytes"] / total[second]
            equal.append({"first": first, "second": second, "ratio": ratio})
            if abs(ratio - 1) > tol:
                problems.append(f"{first}: {ratio:.4f} of {second}'s bytes")
    rebuilt = {}
    for name in ("oQ3e", "oQ2.5e"):
        every = [i for s in SETS for i in ids[s]]
        if name in kl and name in first_rental and all(i in kl[name]["requests"] and i in first_rental[name]["requests"] for i in every) and every:
            now = float(np.mean([kl[name]["requests"][i]["kl"] for i in every]))
            then = float(np.mean([first_rental[name]["requests"][i]["kl"] for i in every]))
            rebuilt[name] = {"now": now, "first_rental": then, "ratio": now / then}
            if abs(now / then - 1) > REBUILT_TOL:
                problems.append(f"rebuilt {name}: pooled KL {now:.4f} against {then:.4f} in the first rental")
        else:
            missing.append(f"{name} here or in the first rental, on the evaluated requests")
    tests = []
    for hyp, first_t, second_t, predicted in PAIRS:
        for s in SETS:
            first, second = first_t.format(s=s), second_t.format(s=s)
            if first not in runs or second not in runs or not ids[s] or any(i not in runs[v]["requests"] for v in (first, second) for i in ids[s]):
                missing.append(f"{hyp} {s}: {first} or {second}")
                continue
            a = np.array([runs[first]["requests"][i]["kl"] for i in ids[s]])
            b = np.array([runs[second]["requests"][i]["kl"] for i in ids[s]])
            d = a - b
            tests.append({"hypothesis": hyp, "set": s, "first": first, "second": second, "requests": len(d),
                          "kl_first": float(a.mean()), "kl_second": float(b.mean()), "ratio_second_to_first": float(b.mean() / a.mean()),
                          "mean_difference": float(d.mean()), "first_less_in": int((d < 0).sum()), "p": float(w2.sign_flip_p(d)),
                          "predicted": "first lower" if s in predicted else "none"})
    for item, p in zip(tests, w2.holm([t["p"] for t in tests])):
        item["p_holm"] = float(p)
        if item["predicted"] == "none":
            item["verdict"] = ("first lower" if item["mean_difference"] < 0 else "second lower") if p < ALPHA else "no difference shown"
        elif p < ALPHA:
            item["verdict"] = "confirmed" if item["mean_difference"] < 0 else "reversed"
        else:
            item["verdict"] = "not confirmed"
    if len(tests) != TESTS:
        problems.append(f"{len(tests)} tests instead of {TESTS}")
    reported = {f"{v} | {s}": float(np.mean([runs[v]["requests"][i]["kl"] for i in ids[s]]))
                for v in runs for s in SETS if ids[s] and all(i in runs[v]["requests"] for i in ids[s])}
    return {"prereg": "prereg/mask_bf16.md", "alpha": ALPHA, "m": len(tests), "correction": "holm", "reference": REFERENCE,
            "missing": missing, "disaster": bool(problems or missing), "problems": problems, "equal_memory": equal,
            "rebuilt_oq": rebuilt, "tests": tests, "kl_to_bf16": reported}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-12-01_qwen_mask_bf16_kl")
    parser.add_argument("--bf", type=Path, default=ROOT / "runs/2026-12-01_qwen_mask_bf16")
    parser.add_argument("--paper", type=Path, default=ROOT / "runs/2026-11-28_qwen_kl100/meta.json")
    parser.add_argument("--first-rental", type=Path, default=ROOT / "runs/2026-12-01_qwen_bf16_kl100")
    args = parser.parse_args()
    sizes = [json.loads(l) for l in (args.kl / "sizes.jsonl").read_text().splitlines() if l.strip()]
    out = analyse(load(args.kl), json.loads((args.kl / "meta.json").read_text()), sizes, load(args.bf),
                  json.loads((args.bf / "mask_bf16_meta.json").read_text()), json.loads(args.paper.read_text())["masks"], load(args.first_rental))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
