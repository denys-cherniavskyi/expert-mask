"""The pre-registered test of prereg/mask_bootstrap.md: does the lead of a 64-hot mask survive another draw of its 25
picking requests?

    osaudit run --prereg prereg/mask_bootstrap.md --input runs/2026-12-01_qwen_mask_bootstrap \
        --input runs/2026-12-01_qwen_mask_bootstrap_kl -o results/mask_bootstrap_confirm.json \
        -- python scripts/mask_bootstrap_confirm.py

Written on 1.12.2026 before any resampled mask was made, and run once on the data. JSON on stdout: per workload (S1..S5)
the four masks picked on bootstrap resamples of its 25 picking requests (scripts/mask_bootstrap.py, at 64 of 128 hot),
their mean KL to the 4-bit model on the workload's 75 new requests (scripts/kl_eval.py --own-only --eval-skip 25), the
one with the largest mean tested against uniform 3 bits on the same requests (KL from runs/2026-11-28_qwen_kl100, same
reference): mean paired difference it - uniform, two-sided sign-flip p (scripts/window2_summary.py sign_flip_p), Holm
over the five, alpha 0.05; the resampled mask predicted lower. Reported beside: the paper's mask on the same requests,
the spread of the four, their overlap with the paper's mask, and the 1,000-resample distributions of bootstrap.json.
Then the disaster check: the paper's masks not recomputed exactly; the paper's GSM8K mask scored again here off its
kl100 KL by more than 1e-6 relative on some request; a resampled mask or a request missing; a mask not 64 per layer.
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
HYP = dict(zip(SETS, ("S1", "S2", "S3", "S4", "S5")))
BOOT, PAPER, UNIFORM, CHECK = "4/2 hot=64 mask=boot{b}:{s}", "4/2 hot=64 mask=set:{s}", "all-3bit", "4/2 hot=64 mask=set:gsm8k"
DRAWS, NEW, HOT, ALPHA, SAME_TOL = 4, 75, 64, 0.05, 1e-6


def load(folder: Path) -> dict:
    path = folder / "results.jsonl"
    if not path.exists():
        return {}
    return {item["variant"]: item for item in map(json.loads, path.read_text().splitlines())}


def analyse(kl: dict, meta: dict, kl100: dict, boot: dict) -> dict:
    missing, problems, tests, spread = [], [], [], {}
    if not boot.get("paper_masks_equal_kl100"):
        problems.append("the paper's masks were not recomputed exactly")
    evaluate = meta["evaluate"]
    for name, mask in meta.get("masks", {}).items():
        if "mask=boot" in name and any(len(row) != HOT for row in mask):
            problems.append(f"{name}: not {HOT} experts in every layer")
    gsm = [i for i in evaluate if i.startswith("gsm8k/")]
    if CHECK in kl and CHECK in kl100 and all(i in kl[CHECK]["requests"] and i in kl100[CHECK]["requests"] for i in gsm) and gsm:
        drift = max(abs(kl[CHECK]["requests"][i]["kl"] - kl100[CHECK]["requests"][i]["kl"]) / max(abs(kl100[CHECK]["requests"][i]["kl"]), 1e-12) for i in gsm)
        if drift > SAME_TOL:
            problems.append(f"the paper's GSM8K mask is off its kl100 KL by {drift:.2e} relative")
    else:
        missing.append(f"{CHECK} on the GSM8K requests, here or in kl100")
    for s in SETS:
        ids = [i for i in evaluate if i.startswith(s + "/")]
        if len(ids) != NEW:
            problems.append(f"{s}: {len(ids)} evaluated requests instead of {NEW}")
        names = [BOOT.format(b=b, s=s) for b in range(1, DRAWS + 1)]
        gone = [f"{v}: {i}" for v in names for i in ids if v not in kl or i not in kl[v]["requests"]]
        gone += [f"kl100 {v}: {i}" for v in (UNIFORM, PAPER.format(s=s)) for i in ids if v not in kl100 or i not in kl100[v]["requests"]]
        if gone or not ids:
            missing += gone or [f"{s}: no requests"]
            continue
        means = {v: float(np.mean([kl[v]["requests"][i]["kl"] for i in ids])) for v in names}
        worst = max(names, key=means.get)
        a = np.array([kl[worst]["requests"][i]["kl"] for i in ids])
        b = np.array([kl100[UNIFORM]["requests"][i]["kl"] for i in ids])
        paper = float(np.mean([kl100[PAPER.format(s=s)]["requests"][i]["kl"] for i in ids]))
        d = a - b
        tests.append({"hypothesis": HYP[s], "set": s, "worst": worst, "other": UNIFORM, "requests": len(d),
                      "kl_worst": float(a.mean()), "kl_other": float(b.mean()), "ratio_other_to_worst": float(b.mean() / a.mean()),
                      "mean_difference": float(d.mean()), "worst_lower_in": int((d < 0).sum()), "p": float(w2.sign_flip_p(d)),
                      "predicted": "resampled lower"})
        overlaps = boot.get("sets", {}).get(s, {}).get(str(HOT), {}).get("kl_masks_overlap")
        spread[s] = {"resampled": means, "paper_mask": paper, "uniform_3": float(b.mean()),
                     "largest_over_smallest": max(means.values()) / min(means.values()),
                     "largest_over_paper": max(means.values()) / paper, "overlap_with_paper": overlaps}
    for t, p in zip(tests, w2.holm([t["p"] for t in tests])):
        t["p_holm"] = float(p)
        t["verdict"] = ("confirmed" if t["mean_difference"] < 0 else "reversed") if p < ALPHA else "not confirmed"
    if len(tests) != len(SETS):
        problems.append(f"{len(tests)} tests instead of {len(SETS)}")
    return {"prereg": "prereg/mask_bootstrap.md", "alpha": ALPHA, "m": len(tests), "correction": "holm",
            "spread": spread, "bootstrap": boot.get("sets"), "resamples": boot.get("resamples"),
            "missing": missing, "disaster": bool(missing or problems), "problems": problems, "tests": tests,
            "confirmed_on": [t["set"] for t in tests if t["verdict"] == "confirmed"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boot", type=Path, default=ROOT / "runs/2026-12-01_qwen_mask_bootstrap")
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-12-01_qwen_mask_bootstrap_kl")
    parser.add_argument("--kl100", type=Path, default=ROOT / "runs/2026-11-28_qwen_kl100")
    args = parser.parse_args()
    meta = json.loads((args.kl / "meta.json").read_text())
    boot = json.loads((args.boot / "bootstrap.json").read_text())
    print(json.dumps(analyse(load(args.kl), meta, load(args.kl100), boot), indent=1))


if __name__ == "__main__":
    main()
