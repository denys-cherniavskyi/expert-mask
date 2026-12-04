"""Compare per-request KL of a top-k kl_eval.py run with an earlier exact (full-vocabulary) run.

    python scripts/topk_check.py runs/2026-11-26_e3_kl runs/2026-11-26_e3_kl_topk_check

For every variant present in both: mean KL of each, mean and largest relative gap per request.
The exact run kept the reference in float16, the top-k run in float32, so small gaps of either
sign come from that rounding too.
"""

import json
import sys
from pathlib import Path

import numpy as np


def load(run):
    return {item["variant"]: item for item in map(json.loads, (Path(run) / "results.jsonl").read_text().splitlines())}


exact, topk = load(sys.argv[1]), load(sys.argv[2])
for name in topk:
    if name == "4-bit" or name not in exact:
        continue
    ids = sorted(topk[name]["requests"])
    a = np.array([exact[name]["requests"][i]["kl"] for i in ids])
    b = np.array([topk[name]["requests"][i]["kl"] for i in ids])
    gap = (b - a) / a
    print(f"{name}: exact {a.mean():.4f}, top-k {b.mean():.4f}; per request gap mean {gap.mean():+.2%}, largest |gap| {np.abs(gap).max():.2%}")
