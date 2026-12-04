"""KL on 100 evaluated requests per workload (scripts/weekend/47_kl100.sh), no model needed.

    python scripts/kl100_summary.py > runs/2026-11-28_qwen_kl100_summary.md

The masks were picked on the same 25 requests per set as the paper's (kl_eval.py --pick 25 over runs/2026-11-26_qwen and
runs/2026-11-28_qwen_more), so the 25 old evaluated requests must score as before: the first section compares them,
request by request, with the earlier results (runs/2026-11-26_qwen_e3_kl, runs/2026-11-27_qwen_equal_bytes,
runs/2026-11-27_qwen_tiers_kl). Then mean KL on the 100 requests (old 25 + new 75) and the paired comparisons of the
paper on them: sign-flip permutation test per set, Holm over the whole table, as scripts/window2_summary.py.
"""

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
OLD = ("runs/2026-11-26_qwen_e3_kl", "runs/2026-11-27_qwen_equal_bytes", "runs/2026-11-27_qwen_tiers_kl")


def merged(dirs):
    kl = w2.KL.__new__(w2.KL)
    kl.results = {}
    for d in dirs:
        path = ROOT / d / "results.jsonl"
        if path.exists():
            kl.results.update(w2.KL(path).results)
    return kl


def columns(name):
    """The variants of the table for set `name`, label first."""
    return [
        ("uniform 3 bits", "all-3bit"),
        ("uniform 2 bits", "all-2bit"),
        ("own, 64 hot", f"4/2 hot=64 mask=set:{name}"),
        ("all sets, 64 hot", "4/2 hot=64 mask=all-sets"),
        ("own, 32 hot", f"4/2 hot=32 mask=set:{name}"),
        ("all sets, 32 hot", "4/2 hot=32 mask=all-sets"),
        ("88:21", f"4/2/0 hot=88 warm=21 mask=set:{name}+se"),
        ("drop 99:0", f"4/2/0 hot=99 warm=0 mask=set:{name}+se"),
        ("72:24", f"4/2/0 hot=72 warm=24 mask=set:{name}+se"),
        ("drop 85:0", f"4/2/0 hot=85 warm=0 mask=set:{name}+se"),
    ]


def old_name(variant):
    """The name of the same variant in the earlier runs: drop at 85 hot came from kl_eval.py there."""
    if variant.startswith("4/2/0 hot=85 warm=0 "):
        return "4/0 hot=85 " + variant.split(" ", 3)[3]
    return variant


def check_section(new, old, old_ids):
    lines = ["## The 25 old evaluated requests against the earlier results", "",
             "Largest |KL new − KL earlier| per variant over the old evaluated requests of every set it was scored on.", "",
             "| variant | requests compared | largest difference |", "|---|---|---|"]
    worst_all = 0.0
    for variant, item in sorted(new.results.items()):
        earlier = old.results.get(old_name(variant))
        if earlier is None:
            lines.append(f"| {variant} | 0 (not in the earlier runs) | – |")
            continue
        ids = [i for i in item["requests"] if i in old_ids and i in earlier["requests"]]
        if not ids:
            lines.append(f"| {variant} | 0 | – |")
            continue
        worst = max(abs(item["requests"][i]["kl"] - earlier["requests"][i]["kl"]) for i in ids)
        worst_all = max(worst_all, worst)
        lines.append(f"| {variant} | {len(ids)} | {worst:.2g} |")
    verdict = "the same within 1e-6" if worst_all <= 1e-6 else f"NOT the same: up to {worst_all:.2g}"
    return lines + ["", f"Old requests: {verdict}.", ""]


def mean_section(kl):
    lines = ["## Mean KL on the evaluated requests per set", "",
             "| variant | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    for i, (label, _) in enumerate(columns("x")):
        cells = []
        for name in SETS:
            variant = columns(name)[i][1]
            if kl.has(variant, name):
                ids, values = kl.values(variant, name)
                cells.append(f"{values.mean():.4f} (n={len(ids)})")
            else:
                cells.append("–")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def pairs(name):
    c = dict((label, v) for label, v in columns(name))
    return [
        (name, c["own, 64 hot"], c["uniform 3 bits"]),
        (name, c["own, 64 hot"], c["all sets, 64 hot"]),
        (name, c["own, 32 hot"], c["all sets, 32 hot"]),
        (name, c["88:21"], c["own, 64 hot"]),
        (name, c["88:21"], c["drop 99:0"]),
        (name, c["drop 99:0"], c["own, 64 hot"]),
        (name, c["72:24"], c["own, 32 hot"]),
        (name, c["72:24"], c["drop 85:0"]),
        (name, c["drop 85:0"], c["own, 32 hot"]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--new", nargs="+", default=["runs/2026-11-28_qwen_kl100", "runs/2026-11-28_qwen_tiers_kl100"])
    parser.add_argument("--old-meta", default="runs/2026-11-26_qwen_e3_kl/meta.json", help="its 'evaluate' are the old evaluated requests")
    args = parser.parse_args()
    new, old = merged(args.new), merged(OLD)
    old_ids = set(json.loads((ROOT / args.old_meta).read_text())["evaluate"])
    counts = {name: len(new.values("all-3bit", name)[0]) for name in SETS if new.has("all-3bit", name)}
    lines = ["# KL on 100 evaluated requests per workload, Qwen3-30B-A3B", "",
             "Generated by `scripts/kl100_summary.py` from " + ", ".join(f"`{d}`" for d in args.new) + ".",
             "KL(4-bit ‖ variant) per answer token. Masks picked on the same 25 requests per set as in the paper.",
             f"Evaluated requests per set (uniform 3 bits): {counts or 'none yet'}.", ""]
    lines += check_section(new, old, old_ids)
    lines += mean_section(new)
    lines += w2.paired_table(new, "Paired comparisons of the paper on all evaluated requests", [row for name in SETS for row in pairs(name)])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
