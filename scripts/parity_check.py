"""Do two KL runs agree on the variants and requests they share? A gate before the long run on another machine.

    python scripts/parity_check.py runs/2026-12-01_qwen_rented_parity runs/2026-11-26_qwen_e3_kl --tolerance 0.10 --pooled

Prints, for every variant both results.jsonl hold, the largest relative difference of per-request KL over the requests
both scored; exits 1 when one exceeds --tolerance, or, with --pooled, when the mean KL of a kind of variant (uniform,
or the masks at one budget, pooled over their requests) differs by more than --tolerance. On the rented machine (MLX's
CUDA backend) a few requests are scored against the 4-bit reference and compared with the same requests scored on the
Mac (Metal): the requantization and the forward pass must agree before hours of KL are spent there.

Per request, two backends do not agree closely on a mixture of experts: the same 4-bit Qwen3-30B-A3B, teacher-forced
on the same tokens, has a KL of 0.001-0.006 between MLX on CUDA and on Metal (runs/2026-12-01_qwen_backend_noise),
small numerical differences flipping some routing choices, so a variant's per-request KL moves by up to about 20% in
either direction (1.12.2026, the first gate at 5% per request failed on that). A broken requantization or forward pass
would instead move the pooled means in one direction; --pooled checks those.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(folder: Path) -> dict:
    return {item["variant"]: item for item in map(json.loads, (folder / "results.jsonl").read_text().splitlines())}


def compare(new: dict, old: dict) -> dict[str, tuple[float, int]]:
    out = {}
    for name in sorted(set(new) & set(old)):
        shared = set(new[name]["requests"]) & set(old[name]["requests"])
        diffs = [abs(new[name]["requests"][i]["kl"] - old[name]["requests"][i]["kl"]) / max(abs(old[name]["requests"][i]["kl"]), 1e-9)
                 for i in shared]
        if diffs:
            out[name] = (max(diffs), len(diffs))
    return out


def kind(variant: str) -> str:
    """'4/2 hot=64 mask=set:chat' -> '4/2 hot=64 mask=set:*'; other names stay."""
    return variant.split("set:")[0] + "set:*" if "mask=set:" in variant else variant


def pooled_ratios(new: dict, old: dict) -> dict[str, tuple[float, int]]:
    """Per kind of variant, the mean KL over the requests both runs scored, here over there (the source itself left out)."""
    sums: dict[str, list[float]] = {}
    for name in set(new) & set(old):
        if name == "4-bit":
            continue
        for i in set(new[name]["requests"]) & set(old[name]["requests"]):
            a, b, n = sums.setdefault(kind(name), [0.0, 0.0, 0])
            sums[kind(name)] = [a + new[name]["requests"][i]["kl"], b + old[name]["requests"][i]["kl"], n + 1]
    return {k: (a / b, n) for k, (a, b, n) in sums.items() if b > 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("new", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--pooled", action="store_true", help="compare the mean KL of each kind of variant instead")
    args = parser.parse_args()
    new, old = load(args.new), load(args.old)
    result = compare(new, old)
    for name, (worst, n) in result.items():
        print(f"{name}: largest relative KL difference {worst:.2e} over {n} requests")
    bad = [name for name, (worst, _) in result.items() if worst > args.tolerance]
    if args.pooled:
        pooled = pooled_ratios(new, old)
        for k, (ratio, n) in pooled.items():
            print(f"{k}: mean KL here / there = {ratio:.3f} over {n} requests")
        bad = [k for k, (ratio, _) in pooled.items() if abs(ratio - 1) > args.tolerance]
    if not result or bad:
        print(f"parity check failed: {'nothing shared' if not result else bad}")
        sys.exit(1)
    print("parity check passed")


if __name__ == "__main__":
    main()
