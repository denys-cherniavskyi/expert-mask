"""Compare two code_eval runs of the same problems problem by problem: how many texts and outcomes differ.

Two runs of one variant with greedy decoding differ only through batching (which prompts share a batch), so this
measures that noise. Exact two-sided McNemar test on the problems solved by one run only.

    python scripts/compare_code_runs.py A.jsonl B.jsonl --out compare.json
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def load(path: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def mcnemar_exact(only_a: int, only_b: int) -> float:
    n, k = only_a + only_b, min(only_a, only_b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2**n)


def compare(a: dict, b: dict) -> dict:
    if set(a) != set(b):
        raise ValueError(f"the runs have different problems ({len(a)} and {len(b)})")
    ids = sorted(a)
    only_a = sum(a[i]["passed"] and not b[i]["passed"] for i in ids)
    only_b = sum(b[i]["passed"] and not a[i]["passed"] for i in ids)
    return {
        "problems": len(ids),
        "same_text": sum(a[i]["text"] == b[i]["text"] for i in ids),
        "passed_a": sum(a[i]["passed"] for i in ids),
        "passed_b": sum(b[i]["passed"] for i in ids),
        "only_a": only_a,
        "only_b": only_b,
        "mcnemar_exact_p": mcnemar_exact(only_a, only_b),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = {"a": str(args.a), "b": str(args.b), **compare(load(args.a), load(args.b))}
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
