"""Quality sets for E3, with reference answers: GSM8K test rows 0..N-1 (question and gold number).

    python scripts/build_eval_sets.py [--n 350]

Writes data/eval/gsm8k.jsonl. Rows 0-49 are the prompts recorded in data/prompts/gsm8k.jsonl
(used to pick masks), so E3 scores rows from 50 on. Only these rows are fetched, through the
Hugging Face dataset viewer API, 100 at a time.
"""

import argparse
import json
import re
import urllib.parse
from pathlib import Path

from build_prompts import VIEWER, get_json, revision

OUT = Path(__file__).resolve().parents[1] / "data" / "eval"


def gsm8k(n):
    dataset = "openai/gsm8k"
    rev = revision(dataset)
    found = []
    while len(found) < n:
        query = {"dataset": dataset, "config": "main", "split": "test", "offset": len(found), "length": min(100, n - len(found))}
        page = [item["row"] for item in get_json(f"{VIEWER}/rows?{urllib.parse.urlencode(query)}")["rows"]]
        if not page:
            raise RuntimeError(f"{dataset}: only {len(found)} rows, wanted {n}")
        found += page
    items = []
    for i, row in enumerate(found):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        if not re.fullmatch(r"-?\d+(\.\d+)?", gold):
            raise RuntimeError(f"gsm8k/{i}: unexpected gold answer {gold!r}")
        items.append(
            {
                "id": f"gsm8k/{i}",
                "source": dataset,
                "revision": rev,
                "license": "MIT",
                "messages": [{"role": "user", "content": row["question"]}],
                "gold": gold,
            }
        )
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=350)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items = gsm8k(args.n)
    path = OUT / "gsm8k.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{path}: {len(items)} rows")


if __name__ == "__main__":
    main()
