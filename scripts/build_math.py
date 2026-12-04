"""The hard math set: MATH level 5 test problems (Hendrycks et al. 2021) from EleutherAI/hendrycks_math.

    python scripts/build_math.py [--prompts 50]

Selection by level only: every test problem marked "Level 5" in the seven subjects (1324 problems,
the "MATH Lvl 5" of the Open LLM Leaderboard v2), nothing else. The order is fixed by the SHA-256
of each problem's id ("math/<subject>/<row>", row = index in the subject's test split), so it
does not depend on any model output and reproduces on any machine. The first --prompts problems
in that order go to data/prompts/math.jsonl (recorded by scripts/record.py: the first half picks
masks, the second half is KL-evaluated by scripts/kl_eval.py); the rest, disjoint from them, go
to data/eval/math.jsonl with the gold answer (the last \\boxed{...} of the reference solution) for
scripts/gsm8k_eval.py --task math.

The user turn is the problem and the line Qwen's model card recommends for math
("Please reason step by step, and put your final answer within \\boxed{}."), so answers end in a
box the checker can find (expert_mask/math_answer.py). Rows are fetched through the Hugging Face
dataset viewer API (filter endpoint), 100 at a time; no full download.

Licence: the dataset card says MIT (as the MATH repository on GitHub). Art of Problem Solving
claims copyright on the problems and solutions; the original hendrycks/competition_math on Hugging
Face was disabled after their DMCA notice of 2 Jan 2025. See paper/sources.md before publishing
these files.
"""

import argparse
import hashlib
import json
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_prompts import VIEWER, get_json, revision  # noqa: E402

from expert_mask.math_answer import extract  # noqa: E402

DATASET = "EleutherAI/hendrycks_math"
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")
LEVEL = "Level 5"
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
LICENSE = "MIT (dataset card); AoPS claims copyright on MATH problems, see paper/sources.md"


def level_rows(subject):
    """All test rows of the subject at LEVEL, as (row index, row)."""
    found, total = [], None
    while total is None or len(found) < total:
        query = {
            "dataset": DATASET,
            "config": subject,
            "split": "test",
            "where": f"\"level\"='{LEVEL}'",
            "offset": len(found),
            "length": 100,
        }
        data = get_json(f"{VIEWER}/filter?{urllib.parse.urlencode(query)}")
        total = data["num_rows_total"]
        page = [(item["row_idx"], item["row"]) for item in data["rows"]]
        if not page:
            raise RuntimeError(f"{DATASET}/{subject}: only {len(found)} of {total} rows")
        found += page
    return found


def order_key(problem_id):
    return hashlib.sha256(problem_id.encode()).hexdigest()


def build():
    rev = revision(DATASET)
    items = []
    for subject in SUBJECTS:
        for row_idx, row in level_rows(subject):
            if row["level"] != LEVEL:
                raise RuntimeError(f"{subject}/{row_idx}: level {row['level']!r}")
            gold = extract(row["solution"])
            if gold is None:
                raise RuntimeError(f"{subject}/{row_idx}: no \\boxed answer in the solution")
            items.append(
                {
                    "id": f"math/{subject}/{row_idx}",
                    "source": DATASET,
                    "revision": rev,
                    "license": LICENSE,
                    "subject": subject,
                    "level": 5,
                    "messages": [{"role": "user", "content": f"{row['problem']}\n\n{INSTRUCTION}"}],
                    "gold": gold,
                }
            )
    items.sort(key=lambda item: order_key(item["id"]))
    return items


def write(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(items)} rows")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=int, default=50, help="problems recorded for masks and KL; the rest score accuracy")
    args = parser.parse_args()
    items = build()
    prompts = [{k: v for k, v in item.items() if k != "gold"} for item in items[: args.prompts]]
    write(ROOT / "data" / "prompts" / "math.jsonl", prompts)
    write(ROOT / "data" / "eval" / "math.jsonl", items[args.prompts :])


if __name__ == "__main__":
    main()
