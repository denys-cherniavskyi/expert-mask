"""Build the code accuracy sets: HumanEval and MBPP problems the masks never saw, with their tests.

    python scripts/build_code_eval.py

The masks of the code workloads come from the first 50 rows of each set (data/prompts/{humaneval,mbpp}.jsonl,
scripts/build_prompts.py: 25 pick the mask, 25 are scored for KL). Accuracy uses every other row of the same split:
HumanEval test rows 50-163 (114 problems), MBPP `full` test rows 50-499 (task ids 61-510, 450 problems). The user turn
is built exactly as in build_prompts.py, so the template is the one the masks were picked on. Rows are fetched from
the Hugging Face dataset viewer API in pages of 100 at the dataset revision of the day; the revision is recorded.

Writes data/eval/humaneval.jsonl (id, messages, prompt, test, entry_point) and data/eval/mbpp.jsonl (id, messages,
test_list, test_setup_code, challenge_test_list), plus the reference solution of each row (`reference`), used only
to check the checker (scripts/code_eval.py --check-references).
"""

import importlib.util
import json
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_prompts", ROOT / "scripts" / "build_prompts.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)

OUT = ROOT / "data" / "eval"


def all_rows(dataset, config, split, total):
    found = []
    while len(found) < total:
        query = {"dataset": dataset, "config": config, "split": split, "offset": len(found), "length": min(100, total - len(found))}
        found += [item["row"] for item in bp.get_json(f"{bp.VIEWER}/rows?{urllib.parse.urlencode(query)}")["rows"]]
    if len(found) != total:
        raise RuntimeError(f"{dataset}: {len(found)} rows, wanted {total}")
    return found


def recorded(name):
    return {json.loads(line)["id"] for line in (ROOT / "data" / "prompts" / f"{name}.jsonl").read_text().splitlines()}


def write(name, items):
    path = OUT / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(items)} problems")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    dataset = "openai/openai_humaneval"
    rev = bp.revision(dataset)
    seen = recorded("humaneval")
    items = []
    for r in all_rows(dataset, "openai_humaneval", "test", 164):
        item_id = f"humaneval/{r['task_id'].split('/')[-1]}"
        if item_id in seen:
            continue
        items.append({
            "id": item_id, "source": dataset, "revision": rev, "license": "MIT",
            "messages": bp.user(f"Complete the following Python function.\n\n```python\n{r['prompt']}```"),
            "prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"], "reference": r["prompt"] + r["canonical_solution"],
        })
    write("humaneval", items)

    dataset = "google-research-datasets/mbpp"
    rev = bp.revision(dataset)
    seen = recorded("mbpp")
    items = []
    for r in all_rows(dataset, "full", "test", 500):
        item_id = f"mbpp/{r['task_id']}"
        if item_id in seen:
            continue
        items.append({
            "id": item_id, "source": dataset, "revision": rev, "license": "CC-BY-4.0",
            "messages": bp.user(f"{r['text']} Your code should pass these tests:\n\n" + "\n".join(r["test_list"])),
            "test_list": r["test_list"], "test_setup_code": r["test_setup_code"], "challenge_test_list": r["challenge_test_list"],
            "reference": r["code"],
        })
    write("mbpp", items)


if __name__ == "__main__":
    main()
