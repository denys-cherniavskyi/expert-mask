"""The 75 new agent prompts (data/prompts_more/agent.jsonl) without mini-swe-agent's wrapper: one plain user request.

    python scripts/build_agent_plain.py   # writes data/prompts_agent_plain/agent.jsonl

Every agent prompt of the paper is a SWE-bench Lite issue inside one fixed wrapper: mini-swe-agent's system prompt and
about 4,400 characters of instructions after the issue (scripts/build_prompts.py). prereg/agent_plain.md asks whether
the agent mask learned the work (fixing an issue) or the wrapper. Here the issue text is taken out of each prompt (it
sits between the wrapper's fixed prefix and suffix, both checked to be the same in all 75 prompts) and put into one
plain request of our own wording, with no system prompt. The ids stay those of data/prompts_more, so each issue pairs
with its KL under the wrapper (runs/2026-11-28_qwen_kl100).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "Consider the following PR description:\n", "\n</pr_description>"
REQUEST = ("Fix this issue in the {repo} repository. Explain the cause briefly, then give the fix as a patch in unified "
           "diff format.\n\n{issue}")


def unwrap(rows: list[dict]) -> list[tuple[str, str]]:
    """(id, issue text) per row; fails unless every row has the same system prompt, prefix and suffix."""
    systems, prefixes, suffixes, out = set(), set(), set(), []
    for row in rows:
        system, user = row["messages"]
        text = user["content"]
        if text.count(START) != 1 or text.count(END) != 1:
            raise SystemExit(f"{row['id']}: not one wrapped issue")
        i, j = text.index(START) + len(START), text.index(END)
        systems.add(system["content"])
        prefixes.add(text[:i])
        suffixes.add(text[j:])
        out.append((row["id"], text[i:j]))
    if len(systems) != 1 or len(prefixes) != 1 or len(suffixes) != 1:
        raise SystemExit(f"the wrapper differs between prompts ({len(systems)}, {len(prefixes)}, {len(suffixes)})")
    return out


def repo(request_id: str) -> str:
    """'agent/django__django-13230' -> 'django/django'."""
    return request_id.split("/", 1)[1].rsplit("-", 1)[0].replace("__", "/", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wrapped", type=Path, default=ROOT / "data/prompts_more/agent.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "data/prompts_agent_plain/agent.jsonl")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.wrapped.read_text().splitlines()]
    by_id = {row["id"]: row for row in rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for request_id, issue in unwrap(rows):
            row = by_id[request_id]
            f.write(json.dumps({"id": request_id, "source": row["source"].split(" + ")[0] + " (no agent wrapper)",
                                "revision": row["revision"], "license": "MIT (SWE-bench); issue texts come from each project's tracker",
                                "messages": [{"role": "user", "content": REQUEST.format(repo=repo(request_id), issue=issue)}]}) + "\n")
    print(f"{args.out}: {len(rows)} prompts")


if __name__ == "__main__":
    main()
