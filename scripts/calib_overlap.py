"""Whether any of our requests or problems is in a quantizer's calibration data (v0.7, prereg/oq_olmoe.md).

    python scripts/calib_overlap.py --calib <oMLX>/omlx/oqe_calibration_data.json > runs/2026-11-29_oqe_calib_overlap.txt

oQe builds its importance matrix from oMLX's own calibration texts (oqe_calibration_data.json: chat, code, tool
calling, reasoning and several languages), close to our workloads. A request of ours inside them would give oQ a
look at the evaluation. Each user message of data/prompts/{chat,humaneval,mbpp,gsm8k,agent}.jsonl (all 50 per set,
picking and evaluated) and each GSM8K problem of data/eval/gsm8k.jsonl is normalized (lower case, whitespace
collapsed) and cut into pieces of 60 characters at every 30; a message counts as found when 3 or more of its pieces
occur in the normalized calibration texts, or all of them when it has fewer than 3. Our own fixed instructions
(the text every request of a set starts or ends with) are left out of the pieces first, so that only the task
itself is looked for. Prints the calibration file's sha256, the count per set and every message found with the
pieces that matched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = ("chat", "humaneval", "mbpp", "gsm8k", "agent")
PIECE, STEP, NEEDED = 60, 30, 3


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def user_text(item: dict) -> str:
    return "\n".join(m["content"] for m in item["messages"] if m["role"] == "user")


def common_ends(texts: list[str]) -> tuple[int, int]:
    """Lengths of the prefix and suffix that every text shares (our instruction around each task)."""
    first = os.path.commonprefix(texts)
    last = os.path.commonprefix([t[::-1] for t in texts])
    return len(first), len(last)


def pieces(text: str) -> list[str]:
    if len(text) <= PIECE:
        return [text] if text else []
    return [text[i:i + PIECE] for i in range(0, len(text) - PIECE + 1, STEP)]


def found(text: str, corpus: str) -> list[str]:
    parts = pieces(text)
    hits = [p for p in parts if p in corpus]
    return hits if len(hits) >= min(NEEDED, len(parts)) and hits else []


def calibration_texts(data) -> list[str]:
    if isinstance(data, dict):
        return [t for v in data.values() for t in calibration_texts(v)]
    if isinstance(data, list):
        return [t for v in data for t in calibration_texts(v)]
    return [data] if isinstance(data, str) else []


def check(groups: dict[str, list[tuple[str, str]]], corpus: str) -> dict[str, list[tuple[str, list[str]]]]:
    """Per group, the (id, matched pieces) of every message found in the corpus."""
    out = {}
    for name, items in groups.items():
        texts = [norm(t) for _, t in items]
        head, tail = common_ends(texts) if len(texts) > 1 else (0, 0)
        out[name] = []
        for (rid, _), text in zip(items, texts):
            hits = found(text[head:len(text) - tail], corpus)
            if hits:
                out[name].append((rid, hits))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calib", type=Path, required=True)
    args = parser.parse_args()
    raw = args.calib.read_bytes()
    corpus = " \n ".join(norm(t) for t in calibration_texts(json.loads(raw)))
    groups = {}
    for s in SETS:
        rows = [json.loads(line) for line in (ROOT / "data/prompts" / f"{s}.jsonl").read_text().splitlines()]
        groups[f"prompts {s}"] = [(r["id"], user_text(r)) for r in rows]
    rows = [json.loads(line) for line in (ROOT / "data/eval/gsm8k.jsonl").read_text().splitlines()][50:350]
    groups["GSM8K problems 50-349"] = [(r["id"], user_text(r)) for r in rows]
    result = check(groups, corpus)
    print(f"calibration file: {args.calib.name}, sha256 {hashlib.sha256(raw).hexdigest()}, "
          f"{len(calibration_texts(json.loads(raw)))} texts, {len(corpus)} characters after normalizing")
    print(f"a message is found when {NEEDED} or more of its {PIECE}-character pieces (one every {STEP}) are in the texts")
    for name, items in groups.items():
        print(f"{name}: {len(result[name])} of {len(items)} found")
    for name, hits in result.items():
        for rid, parts in hits:
            print(f"  {rid}: {len(parts)} pieces, e.g. {parts[0]!r}")


if __name__ == "__main__":
    main()
