"""Check a folder that is to be published: nothing private in any text file.

    python scripts/release_check.py build/expert-mask         a built release
    python scripts/release_check.py --files paper/main.tex ... files that will go out as they are

Refuses, in every text file: Cyrillic text (the notes of this work are Russian, the release is English), local paths
(home folders, temporary folders), e-mail addresses, names and handles listed in a private terms file (all but the
author's name and the two public addresses; the list itself is never published), and strings that look like keys or tokens (Hugging Face, OpenAI,
GitHub, AWS). Also refuses the private files themselves (the notes folder, the history and findings logs, queue
logs) and, in code and text, references to them. Prints file:line: rule: text; exits 1 on a finding.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TEXT = {".py", ".sh", ".md", ".tex", ".bib", ".toml", ".txt", ".json", ".jsonl", ".csv", ".yaml", ".yml", ".cfg", ".log", ""}
IGNORE = "release-check: ignore"  # a line that ends with this (a pattern of this check, a test's sample) is skipped
RULES = [
    ("cyrillic", re.compile("[\\u0400-\\u04FF]")),
    ("local-path", re.compile(r"(?:/Users/[A-Za-z]|/home/[A-Za-z]|/private/tmp/|/private/var/)")),  # release-check: ignore
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|edu|gov|io|ai|dev|de|uk|ru|ua|fr|ch|me|co|info)\b")),
    ("token", re.compile(r"\b(?:hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})\b")),
]
# Names and handles that must not go out live in a private file, never in this one (it is published):
# one regular expression per line, matched case-insensitively as a whole word.
TERMS = Path(__file__).resolve().parents[1] / "notes/release/private_terms.txt"  # release-check: ignore


def name_rule(path: Path = TERMS):
    if not path.exists():
        return None
    terms = [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    return ("name", re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.I)) if terms else None


PRIVATE = [re.compile(p) for p in (r"(^|/)notes/", r"(^|/)HISTORY\.md$", r"(^|/)FINDINGS\.md$", r"(^|/)runs/weekend/",
                                     r"(^|/)\.venv", r"(^|/)secretary", r"private_terms")]
# A public text that points at a private file sends the reader nowhere.
PRIVATE_REF = re.compile(r"(?<![\w/.-])(?:\.\./)?(?:notes/[\w./-]+|HISTORY\.md|FINDINGS\.md|meta/CLAUDE\.md)")
# The arXiv version names its author, and the README links the two public parts: the author's name and these two
# addresses may go out; every other match of the private terms is refused.
PUBLIC_NAME = re.compile(r"Denys Cherniavskyi|(?:github\.com|huggingface\.co/datasets)/denys-cherniavskyi/expert-mask(?:-data)?\b")  # release-check: ignore
# Allowed although a rule matches: an address that is part of a citation or a license text.
ALLOW = [re.compile(p) for p in (r"noreply@", r"@(?:misc|article|inproceedings|software|book)\{", r"opensource@", r"licensing@")]


# Content of public datasets and the model's own answers (JSON Lines under data/ and runs/): issue texts, code and
# answers there may hold paths and addresses of other people. In them only tokens, the private names and the home
# folder of this machine (read at run time, never written down) are refused.
CONTENT = re.compile(r"(^|/)(data|runs)/.*\.jsonl$")


def home_rule():
    return ("local-path", re.compile(re.escape(str(Path.home())) + r"\b"))


def findings(path: Path, shown: str, terms: Path = TERMS) -> list[str]:
    out = []
    rules = RULES + [r for r in [name_rule(terms)] if r]
    content = bool(CONTENT.search(shown))
    if content:
        rules = [r for r in rules if r[0] in ("token", "name")] + [home_rule()]
    if any(p.search(shown) for p in PRIVATE):
        return [f"{shown}:1: private-file: not for publication"]
    if path.suffix not in TEXT or path.stat().st_size > 50_000_000:
        return out
    try:
        text = path.read_text()
    except UnicodeDecodeError:
        return out
    for n, line in enumerate(text.splitlines(), 1):
        if line.rstrip().endswith(IGNORE):
            continue
        if not content and PRIVATE_REF.search(line) and path.suffix in {".py", ".sh", ".md", ".tex", ".bib", ".toml"}:
            out.append(f"{shown}:{n}: private-ref: {line.strip()[:120]}")
        for rule, pattern in rules:
            m = pattern.search(PUBLIC_NAME.sub("", line) if rule == "name" else line)
            if m and not any(a.search(line) for a in ALLOW):
                out.append(f"{shown}:{n}: {rule}: {line.strip()[:120]}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--files", nargs="+", type=Path, default=[])
    args = parser.parse_args()
    paths = []
    if args.folder:
        paths += [(p, str(p.relative_to(args.folder))) for p in sorted(args.folder.rglob("*")) if p.is_file()]
    paths += [(p, str(p)) for p in args.files]
    found = [f for p, shown in paths for f in findings(p, shown)]
    print("\n".join(found) if found else f"release check: clean ({len(paths)} files)")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
