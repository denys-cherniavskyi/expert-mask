"""Check paper/refs.bib against paper/main.tex: one format, nothing missing, nothing extra (scripts/audit.sh runs it).

    python scripts/check_bib.py        prints the problems, exits 1 if there are any

Rules: every cited key has an entry and every entry is cited; braces balance; an entry has the fields of its type
(article: author, title, journal, volume, pages, year; inproceedings: author, title, booktitle, year; misc: author,
title, howpublished); no "note" field (internal remarks would print in the bibliography); an arXiv eprint matches
its url; a DOI looks like one. Venues and authors are checked against their sources by hand (paper/sources.md).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "article": ("author", "title", "journal", "volume", "pages", "year"),
    "inproceedings": ("author", "title", "booktitle", "year"),
    "misc": ("author", "title", "howpublished"),
}
CITE = re.compile(r"\\cite[pt]?\*?(?:\[[^\]]*\])?\{([^}]*)\}")


def cited(tex: str) -> list[str]:
    body = "\n".join(line for line in tex.splitlines() if not line.lstrip().startswith("%"))
    keys = [k.strip() for m in CITE.finditer(body) for k in m.group(1).split(",")]
    return list(dict.fromkeys(keys))


def entries(bib: str) -> dict[str, tuple[str, dict[str, str], str]]:
    out = {}
    for m in re.finditer(r"^@(\w+)\{([^,\s]+),\n(.*?)^\}", bib, re.S | re.M):
        fields = {f.lower(): v for f, v in re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", m.group(3), re.M)}
        out[m.group(2)] = (m.group(1).lower(), fields, m.group(0))
    return out


def problems(tex: str, bib: str) -> list[str]:
    found = []
    keys, items = cited(tex), entries(bib)
    found += [f"cited but not in refs.bib: {k}" for k in keys if k not in items]
    found += [f"in refs.bib but not cited: {k}" for k in items if k not in keys]
    for key, (kind, fields, text) in items.items():
        if text.count("{") != text.count("}"):
            found.append(f"{key}: braces do not balance")
        if kind not in REQUIRED:
            found.append(f"{key}: entry type @{kind} not used in this bibliography")
            continue
        found += [f"{key}: @{kind} without {f}" for f in REQUIRED[kind] if not fields.get(f)]
        if "note" in fields:
            found.append(f"{key}: has a note field")
        if "eprint" in fields and fields.get("url") and fields["eprint"] not in fields["url"]:
            found.append(f"{key}: eprint {fields['eprint']} is not in its url")
        if "eprint" in fields and not re.fullmatch(r"\d{4}\.\d{4,5}", fields["eprint"]):
            found.append(f"{key}: eprint {fields['eprint']} is not an arXiv id")
        if "doi" in fields and not re.fullmatch(r"10\.\d{4,9}/\S+", fields["doi"]):
            found.append(f"{key}: doi {fields['doi']} does not look like a DOI")
    return found


def main():
    found = problems((ROOT / "paper/main.tex").read_text(), (ROOT / "paper/refs.bib").read_text())
    for p in found:
        print(f"paper/refs.bib: {p}")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
