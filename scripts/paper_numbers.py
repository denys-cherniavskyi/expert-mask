"""Every value of the results files the paper cites, by name, as one JSON object on stdout: what osaudit traces the
paper's numbers to (osaudit.toml, scripts/trace_numbers.py). Read only from saved files; nothing is run again.

    osaudit run --input F ... -o results/paper_numbers.json -- python scripts/paper_numbers.py   (scripts/audit.sh)

The files are the ones named in the "% src:" comments of paper/main.tex and in the "<!-- src: ... -->" comments of
the two public documents (DOCS: README.md, DATASET_CARD.md) that exist (inputs()): a folder stands for the readable
files in it, "{a,b}" expands. Per kind of file, every number gets a name:
  Markdown   a table cell by its section heading, the row's label (its first k cells, the smallest k that tells the
             rows of the table apart) and the column header; a number elsewhere by its section heading,
             line number and place on the line;
  JSON       a scalar by its key path;
  JSON Lines a scalar field of a line by the line's identity (variant, set, task, id, ...) and the field; per-request
             rows ("requests") by the mean of kl, top1, nll, topk_mass and greedy_agrees over each set's requests and over all of them ("all sets");
             lists of rows (speed prompts, layer-bench rows) by place and by the mean of each field; a per-problem
             file also by its number of lines, how many have each flag (passed, correct, hit_max_tokens) set and the mean of
             each numeric field; other nested objects
             are left out;
  CSV        a cell by the row's non-numeric cells and the column;
  text, log  a number by its line number and place on the line.
The object is {file: {name: value}}; a value is a number as printed in the file (Markdown, text; a percent as its
share) or as stored.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper/main.tex"
DOCS = ("README.md", "DATASET_CARD.md")  # the public documents, audited with the paper ([paper] md of osaudit.toml)
PATH = re.compile(r"(?:runs|notes|results)/[A-Za-z0-9_./{},+-]*")  # results/: the pre-registered tests (osaudit run --prereg)
NUMBER = re.compile(r"(?<![\w.])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?%?")
READABLE = {".md", ".json", ".jsonl", ".csv", ".txt", ".log"}
IDENTITY = ("variant", "set", "task", "id", "name", "budget", "hot", "kind", "first", "problems")
MAX_JSON_KEYS = 2000


def expand(path: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", path)
    if not m:
        return [path]
    return [p for part in m.group(1).split(",") for p in expand(path[: m.start()] + part + path[m.end() :])]


def src_blocks(tex: str) -> list[tuple[int, int, str]]:
    """(first line, last line, text) of every "% src:" comment block: the src line and the indented comment lines after it."""
    lines, blocks, i = tex.splitlines(), [], 0
    while i < len(lines):
        if lines[i].lstrip().startswith("% src:"):
            j = i
            while j + 1 < len(lines) and re.match(r"\s*%\s{2,}\S", lines[j + 1]):
                j += 1
            blocks.append((i + 1, j + 1, "\n".join(lines[i : j + 1])))
            i = j + 1
        else:
            i += 1
    return blocks


def md_src_blocks(text: str) -> list[tuple[int, int, str]]:
    """(first line, last line, text) of every "<!-- src: ... -->" comment of a Markdown document."""
    return [(text.count("\n", 0, m.start()) + 1, text.count("\n", 0, m.end()) + 1, m.group(1))
            for m in re.finditer(r"<!--\s*(src:.*?)-->", text, re.DOTALL)]


def files_of(block: str) -> list[str]:
    """The readable files a src block names, in order: a folder stands for its readable files, "{a,b}" expands."""
    found: list[str] = []
    for raw in PATH.findall(block):
        for path in expand(raw.rstrip(".,;)")):
            p = ROOT / path
            if p == ROOT / "runs" or not p.exists():
                continue
            files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
            for f in files:
                rel = str(f.relative_to(ROOT))
                if f.suffix in READABLE and rel not in found:
                    found.append(rel)
    return found


def inputs(tex: str | None = None) -> list[str]:
    """The readable files named in the src comments, in order, each once: of the paper and the public documents, or
    of the given TeX only."""
    blocks = src_blocks(PAPER.read_text() if tex is None else tex)
    if tex is None:
        blocks += [b for doc in DOCS if (ROOT / doc).exists() for b in md_src_blocks((ROOT / doc).read_text())]
    found: list[str] = []
    for _, _, block in blocks:
        found += [f for f in files_of(block) if f not in found]
    return found


def number(text: str):
    t = text.replace("−", "-").replace(",", "")
    if t.endswith("%"):
        return float(t[:-1]) / 100  # a share, as osaudit reads a printed percent
    return int(t) if re.fullmatch(r"[-+]?\d+", t) else float(t)


def markdown(text: str) -> dict:
    out: dict = {}
    heading, header, rows = "", None, []

    def flush():
        """The table just read: each row labelled by its first k cells, the smallest k that tells all rows apart."""
        if header is None or not rows:
            return
        width = min(len(header) - 1, 4)
        k = next((k for k in range(1, width + 1) if len({tuple(c[:k]) for _, c in rows}) == len(rows)), None)
        for n, cells in rows:
            row = " ".join(cells[:k]) if k else f"{cells[0]} (line {n})"
            for col, cell in zip(header, cells):
                for i, m in enumerate(NUMBER.finditer(cell)):
                    out[f"{heading} | {row} | {col}" + (f" #{i + 1}" if i else "")] = number(m.group())

    for n, line in enumerate(text.splitlines(), 1):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                continue
            if header is None:
                header, rows = cells, []
            else:
                rows.append((n, cells))
            continue
        flush()
        header, rows = None, []
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            continue
        for i, m in enumerate(NUMBER.finditer(line)):
            out[f"{heading} | line {n} #{i + 1}" if heading else f"line {n} #{i + 1}"] = number(m.group())
    flush()
    return out


def flatten(value, prefix: str, out: dict, depth: int = 0) -> None:
    if len(out) > MAX_JSON_KEYS:
        return
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        out[prefix] = value
    elif isinstance(value, dict) and depth < 4:
        for key, item in value.items():
            flatten(item, f"{prefix}.{key}" if prefix else str(key), out, depth + 1)
    elif isinstance(value, list) and depth < 4 and len(value) <= 50:
        for i, item in enumerate(value):
            flatten(item, f"{prefix}[{test_label(item) or i}]", out, depth + 1)


def test_label(item) -> str:
    """A test of a pre-registered analysis (scripts/kl100_confirm.py, scripts/math600_confirm.py) by its hypothesis and
    workload or variant, e.g. "H1 chat", instead of its place in the list."""
    if not isinstance(item, dict) or "hypothesis" not in item:
        return ""
    return " ".join(str(item[k]) for k in ("hypothesis", "set", "variant") if k in item)


def json_lines(text: str) -> dict:
    out = {}
    counts: dict[str, int] = {}
    sums: dict[str, list] = {}
    total = 0
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        total += 1
        for key, value in item.items():  # per-problem files: how many lines have each flag set
            if isinstance(value, bool):
                counts[key] = counts.get(key, 0) + int(value)
            elif isinstance(value, (int, float)):
                sums.setdefault(key, []).append(value)
        ident = ", ".join(f"{k}={item[k]}" for k in IDENTITY if k in item and not isinstance(item[k], (dict, list))) or f"line {n}"
        for key, value in item.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[f"{ident} | {key}"] = value
            elif key == "requests" and isinstance(value, dict) and value and all(isinstance(r, dict) for r in value.values()):
                # per-request rows (kl_eval.py and its kin): the mean of each measure over each set's requests
                sets: dict = {}
                for rid, row in value.items():
                    sets.setdefault(rid.split("/")[0], []).append(row)
                sets["all sets"] = list(value.values())
                for name, rows in sets.items():
                    for measure in ("kl", "top1", "nll", "topk_mass", "greedy_agrees"):
                        xs = [r[measure] for r in rows if isinstance(r.get(measure), (int, float))]
                        if xs:
                            out[f"{ident} | mean {measure} on {name} ({len(xs)} requests)"] = sum(xs) / len(xs)
            elif isinstance(value, dict) and key in ("stats", "size", "speed", "dims"):
                flat: dict = {}
                flatten(value, key, flat)
                out.update({f"{ident} | {k}": v for k, v in flat.items()})
            elif isinstance(value, list) and value and all(isinstance(r, dict) for r in value) and len(value) <= 200:
                # rows of a measurement (speed prompts, layer-bench rows): each by its place, and numeric means
                for i, row in enumerate(value[:50]):
                    flat = {}
                    flatten(row, f"{key}[{i}]", flat)
                    out.update({f"{ident} | {k}": v for k, v in flat.items()})
                groups = {key: value}
                for r in value:  # rows with ids such as gsm8k/0: also the mean per set
                    if isinstance(r.get("id"), str) and "/" in r["id"]:
                        groups.setdefault(f"{key} of {r['id'].split('/')[0]}", []).append(r)
                for label, rows_ in groups.items():
                    for field in sorted({k for r in rows_ for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}):
                        xs = [r[field] for r in rows_ if isinstance(r.get(field), (int, float)) and not isinstance(r.get(field), bool)]
                        out[f"{ident} | mean {field} over {label} ({len(xs)})"] = sum(xs) / len(xs)
    if total > 1:
        out["all lines | lines"] = total
        out.update({f"all lines | count {key}": c for key, c in counts.items()})
        out.update({f"all lines | mean {key}": sum(xs) / len(xs) for key, xs in sums.items() if len(xs) == total})
    return out


def table(text: str) -> dict:
    out = {}
    rows = list(csv.DictReader(text.splitlines()))
    for n, row in enumerate(rows, 1):
        names = [f"{k}={v}" for k, v in row.items() if not NUMBER.fullmatch(v or "")]
        ident = ", ".join(names) or f"row {n}"
        for k, v in row.items():
            if v and NUMBER.fullmatch(v):
                out[f"{ident} | {k}"] = number(v)
    return out


def lines(text: str) -> dict:
    out = {}
    for n, line in enumerate(text.splitlines(), 1):
        for k, m in enumerate(NUMBER.finditer(line)):
            out[f"line {n} #{k + 1}"] = number(m.group())
    return out


def values(path: str) -> dict:
    text = (ROOT / path).read_text(errors="replace")
    suffix = Path(path).suffix
    if suffix == ".md":
        return markdown(text)
    if suffix == ".json":
        out: dict = {}
        flatten(json.loads(text), "", out)
        return out
    if suffix == ".jsonl":
        return json_lines(text)
    if suffix == ".csv":
        return table(text)
    return lines(text)


def main():
    result = {path: values(path) for path in inputs()}
    json.dump(result, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
