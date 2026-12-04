"""Checks for the number audit of the paper: scripts/paper_numbers.py (values of the cited files) and
scripts/trace_numbers.py (each number of the paper traced to them), on small made-up texts."""

import importlib.util
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/osaudit"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pn = load("paper_numbers")
tn = load("trace_numbers")

SUMMARY = """# Title

## Pairs

Expert tables 10.83 GB against 10.87 GB.

| set | budget | first | KL | wins |
|---|---|---|---|---|
| chat | 64 | own | 0.080 | 19/25 |
| chat | 32 | own | 0.209 | 10/25 |
| agent | 64 | own | 0.015 | 25/25 |

## Accuracy

| variant | accuracy | share |
|---|---|---|
| 4-bit | 0.60 [0.54, 0.67] | 62.3% |
"""


def test_a_table_cell_is_named_by_section_the_fewest_cells_that_tell_rows_apart_and_column():
    values = pn.markdown(SUMMARY)
    assert values["Pairs | chat 64 | KL"] == 0.08
    assert values["Pairs | chat 32 | wins"] == 10  # 10/25: the first number of the cell
    assert values["Pairs | chat 32 | wins #2"] == 25
    assert values["Pairs | agent 64 | KL"] == 0.015
    assert values["Accuracy | 4-bit | accuracy #2"] == 0.54
    assert values["Accuracy | 4-bit | share"] == pytest.approx(0.623)  # a percent is kept as its share
    assert values["Pairs | line 5 #1"] == 10.83  # prose by section, line and place


def test_per_request_rows_give_means_per_set_and_over_all():
    line = {"variant": "4/2 hot=64", "bytes": 12, "requests": {"chat/1": {"kl": 0.1}, "chat/2": {"kl": 0.3}, "mbpp/1": {"kl": 0.5}}}
    values = pn.json_lines(json.dumps(line))
    assert values["variant=4/2 hot=64 | bytes"] == 12
    assert values["variant=4/2 hot=64 | mean kl on chat (2 requests)"] == pytest.approx(0.2)
    assert values["variant=4/2 hot=64 | mean kl on all sets (3 requests)"] == pytest.approx(0.3)


def test_per_problem_files_count_flags_and_average_fields():
    lines = [{"id": "mbpp/1", "passed": True, "generated": 10}, {"id": "mbpp/2", "passed": False, "generated": 30},
             {"id": "mbpp/3", "passed": True, "generated": 20}]
    values = pn.json_lines("\n".join(map(json.dumps, lines)))
    assert values["all lines | lines"] == 3
    assert values["all lines | count passed"] == 2
    assert values["all lines | mean generated"] == 20


def test_rows_of_a_measurement_are_averaged_per_set():
    line = {"variant": "4-bit", "prompts": [{"id": "gsm8k/0", "tps": 10}, {"id": "gsm8k/1", "tps": 20}, {"id": "agent/x", "tps": 60}]}
    values = pn.json_lines(json.dumps(line))
    assert values["variant=4-bit | mean tps over prompts (3)"] == 30
    assert values["variant=4-bit | mean tps over prompts of gsm8k (2)"] == 15


PAPER = r"""\paragraph{A.} Squeezing to 2 bits, the own mask solves 0.0803 at 64 hot on 200 problems, wins on 19 of 25 requests.
% src: runs/s.md ("Pairs"; "Accuracy")
%      runs/t.txt
\paragraph{B.} It beats it on 20 problems; 102.2 of 128 experts; 32 of 64 experts.
% src: runs/s.md
"""


def test_src_blocks_files_and_quoted_sections():
    blocks = pn.src_blocks(PAPER)
    assert [(b[0], b[1]) for b in blocks] == [(2, 3), (5, 5)]
    assert tn.sections(blocks[0][2]) == {"runs/s.md": ["Pairs", "Accuracy"]}
    assert pn.expand("runs/x/{a,b}/s.jsonl") == ["runs/x/a/s.jsonl", "runs/x/b/s.jsonl"]


def test_the_words_around_a_number_say_whether_it_is_a_setting_a_size_or_a_result():
    from osaudit import _tex

    masked = _tex.mask(PAPER)
    spans: dict = {}
    for m in _tex.TEX_NUMBER.finditer(masked):
        spans.setdefault(m.group(0).strip(), m.span())  # the first occurrence of each

    def reason(text):
        start, end = spans[text]
        return tn.allow_reason(masked, start, end, masked.count("\n", 0, start) + 1, (100, 101))

    assert reason("2") == tn.SETTING  # "to 2 bits"
    assert reason("64") == tn.SETTING  # "64 hot"
    assert reason("200") == tn.SIZE  # "on 200 problems": a set size
    assert reason("20") is None  # "on 20 problems": not one of the sizes, a result
    assert reason("102.2") is None  # "102.2 of 128 experts": a result
    assert reason("128") == tn.MODEL  # "of 128 experts"
    assert reason("32") == tn.SETTING  # "32 of 64 experts"
    start, end = [m.span() for m in _tex.TEX_NUMBER.finditer(masked) if m.group(0).strip() == "64"][1]
    assert tn.allow_reason(masked, start, end, 7, (100, 101)) == tn.MODEL  # "of 64 experts"


def test_words_read_bits_and_uniform_alike_in_text_and_names():
    assert {"all", "3bit"} <= tn.words("against uniform 3 bits")
    assert {"all", "3bit"} <= tn.words("4/2 hot=64 mask=set:math all-3bit | c")
    assert "4bit" in tn.words("the 4-bit model") and "4bit" in tn.words("at 4 bits")


def test_an_override_is_found_by_text_on_the_line_value_and_place():
    overrides = [("solves 0.0803 at", "0.0803", 1, ("allow", "x"))]
    from osaudit._number import parse

    n = parse("0.0803")
    assert tn.override_for("the own mask solves 0.0803 at 64 hot", n, 1, overrides) == ("allow", "x")
    assert tn.override_for("the own mask solves 0.0803 at 64 hot", n, 2, overrides) is None
    assert tn.override_for("another line", n, 1, overrides) is None


def test_the_trace_names_the_cited_value_and_allows_settings(tmp_path, monkeypatch):
    (tmp_path / "paper").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "paper/main.tex").write_text("\\section{Related Work}\nNothing.\n\\section{Setup}\n" + PAPER)
    (tmp_path / "runs/s.md").write_text(SUMMARY.replace("0.080", "0.0803"))
    (tmp_path / "runs/t.txt").write_text("nothing\n")
    for mod in (pn, tn.pn):  # trace_numbers loads its own copy of paper_numbers
        monkeypatch.setattr(mod, "ROOT", tmp_path)
        monkeypatch.setattr(mod, "PAPER", tmp_path / "paper/main.tex")
    results = {f: pn.values(f) for f in pn.inputs()}
    (tmp_path / "results").mkdir()
    (tmp_path / "results/paper_numbers.json").write_text(json.dumps(results))
    (tmp_path / "osaudit.toml").write_text("[paper]\n")
    monkeypatch.setattr(tn, "ROOT", tmp_path)
    monkeypatch.setattr(tn, "RESULTS", tmp_path / "results/paper_numbers.json")
    monkeypatch.setattr(tn, "TOML", tmp_path / "osaudit.toml")
    monkeypatch.setattr(tn, "OVERRIDES", [])
    monkeypatch.setattr(tn, "row_actions", lambda results: {})
    monkeypatch.setattr(sys, "argv", ["trace_numbers.py"])
    tn.main()
    toml = (tmp_path / "osaudit.toml").read_text()
    assert 'value = "0.0803"' in toml and 'Pairs | chat 64 | KL' in toml  # traced to its cell
    assert tn.SETTING in toml and tn.SIZE in toml
    # 19 of 25: the wins cell of the row whose words are next to it
    entry = toml.split('value = "19"')[1].split("[[numbers")[0]
    assert "Pairs | chat 64 | wins" in entry
    value = results["runs/s.md"]["Pairs | chat 64 | KL"]
    assert Decimal(repr(value)) == Decimal("0.0803")


README = """# A tool

Runs on one laptop with 32 GB and Python 3.12.

The own mask at 64 hot drifts 0.0803 on chat.
<!-- src: runs/s.md ("Pairs") -->
"""


def test_a_public_document_is_traced_by_its_html_src_comments(tmp_path, monkeypatch):
    (tmp_path / "paper").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "paper/main.tex").write_text("\\section{Related Work}\nNothing.\n\\section{Setup}\nExpert tables take 12.68 GB.\n")
    (tmp_path / "runs/s.md").write_text(SUMMARY.replace("0.080", "0.0803"))
    (tmp_path / "README.md").write_text(README)
    for mod in (pn, tn.pn):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
        monkeypatch.setattr(mod, "PAPER", tmp_path / "paper/main.tex")
        monkeypatch.setattr(mod, "DOCS", ("README.md",))
    assert pn.md_src_blocks(README) == [(6, 6, 'src: runs/s.md ("Pairs") ')]
    assert pn.inputs() == ["runs/s.md"]  # cited by the document only
    results = {f: pn.values(f) for f in pn.inputs()}
    (tmp_path / "results").mkdir()
    (tmp_path / "results/paper_numbers.json").write_text(json.dumps(results))
    (tmp_path / "osaudit.toml").write_text("[paper]\n")
    monkeypatch.setattr(tn, "ROOT", tmp_path)
    monkeypatch.setattr(tn, "RESULTS", tmp_path / "results/paper_numbers.json")
    monkeypatch.setattr(tn, "TOML", tmp_path / "osaudit.toml")
    monkeypatch.setattr(tn, "OVERRIDES", [])
    monkeypatch.setattr(tn, "DOC_OVERRIDES", {})
    monkeypatch.setattr(tn, "row_actions", lambda results: {})
    monkeypatch.setattr(sys, "argv", ["trace_numbers.py"])
    tn.main()
    toml = (tmp_path / "osaudit.toml").read_text()
    readme = [e for e in toml.split("[[numbers.") if 'file = "README.md"' in e]
    assert any('value = "0.0803"' in e and "Pairs | chat 64 | KL" in e for e in readme)
    assert any('value = "32"' in e and tn.MODEL in e for e in readme)  # the machine's memory
    assert any('value = "3.12"' in e and tn.MODEL in e for e in readme)  # the Python version
    # the rules of the public documents do not apply to the paper: 12.68 GB there is a result, not allowed
    assert not any('value = "12.68"' in e for e in toml.split("[[numbers.") if "paper/main.tex" in e)


cb = load("check_bib")

BIB = """@misc{a2021,
  title         = {A},
  author        = {X, Y},
  howpublished  = {arXiv:2101.00001},
  eprint        = {2101.00001},
  url           = {https://arxiv.org/abs/2101.00001},
}

@inproceedings{b2024,
  title         = {B},
  author        = {Z, W},
  year          = {2024},
  note          = {ICLR according to someone},
}
"""


def test_the_bibliography_check_finds_missing_extra_and_incomplete_entries():
    found = cb.problems("We cite \\cite{a2021} and \\citet{c2020}.", BIB)
    assert "cited but not in refs.bib: c2020" in found
    assert "in refs.bib but not cited: b2024" in found
    assert "b2024: @inproceedings without booktitle" in found
    assert "b2024: has a note field" in found
    assert not any(p.startswith("a2021") for p in found)


def test_the_paper_bibliography_is_clean():
    assert cb.problems((ROOT / "paper/main.tex").read_text(), (ROOT / "paper/refs.bib").read_text()) == []


rc = load("release_check")


def test_the_release_check_refuses_private_text(tmp_path):
    terms = tmp_path / "terms.txt"
    terms.write_text("# private\nJane Example\njexample\n")
    (tmp_path / "ok.py").write_text('"""Fine."""\nurl = "https://arxiv.org/abs/2101.00001"\nroute = "\\n@app.route"\n')
    bad = ["\u0417\u0430\u043c\u0435\u0442\u043a\u0430", "see " + "/Us" + "ers/someone/x", "mail me" + "@example.com",
           "Jane Example decides", "hf_" + "a" * 34, "see notes/plan.md", "skipped /Us" + "ers/x  # " + rc.IGNORE]  # release-check: ignore
    (tmp_path / "bad.md").write_text("\n".join(bad) + "\n")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes/plan.md").write_text("private\n")  # release-check: ignore
    assert rc.findings(tmp_path / "ok.py", "ok.py", terms) == []
    rules = [f.split(": ")[1] for f in rc.findings(tmp_path / "bad.md", "bad.md", terms)]
    assert rules == ["cyrillic", "local-path", "email", "name", "token", "private-ref"]
    # in dataset content (JSON Lines under data/ or runs/) only tokens, names and this machine's home folder count
    (tmp_path / "data").mkdir()
    (tmp_path / "data/agent.jsonl").write_text('{"text": "see /Us' + 'ers/someone and me' + '@example.com"}\n{"text": "' + str(Path.home()) + '/x"}\n')
    assert [f.split(": ")[1] for f in rc.findings(tmp_path / "data/agent.jsonl", "data/agent.jsonl", terms)] == ["local-path"]
    assert rc.findings(tmp_path / "notes/plan.md", "notes/plan.md", terms) == ["notes/plan.md:1: private-file: not for publication"]  # release-check: ignore



def test_the_release_check_lets_out_only_the_author_name_and_the_two_public_addresses(tmp_path):
    terms = tmp_path / "terms.txt"
    terms.write_text("Cherniavskyi\ndenys-cherniavskyi\n")  # release-check: ignore
    ok = ["\\author{Denys Cherniavskyi\\\\Independent researcher}", "https://github.com/denys-cherniavskyi/expert-mask",  # release-check: ignore
          "https://huggingface.co/datasets/denys-cherniavskyi/expert-mask-data"]  # release-check: ignore
    bad = ["Cherniavskyi wrote this", "https://github.com/denys-cherniavskyi/other"]  # release-check: ignore
    (tmp_path / "ok.md").write_text("\n".join(ok) + "\n")
    (tmp_path / "bad.md").write_text("\n".join(bad) + "\n")
    assert rc.findings(tmp_path / "ok.md", "ok.md", terms) == []
    assert [f.split(": ")[1] for f in rc.findings(tmp_path / "bad.md", "bad.md", terms)] == ["name", "name"]

er = load("export_release")


def test_the_export_leaves_out_math_texts_queues_and_symlinks(tmp_path, monkeypatch):
    for rel in ("runs/a/results.jsonl", "runs/weekend/queue.log", "runs/b.pid", "data/eval/math.jsonl",
                "data/eval/gsm8k.jsonl", "runs/2026-11-27_qwen_math/traces/math__1.npz", "runs/2026-11-27_qwen_math/outputs.jsonl"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x\n")
    (tmp_path / "runs/c").mkdir()
    (tmp_path / "runs/c/reference").symlink_to(tmp_path / "runs/a")
    monkeypatch.setattr(er, "ROOT", tmp_path)
    out = [str(p) for p in er.selected(er.DATA)]
    assert out == ["data/eval/gsm8k.jsonl", "runs/2026-11-27_qwen_math/outputs.jsonl", "runs/a/results.jsonl"]
