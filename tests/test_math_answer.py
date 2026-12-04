"""Checks for the MATH answer checker (expert_mask/math_answer.py). Gold answers marked "real" are
copied from data/eval/math.jsonl (MATH level 5 test problems)."""

import json
import threading
from pathlib import Path

import pytest

from expert_mask.math_answer import extract, is_equiv, normalize

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "text, want",
    [
        ("so $x = \\boxed{\\frac{1}{2}}$.", "\\frac{1}{2}"),
        ("first \\boxed{1}, then \\boxed{\\left(2, \\frac{3}{4}\\right)}", "\\left(2, \\frac{3}{4}\\right)"),  # last box wins
        ("\\boxed{\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}}", "\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}"),
        ("\\boxed{\\{1,2\\}}", "\\{1,2\\}"),  # escaped braces do not close the box
        ("\\boxed{\\frac{\\sqrt{6}}{3}}", "\\frac{\\sqrt{6}}{3}"),
        ("the answer is $\\boxed 5$", "5"),
        ("\\fbox{7}", "7"),
        ("\\boxed {12}", "12"),
        ("cut off \\boxed{\\frac{1}{2", None),  # truncated answer
        ("echo of the instruction: \\boxed{}", None),
        ("no box, just 42", None),
        ("", None),
        (None, None),
    ],
)
def test_extract_takes_the_last_box_with_nested_braces(text, want):
    assert extract(text) == want


EQUAL = [
    ("0.5", "\\frac{1}{2}"),
    ("1.5", "\\frac32"),
    ("0.475", "\\dfrac{19}{40}"),  # real
    ("-2.5", "-\\tfrac{5}{2}"),  # real
    ("\\frac{19}{40}", "\\dfrac{19}{40}"),
    ("10\\sqrt{3}", "10\\sqrt3"),  # real
    ("\\frac{1}{9}", "\\frac19"),  # real
    ("\\frac{25}{8}", "3\\frac18"),  # real, mixed number
    ("-\\frac{1}{2x}", "-\\frac1{2x}"),  # real
    ("-1+\\sqrt{3}", "\\sqrt{3}-1"),  # real, sympy
    ("\\sqrt{8}", "2 \\sqrt{2}"),  # real, sympy
    ("\\frac{2}{\\sqrt{6}}", "\\frac{\\sqrt{6}}{3}"),  # real, sympy
    ("2+6\\pi", "6\\pi+2"),  # real, sympy
    ("1+2i", "2i+1"),
    ("(\\frac{7}{45},\\frac{4}{45})", "\\left( \\frac{7}{45}, \\frac{4}{45} \\right)"),  # real
    ("\\left[0.5, \\frac{4}{3}\\right]", "\\left[\\frac{1}{2}, \\frac{4}{3}\\right]"),  # real
    ("(-\\infty, -8) \\cup (8, \\infty)", "(-\\infty,-8)\\cup (8,\\infty)"),  # real
    ("\\begin{pmatrix} -\\frac{5}{13} \\\\ \\frac{12}{13} \\end{pmatrix}", "\\begin{pmatrix} -5/13 \\\\ 12/13 \\end{pmatrix}"),  # real
    ("144", "144^\\circ"),  # real
    ("118", "118^{\\circ}"),  # real
    ("63^\\circ, 27^\\circ, 99^\\circ, 135^\\circ, 171^\\circ", "27^\\circ, 63^\\circ, 99^\\circ, 135^\\circ, 171^\\circ"),  # real, unordered
    ("188", "188\\text{ units}"),  # real
    ("1599", "1599 \\text{ dollars}"),  # real
    ("162 minutes", "162\\text{ minutes}"),  # real
    ("15.48", "\\$15.48"),  # real
    ("32348", "\\$32,\\!348"),  # real
    ("115000", "\\$115,000"),  # real
    ("18.9", "\\$18.90"),  # real
    ("\\frac{12}{5525}", "\\frac{12}{5,\\!525}"),  # real, separator inside a fraction
    ("7.2", "7.2\\%"),  # real
    ("Friday", "\\text{Friday}"),  # real
    ("\\text{friday}", "\\text{Friday}"),
    ("13, 12", "12\\text{ and }13"),  # real
    ("-1, 1, 0", "-1,0,1"),  # real, unordered
    ("\\{-1, 0, 1\\}", "-1,0,1"),
    ("5", "x=5"),  # real
    ("y=2x+3", "y = 2x + 3"),  # real
    ("1112112_{3}", "1112112_3"),  # real
    ("0.0011_2", "0.0011_{2}"),  # real
    ("x \\in [1, 9]", "[1,9]"),  # real
]

DIFFERENT = [
    ("0.33", "\\frac{1}{3}"),  # rounding is not equality
    ("(\\frac{4}{45}, \\frac{7}{45})", "\\left( \\frac{7}{45}, \\frac{4}{45} \\right)"),  # tuples are ordered
    ("[1, 9)", "[1,9]"),  # brackets must match
    ("(1, 9)", "1, 9"),
    ("(-\\infty,-8)\\cup[8,\\infty)", "(-\\infty,-8)\\cup (8,\\infty)"),
    ("\\begin{pmatrix} 2 \\\\ 1 \\end{pmatrix}", "\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}"),
    ("-1, 0", "-1,0,1"),
    ("3", "x=5"),
    ("-i", "i"),
    ("2\\sqrt{3}", "3\\sqrt{2}"),
    ("Thursday", "\\text{Friday}"),
    ("1112112", "1112112_3"),
    ("", "5"),
    (None, "5"),
]


@pytest.mark.parametrize("pred, gold", EQUAL)
def test_equal_answers(pred, gold):
    assert is_equiv(pred, gold)


@pytest.mark.parametrize("pred, gold", DIFFERENT)
def test_different_answers(pred, gold):
    assert not is_equiv(pred, gold)


def test_normal_form_drops_formatting_only():
    assert normalize("\\left( \\dfrac{7}{45}, \\tfrac{4}{45} \\right)") == "(\\frac{7}{45},\\frac{4}{45})"
    assert normalize("\\$16,\\!386.16") == "16386.16"
    assert normalize("5\\text{ cm}^2") == "5"
    assert normalize("\\text{Devon}") == "Devon"
    assert normalize("2.50") == "2.5"
    assert normalize(".5") == "0.5"


@pytest.mark.parametrize("pred", ["9^{9^{9}}", "__import__('os').system('echo')", "x.real", "2^{1000000}"])
def test_unsafe_or_huge_expressions_are_not_handed_to_sympy(pred):
    assert not is_equiv(pred, "1")


def test_sympy_runs_under_a_time_limit_and_only_in_the_main_thread():
    pred, gold = "\\sqrt{2}+\\sqrt{3}", "\\sqrt{5+2\\sqrt{6}}"
    assert is_equiv(pred, gold)
    assert not is_equiv(pred, gold, seconds=1e-5)
    out = []
    worker = threading.Thread(target=lambda: out.append(is_equiv(pred, gold)))
    worker.start()
    worker.join()
    assert out == [False]


def test_every_gold_answer_of_the_set_survives_a_round_trip():
    path = ROOT / "data" / "eval" / "math.jsonl"
    if not path.exists():
        pytest.skip("data/eval/math.jsonl not built")
    golds = [json.loads(line)["gold"] for line in path.read_text().splitlines()]
    for gold in golds:
        boxed = f"So the final answer is $\\boxed{{{gold}}}$."
        assert is_equiv(extract(boxed), gold), gold
        assert is_equiv(gold.replace("\\frac", "\\dfrac"), gold), gold
