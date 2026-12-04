"""Statistics helpers of scripts/window2_summary.py."""

import importlib.util
import math
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("window2_summary", Path(__file__).resolve().parents[1] / "scripts" / "window2_summary.py")
w2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w2)


def test_holm_matches_the_textbook_example():
    # Holm 1979 style: sorted p 0.01, 0.02, 0.03, 0.04 with m = 4 -> 0.04, 0.06, 0.06, 0.06
    assert np.allclose(w2.holm([0.03, 0.01, 0.04, 0.02]), [0.06, 0.04, 0.06, 0.06])


def test_one_sided_mcnemar_is_half_the_two_sided_when_the_first_is_worse():
    b, c = 2, 10
    assert math.isclose(w2.mcnemar(b, c, one_sided=True), w2.mcnemar(b, c) / 2)
    assert w2.mcnemar(10, 2, one_sided=True) > 0.9  # the first is better: no evidence it is worse


def test_sign_flip_finds_a_clear_shift_and_not_a_null_one():
    rng = np.random.default_rng(1)
    assert w2.sign_flip_p(rng.normal(1.0, 0.5, 25)) < 0.001
    assert w2.sign_flip_p(rng.normal(0.0, 0.5, 25)) > 0.01


def test_wilson_covers_the_point_estimate():
    low, high = w2.wilson(93, 100)
    assert low < 0.93 < high and 0.85 < low < 0.88
