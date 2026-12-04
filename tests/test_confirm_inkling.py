"""scripts/inkling_confirm.py (prereg/inkling.md) on made-up data, written before Inkling 2 Mini was downloaded."""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("inkling_confirm", ROOT / "scripts" / "inkling_confirm.py")
ic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ic)

EVALUATE = [f"{s}/r{i}" for s in ic.SETS for i in range(10)]


def made_up(own: float, random: float, all_sets: float, low: float = 0.5):
    rng = np.random.default_rng(0)
    levels = {"all-2bit": low, "all-3bit": 0.2, "4/2 hot=32 mask=random": random, "4/2 hot=32 mask=all-sets": all_sets}
    levels.update({ic.OWN.format(s=s): own for s in ic.SETS})
    return {v: {"variant": v, "requests": {i: {"kl": float(level * (1 + 0.05 * rng.standard_normal()))} for i in EVALUATE}}
            for v, level in levels.items()}


def test_both_confirmed_when_the_own_mask_drifts_least():
    out = ic.analyse(made_up(0.10, 0.20, 0.15), EVALUATE)
    assert not out["disaster"] and out["m"] == 2, out["problems"]
    by = {t["hypothesis"]: t for t in out["tests"]}
    assert by["I1"]["requests"] == 50 and by["I2"]["requests"] == 30
    assert by["I1"]["verdict"] == by["I2"]["verdict"] == "confirmed"
    assert {(r["hypothesis"], r["set"]) for r in out["per_set"]} >= {("I1", "humaneval"), ("I2", "agent")}


def test_equal_masks_are_not_confirmed_and_a_reversal_is_named():
    out = ic.analyse(made_up(0.10, 0.10, 0.10), EVALUATE)
    assert all(t["verdict"] == "not confirmed" for t in out["tests"])
    out = ic.analyse(made_up(0.20, 0.10, 0.10), EVALUATE)
    assert all(t["verdict"] == "reversed" for t in out["tests"])


def test_disaster_when_a_mask_is_not_applied_or_requests_are_missing():
    out = ic.analyse(made_up(0.50, 0.60, 0.55, low=0.45), EVALUATE)  # own drifts more than all-2bit
    assert out["disaster"] and out["problems"]
    kl = made_up(0.10, 0.20, 0.15)
    del kl["4/2 hot=32 mask=random"]["requests"]["chat/r3"]
    assert ic.analyse(kl, EVALUATE)["disaster"]
    assert ic.analyse(made_up(0.10, 0.20, 0.15), EVALUATE[:-1])["disaster"]  # 9 agent requests
