"""scripts/oq_olmoe_confirm.py (prereg/oq_olmoe.md) on made-up data, written before any oQ checkpoint of OLMoE existed;
changed with the amendment of 1.12.2026 (oQ3e against 40 hot), before any KL or accuracy existed."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("oq_olmoe_confirm", ROOT / "scripts" / "oq_olmoe_confirm.py")
oc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc)

EVALUATE = [f"{s}/r{i}" for s in oc.SETS for i in range(25)] + sorted(oc.IN_CALIBRATION)  # chat: 25 plus the one left out
SIZES = [{"name": "oq3e-t3.569", "ratio": 1.002, "matches": True}, {"name": "oq25e-t3.103", "ratio": 1.004, "matches": True}]


def made_up(oq_level: float, oq_solved: int):
    """KL of every variant around its level (oQ at oq_level), and GSM8K runs where the first k problems are solved."""
    rng = np.random.default_rng(0)
    levels = {"4-bit": 0.0, "all-2bit": 0.40, "all-3bit": 0.20, "4/2 hot=16 mask=set:{s}": 0.15, "4/2 hot=32 mask=set:{s}": 0.10,
              "4/2 hot=40 mask=set:{s}": 0.08}
    kl = {}
    for template, level in levels.items():
        for s in oc.SETS:
            v = template.format(s=s)
            ids = [i for i in EVALUATE if i.startswith(s + "/") or "{s}" not in template]
            kl.setdefault(v, {"variant": v, "requests": {}})["requests"].update(
                {i: {"kl": float(level * (1 + 0.05 * rng.standard_normal()))} for i in ids})
    for v in oc.OQ:
        kl[v] = {"variant": v, "requests": {i: {"kl": float(oq_level * (1 + 0.05 * rng.standard_normal()))} for i in EVALUATE}}
    old_kl = copy.deepcopy({v: item for v, item in kl.items() if v not in oc.OQ and "hot=40" not in v})  # 40 hot is new
    for item in old_kl.values():
        for row in item["requests"].values():
            row["kl"] *= 1.005  # the exact KL of the earlier run is a little above the top-128 KL
    problems = [f"gsm8k/{i}" for i in range(50, 350)]
    solved = {"4-bit": 186, "all-3bit": 169, "4/2 hot=40 mask=set:gsm8k": 188, "4/2 hot=32 mask=set:gsm8k": 187,
              "4/2 hot=16 mask=set:gsm8k": 171, "oQ3e": oq_solved, "oQ2.5e": oq_solved}
    acc = {v: {p: k < n for k, p in enumerate(problems)} for v, n in solved.items()}
    old_counts = {v: solved[v] for v in oc.OURS_ACC if v not in oc.NEW_ACC}
    return kl, acc, copy.deepcopy(SIZES), EVALUATE, old_kl, old_counts


def test_seventeen_tests_and_a_clear_winner_is_named():
    out = oc.analyse(*made_up(0.05, 230))
    assert out["m"] == 17 and not out["disaster"], out["problems"]
    verdicts = {(t["test"], t["set"]): t["verdict"] for t in out["tests"]}
    assert all(verdicts[("Q1", s)] == "oQ better" for s in oc.SETS)
    assert all(verdicts[("H3", s)] == "confirmed" for s in oc.SETS)
    assert verdicts[("Q4", "gsm8k accuracy")] == "oQ better"  # 230 against 188, none the other way
    assert {t["second"] for t in out["tests"] if t["test"] in ("Q1", "Q4")} == {f"4/2 hot=40 mask=set:{s}" for s in oc.SETS}
    # the chat request in oQe's calibration texts is scored but not tested
    assert all(t["requests"] == 25 for t in out["tests"] if "requests" in t)


def test_equal_is_no_difference_and_a_weak_competitor_is_reported():
    out = oc.analyse(*made_up(0.12, 188))
    verdicts = {(t["test"], t["set"]): t["verdict"] for t in out["tests"]}
    assert verdicts[("Q4", "gsm8k accuracy")] == "no difference shown"  # the same problems solved
    worse = oc.analyse(*made_up(0.30, 150))
    verdicts = {(t["test"], t["set"]): t["verdict"] for t in worse["tests"]}
    assert all(verdicts[("Q1", s)] == "ours better" for s in oc.SETS)
    assert all(verdicts[("H3", s)] == "reversed" for s in oc.SETS)  # oQ3e drifts more than uniform 3 bits


def test_disaster_on_size_drift_counts_or_a_missing_variant():
    data = made_up(0.05, 230)
    data[2][0].update(ratio=1.03, matches=False)
    assert oc.analyse(*data)["disaster"]
    kl, acc, sizes, evaluate, old_kl, old_counts = made_up(0.05, 230)
    for row in old_kl["all-3bit"]["requests"].values():
        row["kl"] *= 1.2  # our variant no longer reproduces the earlier run
    out = oc.analyse(kl, acc, sizes, evaluate, old_kl, old_counts)
    assert out["disaster"] and any("all-3bit" in p for p in out["problems"])
    kl, acc, sizes, evaluate, old_kl, old_counts = made_up(0.05, 230)
    old_counts["4-bit"] = 180  # 186 now: more than 3 problems apart
    assert oc.analyse(kl, acc, sizes, evaluate, old_kl, old_counts)["disaster"]
    kl, acc, sizes, evaluate, old_kl, old_counts = made_up(0.05, 230)
    del kl["oQ2.5e"]
    out = oc.analyse(kl, acc, sizes, evaluate, old_kl, old_counts)
    assert out["disaster"] and out["m"] == 12


def test_accuracy_files_are_named_as_the_eval_script_names_them():
    assert oc.file_name("4/2 hot=32 mask=set:gsm8k") == "4-2_hot32_maskset-gsm8k.jsonl"
    assert oc.file_name("oQ2.5e") == "oQ2.5e.jsonl"
    earlier = ROOT / "runs/2026-11-26_e3_gsm8k"
    if earlier.exists():  # the private repository; the public copy has no runs/
        assert (earlier / oc.file_name("4/2 hot=32 mask=set:gsm8k")).exists()


def test_40_hot_has_no_earlier_count_but_must_be_run():
    kl, acc, sizes, evaluate, old_kl, old_counts = made_up(0.05, 230)
    assert "4/2 hot=40 mask=set:gsm8k" not in old_counts
    out = oc.analyse(kl, acc, sizes, evaluate, old_kl, old_counts)
    assert not out["disaster"], out["problems"]
    assert out["our_gsm8k"]["4/2 hot=40 mask=set:gsm8k"] == {"solved": 188, "earlier": None}
    del acc["4/2 hot=40 mask=set:gsm8k"]
    out = oc.analyse(kl, {**acc, "4/2 hot=40 mask=set:gsm8k": None}, sizes, evaluate, old_kl, old_counts)
    assert out["disaster"] and any("hot=40" in p for p in out["problems"])
