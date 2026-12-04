"""scripts/oq_calibrate.py (row cutting) and scripts/oq_calib_confirm.py (prereg/oq_calib.md) on made-up data, written
before any oQ checkpoint calibrated on a workload existed."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cal = load("oq_calibrate")
cc = load("oq_calib_confirm")


def test_rows_cut_full_rows_and_subset_like_omlx():
    ids = list(range(1300))
    out = cal.rows(ids, 128, 512)
    assert out.shape == (2, 512) and out[1, 0] == 512  # the partial last row is dropped
    out = cal.rows(ids, 3, 256, permutation=lambda n: list(reversed(range(n))))
    assert out.shape == (3, 256) and out[0, 0] == 4 * 256  # more rows than asked: the permutation picks them
    try:
        cal.rows(ids[:100], 1, 256)
        raise AssertionError("too few tokens must fail")
    except ValueError:
        pass


def test_workload_ids_follow_the_pick_list(tmp_path):
    (tmp_path / "traces").mkdir()
    for i, n in (("gsm8k/a", 3), ("chat/b", 2), ("gsm8k/c", 4)):
        np.savez(tmp_path / "traces" / (i.replace("/", "__") + ".npz"), tokens=np.arange(n) + 10 * len(i))
    assert cal.workload_ids(tmp_path, ["gsm8k/c", "chat/b", "gsm8k/a"], "gsm8k") == [70, 71, 72, 73, 70, 71, 72]


EVALUATE = [f"{s}/r{i}" for s in cc.SETS for i in range(25)] + sorted(cc.IN_CALIBRATION)
OURS = {f"4/2 hot={h} mask=set:{s}": 0.10 + 0.01 * (40 - h) / 8 for h in (16, 32, 40) for s in cc.SETS}
OURS.update({f"4/2 hot={h} mask=all-sets": 0.20 for h in (16, 32, 40)})


def made_up(oq=0.08, oq_cal=0.05):
    rng = np.random.default_rng(0)
    levels = {"4-bit": 0.03, **OURS, "oQ3e": oq, "oQ2.5e": oq + 0.05, "oQ2.5e-u3": oq}
    levels.update({f"{lv} cal:{s}": oq_cal + (0.05 if lv == "oQ2.5e" else 0) for lv in ("oQ3e", "oQ2.5e") for s in cc.SETS})
    kl = {}
    for v, level in levels.items():
        own = v.split("set:")[-1] if "set:" in v else (v.split("cal:")[-1] if "cal:" in v else None)
        ids = [i for i in EVALUATE if own is None or i.startswith(own + "/")]
        kl[v] = {"variant": v, "requests": {i: {"kl": float(level * (1 + 0.05 * rng.standard_normal()))} for i in ids}}
    masks = {v: [[1, 2]] for v in OURS}
    meta = {"reference": dict(cc.REFERENCE), "evaluate": EVALUATE, "masks": masks}
    sizes = [{"variant": v, "name": v, "ratio": 1.001, "matches": True}
             for v in levels if v.startswith("oQ") and v not in cc.GENERIC]
    calibration = {v: {"variant": v, "calls": [{"workload": v.split("cal:")[1], "rows_served": 9, "seq_length": n} for n in (512, 256)]}
                   for v in levels if "cal:" in v}
    earlier = {v: copy.deepcopy(kl[v]) for v in ["4-bit", "oQ3e", "oQ2.5e"] + [v for v in OURS if "set:" in v]}
    earlier_meta = {"masks": {v: m for v, m in masks.items() if "set:" in v}}
    return kl, meta, sizes, calibration, earlier, earlier_meta


def test_thirty_five_tests_and_the_registered_verdicts():
    out = cc.analyse(*made_up())
    assert out["m"] == 35 and not out["disaster"] and not out["not_tested"], out["problems"]
    verdicts = {(t["test"], t["set"]): t["verdict"] for t in out["tests"]}
    assert all(verdicts[("C1", s)] == "confirmed" for s in cc.SETS)
    assert all(verdicts[("C3", s)] == "oQ better" for s in cc.SETS)
    assert all(t["requests"] == 25 for t in out["tests"])
    out = cc.analyse(*made_up(oq=0.05, oq_cal=0.30))
    verdicts = {(t["test"], t["set"]): t["verdict"] for t in out["tests"]}
    assert all(verdicts[("C1", s)] == "reversed" for s in cc.SETS)
    assert all(verdicts[("C5", s)] == "ours better" for s in cc.SETS)


def test_a_checkpoint_off_memory_is_not_tested_and_holm_runs_over_the_rest():
    data = made_up()
    data[2].append({"variant": "oQ2.5e-u3", "name": "retry", "ratio": 1.03, "matches": False})
    out = cc.analyse(*data)
    assert not out["disaster"] and out["m"] == 30 and len(out["not_tested"]) == 5
    assert out["missed_memory"] and "oQ2.5e-u3" in out["missed_memory"][0]


def test_disaster_on_reference_changed_values_or_draws_from_elsewhere():
    data = made_up()
    data[1]["reference"] = {"model": "mlx-community/OLMoE-1B-7B-0125-Instruct-4bit", "revision": "x"}
    assert cc.analyse(*data)["disaster"]
    data = made_up()
    first = next(iter(data[0]["oQ3e"]["requests"]))
    data[0]["oQ3e"]["requests"][first]["kl"] *= 1.01  # not the KL of the bf16 run
    assert cc.analyse(*data)["disaster"]
    data = made_up()
    data[3]["oQ3e cal:mbpp"]["calls"][0]["workload"] = "chat"
    out = cc.analyse(*data)
    assert out["disaster"] and any("oQ3e cal:mbpp" in p for p in out["problems"])
    data = made_up()
    data[3]["oQ2.5e cal:agent"]["calls"] = data[3]["oQ2.5e cal:agent"]["calls"][:1]  # no sensitivity draw
    assert cc.analyse(*data)["disaster"]
    data = made_up()
    data[5]["masks"]["4/2 hot=40 mask=set:gsm8k"] = [[0, 1]]
    assert cc.analyse(*data)["disaster"]
    data = made_up()
    del data[0]["oQ2.5e cal:chat"]
    out = cc.analyse(*data)
    assert out["disaster"] and out["m"] == 33
