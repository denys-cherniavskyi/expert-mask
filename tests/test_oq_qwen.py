"""scripts/oq_qwen_confirm.py (prereg/oq_qwen.md, v0.9) on made-up data, written before any oQ checkpoint of Qwen."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("oq_qwen_confirm", ROOT / "scripts" / "oq_qwen_confirm.py")
oq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oq)

NEW = {f"{s}/n{i}" for s in oq.SETS for i in range(75)}
MATH = [f"math/{i}" for i in range(200, 600)]


def made_up(oq3=0.05, ours=0.10, solved_oq=300, solved_ours=250):
    rng = np.random.default_rng(0)
    levels = {"oQ3e": oq3, "oQ2.5e": oq3 * 2, oq.qb.FROM_BF16: 0.2}
    for s in oq.SETS:
        levels.update({f"4/2 hot=70 mask=set:{s}": ours, f"4/2 hot=44 mask=set:{s}": ours * 2, f"4/2 hot=64 mask=set:{s}": ours})
    kl = {v: {"variant": v, "requests": {i: {"kl": float(level * (1 + 0.05 * rng.standard_normal()))} for i in NEW}}
          for v, level in levels.items()}
    masks = {v: [[1]] for v in levels if v.startswith("4/2")}
    meta = {"reference": dict(oq.qb.REFERENCE), "masks": masks}
    sizes = [{"variant": "oQ3e", "hot": 70, "ratio": 1.0002, "matches": True},
             {"variant": "oQ2.5e", "hot": 44, "ratio": 0.998, "matches": True}]
    acc = {"oQ3e": {p: i < solved_oq for i, p in enumerate(MATH)}, "4/2 hot=70 mask=set:math": {p: i < solved_ours for i, p in enumerate(MATH)},
           "oQ2.5e": {p: i < 200 for i, p in enumerate(MATH)}, "4/2 hot=44 mask=set:math": {p: i < 200 for i, p in enumerate(MATH)}}
    return kl, meta, copy.deepcopy({k: v for k, v in masks.items() if "hot=64" in k}), sizes, set(NEW), acc


def test_seventeen_tests_paired_at_the_closest_hot_count():
    out = oq.analyse(*made_up())
    assert out["m"] == 17 and not out["disaster"], out["problems"]
    assert out["hot"] == {"oQ3e": 70, "oQ2.5e": 44}
    verdicts = {(t["test"], t["set"]): t["verdict"] for t in out["tests"]}
    assert all(verdicts[("V1", s)] == "oQ better" for s in oq.SETS)
    assert all(verdicts[("V3", s)] == "confirmed" for s in oq.SETS)
    assert verdicts[("A1", "MATH accuracy")] == "oQ better" and verdicts[("A2", "MATH accuracy")] == "no difference shown"
    out = oq.analyse(*made_up(oq3=0.3, solved_oq=250, solved_ours=300))
    verdicts = {(t["test"], t["set"]): t["verdict"] for t in out["tests"]}
    assert verdicts[("V1", "chat")] == "ours better" and verdicts[("V3", "chat")] == "reversed"
    assert verdicts[("A1", "MATH accuracy")] == "ours better"


def test_disaster_on_size_reference_masks_or_problems():
    data = list(made_up())
    data[3][0]["matches"] = False
    out = oq.analyse(*data)
    assert out["disaster"] and out["m"] == 6  # oQ3e's tests are not run
    data = list(made_up())
    data[1]["reference"] = {"model": "x", "revision": "y"}
    assert oq.analyse(*data)["disaster"]
    data = list(made_up())
    data[1]["masks"]["4/2 hot=64 mask=set:chat"] = [[0]]
    assert oq.analyse(*data)["disaster"]
    data = list(made_up())
    del data[5]["oQ2.5e"]["math/200"]
    assert oq.analyse(*data)["disaster"]
