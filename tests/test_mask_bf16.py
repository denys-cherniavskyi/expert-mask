"""scripts/mask_bf16_confirm.py (prereg/mask_bf16.md) on made-up data, written before the second rental."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mask_bf16_confirm", ROOT / "scripts" / "mask_bf16_confirm.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

IDS = [f"{s}/n{i}" for s in mc.SETS for i in range(75)]


def made_up(own64=0.03, uniform=0.06, oq3=0.03, own20=0.08, oq25=0.08):
    rng = np.random.default_rng(0)

    def rows(level, ids):
        return {i: {"kl": float(level * (1 + 0.1 * rng.standard_normal()))} for i in ids}

    kl = {"4-bit": {"requests": rows(0.01, IDS)}, "oQ3e": {"requests": rows(oq3, IDS)}, "oQ2.5e": {"requests": rows(oq25, IDS)}}
    bf, masks = {mc.UNI: {"requests": rows(uniform, IDS), "total_bytes": 14_333_000_000}}, {}
    for s in mc.SETS:
        own = [i for i in IDS if i.startswith(s + "/")]
        bf[mc.OWN64.format(s=s)] = {"requests": rows(own64, own), "total_bytes": 14_333_100_000}
        bf[mc.OWN20.format(s=s)] = {"requests": rows(own20, own), "total_bytes": 11_850_000_000}
        masks[mc.OWN64.format(s=s)] = [[s, 64]]
        masks[mc.OWN20.format(s=s)] = [[s, 20]]
    paper = {name.removeprefix("bf16 "): mask for name, mask in masks.items() if " hot=64 " in name}
    sizes = [{"variant": "oQ3e", "bytes": 14_332_981_248}, {"variant": "oQ2.5e", "bytes": 11_866_730_496}]
    kl_meta = {"reference": dict(mc.REFERENCE), "evaluate": list(IDS)}
    bf_meta = {"evaluate": list(IDS), "masks": masks}
    first = {"oQ3e": copy.deepcopy(kl["oQ3e"]), "oQ2.5e": copy.deepcopy(kl["oQ2.5e"])}
    return kl, kl_meta, sizes, bf, bf_meta, paper, first


def test_fifteen_tests():
    out = mc.analyse(*made_up())
    assert out["m"] == 15 and not out["disaster"], out["problems"] + out["missing"]
    v = {(t["hypothesis"], t["set"]): t["verdict"] for t in out["tests"]}
    assert all(v[("M1", s)] == "confirmed" for s in ("mbpp", "gsm8k", "agent"))
    assert v[("M1", "chat")] == v[("M1", "humaneval")] == "first lower"
    assert all(v[("M2", s)] == "no difference shown" for s in mc.SETS)
    out = mc.analyse(*made_up(own20=0.05, oq25=0.08))
    assert {t["verdict"] for t in out["tests"] if t["hypothesis"] == "M3"} == {"first lower"}
    assert abs(out["rebuilt_oq"]["oQ3e"]["ratio"] - 1) < 1e-12


def test_disasters():
    data = list(made_up())
    data[1]["reference"] = {"model": "x", "revision": "y"}
    assert mc.analyse(*data)["disaster"]
    data = list(made_up())
    data[3][mc.OWN64.format(s="chat")]["total_bytes"] = 14_500_000_000
    assert mc.analyse(*data)["disaster"]
    data = list(made_up())
    data[3][mc.OWN20.format(s="mbpp")]["total_bytes"] = 11_900_000_000  # 0.3% off: allowed at 20 hot
    assert not mc.analyse(*data)["disaster"]
    data = list(made_up())
    data[5]["4/2 hot=64 mask=set:gsm8k"] = [["other"]]
    assert mc.analyse(*data)["disaster"]
    data = list(made_up())
    for row in data[6]["oQ3e"]["requests"].values():
        row["kl"] *= 1.2
    assert mc.analyse(*data)["disaster"]
    data = list(made_up())
    del data[3][mc.UNI]
    assert mc.analyse(*data)["disaster"]
    data = list(made_up())
    data[4]["evaluate"] = data[4]["evaluate"][:-1]
    assert mc.analyse(*data)["disaster"]
