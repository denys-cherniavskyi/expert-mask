"""scripts/qwen_bf16_confirm.py (prereg/qwen_bf16.md) on made-up data, written before any KL of Qwen to its bf16 weights."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qwen_bf16_confirm", ROOT / "scripts" / "qwen_bf16_confirm.py")
qb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qb)

NEW = {f"{s}/n{i}" for s in qb.SETS for i in range(75)}


def made_up(ours=0.05, from_bf16=0.10):
    rng = np.random.default_rng(0)
    levels = {"4-bit": 0.03, "all-3bit": 0.20, qb.FROM_BF16: from_bf16, "4/2 hot=64 mask=all-sets": 0.08}
    for s in qb.SETS:
        levels.update({f"4/2 hot=64 mask=set:{s}": ours, f"4/2 hot=32 mask=set:{s}": ours * 2,
                       f"4/2/0 hot=88 warm=21 mask=set:{s}+se": ours * 0.8, f"4/2/0 hot=72 warm=24 mask=set:{s}+se": ours * 1.5,
                       f"4/2/0 hot=85 warm=0 mask=set:{s}+se": ours * 3})
    new = {v: {"variant": v, "requests": {i: {"kl": float(level * (1 + 0.05 * rng.standard_normal()))} for i in NEW}}
           for v, level in levels.items()}
    masks = {v: [[1]] for v in levels if v.startswith("4/2 ")}
    tiers = {v: {"hot": [[1]]} for v in levels if v.startswith("4/2/0")}
    metas = [{"reference": dict(qb.REFERENCE), "masks": masks}, {"tiers": tiers}]
    earlier = copy.deepcopy({**masks, **tiers})
    sizes = [{"variant": qb.FROM_BF16, "ratio": 1.0000, "matches": True}]
    return new, metas, earlier, sizes, set(NEW)


def test_thirty_five_tests_with_the_registered_predictions():
    out = qb.analyse(*made_up())
    assert out["m"] == 35 and not out["disaster"], out["problems"]
    assert out["hypotheses"]["H1"]["confirmed_on"] == list(qb.SETS)
    assert out["hypotheses"]["U2"]["confirmed_on"] == list(qb.SETS)
    u1 = [t for t in out["tests"] if t["hypothesis"] == "U1"]
    assert all(t["predicted"] == "none" and t["verdict"] == "first lower" for t in u1)
    out = qb.analyse(*made_up(ours=0.15, from_bf16=0.30))
    assert out["hypotheses"]["H1"]["confirmed_on"] == list(qb.SETS)  # 0.15 against uniform 0.20
    out = qb.analyse(*made_up(ours=0.15, from_bf16=0.10))
    assert {t["verdict"] for t in out["tests"] if t["hypothesis"] == "U1"} == {"second lower"}
    out = qb.analyse(*made_up(ours=0.15, from_bf16=0.30))
    assert {t["verdict"] for t in out["tests"] if t["hypothesis"] == "U2"} == {"reversed"}


def test_disaster_on_reference_masks_source_or_size():
    data = list(made_up())
    data[1][0]["reference"] = {"model": "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit", "revision": "x"}
    assert qb.analyse(*data)["disaster"]
    data = list(made_up())
    for row in data[0]["4-bit"]["requests"].values():
        row["kl"] = 0.0
    assert qb.analyse(*data)["disaster"]
    data = list(made_up())
    data[1][1]["tiers"]["4/2/0 hot=88 warm=21 mask=set:chat+se"] = {"hot": [[0]]}
    assert qb.analyse(*data)["disaster"]
    data = list(made_up())
    data[3][0]["ratio"] = 1.004
    assert qb.analyse(*data)["disaster"]
    assert qb.analyse(*made_up(), same_reference=False)["disaster"]
    data = list(made_up())
    del data[0][qb.FROM_BF16]
    out = qb.analyse(*data)
    assert out["disaster"] and out["m"] == 25


def test_tiers_tests_come_from_the_macs_runs():
    new, metas, earlier, sizes, ids = made_up()
    mac = copy.deepcopy(new)
    for v in mac:
        if v.startswith("4/2/0 hot=88"):
            for row in mac[v]["requests"].values():
                row["kl"] *= 3  # on the Mac the 88:21 point drifts more than squeeze at 64 hot
    out = qb.analyse(new, metas, earlier, sizes, ids, True, mac)
    h3 = [t for t in out["tests"] if t["hypothesis"] == "H3"]
    assert all(t["machine"] == "mac" for t in h3) and {t["verdict"] for t in h3 if t["predicted"] != "none"} == {"reversed"}
    assert all(t["machine"] == "rented" for t in out["tests"] if t["hypothesis"] in ("H1", "U1"))
