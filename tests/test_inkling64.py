"""scripts/inkling64_confirm.py (prereg/inkling64.md) on made-up data, written before any 64-hot KL on Inkling."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("inkling64_confirm", ROOT / "scripts" / "inkling64_confirm.py")
ic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ic)

EVAL = [f"{s}/r{i}" for s in ic.SETS for i in range(25)]
EARLIER_EVAL = [f"{s}/r{i}" for s in ic.SETS for i in range(10)]


def made_up(own=0.02, uniform=0.03):
    rng = np.random.default_rng(0)

    def rows(level, ids):
        return {i: {"kl": float(level * (1 + 0.1 * rng.standard_normal()))} for i in ids}

    kl = {"all-3bit": {"variant": "all-3bit", "bits_per_weight": 3.5, "requests": rows(uniform, EVAL)}}
    for s in ic.SETS:
        kl[ic.OWN.format(s=s)] = {"bits_per_weight": 3.5000017, "requests": rows(own, [i for i in EVAL if i.startswith(s + "/")])}
    earlier = {"all-3bit": {"requests": {i: dict(kl["all-3bit"]["requests"][i]) for i in EARLIER_EVAL}}}
    for s in ic.SETS:
        earlier[ic.OWN32.format(s=s)] = {"requests": rows(own * 2, [i for i in EARLIER_EVAL if i.startswith(s + "/")])}
    return kl, list(EVAL), earlier, list(EARLIER_EVAL)


def test_five_tests_and_their_verdicts():
    out = ic.analyse(*made_up())
    assert out["m"] == 5 and not out["disaster"], out["problems"] + out["missing"]
    assert out["confirmed_on"] == list(ic.SETS)
    assert [t["hypothesis"] for t in out["tests"]] == ["J1", "J2", "J3", "J4", "J5"]
    out = ic.analyse(*made_up(own=0.03, uniform=0.02))
    assert {t["verdict"] for t in out["tests"]} == {"reversed"}
    out = ic.analyse(*made_up(own=0.03, uniform=0.03))
    assert "confirmed" not in {t["verdict"] for t in out["tests"]}


def test_disasters():
    data = list(made_up())
    del data[0]["4/2 hot=64 mask=set:mbpp"]["requests"]["mbpp/r3"]
    out = ic.analyse(*data)
    assert out["disaster"] and out["m"] == 4
    data = list(made_up())
    data[0]["4/2 hot=64 mask=set:chat"]["bits_per_weight"] = 3.0
    assert ic.analyse(*data)["disaster"]
    data = list(made_up())
    data[2]["all-3bit"]["requests"]["gsm8k/r0"]["kl"] *= 1.01
    assert ic.analyse(*data)["disaster"]
    data = list(made_up())
    for row in data[2]["4/2 hot=32 mask=set:agent"]["requests"].values():
        row["kl"] = 0.001  # 32 hot below 64 hot: the masks were not applied
    assert ic.analyse(*data)["disaster"]
    data = list(made_up())
    data[1] = data[1][:-1]
    assert ic.analyse(*data)["disaster"]


def test_the_earlier_runs_order_must_match():
    kl, ev, earlier, earlier_ev = made_up()
    earlier_ev = copy.copy(earlier_ev)
    earlier_ev[0], earlier_ev[1] = earlier_ev[1], earlier_ev[0]
    assert ic.analyse(kl, ev, earlier, earlier_ev)["disaster"]
