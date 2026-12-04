"""scripts/math4096_confirm.py (prereg/math4096.md) on made-up data, written before any answer was continued."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("math4096_confirm", ROOT / "scripts" / "math4096_confirm.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

IDS = [f"math/x/{i}" for i in range(400)]


def made_up(share=None):
    """Old rows at 2048 and new rows at 4096; share: per variant (right at 2048, extra right among the cut at 4096)."""
    share = share or {"4-bit": (0.6, 0.3), "all-3bit": (0.5, 0.2), "88:21": (0.6, 0.3), "72:24": (0.6, 0.3)}
    rng = np.random.default_rng(0)
    base = rng.random(400)
    cut = rng.random(400) < 0.4
    old, new = {}, {}
    for name, (right, gain) in share.items():
        o, n = [], []
        for i, r, c in zip(IDS, base, cut):
            ok = bool(r < right) and not c
            row = {"id": i, "gold": "1", "answer": "1" if ok else None, "correct": ok, "generated": 2048 if c else 900, "hit_max_tokens": bool(c), "text": "t"}
            o.append(row)
            if c:
                won = bool(r < gain)
                n.append({**row, "correct": won, "generated": 3000, "hit_max_tokens": False, "continued": True, "prefix_tokens": 2048, "new_tokens": 952})
            else:
                n.append({**row, "continued": False})
        old[name], new[name] = o, n
    return old, new


def test_the_registered_tests():
    out = mc.analyse(*made_up())
    assert not out["disaster"], out["problems"] + out["missing"]
    assert [t["verdict"] for t in out["tests"]] == ["confirmed", "confirmed"]
    assert [t["verdict"] for t in out["non_inferiority"]] == ["confirmed", "confirmed"]
    v = out["variants"]["4-bit"]
    assert v["solved_4096"] > v["solved_2048"] and v["cut_4096"] == 0 and v["continued_became_right"] > 0
    out = mc.analyse(*made_up({"4-bit": (0.6, 0.3), "all-3bit": (0.6, 0.3), "88:21": (0.6, 0.3), "72:24": (0.45, 0.1)}))
    assert [t["verdict"] for t in out["tests"]] == ["not confirmed", "not confirmed"]
    assert [t["verdict"] for t in out["non_inferiority"]] == ["confirmed", "not confirmed"]


def test_disasters():
    old, new = made_up()
    new["all-3bit"] = new["all-3bit"][:-1]
    assert mc.analyse(old, new)["disaster"]
    old, new = made_up()
    new = copy.deepcopy(new)
    first_plain = next(i for i, r in enumerate(new["4-bit"]) if not r["continued"])
    new["4-bit"][first_plain]["correct"] = not new["4-bit"][first_plain]["correct"]
    assert mc.analyse(old, new)["disaster"]
    old, new = made_up()
    new = copy.deepcopy(new)
    first_cut = next(i for i, r in enumerate(new["88:21"]) if r["continued"])
    new["88:21"][first_cut]["continued"] = False
    assert mc.analyse(old, new)["disaster"]
    old, new = made_up()
    new = copy.deepcopy(new)
    cut = [r for r in new["72:24"] if r["continued"]]
    for r in cut[: len(cut) // 50 + 1]:
        r["prefix_tokens"] = 2047
    assert mc.analyse(old, new)["disaster"]
    old, new = made_up()
    new = copy.deepcopy(new)
    one = next(r for r in new["72:24"] if r["continued"])
    one["prefix_tokens"] = 2049  # one in about 160: within the 1% allowed
    assert not mc.analyse(old, new)["disaster"]
    old, new = made_up()
    new["4-bit"] = list(reversed(new["4-bit"]))
    assert mc.analyse(old, new)["disaster"]
