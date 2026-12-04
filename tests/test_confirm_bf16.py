"""scripts/bf16_kl_confirm.py (prereg/olmoe_bf16_kl.md) on made-up data, written before any KL to the bf16 model existed."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bf16_kl_confirm", ROOT / "scripts" / "bf16_kl_confirm.py")
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)

EVALUATE = [f"{s}/r{i}" for s in bc.SETS for i in range(25)] + sorted(bc.IN_CALIBRATION)
MASKS = {f"4/2 hot={h} mask=set:{s}": [[h, s]] for h in (16, 32, 40) for s in bc.SETS}


def made_up(oq_level: float, ours: float = 0.10):
    rng = np.random.default_rng(0)
    levels = {"4-bit": 0.03, "all-2bit": 0.40, "all-3bit": 0.20, "4/2 hot=16 mask=set:{s}": ours + 0.05,
              "4/2 hot=32 mask=set:{s}": ours + 0.02, "4/2 hot=40 mask=set:{s}": ours}
    kl = {}
    for template, level in levels.items():
        for s in bc.SETS:
            v = template.format(s=s)
            ids = [i for i in EVALUATE if i.startswith(s + "/") or "{s}" not in template]
            kl.setdefault(v, {"variant": v, "requests": {}})["requests"].update(
                {i: {"kl": float(level * (1 + 0.05 * rng.standard_normal()))} for i in ids})
    for v in ("oQ3e", "oQ2.5e"):
        kl[v] = {"variant": v, "requests": {i: {"kl": float(oq_level * (1 + 0.05 * rng.standard_normal()))} for i in EVALUATE}}
    meta = {"reference": dict(bc.REFERENCE), "evaluate": EVALUATE, "masks": copy.deepcopy(MASKS)}
    return kl, meta, copy.deepcopy(MASKS)


def test_fifteen_tests_and_a_winner_either_way():
    out = bc.analyse(*made_up(0.05))
    assert out["m"] == 15 and not out["disaster"], out["problems"]
    verdicts = {(t["test"], t["set"]): t["verdict"] for t in out["tests"]}
    assert all(verdicts[("B1", s)] == "oQ better" for s in bc.SETS)
    assert all(verdicts[("B3", s)] == "confirmed" for s in bc.SETS)
    assert all(t["requests"] == 25 for t in out["tests"])  # the chat request in oQe's calibration is not tested
    out = bc.analyse(*made_up(0.30))
    verdicts = {(t["test"], t["set"]): t["verdict"] for t in out["tests"]}
    assert all(verdicts[("B1", s)] == "ours better" for s in bc.SETS)
    assert all(verdicts[("B3", s)] == "reversed" for s in bc.SETS)
    assert out["kl_to_bf16"]["4-bit | chat"] > 0


def test_disaster_on_wrong_reference_other_masks_or_a_missing_variant():
    kl, meta, earlier = made_up(0.05)
    meta["reference"] = {"model": "mlx-community/OLMoE-1B-7B-0125-Instruct-4bit", "revision": "x"}
    assert bc.analyse(kl, meta, earlier)["disaster"]
    kl, meta, earlier = made_up(0.05)
    for row in kl["4-bit"]["requests"].values():
        row["kl"] = 0.0  # the source scored against itself: the reference was not swapped
    assert bc.analyse(kl, meta, earlier)["disaster"]
    kl, meta, earlier = made_up(0.05)
    meta["masks"]["4/2 hot=40 mask=set:gsm8k"] = [[0, 1]]
    out = bc.analyse(kl, meta, earlier)
    assert out["disaster"] and any("hot=40 mask=set:gsm8k" in p for p in out["problems"])
    kl, meta, earlier = made_up(0.05)
    del kl["oQ2.5e"]
    out = bc.analyse(kl, meta, earlier)
    assert out["disaster"] and out["m"] == 10
