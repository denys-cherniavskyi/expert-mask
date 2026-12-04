"""scripts/mask_bootstrap.py and scripts/mask_bootstrap_confirm.py (prereg/mask_bootstrap.md) on made-up data,
written before any resampled mask was made."""

import copy
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mb = module("mask_bootstrap")
mc = module("mask_bootstrap_confirm")


def test_bootstrap_masks_and_their_statistics():
    rng = np.random.default_rng(1)
    layers = 3
    # every request favours experts 0..63 a little; resamples keep most of them
    base = np.ones((layers, 128))
    base[:, :64] += 2
    pick = {"chat": np.stack([(base + rng.random((layers, 128))) / (base.sum() / layers + 64) for _ in range(25)])}
    new = {"chat": (base * 10).astype(int)}
    stats, masks, full = mb.bootstrap(pick, new, resamples=50, seed=0, kl_masks=4)
    assert full["chat"][64] == [list(range(64))] * layers
    assert sorted(masks) == ["boot1:chat", "boot2:chat", "boot3:chat", "boot4:chat"]
    assert all(len(row) == 64 for m in masks.values() for row in m)
    s = stats["chat"]["64"]
    assert 0.9 < s["overlap"]["mean"] <= 1.0 and s["overlap"]["min"] <= s["overlap"]["mean"]
    assert abs(s["paper_mask_held"] - 0.75) < 1e-9  # 64 experts at 30 against 64 at 10
    assert len(s["kl_masks_overlap"]) == 4 and stats["chat"]["32"]["kl_masks_overlap"] is None
    again, _, _ = mb.bootstrap(pick, new, resamples=50, seed=0, kl_masks=4)
    assert again == stats  # seeded


def test_overlap_and_held():
    assert mb.overlap([[1, 2], [3, 4]], [[1, 2], [3, 5]]) == 0.75
    act = np.array([[1, 3], [0, 4]])
    assert mb.held([[1], [1]], act) == 7 / 8


IDS = {s: [f"{s}/n{i}" for i in range(75)] for s in mc.SETS}


def made_up(boot_level=0.03, uniform=0.06):
    rng = np.random.default_rng(0)

    def rows(level, ids):
        return {i: {"kl": float(level * (1 + 0.1 * rng.standard_normal()))} for i in ids}

    evaluate = [i for s in mc.SETS for i in IDS[s]]
    kl, masks = {}, {}
    for s in mc.SETS:
        for b in range(1, 5):
            name = mc.BOOT.format(b=b, s=s)
            kl[name] = {"requests": rows(boot_level * (1 + 0.05 * b), IDS[s])}
            masks[name] = [[0] * 64] * 48
    kl100 = {"all-3bit": {"requests": rows(uniform, evaluate)}}
    for s in mc.SETS:
        kl100[mc.PAPER.format(s=s)] = {"requests": rows(boot_level * 0.9, IDS[s])}
    kl[mc.CHECK] = {"requests": {i: dict(kl100[mc.CHECK]["requests"][i]) for i in IDS["gsm8k"]}}
    meta = {"evaluate": evaluate, "masks": masks}
    boot = {"paper_masks_equal_kl100": True, "resamples": 1000,
            "sets": {s: {"64": {"kl_masks_overlap": [0.9, 0.92, 0.91, 0.93]}} for s in mc.SETS}}
    return kl, meta, kl100, boot


def test_five_tests_on_the_worst_draw():
    out = mc.analyse(*made_up())
    assert out["m"] == 5 and not out["disaster"], out["problems"] + out["missing"]
    assert out["confirmed_on"] == list(mc.SETS)
    assert all(t["worst"].startswith("4/2 hot=64 mask=boot4:") for t in out["tests"])
    assert all(1.1 < v["largest_over_smallest"] < 1.3 for v in out["spread"].values())
    out = mc.analyse(*made_up(boot_level=0.06, uniform=0.03))
    assert {t["verdict"] for t in out["tests"]} == {"reversed"}


def test_disasters():
    data = list(made_up())
    data[3]["paper_masks_equal_kl100"] = False
    assert mc.analyse(*data)["disaster"]
    data = list(made_up())
    data[0][mc.CHECK]["requests"]["gsm8k/n5"]["kl"] *= 1.001
    assert mc.analyse(*data)["disaster"]
    data = list(made_up())
    del data[0]["4/2 hot=64 mask=boot2:agent"]
    out = mc.analyse(*data)
    assert out["disaster"] and out["m"] == 4
    data = list(made_up())
    data[1] = copy.deepcopy(data[1])
    data[1]["masks"]["4/2 hot=64 mask=boot1:chat"] = [[0] * 63] * 48
    assert mc.analyse(*data)["disaster"]
    data = list(made_up())
    data[1]["evaluate"] = data[1]["evaluate"][1:]
    assert mc.analyse(*data)["disaster"]
