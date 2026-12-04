"""Checks for the pre-registered analyses (scripts/kl100_confirm.py, scripts/math600_confirm.py) on made-up data,
written before the real data existed."""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kc = load("kl100_confirm")
mc = load("math600_confirm")


LEVELS = {"all-3bit": 0.20, "4/2 hot=64 mask=all-sets": 0.18, "4/2 hot=32 mask=set:{s}": 0.17, "4/2/0 hot=85 warm=0 mask=set:{s}+se": 0.16,
          "4/2 hot=64 mask=set:{s}": 0.15, "4/2/0 hot=72 warm=24 mask=set:{s}+se": 0.11, "4/2/0 hot=88 warm=21 mask=set:{s}+se": 0.10}


def kl_runs(spread: float, n_new: int = 30):
    """Made-up KL results on n_new new and 2 old requests per set: each variant at its LEVEL (times spread, around
    0.1), so every predicted first drifts less than its second when spread > 0 and all are equal when spread = 0."""
    rng = np.random.default_rng(0)
    new_ids = {f"{s}/new{i}" for s in kc.SETS for i in range(n_new)}
    old_ids = {f"{s}/old{i}" for s in kc.SETS for i in range(2)}
    new = {}
    for template, level in LEVELS.items():
        for s in kc.SETS:
            v = template.format(s=s)
            new[v] = {"variant": v, "requests": {i: {"kl": float(0.1 + spread * (level - 0.1) + 0.001 * rng.standard_normal())}
                                                  for i in new_ids | old_ids if i.startswith(s + "/") or "{s}" not in template}}
    old = {kc.old_name(v): {"variant": kc.old_name(v), "requests": {i: dict(item["requests"][i]) for i in old_ids if i in item["requests"]}}
           for v, item in new.items()}
    return new, old, new_ids, old_ids


def test_twenty_five_tests_and_the_predicted_ones_confirmed():
    new, old, new_ids, old_ids = kl_runs(1.0)
    out = kc.analyse(new, old, new_ids, old_ids)
    assert out["m"] == 25 and not out["disaster"] and out["old_requests_largest_difference"] == 0.0
    verdicts = {(t["hypothesis"], t["set"]): t["verdict"] for t in out["tests"]}
    assert verdicts[("H1", "chat")] == "confirmed"
    assert verdicts[("H2", "humaneval")] == "no prediction"  # no prediction on code: reported, confirms nothing
    assert out["hypotheses"]["H5"]["confirmed_on"] == ["chat", "agent"]
    assert all(t["requests"] == 30 for t in out["tests"])  # only the new requests are tested


def test_no_difference_is_not_confirmed():
    out = kc.analyse(*kl_runs(0.0))
    assert all(t["verdict"] in ("not confirmed", "no prediction") for t in out["tests"])


def test_the_old_requests_must_reproduce_and_every_variant_must_be_there():
    new, old, new_ids, old_ids = kl_runs(1.0)
    rid = sorted(old_ids)[0]
    old["all-3bit"]["requests"][rid]["kl"] += 1e-4
    assert kc.analyse(new, old, new_ids, old_ids)["disaster"]
    new, old, new_ids, old_ids = kl_runs(1.0)
    del new["4/2 hot=64 mask=all-sets"]
    out = kc.analyse(new, old, new_ids, old_ids)
    assert out["disaster"] and out["missing"]


def math_runs(four_bit: int, three_bit: int, mixed: int):
    """Made-up MATH runs on 400 problems: the first k problems solved by each variant."""
    ids = [f"math/p{i}" for i in range(400)]
    count = {"4-bit": four_bit, "all-3bit": three_bit, "math mask 64 hot": mixed, "gsm8k mask 64 hot": three_bit,
             "72:24": mixed, "88:21": mixed}
    return {n: {i: k < count[n] for k, i in enumerate(ids)} for n in mc.FILES}


def test_math_tests_and_non_inferiority():
    out = mc.analyse(math_runs(240, 200, 238), 0.605)
    assert not out["disaster"] and out["solved"]["4-bit"] == 240
    h1 = next(t for t in out["tests"] if t["hypothesis"] == "H1")
    assert (h1["b"], h1["c"], h1["verdict"]) == (0, 40, "confirmed")  # 3 bits lose 40 problems, gain none
    h4 = next(t for t in out["tests"] if t["hypothesis"] == "H4")
    assert h4["verdict"] == "confirmed"
    h2 = next(t for t in out["non_inferiority"] if t["hypothesis"] == "H2")
    assert h2["difference"] == -2 / 400 and h2["ci95"][0] > -0.05 and h2["verdict"] == "confirmed"
    worse = mc.analyse(math_runs(240, 200, 200), 0.605)
    assert next(t for t in worse["non_inferiority"] if t["hypothesis"] == "H3")["verdict"] == "not confirmed"


def test_math_disaster_on_a_missing_variant_or_a_changed_set():
    runs = math_runs(240, 200, 238)
    runs["88:21"] = None
    assert mc.analyse(runs, 0.605)["disaster"]
    assert mc.analyse(math_runs(240, 200, 238), 0.30)["disaster"]  # 60% here against 30% on 0-199
