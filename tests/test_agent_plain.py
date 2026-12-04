"""scripts/build_agent_plain.py and scripts/agent_plain_confirm.py (prereg/agent_plain.md) on made-up data, written before
the plain prompts were recorded."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load("build_agent_plain")
ap = load("agent_plain_confirm")


def wrapped(i, issue, suffix="\n</pr_description>\n<instructions>do it</instructions>"):
    return {"id": f"agent/django__django-{i}", "messages": [{"role": "system", "content": "S"},
            {"role": "user", "content": f"<pr_description>\nConsider the following PR description:\n{issue}{suffix}"}]}


def test_unwrap_takes_the_issue_and_checks_the_wrapper():
    assert build.unwrap([wrapped(1, "a\nb"), wrapped(2, "c")]) == [("agent/django__django-1", "a\nb"), ("agent/django__django-2", "c")]
    assert build.repo("agent/scikit-learn__scikit-learn-10297") == "scikit-learn/scikit-learn"
    with pytest.raises(SystemExit):
        build.unwrap([wrapped(1, "a"), wrapped(2, "c", suffix="\n</pr_description>\nother")])


OLD = [f"agent/old{i}" for i in range(25)]
NEW = [f"agent/new{i}" for i in range(75)]
LEVELS = {ap.OWN: 0.01, "all-3bit": 0.08, "4/2 hot=64 mask=all-sets": 0.03, "4/2 hot=64 mask=set:humaneval": 0.04,
          "4/2 hot=64 mask=set:chat": 0.05}


def made_up(own_plain=0.01):
    rng = np.random.default_rng(0)

    def rows(level, ids):
        return {i: {"kl": float(level * (1 + 0.05 * rng.standard_normal()))} for i in ids}

    kl100 = {v: {"variant": v, "requests": rows(LEVELS[v], OLD + NEW)} for v in ap.FROM_KL100}
    e3 = {v: {"variant": v, "requests": rows(LEVELS[v], OLD + ["chat/x"])} for v in ap.FROM_E3 + (ap.OWN,)}
    kl = {v: {"variant": v, "requests": {**{i: dict((kl100 if v in ap.FROM_KL100 else e3)[v]["requests"][i]) for i in OLD},
                                         **rows(own_plain if v == ap.OWN else LEVELS[v], NEW)}} for v in LEVELS}
    masks = {v: [[1, 2]] for v in LEVELS if v != "all-3bit"}
    return kl, {"masks": masks}, list(NEW), kl100, {"masks": copy.deepcopy(masks)}, e3, {"masks": copy.deepcopy(masks)}


def test_four_tests_confirmed_and_reversed():
    out = ap.analyse(*made_up())
    assert out["m"] == 4 and not out["disaster"], out["problems"]
    assert all(t["verdict"] == "confirmed" and t["requests"] == 75 for t in out["tests"])
    assert out["uniform_over_agent_mask"]["plain"]["ratio_of_means"] == pytest.approx(8, rel=0.1)
    out = ap.analyse(*made_up(own_plain=0.2))
    assert all(t["verdict"] == "reversed" for t in out["tests"])


def test_disaster_on_other_masks_changed_old_requests_or_other_issues():
    data = made_up()
    data[1]["masks"][ap.OWN] = [[0]]
    assert ap.analyse(*data)["disaster"]
    data = made_up()
    data[0]["all-3bit"]["requests"]["agent/old3"]["kl"] *= 1.001
    assert ap.analyse(*data)["disaster"]
    data = made_up()
    out = ap.analyse(data[0], data[1], NEW[:70], *data[3:])
    assert out["disaster"]
    data = made_up()
    del data[0]["4/2 hot=64 mask=set:chat"]
    out = ap.analyse(*data)
    assert out["disaster"] and out["m"] == 3
