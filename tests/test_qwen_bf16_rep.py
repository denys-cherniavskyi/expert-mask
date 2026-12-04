"""scripts/qwen_bf16_rep_confirm.py (prereg/qwen_bf16_rep.md) on made-up data, written before the new requests were
answered: every test from one machine, U1 predicted on MBPP, GSM8K and the agent prompts."""

import importlib.util
from pathlib import Path

from tests.test_qwen_bf16 import NEW, made_up

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qwen_bf16_rep_confirm", ROOT / "scripts" / "qwen_bf16_rep_confirm.py")
qr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qr)


def test_thirty_five_tests_on_one_machine_with_u1_predicted_on_three():
    new, metas, earlier, sizes, ids = made_up()
    out = qr.analyse(new, metas, earlier, sizes, ids, True, set(NEW))
    assert out["m"] == 35 and not out["disaster"], out["problems"]
    assert out["prereg"] == "prereg/qwen_bf16_rep.md"
    assert {t["machine"] for t in out["tests"]} == {"rented"}
    assert out["hypotheses"]["U1"]["confirmed_on"] == ["mbpp", "gsm8k", "agent"]
    u1 = {t["set"]: t["verdict"] for t in out["tests"] if t["hypothesis"] == "U1"}
    assert u1["chat"] == u1["humaneval"] == "first lower"  # no direction: the side is named
    assert out["new_requests_per_set"]["chat"] == 75


def test_disaster_when_the_new_requests_are_not_the_prompts():
    new, metas, earlier, sizes, ids = made_up()
    assert qr.analyse(new, metas, earlier, sizes, ids, True, set(NEW) - {"chat/n0"})["disaster"]
    assert qr.analyse(new, metas, earlier, sizes, ids, False, set(NEW))["disaster"]
