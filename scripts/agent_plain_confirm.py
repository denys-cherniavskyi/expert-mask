"""The pre-registered test of prereg/agent_plain.md: does the agent mask hold without mini-swe-agent's wrapper?

    osaudit run --prereg prereg/agent_plain.md --input runs/2026-12-01_qwen_agent_plain_kl \
        -o results/agent_plain_confirm.json -- python scripts/agent_plain_confirm.py

Written on 1.12.2026 before the plain prompts were recorded, and run once on the data. Qwen3-30B-A3B, KL to the 4-bit
model per request (as every Qwen KL of the paper) on the 75 SWE-bench Lite issues of runs/2026-11-28_qwen_kl100's new
agent requests, now asked plainly (scripts/build_agent_plain.py) and answered anew by the 4-bit model. Four tests, the
agent mask at 64 of 128 experts hot (picked on the 25 wrapped picking requests, the paper's mask) predicted lower than
(P1) uniform 3 bits, (P2) the mask of all workloads, (P3) the HumanEval mask and (P4) the chat mask, all at the same
memory; mean paired difference over the 75 issues, two-sided sign-flip p (scripts/window2_summary.py: 100,000 flips,
seed 0), Holm over the four, alpha 0.05.
The disaster check: a mask not the paper's (runs/2026-11-28_qwen_kl100 for the agent and all-workload masks,
runs/2026-11-26_qwen_e3_kl for HumanEval and chat); the 25 evaluated wrapped agent requests of runs/2026-11-26_qwen,
scored again in this run, off their earlier KL by more than 1e-6 relative; the plain issues not the 75 of kl100; a
variant or a request missing.
Reported: mean KL per variant on the plain issues and, for the same issues, under the wrapper (kl100); per issue the
log ratio of uniform 3 bits to the agent mask under each, and its mean.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("window2_summary", ROOT / "scripts" / "window2_summary.py")
w2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w2)

ALPHA, SAME = 0.05, 1e-6
OWN = "4/2 hot=64 mask=set:agent"
PAIRS = [("P1", "all-3bit"), ("P2", "4/2 hot=64 mask=all-sets"), ("P3", "4/2 hot=64 mask=set:humaneval"),
         ("P4", "4/2 hot=64 mask=set:chat")]
FROM_KL100 = (OWN, "4/2 hot=64 mask=all-sets", "all-3bit")
FROM_E3 = ("4/2 hot=64 mask=set:humaneval", "4/2 hot=64 mask=set:chat")


def load_kl(folder: Path) -> dict:
    return {item["variant"]: item for item in map(json.loads, (folder / "results.jsonl").read_text().splitlines())}


def analyse(kl: dict, meta: dict, plain_ids: list[str], kl100: dict, kl100_meta: dict, e3: dict, e3_meta: dict) -> dict:
    problems = []
    for name, source, source_meta in [(v, kl100, kl100_meta) for v in FROM_KL100 if v != "all-3bit"] + \
                                     [(v, e3, e3_meta) for v in FROM_E3]:
        if meta.get("masks", {}).get(name) != source_meta.get("masks", {}).get(name):
            problems.append(f"mask {name} is not the paper's")
    new = set(kl100.get(OWN, {}).get("requests", {})) - set(e3.get(OWN, {}).get("requests", {}))
    if set(plain_ids) != new or len(plain_ids) != 75:
        problems.append(f"the plain issues are not the 75 new agent requests of kl100 ({len(plain_ids)} ids)")
    old = sorted(e3.get(OWN, {}).get("requests", {}))
    old = [i for i in old if i.startswith("agent/")]
    for name in FROM_KL100 + FROM_E3:
        earlier = (kl100 if name in FROM_KL100 else e3).get(name, {}).get("requests", {})
        for i in old:
            a, b = kl.get(name, {}).get("requests", {}).get(i), earlier.get(i)
            if a is None or b is None or abs(a["kl"] - b["kl"]) > SAME * max(abs(b["kl"]), 1e-12):
                problems.append(f"{name} {i}: KL {None if a is None else a['kl']} against {None if b is None else b['kl']} before")
                break
    tests = []
    for test, other in PAIRS:
        if any(v not in kl or any(i not in kl[v]["requests"] for i in plain_ids) for v in (OWN, other)) or not plain_ids:
            problems.append(f"{test}: {OWN} or {other} missing")
            continue
        a = np.array([kl[OWN]["requests"][i]["kl"] for i in plain_ids])
        b = np.array([kl[other]["requests"][i]["kl"] for i in plain_ids])
        d = a - b
        tests.append({"test": test, "first": OWN, "second": other, "requests": len(plain_ids), "kl_first": float(a.mean()),
                      "kl_second": float(b.mean()), "mean_difference": float(d.mean()), "first_lower_in": int((d < 0).sum()),
                      "p": float(w2.sign_flip_p(d)), "predicted": "first lower"})
    for t, p in zip(tests, w2.holm([t["p"] for t in tests])):
        t["p_holm"] = float(p)
        t["verdict"] = ("confirmed" if t["mean_difference"] < 0 else "reversed") if p < ALPHA else "not confirmed"
    reported = {}
    for name in FROM_KL100 + FROM_E3:
        rows = kl.get(name, {}).get("requests", {})
        values = [rows[i]["kl"] for i in plain_ids if i in rows]
        if values:
            reported[f"{name} | plain"] = float(np.mean(values))
        rows = kl100.get(name, {}).get("requests", {})
        values = [rows[i]["kl"] for i in plain_ids if i in rows]
        if values:
            reported[f"{name} | wrapped"] = float(np.mean(values))
    ratios = {}
    for label, source in (("plain", kl), ("wrapped", kl100)):
        u, o = source.get("all-3bit", {}).get("requests", {}), source.get(OWN, {}).get("requests", {})
        logs = [np.log(u[i]["kl"] / o[i]["kl"]) for i in plain_ids if i in u and i in o and o[i]["kl"] > 0]
        if logs:
            ratios[label] = {"mean_log_ratio": float(np.mean(logs)), "ratio_of_means": reported.get(f"all-3bit | {label}", 0)
                             / max(reported.get(f"{OWN} | {label}", 0), 1e-12), "issues": len(logs)}
    if len(tests) != len(PAIRS):
        problems.append(f"{len(tests)} tests instead of {len(PAIRS)}")
    return {"prereg": "prereg/agent_plain.md", "alpha": ALPHA, "m": len(tests), "correction": "holm",
            "disaster": bool(problems), "problems": problems, "tests": tests, "kl_to_4bit": reported,
            "uniform_over_agent_mask": ratios}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-12-01_qwen_agent_plain_kl")
    parser.add_argument("--kl100", type=Path, default=ROOT / "runs/2026-11-28_qwen_kl100")
    parser.add_argument("--e3", type=Path, default=ROOT / "runs/2026-11-26_qwen_e3_kl")
    args = parser.parse_args()
    meta = json.loads((args.kl / "meta.json").read_text())
    kl100_meta = json.loads((args.kl100 / "meta.json").read_text())
    e3_meta = json.loads((args.e3 / "meta.json").read_text())
    kl = load_kl(args.kl)
    old = {i for i in e3_meta["evaluate"]}
    plain_ids = sorted(i for i in kl.get(OWN, {}).get("requests", {}) if i not in old)
    print(json.dumps(analyse(kl, meta, plain_ids, load_kl(args.kl100), kl100_meta, load_kl(args.e3), e3_meta), indent=1))


if __name__ == "__main__":
    main()
