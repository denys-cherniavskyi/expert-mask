"""The pre-registered test of prereg/qwen_bf16_rep.md: the Qwen comparisons against bf16 repeated on new requests.

    osaudit run --prereg prereg/qwen_bf16_rep.md --input runs/2026-12-01_qwen_rep --input runs/2026-12-01_qwen_bf16_rep_kl \
        --input runs/2026-12-01_qwen_bf16_rep_tiers_kl -o results/qwen_bf16_rep_confirm.json -- python scripts/qwen_bf16_rep_confirm.py

Written on 1.12.2026 before the new requests were answered, and run once on the data. The analysis of
scripts/qwen_bf16_confirm.py (35 tests, Holm, the same disaster checks) with two changes the registration makes: every
test comes from the rented machine's runs (the kl_eval.py run and the tiers_kl.py run, one reference folder), and U1
predicts the own mask lower on MBPP, GSM8K and the agent prompts (no direction on chat and HumanEval). The new
requests are those of runs/2026-12-01_qwen_rep, which must be the prompts of data/prompts_rep.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qwen_bf16_confirm", ROOT / "scripts" / "qwen_bf16_confirm.py")
qb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qb)

U1_PREDICTED = ("mbpp", "gsm8k", "agent")
PAIRS = [p if p[0] != "U1" else (p[0], p[1], p[2], U1_PREDICTED) for p in qb.PAIRS]


def analyse(runs: dict, metas: list[dict], earlier: dict, sizes: list[dict], new_ids: set[str], same_reference: bool,
            prompt_ids: set[str]) -> dict:
    qb.PAIRS, qb.MAC_TESTS = PAIRS, set()  # one machine: every test from `runs`
    out = qb.analyse(runs, metas, earlier, sizes, new_ids, same_reference, None)
    if new_ids != prompt_ids:
        out["problems"].append("the new requests are not the prompts of data/prompts_rep")
        out["disaster"] = True
    out["prereg"] = "prereg/qwen_bf16_rep.md"
    out["new_requests_per_set"] = {s: sum(i.startswith(s + "/") for i in new_ids) for s in qb.SETS}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kl", default="runs/2026-12-01_qwen_bf16_rep_kl")
    parser.add_argument("--tiers", default="runs/2026-12-01_qwen_bf16_rep_tiers_kl")
    parser.add_argument("--earlier", nargs="+", default=["runs/2026-11-28_qwen_kl100", "runs/2026-11-28_qwen_tiers_kl100"])
    parser.add_argument("--new-run", default="runs/2026-12-01_qwen_rep")
    args = parser.parse_args()
    new_ids = {json.loads(line)["id"] for line in (ROOT / args.new_run / "outputs.jsonl").read_text().splitlines()}
    prompt_ids = {json.loads(line)["id"] for f in sorted((ROOT / "data/prompts_rep").glob("*.jsonl")) for line in f.read_text().splitlines()}
    folders = [args.kl, args.tiers]
    metas = [json.loads((ROOT / d / "meta.json").read_text()) for d in folders]
    earlier = {}
    for d in args.earlier:
        meta = json.loads((ROOT / d / "meta.json").read_text())
        earlier.update({**meta.get("masks", {}), **meta.get("tiers", {})})
    same = len({(ROOT / d / "reference").resolve() for d in folders}) == 1
    sizes_path = ROOT / args.kl / "sizes.jsonl"
    sizes = [json.loads(l) for l in sizes_path.read_text().splitlines() if l.strip()] if sizes_path.exists() else []
    print(json.dumps(analyse(qb.k1.load(folders), metas, earlier, sizes, new_ids, same, prompt_ids), indent=1))


if __name__ == "__main__":
    main()
