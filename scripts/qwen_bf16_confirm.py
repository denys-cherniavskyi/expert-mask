"""The pre-registered test of prereg/qwen_bf16.md: the paper's Qwen comparisons against the bf16 model, and a baseline
rounded once.

    osaudit run --prereg prereg/qwen_bf16.md --input runs/2026-12-01_qwen_bf16_kl100 --input runs/2026-12-01_qwen_bf16_kl100_mac \
        --input runs/2026-12-01_qwen_bf16_tiers_kl100 -o results/qwen_bf16_confirm.json -- python scripts/qwen_bf16_confirm.py

Written on 1.12.2026 before any KL of Qwen to its bf16 weights existed, and run once on the data. KL to the bf16 model
per request on the 75 new requests per workload of prereg/kl100.md (runs/2026-11-28_qwen_more, answers by the 4-bit
model); per pair and workload the mean paired difference first - second, two-sided sign-flip p
(scripts/window2_summary.py: 100,000 flips, seed 0), Holm over all 35 tests, alpha 0.05:
- H1-H5: the 25 tests of prereg/kl100.md (scripts/kl100_confirm.py PAIRS), with their predictions, now against bf16;
  H1 and H2 from the rented machine's run, H3-H5 from the Mac's (amended: the tiers and their partners, the own masks
  at 64 and 32 hot, scored there against the same reference files, so each pair comes from one machine);
- U1: our own mask at 64 hot against uniform 3 bits made once from bf16 (scripts/convert_from_bf16.py, "3-bit from
  bf16"), no direction; U2: 3-bit from bf16 against uniform 3 bits requantized from the 4-bit source (all-3bit), the
  first predicted lower.
The disaster check (no test is read): the reference not the bf16 model at the pinned revision; a mask not that of
runs/2026-11-28_qwen_kl100 and its tiers run; the tiers run on another reference folder; the 4-bit source at KL 0 on every request (the reference would be the source); 3-bit from
bf16 not at the memory of all-3bit within 0.1% (sizes.jsonl); a variant or a request missing.
Reported: the mean KL to bf16 of every variant per workload, the 4-bit source's included.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kl100_confirm", ROOT / "scripts" / "kl100_confirm.py")
k1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k1)

SETS, ALPHA, w2 = k1.SETS, k1.ALPHA, k1.w2
REFERENCE = {"model": "Qwen/Qwen3-30B-A3B-Instruct-2507", "revision": "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"}
FROM_BF16 = "3-bit from bf16"
PAIRS = k1.PAIRS + [("U1", "4/2 hot=64 mask=set:{s}", FROM_BF16, ()), ("U2", FROM_BF16, "all-3bit", SETS)]
TESTS = 35


MAC_TESTS = {"H3", "H4", "H5"}  # scored on the Mac (prereg/qwen_bf16.md, amended)


def analyse(new: dict, metas: list[dict], earlier_masks: dict, sizes: list[dict], new_ids: set[str],
            same_reference: bool = True, mac: dict | None = None) -> dict:
    """new: the rented machine's run (H1, H2, U1, U2); mac: the Mac's runs (H3-H5), None for both from `new`.
    metas: the kl_eval.py runs first (each names its reference), then the tiers_kl.py run; every reference/ folder must
    be the same (same_reference)."""
    mac = new if mac is None else mac
    problems = []
    for meta in metas:
        if "tiers" not in meta and meta.get("reference") != REFERENCE:
            problems.append(f"reference is {meta.get('reference')}, not {REFERENCE}")
    if not same_reference:
        problems.append("the tiers run does not use the reference folder of the kl_eval.py run")
    for meta in metas:
        for name, mask in {**meta.get("masks", {}), **meta.get("tiers", {})}.items():
            if name in earlier_masks and earlier_masks[name] != mask:
                problems.append(f"mask {name} differs from runs/2026-11-28_qwen_kl100 or its tiers run")
    source = new.get("4-bit")
    if source is None or all(row["kl"] == 0 for row in source["requests"].values()):
        problems.append("the 4-bit source is missing or at KL 0 everywhere: the reference is not the bf16 model")
    size = next((line for line in sizes if line.get("variant") == FROM_BF16), None)
    if size is None or abs(size.get("ratio", 0) - 1) > 0.001:
        problems.append(f"{FROM_BF16} not at the memory of all-3bit: {None if size is None else size.get('ratio')}")
    tests = []
    for hyp, first_t, second_t, predicted in PAIRS:
        run = mac if hyp in MAC_TESTS else new
        for s in SETS:
            first, second = first_t.format(s=s), second_t.format(s=s)
            ids = sorted(i for i in new_ids if i.startswith(s + "/"))
            if first not in run or second not in run or not ids or any(i not in run[v]["requests"] for v in (first, second) for i in ids):
                problems.append(f"{hyp} {s}: {first} or {second} missing")
                continue
            a = np.array([run[first]["requests"][i]["kl"] for i in ids])
            b = np.array([run[second]["requests"][i]["kl"] for i in ids])
            d = a - b
            tests.append({"hypothesis": hyp, "set": s, "machine": "mac" if run is mac and mac is not new else "rented",
                          "first": first, "second": second, "requests": len(ids),
                          "kl_first": float(a.mean()), "kl_second": float(b.mean()), "mean_difference": float(d.mean()),
                          "first_less_in": int((d < 0).sum()), "p": float(w2.sign_flip_p(d)),
                          "predicted": "first lower" if s in predicted else "none"})
    for item, p in zip(tests, w2.holm([t["p"] for t in tests])):
        item["p_holm"] = float(p)
        if item["predicted"] == "none":
            item["verdict"] = ("first lower" if item["mean_difference"] < 0 else "second lower") if p < ALPHA else "no difference shown"
        elif p < ALPHA:
            item["verdict"] = "confirmed" if item["mean_difference"] < 0 else "reversed"
        else:
            item["verdict"] = "not confirmed"
    if len(tests) != TESTS:
        problems.append(f"{len(tests)} tests instead of {TESTS}")
    hypotheses = {}
    for hyp, _, _, predicted in PAIRS:
        verdicts = {t["set"]: t["verdict"] for t in tests if t["hypothesis"] == hyp and t["predicted"] != "none"}
        hypotheses[hyp] = {"predicted_on": list(predicted), "confirmed_on": [s for s, v in verdicts.items() if v == "confirmed"],
                           "not_confirmed_on": [s for s, v in verdicts.items() if v != "confirmed"]}
    reported = {}
    for name, item in new.items():
        for s in SETS:
            values = [row["kl"] for i, row in item["requests"].items() if i.startswith(s + "/") and i in new_ids]
            if values:
                reported[f"{name} | {s}"] = float(np.mean(values))
    return {"prereg": "prereg/qwen_bf16.md", "alpha": ALPHA, "m": len(tests), "correction": "holm",
            "reference": REFERENCE, "disaster": bool(problems), "problems": problems, "tests": tests,
            "hypotheses": hypotheses, "kl_to_bf16_new_requests": reported}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--new", default="runs/2026-12-01_qwen_bf16_kl100")
    parser.add_argument("--mac", nargs="+", default=["runs/2026-12-01_qwen_bf16_kl100_mac", "runs/2026-12-01_qwen_bf16_tiers_kl100"])
    parser.add_argument("--earlier", nargs="+", default=["runs/2026-11-28_qwen_kl100", "runs/2026-11-28_qwen_tiers_kl100"])
    parser.add_argument("--new-run", default="runs/2026-11-28_qwen_more")
    args = parser.parse_args()
    new_ids = {json.loads(line)["id"] for line in (ROOT / args.new_run / "outputs.jsonl").read_text().splitlines()}
    folders = [args.new] + args.mac
    metas = [json.loads((ROOT / d / "meta.json").read_text()) for d in folders]
    earlier = {}
    for d in args.earlier:
        meta = json.loads((ROOT / d / "meta.json").read_text())
        earlier.update({**meta.get("masks", {}), **meta.get("tiers", {})})
    same = len({(ROOT / d / "reference").resolve() for d in folders}) == 1
    sizes_path = ROOT / args.new / "sizes.jsonl"
    sizes = [json.loads(l) for l in sizes_path.read_text().splitlines() if l.strip()] if sizes_path.exists() else []
    print(json.dumps(analyse(k1.load([args.new]), metas, earlier, sizes, new_ids, same, k1.load(args.mac)), indent=1))


if __name__ == "__main__":
    main()
