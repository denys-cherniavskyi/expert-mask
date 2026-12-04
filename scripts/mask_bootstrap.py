"""How much a workload mask depends on which 25 requests picked it: masks picked on bootstrap resamples of them.

    python scripts/mask_bootstrap.py --out runs/2026-12-01_qwen_mask_bootstrap

On Qwen3-30B-A3B, per workload, the 25 picking requests of the paper's masks (runs/2026-11-26_qwen, --pick 25 as in
runs/2026-11-28_qwen_kl100) are resampled with replacement --resamples times (numpy default_rng(--seed)); each resample
picks a mask as the paper does (expert_mask/mixed.top_experts on the summed per-request shares of answer activations,
every drawn request weighted equally, so a request drawn twice counts twice). Per resample and budget (64 and 32 hot of
128): the overlap with the paper's mask (shared hot experts / budget, mean over the 48 layers), and the share of the
answer activations of the 75 new evaluated requests of the workload (runs/2026-11-28_qwen_more) that the mask holds,
beside the paper's mask's share. CPU only, from the recorded routing.

Writes <out>/bootstrap.json (the distributions: mean, 2.5% and 97.5% percentiles, min) and <out>/masks.json, the
first --kl-masks resamples' masks at 64 hot as {"boot<b>:<set>": mask}, which scripts/kl_eval.py --extra-masks scores
(prereg/mask_bootstrap.md). The paper's masks are recomputed here and must equal those of the kl100 run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kl_eval", ROOT / "scripts" / "kl_eval.py")
kl_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kl_eval)

RUNS = [ROOT / "runs/2026-11-26_qwen", ROOT / "runs/2026-11-28_qwen_more"]
KL100 = ROOT / "runs/2026-11-28_qwen_kl100/meta.json"
PICK, BUDGETS, EXPERTS = 25, (64, 32), 128


def shares(request, experts=EXPERTS) -> np.ndarray:
    """[layers, experts] share of one request's answer activations (kl_eval.usage for one request)."""
    return kl_eval.usage([request], experts)


def counts(request, experts=EXPERTS) -> np.ndarray:
    """[layers, experts] answer activations of one request."""
    trace = request["trace"]
    decode = trace.experts[trace.prompt_len :]
    return np.stack([np.bincount(decode[:, l].ravel(), minlength=experts) for l in range(decode.shape[1])])


def overlap(mask, full) -> float:
    return float(np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(mask, full)]))


def held(mask, activations: np.ndarray) -> float:
    """Share of the activations (summed [layers, experts]) on the mask's experts, all layers pooled."""
    return float(sum(activations[l, row].sum() for l, row in enumerate(mask)) / activations.sum())


def describe(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5)), "min": float(v.min())}


def bootstrap(pick_shares: dict[str, np.ndarray], new_activations: dict[str, np.ndarray], resamples: int, seed: int, kl_masks: int):
    from expert_mask.mixed import top_experts

    rng = np.random.default_rng(seed)
    out, masks, full = {}, {}, {}
    for s, per_request in pick_shares.items():
        n = len(per_request)
        full[s] = {b: top_experts(per_request.sum(axis=0), b) for b in BUDGETS}
        stats = {b: {"overlap": [], "held": []} for b in BUDGETS}
        for r in range(resamples):
            draw = rng.integers(0, n, size=n)
            total = per_request[draw].sum(axis=0)
            for b in BUDGETS:
                mask = top_experts(total, b)
                stats[b]["overlap"].append(overlap(mask, full[s][b]))
                stats[b]["held"].append(held(mask, new_activations[s]))
                if b == 64 and r < kl_masks:
                    masks[f"boot{r + 1}:{s}"] = mask
        out[s] = {str(b): {"paper_mask_held": held(full[s][b], new_activations[s]),
                           "overlap": describe(stats[b]["overlap"]), "held": describe(stats[b]["held"]),
                           "kl_masks_overlap": stats[b]["overlap"][:kl_masks] if b == 64 else None}
                  for b in BUDGETS}
    return out, masks, full


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kl-masks", type=int, default=4, help="resamples whose 64-hot masks go to masks.json")
    args = parser.parse_args()

    requests = kl_eval.load_requests(RUNS)
    pick, evaluate = kl_eval.split(requests, PICK)
    new_ids = {json.loads(line)["id"] for line in (RUNS[1] / "outputs.jsonl").read_text().splitlines()}
    names = kl_eval.set_names(requests)
    pick_shares = {s: np.stack([shares(r) for r in pick if r["set"] == s]) for s in names}
    new_activations = {s: sum(counts(r) for r in evaluate if r["set"] == s and r["id"] in new_ids) for s in names}
    n_new = {s: sum(r["set"] == s and r["id"] in new_ids for r in evaluate) for s in names}
    stats, masks, full = bootstrap(pick_shares, new_activations, args.resamples, args.seed, args.kl_masks)

    paper = json.loads(KL100.read_text())["masks"]
    for s in names:
        for b in BUDGETS:
            if full[s][b] != paper[f"4/2 hot={b} mask=set:{s}"]:
                raise SystemExit(f"{s} at {b} hot: the recomputed mask is not the kl100 run's")
    args.out.mkdir(parents=True, exist_ok=True)
    result = {"runs": [str(r.relative_to(ROOT)) for r in RUNS], "pick_per_set": PICK, "new_per_set": n_new,
              "resamples": args.resamples, "seed": args.seed, "kl_masks": args.kl_masks, "budgets": list(BUDGETS),
              "paper_masks_equal_kl100": True, "sets": stats}
    (args.out / "bootstrap.json").write_text(json.dumps(result, indent=1))
    (args.out / "masks.json").write_text(json.dumps(masks))
    for s in names:
        for b in BUDGETS:
            o, h = stats[s][str(b)]["overlap"], stats[s][str(b)]["held"]
            print(f"{s:9s} {b:2d} hot: overlap {o['mean']:.3f} [{o['p2.5']:.3f}, {o['p97.5']:.3f}], held {h['mean']:.3f} "
                  f"[{h['p2.5']:.3f}, {h['p97.5']:.3f}] against {stats[s][str(b)]['paper_mask_held']:.3f} for the paper's mask", flush=True)


if __name__ == "__main__":
    main()
