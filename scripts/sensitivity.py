"""Per-expert damage at a lower precision, per prompt set, from the mask-picking requests.

    python scripts/sensitivity.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_sensitivity.npz

For each prompt set, the requests that pick the masks in kl_eval.py (first half of the set) are
fed whole (prompt + recorded answer); on the answer rows only, every expert layer sums the
squared inputs each expert sees (expert_mask/sensitivity.py). The damage of expert e at --bits
is then d_e = sum_j X_e,j * sum_i (W'_ij - W_ij)^2 over its three projections (DuoRate eq. 4,
A = 1), W the stored 4-bit weight and W' the same requantized to --bits.

Writes an .npz with `sets`, `layers` (layer numbers), `damage` [sets, layers, experts] (summed
over the answer tokens: frequency x sensitivity) and `count` [sets, layers, experts] (answer
tokens routed to each expert; damage / count is sensitivity alone). Prints, per set, how the
frequency and frequency-x-sensitivity masks overlap and the rank correlation of frequency with
sensitivity per layer.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="use only this many picking requests per set")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"

    import mlx.core as mx
    from mlx_lm import load

    from expert_mask.mixed import top_experts
    from expert_mask.sensitivity import StatsCollector, weight_error
    from kl_eval import load_requests, set_names, split

    run_meta = json.loads((args.run / "meta.json").read_text())
    pick, _ = split(load_requests(args.run))
    model, _ = load(run_meta["model"], revision=run_meta["revision"])
    collector = StatsCollector(model)
    layers = sorted(collector.layers)
    total = collector.layers[layers[0]].count.shape[0]

    t0 = time.time()
    errors = {}
    for layer in layers:
        inner = collector.layers[layer].inner
        errors[layer] = (
            weight_error(inner.gate_proj, args.bits) + weight_error(inner.up_proj, args.bits),
            weight_error(inner.down_proj, args.bits),
        )
    print(f"weight errors at {args.bits} bits: {len(layers)} layers, {time.time() - t0:.0f} s", flush=True)

    sets = set_names(pick)
    damage = np.zeros((len(sets), len(layers), total), dtype=np.float64)
    count = np.zeros((len(sets), len(layers), total), dtype=np.float64)
    for s, name in enumerate(sets):
        t0 = time.time()
        collector.reset()
        group = [r for r in pick if r["set"] == name][: args.limit]
        for request in group:
            trace = request["trace"]
            tokens = mx.array(trace.tokens[None, :-1].astype(np.int32))
            rows = tokens.shape[1]
            weight = mx.array((np.arange(rows) >= trace.prompt_len).astype(np.float32))
            collector.feed(tokens, weight)
        for i, layer in enumerate(layers):
            stats = collector.layers[layer]
            in_err, mid_err = errors[layer]
            d = (in_err * stats.x_in).sum(axis=-1) + (mid_err * stats.x_mid).sum(axis=-1)
            damage[s, i] = np.array(d, dtype=np.float64)
            count[s, i] = np.array(stats.count, dtype=np.float64)
        print(f"{name}: {len(group)} requests, {int(count[s, 0].sum()) // 8} answer tokens, {time.time() - t0:.0f} s", flush=True)
    collector.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, sets=np.array(sets), layers=np.array(layers), damage=damage, count=count, bits=args.bits, model=run_meta["model"])

    for s, name in enumerate(sets):
        sens = damage[s] / np.maximum(count[s], 1)
        rho = [spearman(count[s, i], sens[i]) for i in range(len(layers)) if count[s, i].sum() > 0]
        cells = []
        for budget in (32, 64):
            a, b = top_experts(count[s], budget), top_experts(damage[s], budget)
            same = np.mean([len(set(x) & set(y)) / budget for x, y in zip(a, b)])
            cells.append(f"hot {budget}: frequency and frequency x sensitivity masks share {same:.0%}")
        print(f"{name}: rank correlation of frequency with sensitivity per layer {np.mean(rho):+.2f} (range {min(rho):+.2f}..{max(rho):+.2f}); " + "; ".join(cells), flush=True)
    print(f"done: {args.out}", flush=True)


if __name__ == "__main__":
    main()
