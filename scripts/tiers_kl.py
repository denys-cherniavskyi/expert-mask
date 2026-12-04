"""KL of squeeze-and-drop variants: hot experts at 4 bits, warm at 2 bits, the rest removed (expert_mask/tiers.py).

    python scripts/tiers_kl.py runs/2026-11-26_qwen --out runs/2026-11-27_qwen_tiers_kl --points 80:35 64:38 \\
        --keep 1:68 2:92 3:82 --own-only --reload

The line between the two ends the paper compares at equal memory: 4/2 (cold squeezed, nothing removed) and 4/0
(cold removed). A point H:W keeps the H most used experts of a layer at 4 bits (plus --keep, e.g. the super experts),
the next W at 2 bits, and removes the rest. The masks come from the pick half of each set and are scored on the other
half, against the 4-bit reference already in <out>/reference (link the reference folder of the kl_eval.py run of the
same records), exactly as kl_eval.py scores its variants: same requests, same score, same results.jsonl format.

Variant names: "4/2/0 hot=H warm=W mask=set:<set>+se" (own masks) and "... mask=random+se" (--random: a random order
of the experts per layer, drawn with --seed).
"""

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("kl_eval", ROOT / "scripts" / "kl_eval.py")
ke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ke)


def plans(pick, points, mask_sets, total, layers, seed, keep, label, random_points):
    from expert_mask.tiers import tier_masks

    out = []
    for hot, warm in points:
        for name in mask_sets:
            counts = ke.usage([r for r in pick if r["set"] == name], total)
            out.append((f"4/2/0 hot={hot} warm={warm} mask=set:{name}+{label}", *tier_masks(counts, hot, warm, keep)))
    rng = np.random.default_rng(seed)
    for hot, warm in random_points:
        counts = np.stack([rng.permutation(total) for _ in range(layers)]).astype(float)
        out.append((f"4/2/0 hot={hot} warm={warm} mask=random+{label}", *tier_masks(counts, hot, warm, keep)))
    return out


def point(text):
    hot, warm = text.split(":")
    return int(hot), int(warm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, nargs="+")
    parser.add_argument("--sets", nargs="+", default=None)
    parser.add_argument("--mask-sets", nargs="+", default=None)
    parser.add_argument("--eval-sets", nargs="+", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=point, nargs="+", default=[], metavar="HOT:WARM")
    parser.add_argument("--random", type=point, nargs="+", default=[], metavar="HOT:WARM", help="points with random masks")
    parser.add_argument("--keep", nargs="+", default=None, metavar="LAYER:EXPERT")
    parser.add_argument("--keep-label", default="se")
    parser.add_argument("--own-only", action="store_true", help="score a set's mask on that set's requests only")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pick", type=int, default=None, help="per set, the first N requests pick the masks (default: half; kl_eval.py)")
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=0)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"

    import mlx.core as mx
    from mlx_lm import load

    from expert_mask.disk import wait_for_free_disk
    from expert_mask.mixed import expert_layers, expert_size, num_experts
    from expert_mask.tiers import apply_tiers

    run_meta = json.loads((args.run[0] / "meta.json").read_text())
    requests = ke.load_requests(args.run, args.sets)
    names = ke.set_names(requests)
    mask_sets = args.mask_sets or names
    pick, evaluate = ke.split(requests, args.pick)
    if args.eval_sets:
        evaluate = [r for r in evaluate if r["set"] in args.eval_sets]
    ref_dir = args.out / "reference"

    def ref_path(request_id):
        return ref_dir / (request_id.replace("/", "__") + ".npz")

    missing = [r["id"] for r in evaluate if not ref_path(r["id"]).exists()]
    if missing:
        raise SystemExit(f"no reference for {len(missing)} requests (e.g. {missing[0]}): link the reference folder of the kl_eval.py run")

    model, _ = load(run_meta["model"], revision=run_meta["revision"], lazy=args.reload)
    layers = expert_layers(model)
    total = num_experts(layers[0][2])
    layer_numbers = [layer for layer, _, _ in layers]
    keep = ke.parse_keep(args.keep) if args.keep else None
    todo = plans(pick, args.points, mask_sets, total, len(layers), args.seed, keep, args.keep_label, args.random)
    del layers

    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.setdefault("calls", []).append({"argv": sys.argv[1:]})
    meta.update({
        "run": [str(run) for run in args.run], "model": run_meta["model"], "revision": run_meta["revision"],
        "pick": [r["id"] for r in pick], "evaluate": [r["id"] for r in evaluate], "seed": args.seed,
        "tiers": {**meta.get("tiers", {}), **{name: {"hot": hot, "warm": warm} for name, hot, warm in todo}},
        "versions": {"mlx": mx.__version__},
    })
    meta_path.write_text(json.dumps(meta, indent=1))
    results_path = args.out / "results.jsonl"
    done = {json.loads(line)["variant"] for line in results_path.read_text().splitlines()} if results_path.exists() else set()
    answers = {r["id"]: mx.array(r["trace"].tokens[r["trace"].prompt_len :].astype(np.int32)) for r in evaluate}

    pristine = True
    for index, (name, hot, warm) in enumerate(todo, 1):
        if name in done:
            continue
        t0 = time.time()
        if args.reload and not pristine:
            del model
            gc.collect()
            mx.clear_cache()
            wait_for_free_disk(args.min_free_gb)
            model, _ = load(run_meta["model"], revision=run_meta["revision"], lazy=True)
        mx.reset_peak_memory()
        restore = apply_tiers(model, dict(zip(layer_numbers, hot)), dict(zip(layer_numbers, warm)), keep=not args.reload)
        pristine = not args.reload
        size = expert_size(model)
        owner = ke.own_set(name) if args.own_only else None
        rows = {}
        for request in evaluate:
            if owner is not None and request["set"] != owner:
                continue
            data = np.load(ref_path(request["id"]))
            logprobs = ke.answer_logprobs(model, request["trace"])
            rows[request["id"]] = ke.score(mx.array(data["values"]), mx.array(data["indices"]), logprobs, answers[request["id"]])
        restore()
        mx.clear_cache()
        line = {"variant": name, "bits_per_weight": size["bits_per_weight"], "bytes": size["bytes"], "requests": rows, "seconds": round(time.time() - t0, 1)}
        with results_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
        per_set = "  ".join(
            f"{s} {np.mean([v['kl'] for k, v in rows.items() if k.startswith(s + '/')]):.3f}" for s in names if any(k.startswith(s + "/") for k in rows)
        )
        print(f"[{index}/{len(todo)}] {name}: {size['bits_per_weight']:.2f} bits/weight, {time.time() - t0:.0f} s, peak {mx.get_peak_memory() / 1e9:.1f} GB; KL {per_set}", flush=True)
    print(f"done: {results_path}", flush=True)


if __name__ == "__main__":
    main()
