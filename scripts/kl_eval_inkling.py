"""E3 on Inkling 2: how far two-precision variants drift from the source model, on recorded answers.

    secretary/.venv-omlx/bin/python scripts/kl_eval_inkling.py runs/<date>_inkling --out runs/<date>_inkling_e3_kl --reload

The same measurement as scripts/kl_eval.py (whose split, top-k KL, scoring and report it reuses), for a run of
scripts/record_inkling.py, in the oMLX environment:
- a mask is per layer and serves all loop passes of that layer: the experts the picking requests' answers use most,
  all passes pooled (expert_mask/loop_analysis.layer_masks);
- variants: all experts at 3 or 2 bits (affine, group 64), and 4/c: hot experts in the source format (NVFP4 or
  affine 4-bit, bit for bit), the rest at c bits (expert_mask/inkling.MixedExperts); masks set:NAME, all-sets,
  random. Pruning (c = 0) and sensitivity masks are not built for Inkling;
- answer log-probs through expert_mask/inkling.answer_logprobs (softcapped head, padded vocabulary at -inf).

--reload loads the model afresh (lazily) for every variant and drops each layer's source experts as it is replaced,
so memory never holds the experts twice. Writes <out>/meta.json, results.jsonl (one line per variant, resumable),
reference/ (the source model's top tokens per answer position) and report.md.
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kl_eval  # noqa: E402

KINDS = ("set", "all-sets", "random")


def variants(pick, budgets, num_experts, moe_layers, seed, kinds=KINDS, cold_bits=(2,), uniform=True, mask_sets=kl_eval.SETS):
    """(name, cold bits, mask per layer or None) for every variant, names as scripts/kl_eval.py."""
    from expert_mask.loop_analysis import layer_masks, layer_numbers
    from expert_mask.mixed import random_experts

    out = [("all-3bit", 3, None), ("all-2bit", 2, None)] if uniform else []
    for budget in budgets:
        masks = {}
        if "set" in kinds:
            for name in mask_sets:
                masks[f"set:{name}"] = layer_masks([r["trace"] for r in pick if r["set"] == name], num_experts, moe_layers, budget)
        if "all-sets" in kinds:
            masks["all-sets"] = layer_masks([r["trace"] for r in pick], num_experts, moe_layers, budget)
        if "random" in kinds:
            masks["random"] = random_experts(len(layer_numbers(moe_layers)), num_experts, budget, seed)
        for cold in cold_bits:
            for name, mask in masks.items():
                out.append((f"4/{cold} hot={budget} mask={name}", cold, mask))
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path, nargs="+", help="run folder(s) of scripts/record_inkling.py, same model and revision")
    parser.add_argument("--sets", nargs="+", default=None, help="load only requests of these sets")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[32, 16, 64], help="hot experts per layer (of 128 in Inkling 2 Mini)")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only this many requests per set")
    parser.add_argument("--only", nargs="+", default=None, help="run only variants whose name starts with one of these")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--topk", type=int, default=128, help="source tokens kept per answer position")
    parser.add_argument("--reload", action="store_true", help="load the model afresh for every variant (needed for the real model)")
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    parser.add_argument("--cold-bits", type=int, nargs="+", default=[2], help="bits of the cold experts (affine, group 64)")
    parser.add_argument("--no-uniform", action="store_true", help="skip the all-3bit / all-2bit variants")
    parser.add_argument("--mask-sets", nargs="+", default=None, help="build set masks for these sets only")
    parser.add_argument("--own-only", action="store_true", help="score a set's mask on that set's requests only")
    parser.add_argument("--eval-sets", nargs="+", default=None, help="evaluate only requests of these sets")
    parser.add_argument("--min-free-gb", type=float, default=0, help="before each reload, wait for this much free disk (swap room)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if any(bits < 1 for bits in args.cold_bits):
        raise SystemExit("cold bits must be at least 1 (pruning is not built for Inkling)")
    os.environ["HF_HUB_OFFLINE"] = "1"

    import mlx.core as mx

    from expert_mask.disk import wait_for_free_disk
    from expert_mask.inkling import answer_logprobs, apply_variant, expert_size, load_inkling, num_experts
    from expert_mask.loop_analysis import layer_numbers

    run_metas = [json.loads((run / "meta.json").read_text()) for run in args.run]
    run_meta = run_metas[0]
    if any((m["model"], m["revision"], m["moe_layers"]) != (run_meta["model"], run_meta["revision"], run_meta["moe_layers"]) for m in run_metas):
        raise SystemExit("the runs were recorded with different models, revisions or loop settings")
    requests = kl_eval.load_requests(args.run, args.sets)
    names = kl_eval.set_names(requests)
    if args.mask_sets is None:
        args.mask_sets = names
    missing_sets = [name for name in args.mask_sets + (args.eval_sets or []) if name not in names]
    if missing_sets:
        raise SystemExit(f"no requests of {missing_sets} in the runs (sets there: {names})")
    pick, evaluate = kl_eval.split(requests)
    if args.limit:
        evaluate = [r for name in names for r in [x for x in evaluate if x["set"] == name][: args.limit]]
    if args.eval_sets:
        evaluate = [r for r in evaluate if r["set"] in args.eval_sets]

    def load():
        return load_inkling(run_meta["model"], revision=run_meta["revision"], lazy=args.reload)[0]

    model = load()
    total = num_experts(model.model.layers[0].mlp.experts)
    moe_layers = run_meta["moe_layers"]
    layers = layer_numbers(moe_layers)
    if layers != [layer.layer_idx for layer in model.model.layers]:
        raise SystemExit("the traces are for other layers than the model's")
    plans = variants(pick, args.budgets, total, moe_layers, args.seed, args.kinds, args.cold_bits, not args.no_uniform, args.mask_sets)
    if args.only:
        plans = [p for p in plans if p[0].startswith(tuple(args.only))]

    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.setdefault("calls", []).append({"argv": sys.argv[1:] if argv is None else list(argv), "budgets": args.budgets})
    meta.update(
        {
            "run": [str(run) for run in args.run],
            "model": run_meta["model"],
            "revision": run_meta["revision"],
            "layers": layers,
            "masks_are": "per layer, shared by all loop passes of the layer",
            "pick": [r["id"] for r in pick],
            "evaluate": meta.get("evaluate", [r["id"] for r in evaluate]),
            "seed": args.seed,
            "topk": args.topk,
            "masks": {**meta.get("masks", {}), **{name: mask for name, _, mask in plans if mask is not None}},
            "versions": {"mlx": mx.__version__},
        }
    )
    meta_path.write_text(json.dumps(meta, indent=1))
    results_path = args.out / "results.jsonl"
    done = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            item = json.loads(line)
            done[item["variant"]] = item

    ref_dir = args.out / "reference"
    ref_dir.mkdir(exist_ok=True)

    def ref_path(request_id):
        return ref_dir / (request_id.replace("/", "__") + ".npz")

    def reference(request_id):
        data = np.load(ref_path(request_id))
        return {key: mx.array(data[key]) for key in data.files}

    answers = {r["id"]: mx.array(r["trace"].tokens[r["trace"].prompt_len :].astype(np.int32)) for r in evaluate}
    start = time.time()
    missing = [r for r in evaluate if not ref_path(r["id"]).exists()]
    for request in missing:
        logprobs = answer_logprobs(model, request["trace"])
        values, indices = kl_eval.top_tokens(logprobs, args.topk)
        answer = answers[request["id"]]
        nll = -mx.take_along_axis(logprobs, answer[:, None], axis=-1)[:, 0]
        tmp = ref_path(request["id"]).with_suffix(".tmp.npz")
        np.savez(tmp, values=np.array(values), indices=np.array(indices), nll=np.array(nll))
        tmp.rename(ref_path(request["id"]))
    source = expert_size(model)
    print(
        f"reference: {len(evaluate)} requests ({len(missing)} computed now, {time.time() - start:.0f} s), "
        f"{sum(len(a) for a in answers.values())} answer tokens; experts {source['bits_per_weight']:.2f} bits/weight",
        flush=True,
    )
    if "4-bit" not in done:
        rows = {}
        for request_id, answer in answers.items():
            ref = reference(request_id)
            rows[request_id] = {
                "kl": 0.0,
                "top1": 1.0,
                "nll": ref["nll"].mean().item(),
                "greedy_agrees": (ref["indices"][:, 0] == answer).mean().item(),
                "topk_mass": mx.exp(ref["values"].astype(mx.float32)).sum(axis=-1).mean().item(),
            }
        agree = np.mean([row["greedy_agrees"] for row in rows.values()])
        mass = np.mean([row["topk_mass"] for row in rows.values()])
        print(f"teacher-forced top token = recorded token in {agree:.4f}; top-{args.topk} hold {mass:.4f} of the probability", flush=True)
        line = {"variant": "4-bit", "bits_per_weight": source["bits_per_weight"], "bytes": source["bytes"], "requests": rows}
        with results_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
        done["4-bit"] = line

    pristine = True
    restore = None
    for index, (name, cold_bits, mask) in enumerate(plans, 1):
        if name in done:
            continue
        t0 = time.time()
        hot = dict(zip(layers, mask)) if mask is not None else {layer: [] for layer in layers}
        if args.reload and not pristine:
            del model, restore
            gc.collect()
            mx.clear_cache()
            wait_for_free_disk(args.min_free_gb)
            model = load()
        mx.reset_peak_memory()
        restore = apply_variant(model, hot, cold_bits, keep=not args.reload)
        pristine = not args.reload
        size = expert_size(model)
        rows = {}
        owner = kl_eval.own_set(name) if args.own_only else None
        for request in evaluate:
            if owner is not None and request["set"] != owner:
                continue
            logprobs = answer_logprobs(model, request["trace"])
            ref = reference(request["id"])
            rows[request["id"]] = kl_eval.score(ref["values"], ref["indices"], logprobs, answers[request["id"]])
        restore()
        mx.clear_cache()
        line = {"variant": name, "bits_per_weight": size["bits_per_weight"], "bytes": size["bytes"], "requests": rows, "seconds": round(time.time() - t0, 1)}
        with results_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
        done[name] = line
        per_set = "  ".join(
            f"{s} {np.mean([v['kl'] for k, v in rows.items() if k.startswith(s + '/')]):.3f}" for s in names if any(k.startswith(s + "/") for k in rows)
        )
        print(
            f"[{index}/{len(plans)}] {name}: {size['bits_per_weight']:.2f} bits/weight, {time.time() - t0:.0f} s, "
            f"peak {mx.get_peak_memory() / 1e9:.1f} GB; KL {per_set}",
            flush=True,
        )

    report = kl_eval.summarize(list(done.values()), evaluate if not args.eval_sets else [r for r in requests if r["id"] in meta["evaluate"]])
    report = report.replace("# E3: two precisions, drift from the 4-bit model", "# E3 on Inkling 2: two precisions, drift from the source model", 1)
    report += "\nThe `4-bit` row is the source checkpoint (NVFP4 and affine 4-bit experts). Masks are per layer, one for all loop passes.\n"
    (args.out / "report.md").write_text(report)
    print(f"done: {args.out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
