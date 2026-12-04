"""E4 on the GPU: KL of masks chosen per request, against the workload's own mask and the mask of the answer itself.

    python scripts/e4_kl.py runs/2026-11-26_qwen --estimate runs/2026-11-27_qwen_e4_estimate/results.json \\
        --e3 runs/2026-11-26_qwen_e3_kl --out runs/2026-11-27_qwen_e4_kl --budgets 64 32 --min-free-gb 3
    python scripts/e4_kl.py ... --masks-only     # build and check the masks, no model

Masks, per layer, for each evaluated request of a set (kl_eval.py's split; runs/2026-11-27_qwen_e4_estimate/summary.md):
  set:S     the set's own mask, the B experts its picking requests use most on their answers (kl_eval.py; checked
            against the masks of --e3);
  blend:S   the B largest of (own-set answer shares + lambda x this request's shares while reading its prompt), lambda
            per set and budget from the estimate (picked on the pick half);
  answer:S  the B experts this request's own answer uses most: the best fixed mask for it, a ceiling, not a method.
Hot experts at 4 bits, the others at 2 (4/2). The model is loaded (lazily) once per budget; each set starts by switching
to its own mask, and each request then switches only the experts that differ (expert_mask/swap.py, the entering ones read from the
checkpoint), timed. Before anything, a swap check: from the chat mask, switch to the gsm8k mask and score the first
evaluated gsm8k request; it must equal --e3's "4/2 hot=B mask=set:gsm8k" on that request (exit 3 otherwise). The own
mask's KL is scored again per request and compared with --e3 (printed).

KL as kl_eval.py, on the reference top tokens of --e3 (<out>/reference must link to <e3>/reference). Writes
<out>/results.jsonl in kl_eval.py's format (one line per variant, per set; resumable), <out>/meta.json with the masks.
Exits 4 when free disk falls under 2 GB between requests (swap room; the weekend disk guard does not know this script).

Until 28.11.2026 the model was loaded afresh for every set. On 28.11 at 05:26 the second load in one process (after the
swap check) grew swap from 7 to 10 GB and free disk fell to 1 GB, stopping the run. A switch scores exactly as a fresh
load (the swap check: difference 0), so a set now switches instead, and the weekend stage runs one process per budget;
meta.json then gathers the masks of all budgets run so far.

That was not the cause: at 10:37 the next run, with one load, filled the disk the same way while scoring the first set.
Live arrays do not grow over switches, MLX's buffer cache does: a switch frees and allocates buffers of sizes that
change with the experts entering, and the cache keeps them (scripts/swap_cache_check.py, runs/2026-11-28_swap_cache.txt:
on one synthetic layer of 42 MB, 617 to 968 MB of cache over 30 switches, 0 with a clear after each). A switch now
clears the cache after each layer; the switch times include it.
"""

import argparse
import gc
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GUARD_GB = 2.0


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def counts(experts, num_experts):
    """[rows, layers, k] -> [layers, num_experts] activation counts (scripts/analyze.py)."""
    return np.stack([np.bincount(experts[:, layer].ravel(), minlength=num_experts) for layer in range(experts.shape[1])])


def shares(c):
    total = c.sum(axis=-1, keepdims=True)
    return np.divide(c, total, out=np.zeros(c.shape, dtype=np.float64), where=total > 0)


def build_masks(kl, requests, estimate, budgets, num_experts, e3_masks):
    """{(set, budget): {"set": mask, "blend": {id: mask}, "answer": {id: mask}, "lambda": float}} and the evaluated requests."""
    from expert_mask.mixed import top_experts

    pick, evaluate = kl.split(requests)
    if [r["id"] for r in evaluate] != estimate["evaluate"]:
        raise SystemExit("the evaluated requests differ from the estimate's")
    out = {}
    for name in kl.set_names(requests):
        group = [r for r in pick if r["set"] == name]
        set_share = kl.usage(group, num_experts) / len(group)
        for b in budgets:
            own = top_experts(set_share, b)
            e3_name = f"4/2 hot={b} mask=set:{name}"
            if e3_name in e3_masks and e3_masks[e3_name] != own:
                raise SystemExit(f"{e3_name}: not the mask of {e3_name} in --e3")
            lam = estimate["lambdas"][f"{name}@{b}"]["lambda"]
            blend, answer = {}, {}
            for r in evaluate:
                if r["set"] != name:
                    continue
                t = r["trace"]
                blend[r["id"]] = top_experts(set_share + lam * shares(counts(t.experts[: t.prompt_len], num_experts)), b)
                answer[r["id"]] = top_experts(counts(t.experts[t.prompt_len :], num_experts).astype(np.float64), b)
            out[(name, b)] = {"set": own, "blend": blend, "answer": answer, "lambda": lam}
    return out, evaluate


def differ(a, b):
    """Mean over layers of the experts in mask a and not in mask b."""
    return float(np.mean([len(set(x) - set(y)) for x, y in zip(a, b)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--estimate", type=Path, required=True, help="results.json of scripts/e4_estimate.py")
    parser.add_argument("--e3", type=Path, required=True, help="kl_eval.py folder of the same run (masks, reference, own-mask KL)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[64, 32])
    parser.add_argument("--sets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None, help="score only this many requests per set")
    parser.add_argument("--min-free-gb", type=float, default=0, help="before each load, wait for this much free disk")
    parser.add_argument("--masks-only", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    kl = module("kl_eval")

    run_meta = json.loads((args.run / "meta.json").read_text())
    e3_meta = json.loads((args.e3 / "meta.json").read_text())
    e3_results = {}
    for line in (args.e3 / "results.jsonl").read_text().splitlines():
        item = json.loads(line)
        e3_results[item["variant"]] = item
    estimate = json.loads(args.estimate.read_text())
    requests = kl.load_requests(args.run)
    num_experts = int(estimate["num_experts"])
    plans, evaluate = build_masks(kl, requests, estimate, args.budgets, num_experts, e3_meta["masks"])
    sets = [s for s in kl.set_names(requests) if args.sets is None or s in args.sets]
    for (name, b), plan in plans.items():
        if name in sets:
            print(f"{name}@{b}: lambda {plan['lambda']:g}; blend differs from the own mask by "
                  f"{np.mean([differ(m, plan['set']) for m in plan['blend'].values()]):.1f} experts per layer, "
                  f"the answer's mask by {np.mean([differ(m, plan['set']) for m in plan['answer'].values()]):.1f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {
        "run": str(args.run), "model": run_meta["model"], "revision": run_meta["revision"], "estimate": str(args.estimate),
        "e3": str(args.e3), "budgets": args.budgets, "evaluate": [r["id"] for r in evaluate],
        "masks": {f"{name}@{b}": {"lambda": p["lambda"], "set": p["set"], "blend": p["blend"], "answer": p["answer"]} for (name, b), p in plans.items()},
    }
    meta_path = args.out / "meta.json"
    if meta_path.exists():  # an earlier process with other budgets: keep its masks
        old = json.loads(meta_path.read_text())
        if old.get("evaluate") != meta["evaluate"]:
            raise SystemExit(f"{meta_path} was written for other evaluated requests")
        meta["masks"] = {**old.get("masks", {}), **meta["masks"]}
        meta["budgets"] = sorted(set(old.get("budgets", [])) | set(args.budgets), reverse=True)
    meta_path.write_text(json.dumps(meta))
    if args.masks_only:
        print(f"masks: {args.out / 'meta.json'}", flush=True)
        return
    if not (args.out / "reference").exists():
        raise SystemExit(f"{args.out / 'reference'} must link to {args.e3 / 'reference'}")

    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    from expert_mask.disk import wait_for_free_disk
    from expert_mask.mixed import apply_variant, expert_layers, expert_size
    from expert_mask.swap import CheckpointRows, set_hot, two_bank_layers

    checkpoint = CheckpointRows(Path(snapshot_download(run_meta["model"], revision=run_meta["revision"], local_files_only=True)))
    answers = {r["id"]: mx.array(r["trace"].tokens[r["trace"].prompt_len :].astype(np.int32)) for r in evaluate}

    def reference(request_id):
        data = np.load(args.out / "reference" / (request_id.replace("/", "__") + ".npz"))
        return {key: mx.array(data[key]) for key in data.files}

    def guard():
        free = shutil.disk_usage("/").free / 2**30
        if free < GUARD_GB:
            print(f"{time.strftime('%H:%M:%S')} only {free:.1f} GB free on disk: stopping (exit 4)", flush=True)
            sys.exit(4)

    model = layers = loaded_budget = None

    def fresh(mask, budget):
        """Load the model afresh with `mask` as 4/2; drops the previous one first (and the caller's layer list with it)."""
        nonlocal model, layers, loaded_budget
        if model is not None:
            model = layers = None
            gc.collect()
            mx.clear_cache()
        wait_for_free_disk(args.min_free_gb)
        model, _ = load(run_meta["model"], revision=run_meta["revision"], lazy=True)
        layer_numbers = [layer for layer, _, _ in expert_layers(model)]
        apply_variant(model, dict(zip(layer_numbers, mask)), 4, 2, keep=False)
        layers = [(path, module) for _, path, module in two_bank_layers(model)]
        loaded_budget = budget

    def ready(mask, budget):
        """The model with `mask` hot: switched in place if the loaded model has this budget (exact), else loaded afresh."""
        if model is not None and loaded_budget == budget:
            switch(mask)
        else:
            fresh(mask, budget)

    def switch(mask):
        """Switch every layer to `mask`, clearing MLX's buffer cache after each layer (see the module doc); timed."""
        t0 = time.time()
        entered = 0
        for (path, module), hot in zip(layers, mask):
            entered += set_hot(module, hot, checkpoint.fetch(path))
            mx.clear_cache()
        return entered / len(layers), time.time() - t0

    def kl_of(request):
        logprobs = kl.answer_logprobs(model, request["trace"])
        ref = reference(request["id"])
        return kl.score(ref["values"], ref["indices"], logprobs, answers[request["id"]])

    results_path = args.out / "results.jsonl"
    done = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            item = json.loads(line)
            done[(item["variant"], item["set"])] = item

    # The swap check, before any scoring: chat's own mask switched to gsm8k's must score as kl_eval.py's gsm8k mask.
    if not done and "chat" in kl.set_names(requests) and "gsm8k" in kl.set_names(requests):
        b = args.budgets[0]
        target = next(r for r in evaluate if r["set"] == "gsm8k")
        expected = e3_results[f"4/2 hot={b} mask=set:gsm8k"]["requests"][target["id"]]["kl"]
        fresh(plans[("chat", b)]["set"], b)
        entered, seconds = switch(plans[("gsm8k", b)]["set"])
        got = kl_of(target)["kl"]
        print(f"swap check: chat -> gsm8k mask at {b} hot ({entered:.1f} experts entered per layer, {seconds:.1f} s); "
              f"{target['id']}: KL {got:.6f}, kl_eval.py {expected:.6f}, difference {abs(got - expected):.2g}", flush=True)
        if abs(got - expected) > 1e-6:
            sys.exit(3)

    for b in args.budgets:
        for name in sets:
            names = {kind: f"4/2 hot={b} mask={kind}:{name}" for kind in ("set", "blend", "answer")}
            if all((v, name) in done for v in names.values()):
                continue
            plan = plans[(name, b)]
            t0 = time.time()
            mx.reset_peak_memory()
            ready(plan["set"], b)
            size = expert_size(model)
            rows = {kind: {} for kind in names}
            group = [r for r in evaluate if r["set"] == name][: args.limit]
            for request in group:
                guard()
                rid = request["id"]
                for kind in names:
                    mask = plan["set"] if kind == "set" else plan[kind][rid]
                    entered, seconds = switch(mask)
                    row = kl_of(request)
                    row.update({"entered_per_layer": round(entered, 3), "switch_seconds": round(seconds, 3), "differs_from_own": round(differ(mask, plan["set"]), 3)})
                    rows[kind][rid] = row
            e3_own = e3_results.get(names["set"], {}).get("requests", {})
            worst = max((abs(rows["set"][rid]["kl"] - e3_own[rid]["kl"]) for rid in rows["set"] if rid in e3_own), default=float("nan"))
            with results_path.open("a") as f:
                for kind, variant in names.items():
                    line = {"variant": variant, "set": name, "bits_per_weight": size["bits_per_weight"], "bytes": size["bytes"], "requests": rows[kind],
                            "lambda": plan["lambda"] if kind == "blend" else None, "seconds": round(time.time() - t0, 1)}
                    f.write(json.dumps(line) + "\n")
                    done[(variant, name)] = line
            means = {kind: np.mean([v["kl"] for v in rows[kind].values()]) for kind in names}
            switch_s = np.mean([v["switch_seconds"] for v in rows["blend"].values()])
            print(f"{name}@{b}: KL own {means['set']:.4f}, blend {means['blend']:.4f}, answer {means['answer']:.4f}; own vs kl_eval.py: largest difference "
                  f"{worst:.2g}; switch to the blend {switch_s:.2f} s; {time.time() - t0:.0f} s, peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
