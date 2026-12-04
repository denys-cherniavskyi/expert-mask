"""E3: how far two-precision variants of the recorded model drift from it, on recorded answers.

    python scripts/kl_eval.py runs/2026-11-25_olmoe --out runs/2026-11-26_e3_kl
    python scripts/kl_eval.py runs/2026-11-26_qwen runs/<date>_qwen_math --sets gsm8k math --eval-sets math --out ...

Sets: a request's set is the part of its id before the first "/" (gsm8k/12 -> gsm8k). The sets are
the ones found in the run(s), the five of E1 first in their old order (chat, humaneval, mbpp,
gsm8k, agent), then new ones in order of appearance; --sets keeps only those. Several run folders
may be given (same model and revision): e.g. the GSM8K traces of one run and the MATH traces of
another, so a set:gsm8k mask can be scored on MATH requests.

Split: within every prompt set of the run(s), the first half of the requests (recording order)
picks the masks, the second half is evaluated; --pick N makes the first N pick instead (28.11.2026: with
runs/2026-11-26_qwen first and 75 more requests per set after it, --pick 25 keeps the masks and evaluates 100). A mask is, per MoE layer, the experts used most
on the answers (decode rows) of the picking requests, every request weighted equally.

Each evaluated request (prompt + recorded answer) is fed whole through the source model once;
at every answer position the --topk most likely tokens and their log-probabilities are kept on
disk (all of the vocabulary does not fit for large vocabularies). Then, variant by variant, the
expert layers are swapped (expert_mask/mixed.py) and the same requests are fed again. Per
request: mean KL(source || variant) over answer positions, share of positions where the most
likely token is the same, mean negative log-likelihood of the recorded answer.

KL is computed on the source's top-k tokens plus one "rest" bucket holding all other tokens:
sum_i p_i log(p_i / q_i) + p_rest log(p_rest / q_rest). This never exceeds the full KL (merging
tokens cannot increase it) and equals it when the rest holds no probability.

--reload loads the model afresh for every variant, lazily, and drops the original experts while
the variant is built, so memory holds one layer of the source experts at a time and never two
copies of the model (needed near the RAM size).

Variants: all experts at 3 or 2 bits; and 4/c (hot experts at the source 4 bits, the rest at c
bits; c = 0 removes them and the router picks among the hot ones only) for each budget, with
masks (--kinds):
  set:NAME   the experts NAME's picking requests use most on their answers (frequency);
  fs:NAME    largest damage at 2 bits summed over NAME's answer tokens (frequency x sensitivity,
             from scripts/sensitivity.py, --sensitivity);
  s:NAME     largest damage per routed token (sensitivity alone);
  all-sets   most used by all picking requests;  random  seeded.
--own-only scores a NAME mask on NAME's requests only; --eval-sets keeps only those sets.

--reference-model REPO (with --reference-revision) takes the reference distributions from another checkpoint of the
same model instead of the source, e.g. its bf16 weights (v0.7, 1.12.2026: the source keeps 4-bit weights that our
hot experts copy bit for bit, so KL to the source favours them over a quantization made from bf16). The answers stay
the recorded ones; the source itself is then scored like any variant, as the row "4-bit", against that reference.
--reference-only (with --reference-model) computes the missing reference files and stops: the source is never
materialized and no variant is scored, so the reference of a model too large for this machine can be computed
elsewhere and its reference/ folder copied into the run folder here (kl_eval.py then reuses it).
--keep L:E ... adds those experts to every mask (names get "+keep"), e.g. a model's super experts.

--extra-masks FILE adds masks made elsewhere, a JSON {name: per-layer expert lists} (e.g. masks picked on resampled
requests, scripts/mask_bootstrap.py): each is scored as "4/c hot=<experts per layer> mask=<name>" for every --cold-bits
c; a name "NAME:SET" counts as SET's mask for --own-only. --eval-skip N leaves out the first N evaluated requests of
each set (with --pick 25 on runs/2026-11-26_qwen and runs/2026-11-28_qwen_more, --eval-skip 25 keeps the 75 new ones).

--variant-model NAME PATH also scores another checkpoint of the same model (an oQ quantization, v0.7) on the same
requests against the same reference, with its expert bits per weight and its total bytes.

Writes <out>/meta.json, <out>/results.jsonl (one line per variant, resumable) and
<out>/report.md. Needs the traces of the run and the model in the local Hugging Face cache.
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

SETS = ("chat", "humaneval", "mbpp", "gsm8k", "agent")  # the sets of E1, in report order


def set_names(requests):
    """Sets present in the requests: those of SETS first, in that order, then new ones in order of appearance."""
    present = list(dict.fromkeys(r["set"] for r in requests))
    return [name for name in SETS if name in present] + [name for name in present if name not in SETS]


def load_requests(runs, sets=None):
    """Requests of one run folder or several (a list), optionally only those of `sets`."""
    from expert_mask.record import load_trace

    requests = []
    for run in [runs] if isinstance(runs, (str, Path)) else runs:
        run = Path(run)
        for line in (run / "outputs.jsonl").read_text().splitlines():
            item = json.loads(line)
            name = item["id"].split("/")[0]
            if sets is not None and name not in sets:
                continue
            trace = load_trace(run / "traces" / (item["id"].replace("/", "__") + ".npz"))
            requests.append({"id": item["id"], "set": name, "trace": trace})
    ids = [r["id"] for r in requests]
    if len(set(ids)) != len(ids):
        raise SystemExit("the same request id is in more than one run")
    return requests


def split(requests, pick=None):
    """(picking, evaluated) requests: per set, the first `pick` in recording order (default: half) and the rest."""
    picking, evaluate = [], []
    for name in set_names(requests):
        group = [r for r in requests if r["set"] == name]
        n = len(group) // 2 if pick is None else pick
        if pick is not None and not 0 < n < len(group):
            raise SystemExit(f"--pick {pick}: set {name} has {len(group)} requests")
        picking += group[:n]
        evaluate += group[n:]
    return picking, evaluate


def usage(requests, num_experts):
    """[layers, experts] share of answer activations, each request weighted equally."""
    total = None
    for request in requests:
        trace = request["trace"]
        decode = trace.experts[trace.prompt_len :]
        layers = decode.shape[1]
        counts = np.stack([np.bincount(decode[:, l].ravel(), minlength=num_experts) for l in range(layers)])
        share = counts / counts.sum(axis=-1, keepdims=True)
        total = share if total is None else total + share
    return total


KINDS = ("set", "fs", "s", "all-sets", "random")


def parse_keep(items):
    """['1:68', '2:92'] -> {1: [68], 2: [92]}: experts every mask must hold (layer as in the traces, from 0)."""
    keep = {}
    for item in items:
        layer, expert = (int(x) for x in item.split(":"))
        keep.setdefault(layer, []).append(expert)
    return keep


def with_kept(mask, keep):
    """The mask with the kept experts added to their layers (those layers hold one or two more experts)."""
    return [sorted(set(row) | set(keep.get(layer, []))) for layer, row in enumerate(mask)]


def variants(pick, budgets, num_experts, layers, seed, kinds=("set", "all-sets", "random"), cold_bits=(2,), uniform=True, sensitivity=None, mask_sets=SETS, keep=None, keep_label="keep"):
    """(name, hot bits, cold bits, mask) for every variant. With `keep` every mask also holds those experts and its
    name gets '+keep_label' (the uniform variants are then left out: they have no mask)."""
    from expert_mask.mixed import random_experts, top_experts

    if keep:
        uniform = False

    out = [("all-3bit", 3, 3, None), ("all-2bit", 2, 2, None)] if uniform else []
    for budget in budgets:
        masks = {}
        for name in mask_sets:
            if "set" in kinds:
                masks[f"set:{name}"] = top_experts(usage([r for r in pick if r["set"] == name], num_experts), budget)
            if "fs" in kinds:
                masks[f"fs:{name}"] = top_experts(sensitivity["damage"][name], budget)
            if "s" in kinds:
                masks[f"s:{name}"] = top_experts(sensitivity["damage"][name] / np.maximum(sensitivity["count"][name], 1), budget)
        if "all-sets" in kinds:
            masks["all-sets"] = top_experts(usage(pick, num_experts), budget)
        if "random" in kinds:
            masks["random"] = random_experts(layers, num_experts, budget, seed)
        if keep:
            masks = {f"{name}+{keep_label}": with_kept(mask, keep) for name, mask in masks.items()}
        for cold in cold_bits:
            for name, mask in masks.items():
                out.append((f"4/{cold} hot={budget} mask={name}", 4, cold, mask))
    return out


def load_sensitivity(path):
    data = np.load(path)
    sets = [str(s) for s in data["sets"]]
    return {
        "damage": {name: data["damage"][i] for i, name in enumerate(sets)},
        "count": {name: data["count"][i] for i, name in enumerate(sets)},
        "layers": [int(l) for l in data["layers"]],
    }


def own_set(variant):
    """'chat' for a mask chosen on chat (set:/fs:/s:chat, also with a '+keep' suffix), None for all-sets, random
    and uniform variants."""
    mask = variant.split("mask=")[-1].split("+")[0] if "mask=" in variant else ""
    return mask.split(":", 1)[1] if ":" in mask else None


# A request longer than this runs through the model in pieces of this many tokens with a KV cache (2.12.2026). MLX's
# CUDA backend launches the quantized expert matmul with one grid row per (token, expert) slot and fails above 65,535
# slots (8,192 tokens with 8 experts each); no request scored before 2.12.2026 was longer than 3,153 tokens, so none of
# them took this path.
CHUNK = 4096


def hidden_states(inner, tokens, chunk: int = CHUNK):
    """The model body's output for `tokens`, whole or, when longer than `chunk`, in pieces with a KV cache."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    if tokens.shape[1] <= chunk:
        return inner(tokens)
    cache = [KVCache() for _ in inner.layers]
    parts = []
    for start in range(0, tokens.shape[1], chunk):
        out = inner(tokens[:, start : start + chunk], cache=cache)
        mx.eval(out)
        parts.append(out)
    return mx.concatenate(parts, axis=1)


def answer_logprobs(model, trace):
    """Log-probabilities at the answer positions; the output head runs on those positions only."""
    import mlx.core as mx

    tokens = mx.array(trace.tokens[None, :-1].astype(np.int32))
    start = trace.prompt_len - 1
    inner = getattr(model, "model", None)
    if inner is not None and (hasattr(model, "lm_head") or hasattr(inner, "embed_tokens")):
        hidden = hidden_states(inner, tokens)[0, start:]
        logits = model.lm_head(hidden) if hasattr(model, "lm_head") else inner.embed_tokens.as_linear(hidden)
    else:
        logits = model(tokens)[0, start:]
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def top_tokens(logprobs, k):
    """(values float32 [T, k], indices int32 [T, k]) of the k most likely tokens, most likely first."""
    import mlx.core as mx

    indices = mx.argsort(-logprobs, axis=-1)[:, :k].astype(mx.int32)
    return mx.take_along_axis(logprobs, indices, axis=-1).astype(mx.float32), indices


def score(values, indices, logprobs, answer):
    """KL(source || variant) on the source's top-k tokens plus a rest bucket; see the module doc."""
    import mlx.core as mx

    ref = values.astype(mx.float32)
    var = mx.take_along_axis(logprobs, indices, axis=-1)
    p = mx.exp(ref)
    tiny = 1e-12
    p_rest = mx.maximum(1 - p.sum(axis=-1), tiny)
    q_rest = mx.maximum(1 - mx.exp(var).sum(axis=-1), tiny)
    kl = (p * (ref - var)).sum(axis=-1) + p_rest * (mx.log(p_rest) - mx.log(q_rest))
    top1 = indices[:, 0] == mx.argmax(logprobs, axis=-1)
    nll = -mx.take_along_axis(logprobs, answer[:, None], axis=-1)[:, 0]
    return {"kl": kl.mean().item(), "top1": top1.mean().item(), "nll": nll.mean().item()}


def summarize(results, evaluate, reference=None):
    """reference: the checkpoint the reference distributions came from when it is not the source (--reference-model)."""
    sets = set_names(evaluate)
    ref = "4-bit" if reference is None else reference
    lines = [
        "# E3: two precisions, drift from the 4-bit model" if reference is None else f"# E3: two precisions, drift from {reference}",
        "",
        f"Mean over evaluated requests of each set (± std across requests). KL({ref} ‖ variant) in nats per answer token;",
        "top-1 = share of answer positions where both models rank the same token first; nll = mean negative",
        "log-likelihood of the recorded answer (the 4-bit model's own: see the `4-bit` row)." if reference is None
        else "log-likelihood of the recorded answer (recorded by the 4-bit model, a variant here).",
        "Bits per weight are for the expert tables only (scales and offsets included).",
        "",
    ]
    for metric, fmt in (("kl", "{:.3f}"), ("top1", "{:.3f}"), ("nll", "{:.3f}")):
        lines += [f"## {metric}", "", "| variant | bits/weight | " + " | ".join(sets) + " |", "|---|---|" + "---|" * len(sets)]
        for result in results:
            cells = []
            for name in sets:
                values = [v[metric] for k, v in result["requests"].items() if k.startswith(name + "/")]
                cells.append(f"{fmt.format(np.mean(values))} ± {fmt.format(np.std(values))}" if values else "—")
            lines.append(f"| {result['variant']} | {result['bits_per_weight']:.2f} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, nargs="+", help="run folder(s) of scripts/record.py, same model and revision")
    parser.add_argument("--sets", nargs="+", default=None, help="load only requests of these sets (default: every set in the runs)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[16, 32, 8])
    parser.add_argument("--limit", type=int, default=None, help="evaluate only this many requests per set")
    parser.add_argument("--pick", type=int, default=None, help="per set, the first N requests pick the masks (default: half)")
    parser.add_argument("--only", nargs="+", default=None, help="run only variants whose name starts with one of these")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--topk", type=int, default=128, help="source tokens kept per answer position")
    parser.add_argument("--reload", action="store_true", help="load the model afresh for every variant (large models)")
    parser.add_argument("--kinds", nargs="+", default=["set", "all-sets", "random"], choices=KINDS)
    parser.add_argument("--cold-bits", type=int, nargs="+", default=[2], help="bits of the cold experts; 0 removes them")
    parser.add_argument("--no-uniform", action="store_true", help="skip the all-3bit / all-2bit variants")
    parser.add_argument("--sensitivity", type=Path, default=None, help=".npz from scripts/sensitivity.py (kinds fs, s)")
    parser.add_argument("--mask-sets", nargs="+", default=None, help="build set masks for these sets only (default: every loaded set)")
    parser.add_argument("--own-only", action="store_true", help="score a set's mask on that set's requests only")
    parser.add_argument("--eval-sets", nargs="+", default=None, help="evaluate only requests of these sets")
    parser.add_argument("--min-free-gb", type=float, default=0, help="before each reload, wait for this much free disk (swap room)")
    parser.add_argument("--keep", nargs="+", default=None, metavar="LAYER:EXPERT", help="experts every mask must hold (e.g. Qwen3-30B-A3B's super experts 1:68 2:92 3:82, arXiv 2507.23279)")
    parser.add_argument("--keep-label", default="keep", help="suffix of the mask names with --keep")
    parser.add_argument("--variant-model", nargs=2, action="append", default=[], metavar=("NAME", "PATH"),
                        help="also score another checkpoint of the same model (e.g. its oQ quantization) as the variant NAME")
    parser.add_argument("--reference-model", default=None, help="take the reference from this checkpoint (repo or folder), not the source")
    parser.add_argument("--reference-revision", default=None, help="revision of --reference-model")
    parser.add_argument("--reference-only", action="store_true", help="compute the missing reference files and stop")
    parser.add_argument("--extra-masks", type=Path, default=None, help="JSON {name: per-layer expert lists}, scored as 4/c masks")
    parser.add_argument("--eval-skip", type=int, default=0, help="leave out the first N evaluated requests of each set")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load

    from expert_mask.disk import wait_for_free_disk
    from expert_mask.mixed import apply_variant, expert_layers, expert_size, num_experts

    run_metas = [json.loads((run / "meta.json").read_text()) for run in args.run]
    run_meta = run_metas[0]
    if any((m["model"], m["revision"]) != (run_meta["model"], run_meta["revision"]) for m in run_metas):
        raise SystemExit("the runs were recorded with different models or revisions")
    requests = load_requests(args.run, args.sets)
    names = set_names(requests)
    if args.mask_sets is None:
        args.mask_sets = names
    missing_sets = [name for name in args.mask_sets + (args.eval_sets or []) if name not in names]
    if missing_sets:
        raise SystemExit(f"no requests of {missing_sets} in the runs (sets there: {names})")
    pick, evaluate = split(requests, args.pick)
    if args.eval_skip:
        evaluate = [r for name in names for r in [x for x in evaluate if x["set"] == name][args.eval_skip :]]
    if args.limit:
        evaluate = [r for name in names for r in [x for x in evaluate if x["set"] == name][: args.limit]]
    if args.eval_sets:
        evaluate = [r for r in evaluate if r["set"] in args.eval_sets]
    sensitivity = load_sensitivity(args.sensitivity) if args.sensitivity else None
    if {"fs", "s"} & set(args.kinds) and sensitivity is None:
        raise SystemExit("kinds fs and s need --sensitivity")

    if args.reference_only and not args.reference_model:
        raise SystemExit("--reference-only needs --reference-model")
    model, _ = load(run_meta["model"], revision=run_meta["revision"], lazy=args.reload or args.reference_only)
    layers = expert_layers(model)
    total = num_experts(layers[0][2])
    layer_numbers = [layer for layer, _, _ in layers]
    plans = variants(
        pick, args.budgets, total, len(layers), args.seed, args.kinds, args.cold_bits, not args.no_uniform, sensitivity, args.mask_sets,
        parse_keep(args.keep) if args.keep else None, args.keep_label,
    )
    if args.extra_masks:
        for name, mask in json.loads(args.extra_masks.read_text()).items():
            if len(mask) != len(layer_numbers) or len({len(row) for row in mask}) != 1:
                raise SystemExit(f"--extra-masks {name}: not one list of the same length per expert layer")
            plans += [(f"4/{cold} hot={len(mask[0])} mask={name}", 4, cold, mask) for cold in args.cold_bits]
    if sensitivity is not None and sensitivity["layers"] != layer_numbers:
        raise SystemExit("the sensitivity file is for other layers")
    del layers  # holds the original expert modules; --reload must be able to free them
    if args.only:
        plans = [p for p in plans if p[0].startswith(tuple(args.only))]

    args.out.mkdir(parents=True, exist_ok=True)
    # Later calls add masks to the same meta.json, so gsm8k_eval.py finds every mask in one place.
    meta_path = args.out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.setdefault("calls", []).append({"argv": sys.argv[1:], "budgets": args.budgets})
    meta.update(
        {
            "run": str(args.run[0]) if len(args.run) == 1 else [str(run) for run in args.run],
            "model": run_meta["model"],
            "revision": run_meta["revision"],
            "pick": [r["id"] for r in pick],
            "evaluate": meta.get("evaluate", [r["id"] for r in evaluate]),
            "seed": args.seed,
            "topk": args.topk,
            "reference": ({"model": args.reference_model, "revision": args.reference_revision}
                          if args.reference_model else {"model": run_meta["model"], "revision": run_meta["revision"]}),
            "masks": {**meta.get("masks", {}), **{name: mask for name, _, _, mask in plans if mask is not None}},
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

    # The source model's top tokens per answer position live on disk, so memory holds one request
    # at a time and a restart does not recompute them.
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
    ref_model = model
    if args.reference_model and missing:
        ref_model, _ = load(args.reference_model, revision=args.reference_revision, lazy=True)
        vocab = getattr(getattr(model, "args", None), "vocab_size", None)
        if vocab is not None and getattr(ref_model.args, "vocab_size", vocab) != vocab:
            raise SystemExit(f"{args.reference_model}: another vocabulary than the recorded model")
    for request in missing:
        logprobs = answer_logprobs(ref_model, request["trace"])
        values, indices = top_tokens(logprobs, args.topk)
        answer = answers[request["id"]]
        nll = -mx.take_along_axis(logprobs, answer[:, None], axis=-1)[:, 0]
        tmp = ref_path(request["id"]).with_suffix(".tmp.npz")
        np.savez(tmp, values=np.array(values), indices=np.array(indices), nll=np.array(nll))
        tmp.rename(ref_path(request["id"]))
    if ref_model is not model:
        del ref_model
        gc.collect()
        mx.clear_cache()
    if args.reference_only:
        print(f"reference: {len(evaluate)} requests ({len(missing)} computed now, {time.time() - start:.0f} s) from "
              f"{args.reference_model}; --reference-only: no variant scored", flush=True)
        return
    source = expert_size(model)
    print(
        f"reference: {len(evaluate)} requests ({len(missing)} computed now, {time.time() - start:.0f} s), "
        f"{sum(len(a) for a in answers.values())} answer tokens; experts {source['bits_per_weight']:.2f} bits/weight",
        flush=True,
    )
    if "4-bit" not in done and args.reference_model:
        # the source is a variant like the others here: scored against the other reference
        ref_rows = {}
        for request in evaluate:
            ref = reference(request["id"])
            row = score(ref["values"], ref["indices"], answer_logprobs(model, request["trace"]), answers[request["id"]])
            ref_rows[request["id"]] = {**row, "topk_mass": mx.exp(ref["values"].astype(mx.float32)).sum(axis=-1).mean().item(),
                                       "reference_nll": ref["nll"].mean().item()}
        mass = np.mean([row["topk_mass"] for row in ref_rows.values()])
        kl = "  ".join(f"{s} {np.mean([v['kl'] for k, v in ref_rows.items() if k.startswith(s + '/')]):.3f}"
                       for s in names if any(k.startswith(s + "/") for k in ref_rows))
        print(f"4-bit against {args.reference_model}: KL {kl}; top-{args.topk} of the reference hold {mass:.4f} of its probability", flush=True)
        line = {"variant": "4-bit", "bits_per_weight": source["bits_per_weight"], "bytes": source["bytes"], "requests": ref_rows}
        with results_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
        done["4-bit"] = line
    if "4-bit" not in done:
        ref_rows = {}
        for request_id, answer in answers.items():
            ref = reference(request_id)
            ref_rows[request_id] = {
                "kl": 0.0,
                "top1": 1.0,
                "nll": ref["nll"].mean().item(),
                "greedy_agrees": (ref["indices"][:, 0] == answer).mean().item(),
                "topk_mass": mx.exp(ref["values"].astype(mx.float32)).sum(axis=-1).mean().item(),
            }
        agree = np.mean([row["greedy_agrees"] for row in ref_rows.values()])
        mass = np.mean([row["topk_mass"] for row in ref_rows.values()])
        print(f"teacher-forced top token = recorded token in {agree:.4f}; top-{args.topk} hold {mass:.4f} of the probability", flush=True)
        line = {"variant": "4-bit", "bits_per_weight": source["bits_per_weight"], "bytes": source["bytes"], "requests": ref_rows}
        with results_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
        done["4-bit"] = line

    pristine = True  # the model in memory is the source model
    for index, (name, hot_bits, cold_bits, mask) in enumerate(plans, 1):
        if name in done:
            continue
        t0 = time.time()
        hot = dict(zip(layer_numbers, mask)) if mask is not None else {layer: [] for layer in layer_numbers}
        if args.reload and not pristine:
            del model, restore
            gc.collect()
            mx.clear_cache()
            wait_for_free_disk(args.min_free_gb)
            model, _ = load(run_meta["model"], revision=run_meta["revision"], lazy=True)
        mx.reset_peak_memory()
        restore = apply_variant(model, hot, hot_bits, cold_bits, keep=not args.reload)
        pristine = not args.reload
        size = expert_size(model)
        rows = {}
        owner = own_set(name) if args.own_only else None
        for request in evaluate:
            if owner is not None and request["set"] != owner:
                continue
            logprobs = answer_logprobs(model, request["trace"])
            ref = reference(request["id"])
            rows[request["id"]] = score(ref["values"], ref["indices"], logprobs, answers[request["id"]])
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

    # Other checkpoints of the same model (v0.7: oQ quantizations), scored on the same requests against the same
    # reference. The source model is dropped first: the reference is on disk and two models need not fit together.
    source_vocab = getattr(getattr(model, "args", None), "vocab_size", None)
    if any(name not in done for name, _ in args.variant_model):
        del model
        gc.collect()
        mx.clear_cache()
    for name, path in args.variant_model:
        if name in done:
            continue
        t0 = time.time()
        wait_for_free_disk(args.min_free_gb)
        mx.reset_peak_memory()
        variant, _ = load(path, lazy=True)
        if source_vocab is not None and getattr(variant.args, "vocab_size", source_vocab) != source_vocab:
            raise SystemExit(f"{path}: another vocabulary than the recorded model")
        size = expert_size(variant)
        total = sum(v.nbytes for _, v in tree_flatten(variant.parameters()))
        rows = {}
        for request in evaluate:
            logprobs = answer_logprobs(variant, request["trace"])
            ref = reference(request["id"])
            rows[request["id"]] = score(ref["values"], ref["indices"], logprobs, answers[request["id"]])
        line = {"variant": name, "source": str(path), "bits_per_weight": size["bits_per_weight"], "bytes": size["bytes"],
                "model_bytes": total, "requests": rows, "seconds": round(time.time() - t0, 1)}
        with results_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
        done[name] = line
        del variant
        gc.collect()
        mx.clear_cache()
        print(f"{name}: {size['bits_per_weight']:.2f} bits/weight in the experts, {total / 1e9:.2f} GB in all, {time.time() - t0:.0f} s, "
              f"peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)

    (args.out / "report.md").write_text(summarize(list(done.values()), evaluate if not args.eval_sets else [r for r in requests if r["id"] in meta["evaluate"]],
                                                  args.reference_model))
    print(f"done: {args.out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
