"""Accuracy of squeeze-and-drop variants (expert_mask/tiers.py) on MATH or code, in the files of the other variants.

    python scripts/tiers_acc.py --task math --tiers runs/2026-11-27_qwen_tiers_math_kl/meta.json \\
        --out runs/2026-11-27_qwen_math_acc2048 --start 0 --end 200 --max-tokens 2048 --reload \\
        --variants "4/2/0 hot=72 warm=24 mask=set:math+se"
    python scripts/tiers_acc.py --task humaneval --tiers runs/2026-11-27_qwen_tiers_kl/meta.json \\
        --out runs/2026-11-27_qwen_code/humaneval --reload --variants "4/2/0 hot=72 warm=24 mask=set:humaneval+se"

The hot and warm experts of each variant come from the "tiers" entry of a scripts/tiers_kl.py meta.json (masks from
the pick half of the records). Generation, batching and scoring are those of scripts/gsm8k_eval.py (--task math:
data/eval/math.jsonl rows --start..--end-1, the boxed answer) and scripts/code_eval.py (--task humaneval / mbpp: the
code run against the tests in a sandbox), and the rows and the summary line have their formats, so
scripts/math_summary.py and scripts/code_summary.py read them with the other variants.
"""

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("math", "humaneval", "mbpp"), required=True)
    parser.add_argument("--tiers", type=Path, required=True, help="meta.json of a tiers_kl.py run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None, help="default: 2048 for math, 1024 for code")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=0, help="prompts per batch_generate call (0: all at once); bounds its memory")
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=0)
    args = parser.parse_args()
    ge = module("gsm8k_eval")
    from expert_mask import code_check

    meta = json.loads(args.tiers.read_text())
    missing = [v for v in args.variants if v not in meta.get("tiers", {})]
    if missing:
        raise SystemExit(f"no tiers for {missing} in {args.tiers}")
    code = args.task != "math"
    max_tokens = args.max_tokens or (1024 if code else 2048)
    path = ROOT / "data" / "eval" / f"{args.task}.jsonl"
    items = [json.loads(line) for line in path.read_text().splitlines()][args.start : args.end]

    import mlx.core as mx
    from mlx_lm import batch_generate, load

    from expert_mask import batching

    from expert_mask.disk import wait_for_free_disk
    from expert_mask.mixed import expert_layers, expert_size
    from expert_mask.tiers import apply_tiers
    from record import encode

    model, tokenizer = load(meta["model"], revision=meta["revision"], lazy=args.reload)
    prompts = [encode(tokenizer, item) for item in items]
    layer_numbers = [layer for layer, _, _ in expert_layers(model)]
    args.out.mkdir(parents=True, exist_ok=True)
    pristine = True
    for name in args.variants:
        out = args.out / (name.replace("/", "-").replace(" ", "_").replace(":", "-").replace("=", "") + ".jsonl")
        if out.exists() and len(out.read_text().splitlines()) == len(items):
            print(f"{name}: done before, skipped", flush=True)
            continue
        if args.reload and not pristine:
            del model
            gc.collect()
            mx.clear_cache()
            wait_for_free_disk(args.min_free_gb)
            model, _ = load(meta["model"], revision=meta["revision"], lazy=True)
        tiers = meta["tiers"][name]
        restore = apply_tiers(model, dict(zip(layer_numbers, tiers["hot"])), dict(zip(layer_numbers, tiers["warm"])), keep=not args.reload)
        pristine = not args.reload
        size = expert_size(model)
        t0 = time.time()
        texts, token_ids, stats = batching.generate(batch_generate, model, tokenizer, prompts, max_tokens=max_tokens, batch=args.batch, chunk=args.chunk)
        seconds = time.time() - t0
        restore()
        mx.clear_cache()
        if code:
            results = code_check.check_all(args.task, items, texts)
            rows = [
                {"id": item["id"], "passed": ok, "reason": reason, "generated": len(ids), "hit_max_tokens": len(ids) >= max_tokens, "text": text}
                for item, text, ids, (ok, reason) in zip(items, texts, token_ids, results)
            ]
            right = [r["passed"] for r in rows]
        else:
            rows = [ge.score("math", item, text, len(ids), max_tokens) for item, text, ids in zip(items, texts, token_ids)]
            right = [r["correct"] for r in rows]
        with out.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = {
            "variant": name, "problems": len(rows), "first": items[0]["id"], "accuracy": sum(right) / len(rows),
            "bits_per_weight": size["bits_per_weight"], "seconds": round(seconds, 1), "generated_tokens": sum(r["generated"] for r in rows),
            "hit_max_tokens": sum(r["generated"] >= max_tokens for r in rows), "generation_tps": stats.generation_tps,
            "peak_memory_gb": stats.peak_memory, "batch": args.batch, "chunk": args.chunk, "task": args.task, "max_tokens": max_tokens,
        }
        if not code:
            summary["no_answer"] = sum(r["answer"] is None for r in rows)
        with (args.out / "summary.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")
        print(
            f"{name}: {summary['accuracy']:.3f} on {len(rows)} {args.task} problems, {size['bits_per_weight']:.2f} bits/weight, "
            f"{seconds / 60:.1f} min, {stats.generation_tps:.0f} tok/s in batch, {summary['hit_max_tokens']} cut at {max_tokens} tokens",
            flush=True,
        )


if __name__ == "__main__":
    main()
