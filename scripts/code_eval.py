"""Accuracy of two-precision variants on code: HumanEval and MBPP problems the masks never saw.

    python scripts/code_eval.py --task humaneval --masks runs/2026-11-26_qwen_e3_kl/meta.json --out <dir> \\
        --reload --batch 16 --variants 4-bit all-3bit "4/2 hot=64 mask=set:humaneval"
    python scripts/code_eval.py --check-references --out <dir>     # the checker on the reference solutions, no model

Problems: data/eval/{humaneval,mbpp}.jsonl (scripts/build_code_eval.py; disjoint from the 50 recorded prompts of each
set that built and scored the masks). Zero-shot, the prompt as the user turn of the chat template (the template the
masks were picked on), greedy, batched with mlx-lm's batch_generate as in scripts/gsm8k_eval.py, up to 1024 new
tokens. The answer is checked by expert_mask/code_check.py: the code is run with the set's tests in a sandboxed
process; right = exit 0 within 10 s.

Variant names as in kl_eval.py and gsm8k_eval.py. Writes <out>/<variant>.jsonl (id, passed, reason, generated,
hit_max_tokens, text) and appends a summary line per variant to <out>/summary.jsonl. A complete variant is skipped.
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

from expert_mask import code_check  # noqa: E402

spec_ = importlib.util.spec_from_file_location("gsm8k_eval", ROOT / "scripts" / "gsm8k_eval.py")
ge = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(ge)


def file_of(name):
    return name.replace("/", "-").replace(" ", "_").replace(":", "-").replace("=", "") + ".jsonl"


def check_references(out):
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for task in ("humaneval", "mbpp"):
        items = [json.loads(line) for line in (ROOT / "data" / "eval" / f"{task}.jsonl").read_text().splitlines()]
        texts = [f"```python\n{item['reference']}\n```" for item in items]
        results = code_check.check_all(task, items, texts)
        failed = [(item["id"], reason) for item, (ok, reason) in zip(items, results) if not ok]
        lines.append(f"{task}: the reference solution passes on {len(items) - len(failed)} of {len(items)} problems")
        lines += [f"  fails: {item_id} ({reason})" for item_id, reason in failed]
    (out / "references.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("humaneval", "mbpp"))
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=0, help="prompts per batch_generate call (0: all at once); bounds its memory")
    parser.add_argument("--reload", action="store_true", help="load the model afresh for every variant (large models)")
    parser.add_argument("--min-free-gb", type=float, default=0, help="before each reload, wait for this much free disk (swap room)")
    parser.add_argument("--check-references", action="store_true")
    args = parser.parse_args()
    if args.check_references:
        check_references(args.out)
        return
    if not (args.task and args.masks and args.variants):
        parser.error("--task, --masks and --variants are needed")

    import mlx.core as mx
    from mlx_lm import batch_generate, load

    from expert_mask import batching

    from expert_mask.disk import wait_for_free_disk
    from expert_mask.mixed import apply_variant, expert_layers, expert_size
    from record import encode

    meta = json.loads(args.masks.read_text())
    items = [json.loads(line) for line in (ROOT / "data" / "eval" / f"{args.task}.jsonl").read_text().splitlines()]
    model, tokenizer = load(meta["model"], revision=meta["revision"], lazy=args.reload)
    prompts = [encode(tokenizer, item) for item in items]
    layer_numbers = [layer for layer, _, _ in expert_layers(model)]
    args.out.mkdir(parents=True, exist_ok=True)

    pristine = True
    for name in args.variants:
        path = args.out / file_of(name)
        if path.exists() and len(path.read_text().splitlines()) == len(items):
            print(f"{name}: done before, skipped", flush=True)
            continue
        plan = ge.spec(name, meta.get("masks", {}))
        restore = None
        if args.reload and not pristine:
            del model
            gc.collect()
            mx.clear_cache()
            wait_for_free_disk(args.min_free_gb)
            model, _ = load(meta["model"], revision=meta["revision"], lazy=True)
            pristine = True
        if plan is not None:
            hot_bits, cold_bits, mask = plan
            hot = dict(zip(layer_numbers, mask)) if mask is not None else {layer: [] for layer in layer_numbers}
            restore = apply_variant(model, hot, hot_bits, cold_bits, keep=not args.reload)
            pristine = not args.reload
        size = expert_size(model)
        t0 = time.time()
        texts, token_ids, stats = batching.generate(
            batch_generate, model, tokenizer, prompts, max_tokens=args.max_tokens, batch=args.batch, chunk=args.chunk
        )
        seconds = time.time() - t0
        if restore is not None:
            restore()
        mx.clear_cache()
        results = code_check.check_all(args.task, items, texts)
        rows = [
            {"id": item["id"], "passed": ok, "reason": reason, "generated": len(ids), "hit_max_tokens": len(ids) >= args.max_tokens, "text": text}
            for item, text, ids, (ok, reason) in zip(items, texts, token_ids, results)
        ]
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        accuracy = sum(r["passed"] for r in rows) / len(rows)
        summary = {
            "variant": name, "task": args.task, "problems": len(rows), "first": items[0]["id"], "accuracy": accuracy,
            "bits_per_weight": size["bits_per_weight"], "seconds": round(seconds, 1),
            "generated_tokens": sum(r["generated"] for r in rows), "hit_max_tokens": sum(r["hit_max_tokens"] for r in rows),
            "max_tokens": args.max_tokens, "generation_tps": stats.generation_tps,
            "peak_memory_gb": stats.peak_memory, "batch": args.batch, "chunk": args.chunk,
        }
        with (args.out / "summary.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")
        print(
            f"{name}: {accuracy:.3f} on {len(rows)} {args.task} problems, {size['bits_per_weight']:.2f} bits/weight, "
            f"{seconds / 60:.1f} min, {stats.generation_tps:.0f} tok/s in batch, {summary['hit_max_tokens']} cut at {args.max_tokens} tokens",
            flush=True,
        )


if __name__ == "__main__":
    main()
