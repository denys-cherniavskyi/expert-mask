"""E3: accuracy of two-precision variants on problems the masks never saw, GSM8K or MATH.

    python scripts/gsm8k_eval.py --masks runs/2026-11-26_e3_kl/meta.json --out runs/2026-11-26_e3_gsm8k \\
        --variants 4-bit all-2bit "4/2 hot=16 mask=set:gsm8k" "4/2 hot=16 mask=random"
    python scripts/gsm8k_eval.py --task math --masks <kl run>/meta.json --out <dir> --end 300 --variants 4-bit

Zero-shot, the problem as the user turn of the chat template, greedy, batched with mlx-lm's
batch_generate (the same batching for every variant).

--task gsm8k (default): data/eval/gsm8k.jsonl rows --start..--end-1 (default 50..349; rows 0-49
were recorded and picked the masks), up to 512 new tokens. The answer is the last \\boxed{...} if
there is one, else the last number of the text; it counts as right when it equals the gold number.

--task math: data/eval/math.jsonl (MATH level 5, scripts/build_math.py; disjoint from the recorded
prompts, so the default range is every row), up to 1024 new tokens. Why 1024: on GSM8K Qwen's
answers average 253 tokens and 512 cut 5% of them (runs/2026-11-26_qwen_e3_gsm8k); level-5 MATH
solutions are several times longer, so 512 would cut most. 1024 is what the Open LLM Leaderboard v2
uses for MATH level 5 (lm-eval leaderboard/math: greedy, max_gen_toks 1024), and each doubling
doubles the cost of the long answers. A cut answer usually has no box and counts as wrong; every
row records `hit_max_tokens`, so such losses can be told apart from wrong final answers. The answer
is the last \\boxed{...}, checked against the gold one by expert_mask/math_answer.py (normal form,
numbers, sympy with a time limit).

Variant names as in kl_eval.py: "4-bit" (the source), "all-3bit" / "all-2bit" (every expert
requantized), or a "4/c hot=..." name (c = 0: cold experts removed) whose mask is read from the
--masks file (any meta.json with "model" and "revision" will do for the 4-bit and all-* variants).

Writes <out>/<variant>.jsonl (one line per problem) and appends a summary line per variant to
<out>/summary.jsonl. A variant whose file is complete is skipped. GSM8K rows: id, gold, answer
(number), correct, generated (tokens), text. MATH rows add hit_max_tokens, and their answer is the
boxed string; MATH summaries add task, max_tokens and no_answer (rows without a box).
"""

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def extract(text):
    boxed = BOXED.findall(text)
    numbers = NUMBER.findall(boxed[-1] if boxed else text)
    if not numbers:
        return None
    try:
        return float(numbers[-1].replace(",", ""))
    except ValueError:
        return None


def correct(text, gold):
    value = extract(text)
    return value is not None and abs(value - float(gold)) < 1e-6


TASKS = {
    "gsm8k": {"data": ROOT / "data" / "eval" / "gsm8k.jsonl", "start": 50, "end": 350, "max_tokens": 512},
    "math": {"data": ROOT / "data" / "eval" / "math.jsonl", "start": 0, "end": None, "max_tokens": 1024},
}


def score(task, item, text, generated, max_tokens):
    """One output row; the GSM8K row keeps the format of the first runs."""
    if task == "gsm8k":
        return {"id": item["id"], "gold": item["gold"], "answer": extract(text), "correct": correct(text, item["gold"]), "generated": generated, "text": text}
    from expert_mask.math_answer import extract as boxed, is_equiv

    answer = boxed(text)
    return {
        "id": item["id"],
        "gold": item["gold"],
        "answer": answer,
        "correct": is_equiv(answer, item["gold"]),
        "generated": generated,
        "hit_max_tokens": generated >= max_tokens,
        "text": text,
    }


def spec(name, masks):
    """-> (hot_bits, cold_bits, per-layer hot experts) or None for the source model."""
    if name == "4-bit":
        return None
    if name.startswith("all-") and name.endswith("bit"):
        bits = int(name[4:-3])
        return bits, bits, None
    if name not in masks:
        raise SystemExit(f"no mask for {name!r} in the masks file")
    hot_bits, cold_bits = (int(b) for b in name.split()[0].split("/"))
    return hot_bits, cold_bits, masks[name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks", type=Path, required=True, help="meta.json of a kl_eval.py run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=[])
    parser.add_argument("--variant-model", nargs=2, action="append", default=[], metavar=("NAME", "PATH"),
                        help="also score another checkpoint of the same model (e.g. its oQ quantization) as the variant NAME")
    parser.add_argument("--task", choices=sorted(TASKS), default="gsm8k")
    parser.add_argument("--data", "--problems", dest="data", type=Path, default=None, help="eval file (default: the task's)")
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None, help="default: 512 for gsm8k, 1024 for math (see the module doc)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--reload", action="store_true", help="load the model afresh for every variant (large models)")
    parser.add_argument("--min-free-gb", type=float, default=0, help="before each reload, wait for this much free disk (swap room)")
    args = parser.parse_args()
    for key, value in TASKS[args.task].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    os.environ["HF_HUB_OFFLINE"] = "1"

    import mlx.core as mx
    from mlx_lm import batch_generate, load

    from expert_mask.mixed import apply_variant, expert_layers, expert_size
    from expert_mask.disk import wait_for_free_disk
    from record import encode

    meta = json.loads(args.masks.read_text())
    problems = [json.loads(line) for line in args.data.read_text().splitlines()][args.start : args.end]
    model, tokenizer = load(meta["model"], revision=meta["revision"], lazy=args.reload)
    prompts = [encode(tokenizer, item) for item in problems]
    layer_numbers = [layer for layer, _, _ in expert_layers(model)]
    args.out.mkdir(parents=True, exist_ok=True)

    pristine = True  # the model in memory is the source model
    loaded_foreign = False
    foreign = dict(args.variant_model)  # NAME -> checkpoint of another quantization of the same model
    for name in args.variants + list(foreign):
        path = args.out / (name.replace("/", "-").replace(" ", "_").replace(":", "-").replace("=", "") + ".jsonl")
        if path.exists() and len(path.read_text().splitlines()) == len(problems):
            print(f"{name}: done before, skipped", flush=True)
            continue
        plan = None if name in foreign else spec(name, meta.get("masks", {}))
        restore = None
        if name in foreign:
            del model
            gc.collect()
            mx.clear_cache()
            wait_for_free_disk(args.min_free_gb)
            model, _ = load(foreign[name], lazy=True)
            pristine = False  # the next variant needs the source again, with or without --reload
        elif not pristine and (args.reload or loaded_foreign):
            del model
            gc.collect()
            mx.clear_cache()
            wait_for_free_disk(args.min_free_gb)
            model, _ = load(meta["model"], revision=meta["revision"], lazy=True)
            pristine = True
        loaded_foreign = name in foreign
        if plan is not None:
            hot_bits, cold_bits, mask = plan
            hot = dict(zip(layer_numbers, mask)) if mask is not None else {layer: [] for layer in layer_numbers}
            restore = apply_variant(model, hot, hot_bits, cold_bits, keep=not args.reload)
            pristine = not args.reload
        size = expert_size(model)
        t0 = time.time()
        response = batch_generate(
            model, tokenizer, prompts, max_tokens=args.max_tokens, return_token_ids=True, completion_batch_size=args.batch
        )
        seconds = time.time() - t0
        if restore is not None:
            restore()
        mx.clear_cache()
        rows = [score(args.task, item, text, len(ids), args.max_tokens) for item, text, ids in zip(problems, response.texts, response.token_ids)]
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        accuracy = sum(r["correct"] for r in rows) / len(rows)
        summary = {
            "variant": name,
            "problems": len(rows),
            "first": problems[0]["id"],
            "accuracy": accuracy,
            "bits_per_weight": size["bits_per_weight"],
            "seconds": round(seconds, 1),
            "generated_tokens": sum(r["generated"] for r in rows),
            "hit_max_tokens": sum(r["generated"] >= args.max_tokens for r in rows),
            "generation_tps": response.stats.generation_tps,
            "peak_memory_gb": response.stats.peak_memory,
            "batch": args.batch,
        }
        if args.task != "gsm8k":
            summary.update({"task": args.task, "max_tokens": args.max_tokens, "no_answer": sum(r["answer"] is None for r in rows)})
        with (args.out / "summary.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")
        print(
            f"{name}: {accuracy:.3f} on {len(rows)} problems, {size['bits_per_weight']:.2f} bits/weight, "
            f"{seconds / 60:.1f} min, {response.stats.generation_tps:.0f} tok/s in batch"
            + (f", {summary['hit_max_tokens']} cut at {args.max_tokens} tokens, {summary['no_answer']} without a box" if args.task != "gsm8k" else ""),
            flush=True,
        )


if __name__ == "__main__":
    main()
