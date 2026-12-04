"""MATH at 4096 tokens from a 2048-token run: every answer cut at 2048 is continued for up to 2048 more tokens.

    python scripts/math_continue.py --from runs/2026-11-27_qwen_math_more/200-399 runs/2026-11-27_qwen_math_more/400-599 \\
        --out runs/2026-12-01_qwen_math4096 --masks runs/2026-11-27_qwen_math_kl/meta.json \\
        --tiers runs/2026-11-27_qwen_tiers_math_kl/meta.json --reload --variants 4-bit all-3bit

Greedy decoding does not look ahead, so an answer that ended before 2048 tokens ends the same way under a cap of 4096;
only the cut ones need more tokens. Their prompt is the problem as before (record.encode) followed by the text of
their 2048 tokens, tokenized again (it gives back 2048 tokens for 685 of the 687 cut answers of the four variants of
prereg/math4096.md; each row records the count), and the variant continues it, greedy, batched with mlx-lm's
batch_generate (prompts read in steps of 512 tokens to bound memory). The continued answer is the old text and the
new one; it is scored as before (expert_mask/math_answer.py, last box) and counts as cut when the continuation used
all its tokens. As in every batched run, which prompts share a batch can move a greedy answer
(expert_mask/batching.py), so a continued answer is not bit for bit the one a single 4096-token run would give.

Variants: names of scripts/gsm8k_eval.py (4-bit, all-3bit, 4/c hot=..., masks from --masks) or of
scripts/tiers_acc.py (4/2/0 hot=H warm=W ..., from --tiers). Per variant, the rows of the --from folders in order;
writes <out>/<variant>.jsonl (every problem: the old row with "continued": false, or the continued one with
"continued": true, "prefix_tokens", "new_tokens") and a line in <out>/summary.jsonl. A complete file is skipped.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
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


def file_name(variant: str) -> str:
    return variant.replace("/", "-").replace(" ", "_").replace(":", "-").replace("=", "") + ".jsonl"


def old_rows(folders: list[Path], variant: str) -> list[dict]:
    rows = []
    for folder in folders:
        path = folder / file_name(variant)
        if not path.exists():
            raise SystemExit(f"{path}: no 2048-token answers of {variant}")
        rows += [json.loads(line) for line in path.read_text().splitlines()]
    return rows


def merge(ge, rows: list[dict], problems: dict, continued: dict, extra: int, cap: int) -> list[dict]:
    """The rows at the new cap: continued ones rescored on old + new text, the others as they were.

    continued: id -> (prefix token count, new text, new token count)."""
    out = []
    for row in rows:
        if row["id"] not in continued:
            out.append({**row, "continued": False})
            continue
        prefix, text, new = continued[row["id"]]
        merged = ge.score("math", problems[row["id"]], row["text"] + text, prefix + new, cap)
        merged.update({"hit_max_tokens": new >= extra, "continued": True, "prefix_tokens": prefix, "new_tokens": new})
        out.append(merged)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="sources", type=Path, nargs="+", required=True, help="folders of the 2048-token run, in order")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--masks", type=Path, required=True, help="meta.json of a kl_eval.py run (4-bit, all-*, 4/c variants)")
    parser.add_argument("--tiers", type=Path, default=None, help="meta.json of a tiers_kl.py run (4/2/0 variants)")
    parser.add_argument("--problems", type=Path, default=ROOT / "data/eval/math.jsonl")
    parser.add_argument("--old-cap", type=int, default=2048)
    parser.add_argument("--extra-tokens", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--prefill-step", type=int, default=512)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=0)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    ge = module("gsm8k_eval")

    import mlx.core as mx
    from mlx_lm import batch_generate, load

    from expert_mask.disk import wait_for_free_disk
    from expert_mask.mixed import apply_variant, expert_layers, expert_size
    from expert_mask.tiers import apply_tiers
    from record import encode

    meta = json.loads(args.masks.read_text())
    tiers_meta = json.loads(args.tiers.read_text()) if args.tiers else {}
    if tiers_meta and (tiers_meta["model"], tiers_meta["revision"]) != (meta["model"], meta["revision"]):
        raise SystemExit("--masks and --tiers are of different models")
    problems = {item["id"]: item for item in map(json.loads, args.problems.read_text().splitlines())}
    cap = args.old_cap + args.extra_tokens
    args.out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load(meta["model"], revision=meta["revision"], lazy=args.reload)
    layer_numbers = [layer for layer, _, _ in expert_layers(model)]
    pristine = True
    for name in args.variants:
        rows = old_rows(args.sources, name)
        path = args.out / file_name(name)
        if path.exists() and len(path.read_text().splitlines()) == len(rows):
            print(f"{name}: done before, skipped", flush=True)
            continue
        cut = [r for r in rows if r["hit_max_tokens"]]
        prompts, prefixes = [], []
        for row in cut:
            prefix = tokenizer.encode(row["text"], add_special_tokens=False)
            prompts.append(encode(tokenizer, problems[row["id"]]) + list(prefix))
            prefixes.append(len(prefix))
        if args.reload and not pristine:
            del model
            gc.collect()
            mx.clear_cache()
            wait_for_free_disk(args.min_free_gb)
            model, _ = load(meta["model"], revision=meta["revision"], lazy=True)
        restore = None
        if name.startswith("4/2/0 "):
            if name not in tiers_meta.get("tiers", {}):
                raise SystemExit(f"no tiers for {name!r} in --tiers")
            tiers = tiers_meta["tiers"][name]
            restore = apply_tiers(model, dict(zip(layer_numbers, tiers["hot"])), dict(zip(layer_numbers, tiers["warm"])), keep=not args.reload)
        else:
            plan = ge.spec(name, meta.get("masks", {}))
            if plan is not None:
                hot_bits, cold_bits, mask = plan
                hot = dict(zip(layer_numbers, mask)) if mask is not None else {layer: [] for layer in layer_numbers}
                restore = apply_variant(model, hot, hot_bits, cold_bits, keep=not args.reload)
        pristine = restore is None or not args.reload
        size = expert_size(model)
        mx.reset_peak_memory()
        t0 = time.time()
        texts, token_ids, stats = [], [], None
        if prompts:
            response = batch_generate(model, tokenizer, prompts, max_tokens=args.extra_tokens, return_token_ids=True,
                                      completion_batch_size=args.batch, prefill_batch_size=args.batch, prefill_step_size=args.prefill_step)
            texts, token_ids, stats = response.texts, response.token_ids, response.stats
        seconds = time.time() - t0
        if restore is not None:
            restore()
        mx.clear_cache()
        continued = {row["id"]: (n, text, len(ids)) for row, n, text, ids in zip(cut, prefixes, texts, token_ids)}
        merged = merge(ge, rows, problems, continued, args.extra_tokens, cap)
        with path.open("w") as f:
            for row in merged:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = {
            "variant": name, "problems": len(merged), "first": merged[0]["id"], "accuracy": sum(r["correct"] for r in merged) / len(merged),
            "accuracy_at_old_cap": sum(r["correct"] for r in rows) / len(rows), "continued": len(cut),
            "prefix_not_old_cap": sum(n != args.old_cap for n in prefixes), "bits_per_weight": size["bits_per_weight"],
            "seconds": round(seconds, 1), "new_tokens": sum(len(ids) for ids in token_ids),
            "hit_max_tokens": sum(r["hit_max_tokens"] for r in merged), "generation_tps": stats.generation_tps if stats else 0.0,
            "prompt_tps": stats.prompt_tps if stats else 0.0, "peak_memory_gb": stats.peak_memory if stats else 0.0, "batch": args.batch,
            "prefill_step": args.prefill_step, "task": "math", "old_max_tokens": args.old_cap, "max_tokens": cap,
            "no_answer": sum(r["answer"] is None for r in merged),
        }
        with (args.out / "summary.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"{name}: {summary['accuracy']:.3f} at {cap} tokens against {summary['accuracy_at_old_cap']:.3f} at {args.old_cap}, "
              f"{len(cut)} continued, {summary['hit_max_tokens']} still cut, {seconds / 60:.1f} min, "
              f"{summary['generation_tps']:.0f} tok/s, peak {summary['peak_memory_gb']:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
