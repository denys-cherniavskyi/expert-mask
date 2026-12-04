"""E3: memory and generation speed of two-precision variants, batch 1, on this machine.

    python scripts/speed_eval.py --masks runs/2026-11-26_e3_kl/meta.json --out runs/2026-11-26_e3_speed \\
        --variants 4-bit all-2bit "4/2 hot=16 mask=set:gsm8k"

For each variant the model is loaded fresh and its expert layers are replaced without keeping
the originals, so memory is that of the variant alone. Then, per prompt: prefill, and greedy
decoding of --tokens tokens without stopping at EOS (same length for every variant), timed
separately; one untimed warm-up prompt first. Prompts: the first --n prompts of each given
prompt file, after its first --skip (e.g. --skip 25 --n 25: the 25 evaluated agent prompts of runs/2026-11-26_qwen).
Memory = MLX active memory after loading (weights) and peak during the run. Per prompt, prefill_s is the time to the
first token (prefill and its argmax) and decode_s the time of the other --tokens - 1 tokens.

Appends one line per variant to <out>/speed.jsonl.
"""

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--prompts", type=Path, nargs="+", default=[ROOT / "data/prompts/gsm8k.jsonl", ROOT / "data/prompts/agent.jsonl"])
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--skip", type=int, default=0, help="skip the first N prompts of each file")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--min-free-gb", type=float, default=0, help="before each load, wait for this much free disk (swap room)")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    from expert_mask.disk import wait_for_free_disk
    from expert_mask.mixed import apply_variant, expert_layers, expert_size
    from gsm8k_eval import spec
    from record import encode

    meta = json.loads(args.masks.read_text())
    items = []
    for path in args.prompts:
        items += [json.loads(line) for line in path.read_text().splitlines()][args.skip : args.skip + args.n]
    args.out.mkdir(parents=True, exist_ok=True)

    def run(model, ids):
        cache = make_prompt_cache(model)
        t0 = time.perf_counter()
        logits = None
        for start in range(0, len(ids), 512):
            logits = model(mx.array([ids[start : start + 512]]), cache=cache)
            mx.eval(logits)
        token = mx.argmax(logits[:, -1], axis=-1)
        mx.eval(token)
        t1 = time.perf_counter()
        for _ in range(args.tokens - 1):
            token = mx.argmax(model(token[:, None], cache=cache)[:, -1], axis=-1)
            mx.async_eval(token)
        mx.eval(token)
        t2 = time.perf_counter()
        return t1 - t0, t2 - t1

    for name in args.variants:
        gc.collect()
        mx.clear_cache()
        wait_for_free_disk(args.min_free_gb)
        mx.reset_peak_memory()
        # lazily: a variant reads the source experts one layer at a time, so memory never holds two models
        model, tokenizer = load(meta["model"], revision=meta["revision"], lazy=True)
        plan = spec(name, meta.get("masks", {}))
        if plan is not None:
            hot_bits, cold_bits, mask = plan
            layers = [layer for layer, _, _ in expert_layers(model)]
            hot = dict(zip(layers, mask)) if mask is not None else {layer: [] for layer in layers}
            apply_variant(model, hot, hot_bits, cold_bits, keep=False)  # originals dropped
        mx.eval(model.parameters())
        mx.clear_cache()
        weights_gb = mx.get_active_memory() / 1e9
        size = expert_size(model)
        prompts = [encode(tokenizer, item) for item in items]
        run(model, prompts[0])  # warm-up
        mx.reset_peak_memory()
        rows = []
        for item, ids in zip(items, prompts):
            prefill, decode = run(model, ids)
            rows.append({"id": item["id"], "prompt": len(ids), "prefill_tps": len(ids) / prefill, "decode_tps": (args.tokens - 1) / decode,
                         "prefill_s": prefill, "decode_s": decode})
        line = {
            "variant": name,
            "masks_file": str(args.masks),
            "bits_per_weight": size["bits_per_weight"],
            "expert_gb": size["bytes"] / 1e9,
            "weights_gb": weights_gb,
            "peak_gb": mx.get_peak_memory() / 1e9,
            "decode_tokens": args.tokens,
            "machine": platform.machine(),
            "mlx": mx.__version__,
            "prompts": rows,
        }
        with (args.out / "speed.jsonl").open("a") as f:
            f.write(json.dumps(line) + "\n")
        by_set = {}
        for row in rows:
            by_set.setdefault(row["id"].split("/")[0], []).append(row)
        cells = "; ".join(
            f"{s}: prefill {sum(r['prefill_tps'] for r in rs) / len(rs):.0f} tok/s, decode {sum(r['decode_tps'] for r in rs) / len(rs):.1f} tok/s"
            for s, rs in by_set.items()
        )
        print(f"{name}: experts {size['bytes'] / 1e9:.2f} GB, all weights {weights_gb:.2f} GB; {cells}", flush=True)
        del model
        mx.clear_cache()


if __name__ == "__main__":
    main()
