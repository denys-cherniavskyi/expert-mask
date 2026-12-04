"""Record expert routing of an MoE model on a set of prompts.

    python scripts/record.py --model mlx-community/OLMoE-1B-7B-0125-Instruct-4bit \\
        --revision e23844197887b031e7ddddbb0b8959c5a6853a7b \\
        --prompts data/prompts/humaneval.jsonl --out runs/2026-11-26_olmoe_humaneval \\
        --max-tokens 512 --logits

Prompts: one JSON object per line with "id", "source", "license" and either "messages"
(chat, the model's chat template is applied) or "text" (fed as is).

Writes into --out: meta.json (model, versions, settings), outputs.jsonl (one line per
prompt: lengths, stop reason, timings, generated text) and traces/<id>.npz (see
expert_mask/record.py). Prompts already in outputs.jsonl are skipped, so a stopped run
can be resumed. Weights come from the local Hugging Face cache only, unless
--allow-download is given.
"""

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--prompts", required=True, nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--prefill-step", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None, help="first N prompts of each file")
    parser.add_argument("--logits", action="store_true", help="also keep full router logits")
    parser.add_argument("--allow-download", action="store_true")
    return parser.parse_args()


def read_prompts(paths, limit):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate(f):
                if limit is not None and number >= limit:
                    break
                yield json.loads(line)


def encode(tokenizer, item):
    if "messages" in item:
        ids = tokenizer.apply_chat_template(item["messages"], add_generation_prompt=True, tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids)
    return tokenizer.encode(item["text"])


def main():
    args = parse_args()
    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import mlx.core as mx
    import mlx_lm
    import transformers
    from mlx_lm import load

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from expert_mask.record import Recorder, generate_traced, save_trace

    model, tokenizer = load(args.model, revision=args.revision)
    recorder = Recorder(model, logits=args.logits)
    eos_ids = set(tokenizer.eos_token_ids)

    (args.out / "traces").mkdir(parents=True, exist_ok=True)
    meta = {
        "model": args.model,
        "revision": args.revision,
        "prompts": [str(p) for p in args.prompts],
        "max_tokens": args.max_tokens,
        "prefill_step": args.prefill_step,
        "decoding": "greedy",
        "logits": args.logits,
        "moe_layers": recorder.moe_layers,
        "versions": {
            "mlx": mx.__version__,
            "mlx_lm": mlx_lm.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "macos": platform.mac_ver()[0],
        },
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    outputs = args.out / "outputs.jsonl"
    done = set()
    if outputs.exists():
        done = {json.loads(line)["id"] for line in outputs.read_text().splitlines() if line}

    items = [item for item in read_prompts(args.prompts, args.limit) if item["id"] not in done]
    print(f"{args.model}: {len(recorder.moe_layers)} MoE layers; {len(items)} prompts to go, {len(done)} done before", flush=True)

    started = time.perf_counter()
    total_tokens = 0
    for number, item in enumerate(items, 1):
        ids = encode(tokenizer, item)
        trace = generate_traced(model, recorder, ids, args.max_tokens, eos_ids, args.prefill_step)
        name = item["id"].replace("/", "__")
        save_trace(args.out / "traces" / f"{name}.npz", trace)
        record = {
            "id": item["id"],
            "source": item.get("source"),
            "prompt_len": trace.prompt_len,
            "generated_len": int(len(trace.generated)),
            "stop": trace.stop,
            "prefill_s": round(trace.prefill_s, 3),
            "decode_s": round(trace.decode_s, 3),
            "text": tokenizer.decode(trace.generated.tolist()),
        }
        with open(outputs, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        total_tokens += len(trace.tokens)
        elapsed = time.perf_counter() - started
        left = elapsed / number * (len(items) - number)
        speed = len(trace.generated) / trace.decode_s if trace.decode_s else 0.0
        print(
            f"[{number}/{len(items)}] {item['id']}: prompt {trace.prompt_len}, answer {len(trace.generated)} ({trace.stop}), "
            f"{speed:.0f} tok/s; {elapsed / 60:.1f} min, about {left / 60:.1f} min left; "
            f"peak memory {mx.get_peak_memory() / 2**30:.1f} GB",
            flush=True,
        )
    recorder.close()
    print(f"done: {len(items)} prompts, {total_tokens} tokens in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
