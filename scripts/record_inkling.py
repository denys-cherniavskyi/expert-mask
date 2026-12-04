"""Record expert routing of Inkling 2 (oMLX's looped MoE) on a set of prompts, as scripts/record.py does for mlx-lm.

    secretary/.venv-omlx/bin/python scripts/record_inkling.py --model mlx-community/Inkling-2-Mini-oQ4e-mtp \\
        --revision 3eea042751cd296b7266628a8342c1749242e1fe \\
        --prompts data/prompts/chat.jsonl data/prompts/humaneval.jsonl ... --out runs/<date>_inkling --max-tokens 512

Needs the oMLX environment (Inkling 2 is registered with mlx-lm by oMLX; expert_mask/inkling.py). Prompts as in
scripts/record.py. Chat prompts go through the model's chat template with --reasoning-effort (the template's own
default is 0.9, a long thinking part before every answer; "default" leaves the template's choice).

Writes into --out: meta.json, outputs.jsonl and traces/<id>.npz like scripts/record.py, with one trace column per
layer visit: `moe_layers` repeats a core layer's number once per loop pass (meta.json also lists `moe_passes`;
expert_mask/loop_analysis.passes recovers them from a trace). Prompts already in outputs.jsonl are skipped. Weights
come from the local Hugging Face cache only, unless --allow-download is given. Greedy decoding, batch size 1, no
draft model (mtp.safetensors is not loaded), no loop contrastive decoding.
"""

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

EFFORTS = ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--prompts", required=True, nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--prefill-step", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None, help="first N prompts of each file")
    parser.add_argument("--reasoning-effort", default="none", choices=EFFORTS, help="thinking effort the chat template announces (default: none)")
    parser.add_argument("--allow-download", action="store_true")
    return parser.parse_args(argv)


def read_prompts(paths, limit):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate(f):
                if limit is not None and number >= limit:
                    break
                yield json.loads(line)


def encode(tokenizer, item, effort):
    if "messages" in item:
        extra = {} if effort == "default" else {"reasoning_effort": effort}
        ids = tokenizer.apply_chat_template(item["messages"], add_generation_prompt=True, tokenize=True, **extra)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids)
    return tokenizer.encode(item["text"])


def main(argv=None):
    args = parse_args(argv)
    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import mlx.core as mx
    import mlx_lm

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from expert_mask.inkling import InklingRecorder, load_inkling
    from expert_mask.record import generate_traced, save_trace

    model, tokenizer = load_inkling(args.model, revision=args.revision)
    recorder = InklingRecorder(model)
    eos_ids = set(tokenizer.eos_token_ids)

    (args.out / "traces").mkdir(parents=True, exist_ok=True)
    meta = {
        "model": args.model,
        "revision": args.revision,
        "prompts": [str(p) for p in args.prompts],
        "max_tokens": args.max_tokens,
        "prefill_step": args.prefill_step,
        "decoding": "greedy",
        "reasoning_effort": args.reasoning_effort,
        "logits": False,
        "moe_layers": recorder.moe_layers,
        "moe_passes": recorder.moe_passes,
        "loop_config": model.args.text.loop_config,
        "num_experts": model.args.text.n_routed_experts,
        "top_k": model.args.text.num_experts_per_tok,
        "versions": {
            "mlx": mx.__version__,
            "mlx_lm": mlx_lm.__version__,
            "omlx": _omlx_version(),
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
    layers = len(set(recorder.moe_layers))
    print(f"{args.model}: {layers} MoE layers, {len(recorder.moe_layers)} visits per token; {len(items)} prompts to go, {len(done)} done before", flush=True)

    started = time.perf_counter()
    total_tokens = 0
    for number, item in enumerate(items, 1):
        ids = encode(tokenizer, item, args.reasoning_effort)
        trace = generate_traced(model, recorder, ids, args.max_tokens, eos_ids, args.prefill_step)
        save_trace(args.out / "traces" / (item["id"].replace("/", "__") + ".npz"), trace)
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


def _omlx_version():
    """oMLX's package version and, for a source checkout, its git commit (the model code lives there)."""
    import subprocess
    from importlib.metadata import PackageNotFoundError, version

    import omlx

    out = {"version": None, "commit": None}
    try:
        out["version"] = version("omlx")
    except PackageNotFoundError:
        pass
    try:
        root = Path(omlx.__file__).resolve().parents[1]
        out["commit"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return out


if __name__ == "__main__":
    main()
