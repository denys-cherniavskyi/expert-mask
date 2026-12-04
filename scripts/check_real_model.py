"""Check the recorder on a real model before recording prompt sets.

    python scripts/check_real_model.py [--model ...] [--revision ...] [--max-tokens 128]

For three short prompts written here (chat, code, agent-style) it checks that:
  1. greedy generation with the recorder gives exactly the same tokens as a plain loop
     on the untapped model (the recorder does not change the model);
  2. the same tokens come out of mlx-lm's own `generate` (our loop is ordinary greedy decoding;
     a mismatch here would be reported, not hidden);
  3. recorded experts agree with the top-k of the recorded router logits (exact agreement is
     not required: the model ranks experts in its own dtype, near-ties can flip);
  4. there is one row per token fed in.
Weights come from the local cache only.
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm import generate, load  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expert_mask.record import Recorder, generate_traced  # noqa: E402

PROMPTS = {
    "chat": [{"role": "user", "content": "Explain in three sentences why the sky is blue."}],
    "code": [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number. Add a docstring."}],
    "agent": [
        {"role": "system", "content": "You are a coding agent working in a Python repository. Think step by step and say which file you would open first."},
        {"role": "user", "content": "The test test_parse_record fails with KeyError: 'id'. Find the likely cause and propose a fix."},
    ],
}


def plain_greedy(model, prompt, max_tokens, eos_ids):
    cache = make_prompt_cache(model)
    logits = model(mx.array(prompt)[None], cache=cache)
    out = [mx.argmax(logits[0, -1]).item()]
    while out[-1] not in eos_ids and len(out) < max_tokens:
        logits = model(mx.array([[out[-1]]]), cache=cache)
        out.append(mx.argmax(logits[0, -1]).item())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/OLMoE-1B-7B-0125-Instruct-4bit")
    parser.add_argument("--revision", default="e23844197887b031e7ddddbb0b8959c5a6853a7b")
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    model, tokenizer = load(args.model, revision=args.revision)
    eos_ids = set(tokenizer.eos_token_ids)
    failures = 0
    for name, messages in PROMPTS.items():
        prompt = list(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True))

        with Recorder(model, logits=True) as recorder:
            started = time.perf_counter()
            trace = generate_traced(model, recorder, prompt, args.max_tokens, eos_ids)
            seconds = time.perf_counter() - started
            layers, top_k = len(recorder.moe_layers), recorder.top_k
        plain = plain_greedy(model, prompt, args.max_tokens, eos_ids)
        library_text = generate(model, tokenizer, prompt, max_tokens=args.max_tokens, verbose=False)

        ours = trace.generated.tolist()
        ours_text = tokenizer.decode([t for t in ours if t not in eos_ids])
        same_plain = ours == plain
        same_library = ours_text.strip() == library_text.strip()
        k = trace.experts.shape[-1]
        top = np.sort(np.argsort(-trace.logits.astype(np.float32), axis=-1)[..., :k], axis=-1)
        agree = float((top == trace.experts).all(axis=-1).mean())
        rows_ok = len(trace.experts) == len(trace.tokens) - 1

        failures += not (same_plain and rows_ok)
        print(f"--- {name}: prompt {trace.prompt_len} tokens, answer {len(ours)} ({trace.stop}), {seconds:.1f} s")
        print(f"    {layers} MoE layers, {top_k} experts per token; rows {len(trace.experts)} = tokens fed in: {rows_ok}")
        print(f"    same tokens as the plain loop without recorder: {same_plain}")
        print(f"    same text as mlx-lm generate: {same_library}")
        print(f"    recorded experts = top-{k} of router logits in {agree:.2%} of (token, layer) cells")
        print(f"    answer: {ours_text[:300]!r}")
        if not same_library:
            print(f"    mlx-lm: {library_text[:300]!r}")
    print(f"peak memory {mx.get_peak_memory() / 2**30:.1f} GB; {'all checks passed' if not failures else f'{failures} prompt(s) failed'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
