"""Greedy batch generation over consecutive chunks of prompts.

Added on 27.11.2026 because on Qwen3-30B-A3B at batch 16 the 450 MBPP problems in one batch_generate call peaked at
31.3 GB of the machine's 32 and generated 34 tokens a second, against 22 GB and 78 tokens a second for the 114
HumanEval problems (runs/2026-11-27_qwen_code). The guess was that the call holds memory growing with the tokens it
generates. It was wrong: in chunks of 150 the 4-bit MBPP run peaked at 31.5 GB and generated 35 tokens a second
(runs/2026-11-27_qwen_code/mbpp/summary.jsonl), and mlx-lm's BatchKVCache trims its padding as sequences finish.
MBPP keeps the chunks so that all its variants are generated the same way.

Inside a chunk the batching is the same (completion_batch_size), so the chunk changes a prompt's text only through
which prompts share its batch, as which prompts finish first already does. That is not small: the one-call and the
chunked 4-bit MBPP runs differ in 278 of 450 texts and in 12 outcomes
(runs/2026-11-27_qwen_code_mbpp_one_call/compare_chunked.json).
"""

from __future__ import annotations

from typing import Callable, Sequence


def generate(batch_generate: Callable, model, tokenizer, prompts: Sequence, *, max_tokens: int, batch: int, chunk: int = 0):
    """(texts, token_ids, stats) of `batch_generate` over `prompts` in order, `chunk` prompts per call (0: one call).

    `stats` adds up the calls' BatchStats (tokens and times summed, the larger peak memory)."""
    import mlx.core as mx
    from mlx_lm.generate_utils import BatchStats

    size = chunk if chunk > 0 else max(1, len(prompts))
    texts, token_ids, stats = [], [], BatchStats()
    for start in range(0, len(prompts), size):
        response = batch_generate(
            model, tokenizer, list(prompts[start : start + size]), max_tokens=max_tokens, return_token_ids=True, completion_batch_size=batch
        )
        texts += response.texts
        token_ids += response.token_ids
        stats += response.stats
        mx.clear_cache()
    return texts, token_ids, stats
