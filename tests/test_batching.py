"""Checks for generation in chunks of prompts (expert_mask/batching.py), with a stand-in for batch_generate."""

from types import SimpleNamespace

import pytest
from mlx_lm.generate_utils import BatchStats

from expert_mask.batching import generate


class FakeBatchGenerate:
    """Answers each prompt with its own tokens reversed; records the calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, model, tokenizer, prompts, *, max_tokens, return_token_ids, completion_batch_size):
        self.calls.append((list(prompts), max_tokens, return_token_ids, completion_batch_size))
        ids = [list(reversed(p))[:max_tokens] for p in prompts]
        stats = BatchStats(generation_tokens=sum(map(len, ids)), wall_time=float(len(prompts)), peak_memory=float(len(prompts)))
        return SimpleNamespace(texts=[" ".join(map(str, i)) for i in ids], token_ids=ids, stats=stats)


PROMPTS = [[i, i + 1, i + 2] for i in range(10)]


@pytest.mark.parametrize("chunk", [0, 1, 3, 4, 10, 11])
def test_chunks_give_the_answers_of_one_call_in_order(chunk):
    fake = FakeBatchGenerate()
    texts, ids, stats = generate(fake, None, None, PROMPTS, max_tokens=2, batch=16, chunk=chunk)
    one = FakeBatchGenerate()
    texts1, ids1, _ = generate(one, None, None, PROMPTS, max_tokens=2, batch=16)
    assert (texts, ids) == (texts1, ids1)
    assert ids[3] == [5, 4]
    calls = len(PROMPTS) if chunk == 1 else -(-len(PROMPTS) // chunk) if chunk else 1
    assert len(fake.calls) == calls
    assert [p for call in fake.calls for p in call[0]] == PROMPTS  # consecutive, each prompt once
    assert all(call[1:] == (2, True, 16) for call in fake.calls)
    assert stats.generation_tokens == 20
    assert stats.wall_time == len(PROMPTS)
    assert stats.peak_memory == max(len(call[0]) for call in fake.calls)


def test_no_chunk_is_one_call():
    fake = FakeBatchGenerate()
    generate(fake, None, None, PROMPTS, max_tokens=5, batch=8, chunk=0)
    assert len(fake.calls) == 1 and fake.calls[0][0] == PROMPTS and fake.calls[0][3] == 8
