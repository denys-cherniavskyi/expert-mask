"""The two-bank expert layer as it was before the speed work (commit e0b722c), kept as the reference.

The new `expert_mask.mixed.TwoBankExperts` must give exactly the same output (`mx.array_equal`).
Used by tests/test_mixed.py and scripts/layer_bench.py; do not change its call path.
"""

from __future__ import annotations

from typing import Iterable

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from expert_mask.mixed import bank, num_experts


class ReferenceTwoBankExperts(nn.Module):
    def __init__(self, source: nn.Module, hot: Iterable[int], hot_bits: int, cold_bits: int):
        super().__init__()
        total = num_experts(source)
        hot = sorted(set(int(e) for e in hot))
        if not hot or len(hot) == total:
            raise ValueError("two banks need at least one hot and one cold expert; use bank() instead")
        cold = [e for e in range(total) if e not in set(hot)]
        self.hot = bank(source, hot, hot_bits)
        self.cold = bank(source, cold, cold_bits)
        is_hot = np.zeros(total, dtype=bool)
        is_hot[hot] = True
        row = np.zeros(total, dtype=np.int32)
        row[hot] = np.arange(len(hot))
        row[cold] = np.arange(len(cold))
        self._is_hot = mx.array(is_hot)
        self._row = mx.array(row)
        self.hot_experts = hot
        self.hot_bits = hot_bits
        self.cold_bits = cold_bits

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        hot = self._is_hot[indices]
        row = self._row[indices]
        hot_fill = mx.maximum(mx.max(mx.where(hot, row, -1), axis=-1, keepdims=True), 0)
        cold_fill = mx.maximum(mx.max(mx.where(hot, -1, row), axis=-1, keepdims=True), 0)
        hot_rows = mx.where(hot, row, hot_fill).astype(mx.uint32)
        cold_rows = mx.where(hot, cold_fill, row).astype(mx.uint32)
        return mx.where(hot[..., None], self.hot(x, hot_rows), self.cold(x, cold_rows))


def reference_like(layer: nn.Module) -> ReferenceTwoBankExperts:
    """The reference call path around the banks of an existing TwoBankExperts (no second copy)."""
    total = len(layer._key)
    hot = layer.hot_experts
    ref = ReferenceTwoBankExperts.__new__(ReferenceTwoBankExperts)
    nn.Module.__init__(ref)
    ref.hot, ref.cold = layer.hot, layer.cold
    is_hot = np.zeros(total, dtype=bool)
    is_hot[hot] = True
    row = np.zeros(total, dtype=np.int32)
    row[hot] = np.arange(len(hot))
    row[~is_hot] = np.arange(total - len(hot))
    ref._is_hot = mx.array(is_hot)
    ref._row = mx.array(row)
    ref.hot_experts, ref.hot_bits, ref.cold_bits = hot, layer.hot_bits, layer.cold_bits
    return ref
