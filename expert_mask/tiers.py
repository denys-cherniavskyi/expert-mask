"""Squeeze and drop in one layer: hot experts at hot_bits, warm experts at warm_bits, the rest removed.

At equal memory the paper compares squeezing the cold experts (4/2) with removing them (4/0). This is the line between:
the hottest experts stay at 4 bits, the middle ones go to 2 bits, the coldest are removed and the router never picks
them (mixed.mask_routers, as for 4/0). Built from the layers of expert_mask.mixed only, so it adds no new kernel: the
kept experts are taken as they are into one plain bank, and that bank is split into the existing two-bank layer;
global expert indices map to kept rows through a table, as in KeptExperts.
"""

from collections.abc import Callable, Iterable

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from expert_mask.mixed import KeptExperts, TwoBankExperts, _kind, bank, mask_routers, num_experts, swap_experts


class TieredExperts(KeptExperts):
    """Experts in `hot` at hot_bits, in `warm` at warm_bits, every other expert removed.

    A KeptExperts for expert_size and mask_routers: the removed experts count as weights at 0 bits.
    """

    def __init__(self, source: nn.Module, hot: Iterable[int], warm: Iterable[int], hot_bits: int, warm_bits: int):
        nn.Module.__init__(self)
        total = num_experts(source)
        hot = sorted(set(int(e) for e in hot))
        warm = sorted(set(int(e) for e in warm) - set(hot))
        kept = sorted(set(hot) | set(warm))
        if not hot:
            raise ValueError("keep at least one hot expert")
        _, names = _kind(source)
        kept_bank = bank(source, kept, source[names[0]].bits)  # the kept experts unchanged
        local = {e: i for i, e in enumerate(kept)}
        if warm:
            self.inner = TwoBankExperts(kept_bank, [local[e] for e in hot], hot_bits, warm_bits)
        else:
            self.inner = bank(kept_bank, range(len(kept)), hot_bits)
        del kept_bank
        row = np.zeros(total, dtype=np.uint32)
        row[kept] = np.arange(len(kept))
        self._row = mx.array(row)
        self._per_expert = sum(source[name].output_dims * source[name].input_dims for name in names)
        self.kept_experts = kept
        self.total_experts = total
        self.hot_experts = hot
        self.warm_experts = warm
        self.hot_bits = hot_bits
        self.warm_bits = warm_bits

    def pruned_weights(self) -> int:
        return (self.total_experts - len(self.kept_experts)) * self._per_expert

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        return self.inner(x, self._row[indices])


def apply_tiers(model: nn.Module, hot: dict[int, Iterable[int]], warm: dict[int, Iterable[int]], hot_bits: int = 4,
                warm_bits: int = 2, keep: bool = True) -> Callable[[], None]:
    """Swap every expert layer for its TieredExperts and mask its router to hot + warm; return an undo."""
    hot = {layer: sorted(set(int(e) for e in experts)) for layer, experts in hot.items()}
    warm = {layer: sorted(set(int(e) for e in warm[layer]) - set(hot[layer])) for layer in hot}
    undo_routers = mask_routers(model, {layer: hot[layer] + warm[layer] for layer in hot})
    undo_experts = swap_experts(model, lambda layer, m: TieredExperts(m, hot[layer], warm[layer], hot_bits, warm_bits), keep=keep)

    def restore() -> None:
        undo_routers()
        undo_experts()

    return restore


def tier_masks(counts: np.ndarray, hot: int, warm: int, keep: dict[int, Iterable[int]] | None = None) -> tuple[list[list[int]], list[list[int]]]:
    """Per layer: the `hot` most used experts (plus `keep`, e.g. super experts, at the hot bits) and the next `warm`.

    counts: [layers, experts] uses on the pick requests. Ties go to the lower index, as in mixed.top_experts.
    """
    hot_masks, warm_masks = [], []
    for layer, row in enumerate(counts):
        order = sorted(range(len(row)), key=lambda e: (-row[e], e))
        top = set(order[:hot]) | set((keep or {}).get(layer, []))
        rest = [e for e in order if e not in top]
        hot_masks.append(sorted(top))
        warm_masks.append(sorted(rest[:warm]))
    return hot_masks, warm_masks
