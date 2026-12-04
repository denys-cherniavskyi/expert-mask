"""Traces of a looped MoE model: passes, masks per layer, and H5 (do the passes of a layer pick the same experts?).

A looped model (Inkling 2) runs its core layers several times per token, every time with the same router and the
same experts. Its traces (expert_mask/inkling.py) have one column per layer visit, in execution order, and
`moe_layers` repeats a core layer's number once per pass: Inkling 2 Mini has 6 + 12 x 3 + 6 = 48 columns over 24
layers. The pass of a column is the number of earlier columns with the same layer number.

Pure numpy: needs no model and no oMLX.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def passes(moe_layers: Sequence[int]) -> np.ndarray:
    """Pass of every trace column: how many earlier columns have the same layer number."""
    seen: dict[int, int] = {}
    out = []
    for layer in moe_layers:
        layer = int(layer)
        out.append(seen.get(layer, 0))
        seen[layer] = out[-1] + 1
    return np.array(out, dtype=np.int32)


def layer_numbers(moe_layers: Sequence[int]) -> list[int]:
    """The distinct layer numbers, sorted."""
    return sorted({int(layer) for layer in moe_layers})


def looped_layers(moe_layers: Sequence[int]) -> dict[int, list[int]]:
    """{layer: [column of pass 0, column of pass 1, ...]} for every layer visited more than once."""
    columns: dict[int, list[int]] = {}
    for column, layer in enumerate(moe_layers):
        columns.setdefault(int(layer), []).append(column)
    return {layer: cols for layer, cols in sorted(columns.items()) if len(cols) > 1}


def fold_columns(per_column: np.ndarray, moe_layers: Sequence[int]) -> np.ndarray:
    """[columns, ...] -> [layers, ...] (layers as `layer_numbers`): the sum over the passes of each layer."""
    layers = layer_numbers(moe_layers)
    index = {layer: i for i, layer in enumerate(layers)}
    out = np.zeros((len(layers),) + per_column.shape[1:], dtype=np.result_type(per_column.dtype, np.float64))
    for column, layer in enumerate(moe_layers):
        out[index[int(layer)]] += per_column[column]
    return out


def share(experts: np.ndarray, num_experts: int) -> np.ndarray:
    """[rows, columns, k] -> [columns, experts]: share of each column's activations that went to each expert."""
    columns = experts.shape[1]
    counts = np.stack([np.bincount(experts[:, c].ravel(), minlength=num_experts) for c in range(columns)]).astype(np.float64)
    return counts / np.maximum(counts.sum(axis=-1, keepdims=True), 1)


def mean_share(traces: Iterable, num_experts: int, phase: str = "decode") -> np.ndarray:
    """[columns, experts] share of activations, every request weighted equally (as scripts/kl_eval.py `usage`)."""
    total, n = None, 0
    for trace in traces:
        rows = _rows(trace, phase)
        part = share(rows, num_experts)
        total = part if total is None else total + part
        n += 1
    if total is None:
        raise ValueError("no traces")
    return total / n


def top(scores: np.ndarray, budget: int) -> np.ndarray:
    """[..., experts] -> [..., experts] bool: the `budget` highest per row (ties: lower index, as mixed.top_experts)."""
    order = np.argsort(-scores, axis=-1, kind="stable")[..., :budget]
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, order, True, axis=-1)
    return mask


def layer_masks(traces: Iterable, num_experts: int, moe_layers: Sequence[int], budget: int) -> list[list[int]]:
    """Per layer (as `layer_numbers`), the `budget` experts its answers use most, all passes pooled.

    Every pass of a layer has as many activations as the others, so summing the per-pass shares pools them."""
    folded = fold_columns(mean_share(traces, num_experts), moe_layers)
    return [sorted(int(e) for e in np.nonzero(row)[0]) for row in top(folded, budget)]


def _rows(trace, phase: str) -> np.ndarray:
    if phase == "decode":
        return trace.experts[trace.prompt_len :]
    if phase == "prefill":
        return trace.experts[: trace.prompt_len]
    if phase == "all":
        return trace.experts
    raise ValueError(f"unknown phase {phase!r}")


def _onehot(experts: np.ndarray, num_experts: int) -> np.ndarray:
    """[rows, k] -> [rows, experts] bool."""
    out = np.zeros((experts.shape[0], num_experts), dtype=bool)
    np.put_along_axis(out, experts.astype(np.int64), True, axis=-1)
    return out


def pass_overlap(traces: Iterable, num_experts: int, phase: str = "decode") -> dict[int, dict]:
    """Per looped layer: how far the passes of one token pick the same experts.

    For every token fed in (rows of `phase`), with S_p the k experts pass p picks:
      pairs[(p, q)]  mean |S_p & S_q| / k, every token weighted equally (1: same experts; random: k / experts);
      all            mean |S_0 & S_1 & ...| / k;
      distinct       mean |S_0 | S_1 | ...| / k (1 when all passes agree, the number of passes when none share any).
    """
    sums: dict[int, dict] = {}
    rows_total = 0
    k = None
    for trace in traces:
        rows = _rows(trace, phase)
        if not len(rows):
            continue
        k = rows.shape[-1]
        rows_total += len(rows)
        for layer, columns in looped_layers(trace.moe_layers).items():
            sets = [_onehot(rows[:, c], num_experts) for c in columns]
            entry = sums.setdefault(layer, {"pairs": {}, "all": 0.0, "distinct": 0.0})
            for p in range(len(sets)):
                for q in range(p + 1, len(sets)):
                    entry["pairs"][(p, q)] = entry["pairs"].get((p, q), 0.0) + float((sets[p] & sets[q]).sum())
            entry["all"] += float(np.logical_and.reduce(sets).sum())
            entry["distinct"] += float(np.logical_or.reduce(sets).sum())
    if not rows_total:
        raise ValueError(f"no {phase} rows")
    scale = 1.0 / (rows_total * k)
    return {
        layer: {"pairs": {pair: v * scale for pair, v in e["pairs"].items()}, "all": e["all"] * scale, "distinct": e["distinct"] * scale}
        for layer, e in sums.items()
    }


def mask_recall(pick: Sequence, evaluate: Sequence, num_experts: int, budget: int) -> dict[int, dict]:
    """Per looped layer: share of the evaluated answers' activations, pass by pass, that a mask of `budget` experts
    built on the picking answers holds (every request weighted equally), for three masks:
      shared  one mask for all passes of the layer (pooled usage), what one TwoBankExperts per layer serves;
      own     a mask per pass, from that pass's usage (the best a per-pass mask can do with this rule);
      first   the mask of pass 0, used for every pass.
    Values are lists, one per pass."""
    moe_layers = pick[0].moe_layers
    picked = mean_share(pick, num_experts)
    evaluated = mean_share(evaluate, num_experts)
    out = {}
    for layer, columns in looped_layers(moe_layers).items():
        shared = top(picked[columns].sum(axis=0), budget)
        own = [top(picked[c], budget) for c in columns]
        out[layer] = {
            "shared": [float(evaluated[c][shared].sum()) for c in columns],
            "own": [float(evaluated[c][mask].sum()) for c, mask in zip(columns, own)],
            "first": [float(evaluated[c][own[0]].sum()) for c in columns],
        }
    return out
