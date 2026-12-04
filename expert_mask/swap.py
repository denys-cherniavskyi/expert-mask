"""Change which experts a TwoBankExperts layer holds at the hot width, in place (E4: a hot set per request).

A layer built for one hot set (a workload's mask) serves a request with another hot set of the same size. Every expert
that enters the hot set takes the hot row of one that leaves, and the one that leaves takes the entering expert's cold
row. The entering expert's hot weights are its source weights, read from the checkpoint (`CheckpointRows`); the
leaving expert's cold weights are its hot weights rounded again at the cold width, as `mixed.bank` does with the
source (the hot weights are the source's, so the result is the same). The layer then computes what
`TwoBankExperts(source, new_hot, ...)` computes (tests/test_swap.py), at the cost of reading and rounding only the
changed experts. The hot width must be the source width.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Callable, Iterable

import mlx.core as mx
import numpy as np

from expert_mask.mixed import TwoBankExperts, _kind, _two_bank_forward

_NUMPY = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8}


class CheckpointRows:
    """Rows (experts, axis 0) of stacked expert tensors, read from the safetensors files without loading the rest."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._headers = {}
        index = self.folder / "model.safetensors.index.json"
        if index.exists():
            self.files = {key: self.folder / name for key, name in json.loads(index.read_text())["weight_map"].items()}
        else:
            single = self.folder / "model.safetensors"
            self.files = {key: single for key in self._header(single)[0]}

    def _header(self, path: Path):
        """(tensor entries, byte offset of the data) of one safetensors file."""
        if path not in self._headers:
            with open(path, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            header.pop("__metadata__", None)
            self._headers[path] = (header, 8 + size)
        return self._headers[path]

    def __contains__(self, key: str) -> bool:
        return key in self.files

    def rows(self, key: str, experts: Iterable[int]) -> mx.array:
        path = self.files[key]
        header, start = self._header(path)
        info = header[key]
        begin, _ = info["data_offsets"]
        data = np.memmap(path, dtype=_NUMPY[info["dtype"]], mode="r", offset=start + begin, shape=tuple(info["shape"]))
        out = mx.array(np.ascontiguousarray(data[np.asarray(list(experts), dtype=np.int64)]))
        return out.view(mx.bfloat16) if info["dtype"] == "BF16" else out

    def fetch(self, path: str) -> Callable[[str, list[int]], dict[str, mx.array]]:
        """For the expert layer at module path `path`: (projection, experts) -> its quantized arrays for those experts."""

        def get(projection: str, experts: list[int]) -> dict[str, mx.array]:
            prefix = f"{path}.{projection}."
            return {name: self.rows(prefix + name, experts) for name in ("weight", "scales", "biases", "bias") if prefix + name in self}

        return get


def two_bank_layers(model) -> list[tuple[int, str, TwoBankExperts]]:
    """(layer number, path, module) of every TwoBankExperts layer, by layer number."""
    from expert_mask.record import _layer_number

    return sorted(((_layer_number(path), path, m) for path, m in model.named_modules() if isinstance(m, TwoBankExperts)), key=lambda item: item[0])


def hot_experts(layer: TwoBankExperts) -> list[int]:
    rows = np.array(layer._rows)
    return [int(e) for e in np.nonzero(rows[:, 0] >= 0)[0]]


def set_hot(layer: TwoBankExperts, new_hot: Iterable[int], fetch: Callable[[str, list[int]], dict[str, mx.array]]) -> int:
    """Make `new_hot` (same size as the current hot set) the hot experts of `layer`; return how many entered."""
    rows = np.array(layer._rows)
    key = np.array(layer._key)
    current = set(int(e) for e in np.nonzero(rows[:, 0] >= 0)[0])
    new = set(int(e) for e in new_hot)
    if len(new) != len(current):
        raise ValueError(f"the hot set must keep its size ({len(current)}), got {len(new)}")
    enter, leave = sorted(new - current), sorted(current - new)
    if not enter:
        return 0
    hot_slots = rows[leave, 0].copy()
    cold_slots = rows[enter, 1].copy()
    hot_index, cold_index = mx.array(hot_slots.astype(np.uint32)), mx.array(cold_slots.astype(np.uint32))
    _, names = _kind(layer.hot)
    arrays = []
    for name in names:
        hot, cold = layer.hot[name], layer.cold[name]
        source = fetch(name, enter)
        if source["weight"].shape[1:] != hot.weight.shape[1:] or source["weight"].dtype != hot.weight.dtype:
            raise ValueError(f"{name}: checkpoint rows {source['weight'].shape} do not fit the hot bank {hot.weight.shape} (hot width must be the source width)")
        dense = mx.dequantize(hot.weight[hot_index], hot.scales[hot_index], hot.biases[hot_index], group_size=hot.group_size, bits=hot.bits)
        weight, scales, biases = mx.quantize(dense, group_size=cold.group_size, bits=cold.bits)
        bias = hot["bias"][hot_index] if "bias" in hot else None
        mx.eval(weight, scales, biases, *([] if bias is None else [bias]))  # before the hot rows are overwritten
        cold.weight[cold_index] = weight
        cold.scales[cold_index] = scales
        cold.biases[cold_index] = biases
        if bias is not None:
            cold["bias"][cold_index] = bias
        hot.weight[hot_index] = source["weight"]
        hot.scales[hot_index] = source["scales"]
        hot.biases[hot_index] = source["biases"]
        if "bias" in hot:
            hot["bias"][hot_index] = source["bias"]
        arrays += [hot.weight, hot.scales, hot.biases, cold.weight, cold.scales, cold.biases]
    mx.eval(*arrays)
    rows[enter, 0], rows[enter, 1] = hot_slots, -1
    rows[leave, 0], rows[leave, 1] = -1, cold_slots
    key[enter] = rows.shape[0] - len(current) + hot_slots
    key[leave] = cold_slots
    layer._rows = mx.array(rows)
    layer._key = mx.array(key)
    layer.hot_experts = sorted(new)
    # The compiled forward holds the old tables and weights as constants: build it again.
    layer._forward = _two_bank_forward(layer.hot, layer.cold, layer._rows, layer._key, layer.fused)
    return len(enter)
