"""Record which experts a mixture-of-experts model routes every token to.

The recorder taps the expert layer of every MoE block. In mlx-lm that layer is a
`SwitchGLU` or `SwitchMLP`, and it receives the exact expert indices the model chose, so
the record is the model's own routing for any architecture that uses it (OLMoE, Qwen3-MoE,
gpt-oss, GLM-4.5, ...). Optionally it also taps the router (a `gate` or `router` linear
layer next to the experts) to keep the full router logits.

A tap swaps the class of one module instance for a subclass whose `__call__` records and
then runs the original. Parameters, names and outputs stay unchanged.

One trace covers one request processed with batch size 1: every prompt token, then every
generated token except the last one (it is never fed back). Row `t` of a trace is the token
at position `t`; rows before `prompt_len` are prefill, the rest are decode.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.switch_layers import SwitchGLU, SwitchMLP

EXPERT_LAYERS = (SwitchGLU, SwitchMLP)
ROUTER_NAMES = ("gate", "router")
ROUTER_LAYERS = (nn.Linear, nn.QuantizedLinear)

_subclasses: dict[tuple[type, str], type] = {}


def _tapped(cls: type, kind: str) -> type:
    key = (cls, kind)
    if key not in _subclasses:
        if kind == "experts":

            def __call__(self, x, indices, *args, **kwargs):
                self._tap_recorder._add("experts", self._tap_layer, indices)
                return cls.__call__(self, x, indices, *args, **kwargs)

        else:

            def __call__(self, x, *args, **kwargs):
                out = cls.__call__(self, x, *args, **kwargs)
                self._tap_recorder._add("logits", self._tap_layer, out)
                return out

        _subclasses[key] = type(f"Tapped{cls.__name__}", (cls,), {"__call__": __call__})
    return _subclasses[key]


def _layer_number(path: str) -> int:
    match = re.search(r"layers\.(\d+)\.", path)
    if match is None:
        raise ValueError(f"cannot tell the layer number of {path!r}")
    return int(match.group(1))


class Recorder:
    """Taps a model's MoE layers and collects expert indices (and router logits)."""

    def __init__(self, model: nn.Module, logits: bool = False):
        self.model = model
        self.moe_layers: list[int] = []
        self.top_k: int | None = None
        self.num_experts: int | None = None
        self._taps: list[tuple[nn.Module, type]] = []
        self._pending: dict[str, dict[int, list[mx.array]]] = {"experts": {}, "logits": {}}
        self._rows: dict[str, dict[int, list[np.ndarray]]] = {"experts": {}, "logits": {}}

        modules = dict(model.named_modules())
        found = sorted(
            (_layer_number(path), path, module) for path, module in modules.items() if isinstance(module, EXPERT_LAYERS)
        )
        for layer, path, module in found:
            self._tap(module, "experts", layer)
            self.moe_layers.append(layer)
            if logits:
                parent = modules[path.rsplit(".", 1)[0]]
                router = next(
                    (parent[name] for name in ROUTER_NAMES if isinstance(parent.get(name), ROUTER_LAYERS)),
                    None,
                )
                if router is None:
                    self.close()
                    raise ValueError(f"no linear router next to {path!r}; record without logits")
                self._tap(router, "logits", layer)
        if not self.moe_layers:
            raise ValueError("the model has no SwitchGLU / SwitchMLP expert layers")
        if len(set(self.moe_layers)) != len(self.moe_layers):
            self.close()
            raise ValueError("more than one expert layer per transformer layer is not supported")
        self.logits = logits

    def _tap(self, module: nn.Module, kind: str, layer: int) -> None:
        original = type(module)
        module.__class__ = _tapped(original, kind)
        module._tap_recorder = self
        module._tap_layer = layer
        self._taps.append((module, original))

    def close(self) -> None:
        """Remove the taps; the model is exactly as before."""
        for module, original in self._taps:
            module.__class__ = original
            del module._tap_recorder
            del module._tap_layer
        self._taps.clear()

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def reset(self) -> None:
        """Drop anything recorded so far."""
        for store in (self._pending, self._rows):
            for kind in store.values():
                kind.clear()

    def _add(self, kind: str, layer: int, array: mx.array) -> None:
        self._pending[kind].setdefault(layer, []).append(array.reshape(-1, array.shape[-1]))

    def flush(self) -> None:
        """Evaluate what the last forward pass recorded and move it to host memory."""
        pending = [a for kind in self._pending.values() for items in kind.values() for a in items]
        if not pending:
            return
        mx.eval(pending)
        for layer, items in self._pending["experts"].items():
            for a in items:
                rows = np.sort(np.array(a), axis=-1).astype(np.uint16)
                self._rows["experts"].setdefault(layer, []).append(rows)
                self.top_k = rows.shape[-1]
        for layer, items in self._pending["logits"].items():
            for a in items:
                rows = np.array(a.astype(mx.float32)).astype(np.float16)
                self._rows["logits"].setdefault(layer, []).append(rows)
                self.num_experts = rows.shape[-1]
        for kind in self._pending.values():
            kind.clear()

    def take(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Return everything recorded since the last call as [tokens, layers, ...] and reset."""
        self.flush()

        def stack(kind: str) -> np.ndarray:
            per_layer = [np.concatenate(self._rows[kind][layer]) for layer in self.moe_layers]
            if len({len(rows) for rows in per_layer}) != 1:
                raise RuntimeError(f"layers recorded different numbers of {kind} rows")
            return np.stack(per_layer, axis=1)

        experts = stack("experts")
        logits = stack("logits") if self.logits else None
        for kind in self._rows.values():
            kind.clear()
        return experts, logits


@dataclass
class Trace:
    tokens: np.ndarray  # int32 [prompt_len + generated], the generated part includes a final EOS
    prompt_len: int
    experts: np.ndarray  # uint16 [rows, layers, top_k], sorted per row; rows = len(tokens) - 1
    moe_layers: np.ndarray  # int32 [layers], transformer layer number of each column
    logits: np.ndarray | None  # float16 [rows, layers, num_experts]
    stop: str  # "eos" or "length"
    prefill_s: float
    decode_s: float

    @property
    def generated(self) -> np.ndarray:
        return self.tokens[self.prompt_len :]


def generate_traced(
    model: nn.Module,
    recorder: Recorder,
    prompt: list[int],
    max_tokens: int,
    eos_ids: set[int] | frozenset[int] = frozenset(),
    prefill_step: int = 512,
) -> Trace:
    """Greedy generation with batch size 1, recording expert routing for every token fed in."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if not prompt:
        raise ValueError("empty prompt")
    recorder.reset()
    cache = make_prompt_cache(model)
    tokens = mx.array(prompt, dtype=mx.int32)

    started = time.perf_counter()
    for start in range(0, len(prompt), prefill_step):
        logits = model(tokens[start : start + prefill_step][None], cache=cache)
        recorder.flush()
    token = mx.argmax(logits[0, -1]).item()
    prefill_s = time.perf_counter() - started

    generated = [token]
    stop = "length"
    started = time.perf_counter()
    while True:
        if token in eos_ids:
            stop = "eos"
            break
        if len(generated) >= max_tokens:
            break
        logits = model(mx.array([[token]], dtype=mx.int32), cache=cache)
        recorder.flush()
        token = mx.argmax(logits[0, -1]).item()
        generated.append(token)
    decode_s = time.perf_counter() - started

    experts, router_logits = recorder.take()
    all_tokens = np.array(list(prompt) + generated, dtype=np.int32)
    if len(experts) != len(all_tokens) - 1:
        raise RuntimeError(f"recorded {len(experts)} rows for {len(all_tokens) - 1} tokens fed in")
    return Trace(
        tokens=all_tokens,
        prompt_len=len(prompt),
        experts=experts,
        moe_layers=np.array(recorder.moe_layers, dtype=np.int32),
        logits=router_logits,
        stop=stop,
        prefill_s=prefill_s,
        decode_s=decode_s,
    )


def save_trace(path: str | Path, trace: Trace) -> None:
    arrays = {
        "tokens": trace.tokens,
        "prompt_len": np.array(trace.prompt_len),
        "experts": trace.experts,
        "moe_layers": trace.moe_layers,
        "stop": np.array(trace.stop),
        "prefill_s": np.array(trace.prefill_s),
        "decode_s": np.array(trace.decode_s),
    }
    if trace.logits is not None:
        arrays["logits"] = trace.logits
    np.savez_compressed(path, **arrays)


def load_trace(path: str | Path) -> Trace:
    with np.load(path) as data:
        return Trace(
            tokens=data["tokens"],
            prompt_len=int(data["prompt_len"]),
            experts=data["experts"],
            moe_layers=data["moe_layers"],
            logits=data["logits"] if "logits" in data else None,
            stop=str(data["stop"]),
            prefill_s=float(data["prefill_s"]),
            decode_s=float(data["decode_s"]),
        )
