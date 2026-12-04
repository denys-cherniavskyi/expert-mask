"""One Metal kernel per projection for both banks of a two-precision expert layer.

`mx.gather_qmm` takes one bit width per call, so a layer with two banks needs one call per bank
and projection, and each call computes every slot, also the slots of the other bank (their
output is dropped). For the rows that `gather_qmm` sends to its matrix-vector kernel
(`gather_qmv` / `gather_qmv_fast`), this kernel instead computes each slot once, with the bank
that owns its expert, by calling the same device functions (`qmv_fast_impl` / `qmv_impl`, taken
from the installed mlx's own `quantized.h`) with the same threadgroup layout. So each slot's
output is bit-identical to what `gather_qmm` gives for it (tests/test_mixed.py checks this
against the two-call layer, tests/reference_two_bank.py).

When `gather_qmm` uses `gather_qmv` (mlx 0.32.4, mlx/backend/metal/quantized.cpp,
GatherQMM::eval_gpu): one row of x per index (M == 1), and not the sorted-rows kernel
`gather_qmm_rhs`, which it takes when the indices are marked sorted, there are at least 16 of
them and at least 4 per expert of the table. `qmv_fast` when N % 8 == 0 and K is a multiple of
`qmv_fast_k_alignment(bits)`. `uses_qmv` and `_fast` restate these rules; the tests and
scripts/layer_bench.py check them against `gather_qmm` itself.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import mlx.core as mx

RHS_MIN_ROWS = 16  # gather_qmm_rhs needs at least this many sorted indices
RHS_ROWS_PER_EXPERT = 4  # ... and at least this many per expert of the table

_C_TYPES = {mx.float32: "float", mx.float16: "half", mx.bfloat16: "bfloat16_t"}


def uses_qmv(rows: int, experts: int, sorted_rows: bool) -> bool:
    """Whether gather_qmm with `rows` single-row indices into `experts` experts runs gather_qmv."""
    return not (sorted_rows and rows >= RHS_MIN_ROWS and rows // experts >= RHS_ROWS_PER_EXPERT)


def _pack_factor(bits: int) -> int:
    return 8 if bits in (3, 5) else (4 if bits == 6 else 32 // bits)


def _fast(bits: int, out_dims: int, in_dims: int) -> bool:
    return out_dims % 8 == 0 and in_dims % (_pack_factor(bits) * (1 if bits == 2 else 2) * 32) == 0


@lru_cache(maxsize=1)
def _header() -> str | None:
    """quantized.h of the installed mlx, up to the end of qmv_impl (no steel GEMM code), or None."""
    path = Path(mx.__file__).parent / "include/mlx/backend/metal/kernels/quantized.h"
    try:
        lines = path.read_text().splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("using namespace metal"))
        begin = next(i for i, line in enumerate(lines) if "METAL_FUNC void qmv_impl(" in line)
    except (OSError, StopIteration):
        return None
    depth, opened = 0, False
    for end in range(begin, len(lines)):
        depth += lines[end].count("{") - lines[end].count("}")
        opened = opened or "{" in lines[end]
        if opened and depth == 0:
            break
    else:
        return None
    body = "\n".join(lines[start : end + 1])
    if "qmv_fast_impl" not in body:
        return None
    return "#include <metal_simdgroup>\n#include <metal_stdlib>\n" + body + "\n"


def available() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu and _header() is not None


@lru_cache(maxsize=None)
def _kernel(dtype, group_size: int, hot_bits: int, cold_bits: int, in_dims: int, out_dims: int, projections: int, x_per_slot: int):
    """Kernel computing `projections` projections (same shape, same input) of both banks.

    Grid: x = projection, y = block of 8 output rows (as gather_qmv), z = slot. x_per_slot: 0 if
    the input row is the slot's own (down projection), else the number of slots per token.
    """
    t = _C_TYPES[dtype]
    tag = hashlib.sha1(repr((t, group_size, hot_bits, cold_bits, in_dims, out_dims, projections, x_per_slot)).encode()).hexdigest()[:12]
    k_name, n_name = f"K_{tag}", f"N_{tag}"
    groups = out_dims * (in_dims // group_size)

    def qmv(bits: int, prefix: str, p: int, row: str) -> str:
        words = out_dims * in_dims * bits // 32
        impl = "qmv_fast_impl" if _fast(bits, out_dims, in_dims) else "qmv_impl"
        return (
            f"{impl}<{t}, {group_size}, {bits}>({prefix}w{p} + size_t({row}) * {words}, "
            f"{prefix}s{p} + size_t({row}) * {groups}, {prefix}b{p} + size_t({row}) * {groups}, "
            f"xs, y{p} + size_t(slot) * {out_dims}, {k_name}, {n_name}, tid, "
            "simdgroup_index_in_threadgroup, thread_index_in_simdgroup);"
        )

    x_row = "slot" if x_per_slot == 0 else f"(slot / {x_per_slot})"
    branches = []
    for p in range(projections):
        branches.append(
            f"if (p == {p}) {{ if (hot >= 0) {{ {qmv(hot_bits, 'h', p, 'hot')} }} "
            f"else if (cold >= 0) {{ {qmv(cold_bits, 'c', p, 'cold')} }} }}"
        )
    source = f"""
    uint p = threadgroup_position_in_grid.x;
    uint slot = threadgroup_position_in_grid.z;
    uint3 tid = uint3(0, threadgroup_position_in_grid.y, 0);
    uint e = idx[slot];
    int hot = rows[2 * e];
    int cold = rows[2 * e + 1];
    const device {t}* xs = x + size_t({x_row}) * {in_dims};
    {" else ".join(branches)}
    """
    header = _header() + f"constant int {k_name} = {in_dims};\nconstant int {n_name} = {out_dims};\n"
    inputs = ["x", "idx", "rows"]
    for p in range(projections):
        inputs += [f"hw{p}", f"hs{p}", f"hb{p}", f"cw{p}", f"cs{p}", f"cb{p}"]
    return mx.fast.metal_kernel(
        name=f"two_bank_qmv_{tag}",
        input_names=inputs,
        output_names=[f"y{p}" for p in range(projections)],
        source=source,
        header=header,
    )


def supported(layers) -> bool:
    """Affine QuantizedSwitchLinear without bias, a dtype the kernel knows."""
    return all(
        layer.mode == "affine" and layer.global_scale is None and "bias" not in layer and layer.scales.dtype in _C_TYPES
        for layer in layers
    )


def two_bank_qmv(x: mx.array, idx: mx.array, rows: mx.array, pairs, x_per_slot: int) -> list[mx.array]:
    """[n, out] per (hot, cold) QuantizedSwitchLinear pair in `pairs` (same shapes, same x).

    x: [tokens, in] (x_per_slot = slots per token) or [n, in] (x_per_slot = 0); idx: [n] expert
    ids; rows: [ids, 2] int32 row in the hot / cold bank, -1 where the bank lacks it. A slot with
    -1 in both is skipped: its output row is left unwritten (whatever the buffer held).
    """
    hot, cold = pairs[0]
    out_dims, in_dims = hot.output_dims, hot.input_dims
    kernel = _kernel(x.dtype, hot.group_size, hot.bits, cold.bits, in_dims, out_dims, len(pairs), x_per_slot)
    inputs = [x, idx, rows]
    for h, c in pairs:
        inputs += [h["weight"], h["scales"], h["biases"], c["weight"], c["scales"], c["biases"]]
    n = idx.size
    return kernel(
        inputs=inputs,
        grid=(32 * len(pairs), 2 * ((out_dims + 7) // 8), n),
        threadgroup=(32, 2, 1),
        output_shapes=[(n, out_dims)] * len(pairs),
        output_dtypes=[x.dtype] * len(pairs),
    )
