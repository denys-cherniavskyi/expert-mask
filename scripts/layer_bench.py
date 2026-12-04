"""Micro-benchmark: one synthetic expert layer, plain 4-bit against the old and the new 4/2 layer.

    python scripts/layer_bench.py --model qwen3-30b-a3b --out runs/<date>_layer_bench.jsonl
    python scripts/layer_bench.py --model olmoe --out runs/<date>_layer_bench.jsonl

Builds one SwitchGLU with random weights at the given real dimensions, quantizes it to 4 bits
(group 64, bfloat16, like the mlx-community checkpoints; in chunks of experts, so no full float
copy), and makes from it:
- plain-4bit: the source layer itself (one gather_qmm per projection);
- old-4/2: the two-bank layer before the speed work (tests/reference_two_bank.py);
- new-4/2-mlx: the new layer with stock mlx ops only (compiled index work, one shared sort);
- new-4/2: the new layer as used (one Metal kernel per projection for both banks where
  gather_qmm would use gather_qmv, else as new-4/2-mlx).
The three 4/2 variants share the same two banks (--hot experts at 4 bits, the rest at
--cold-bits). Routing is random: each token takes --top-k distinct experts, a slot lands on a
hot expert with probability --hot-share (a frequency mask puts most of the work on hot experts).

First, for every batch size (and --prefill), the new outputs are compared with the old one
(mx.array_equal); then the kernels per call are counted (mx.export_to_dot, view ops not
counted); then timing. A "step" mimics one generated token: --layers calls of the layer in a
chain (each followed by the MoE sum and an RMS norm, the same for all variants), with
mx.async_eval per step as in generation. Variants are interleaved, --repeats times; the median
microseconds per layer call is reported, and its ratio to plain-4bit.

Memory at Qwen3-30B-A3B sizes: about 0.6 GB of tables plus 0.2 GB while the cold bank is
re-quantized. Run it only when nothing else uses the GPU: timings are meaningless otherwise.
"""

import argparse
import io
import json
import platform
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRESETS = {
    "qwen3-30b-a3b": dict(hidden=2048, intermediate=768, experts=128, top_k=8, layers=48),
    "olmoe": dict(hidden=2048, intermediate=1024, experts=64, top_k=8, layers=16),
}
VIEWS = {"Reshape", "ExpandDims", "Squeeze", "Broadcast", "Slice", "Flatten", "Unflatten", "StopGradient", "Transpose"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(PRESETS), help="dimensions of this model (others override)")
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--intermediate", type=int)
    parser.add_argument("--experts", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--layers", type=int, help="layer calls per step (one generated token)")
    parser.add_argument("--hot", type=int, help="hot experts (default: half)")
    parser.add_argument("--cold-bits", type=int, default=2)
    parser.add_argument("--hot-share", type=float, default=0.8, help="probability that a slot picks a hot expert")
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 16], help="sequences per decode step")
    parser.add_argument("--prefill", type=int, nargs="*", default=[], help="also time prefill chunks of this many tokens")
    parser.add_argument("--steps", type=int, default=32, help="steps per timing")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--check-only", action="store_true", help="bit-exactness and kernel counts, no timing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="append one JSON line with the results")
    args = parser.parse_args()
    dims = dict(PRESETS.get(args.model, {}))
    for name in ("hidden", "intermediate", "experts", "top_k", "layers"):
        if getattr(args, name) is not None:
            dims[name] = getattr(args, name)
    missing = [name for name in ("hidden", "intermediate", "experts", "top_k") if name not in dims]
    if missing:
        parser.error(f"give --model or {', '.join('--' + m.replace('_', '-') for m in missing)}")
    dims.setdefault("layers", 16)
    hot_count = args.hot if args.hot is not None else dims["experts"] // 2

    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.switch_layers import SwitchGLU

    from expert_mask import two_bank_kernel
    from expert_mask.mixed import TwoBankExperts, _linear, _two_bank_forward
    from tests.reference_two_bank import reference_like

    rng = np.random.default_rng(args.seed)
    mx.random.seed(args.seed)
    D, I, E, k = dims["hidden"], dims["intermediate"], dims["experts"], dims["top_k"]

    source = SwitchGLU(D, I, E)  # float weights replaced below, a projection and a chunk at a time
    for name, (out_dims, in_dims) in {"gate_proj": (I, D), "up_proj": (I, D), "down_proj": (D, I)}.items():
        parts = []
        for start in range(0, E, 8):
            w = mx.random.uniform(-(in_dims**-0.5), in_dims**-0.5, (min(8, E - start), out_dims, in_dims)).astype(mx.bfloat16)
            parts.append(mx.quantize(w, group_size=64, bits=4))
            mx.eval(parts[-1])
        weight, scales, biases = (mx.concatenate([part[i] for part in parts]) for i in range(3))
        mx.eval(weight, scales, biases)
        del parts
        setattr(source, name, _linear(weight, scales, biases, None, 64, 4))
    source.freeze()
    mx.clear_cache()

    hot = sorted(rng.choice(E, size=hot_count, replace=False).tolist())
    new = TwoBankExperts(source, hot, 4, args.cold_bits)
    variants = {
        "plain-4bit": source,
        "old-4/2": reference_like(new),
        "new-4/2-mlx": _two_bank_forward(new.hot, new.cold, new._rows, new._key, fused=False),
        "new-4/2": new,
    }
    is_hot = np.zeros(E, dtype=bool)
    is_hot[hot] = True
    weights = np.where(is_hot, args.hot_share / hot_count, (1 - args.hot_share) / (E - hot_count))

    def routing(tokens):
        # k distinct experts per token, drawn by `weights` without replacement (Gumbel top-k).
        picks = np.argsort(-(np.log(weights) + rng.gumbel(size=(tokens, E))), axis=-1)[:, :k]
        return mx.array(picks.astype(np.uint32))

    def kernels(out):
        f = io.StringIO()
        mx.export_to_dot(f, out)
        counts = Counter(re.findall(r'label ="([^"]+)"', f.getvalue()))
        return sum(n for name, n in counts.items() if name not in VIEWS)

    shapes = [("decode", b) for b in args.batch] + [("prefill", p) for p in args.prefill]
    result = {
        "dims": dims,
        "hot": hot_count,
        "cold_bits": args.cold_bits,
        "hot_share": args.hot_share,
        "fused_kernel": new.fused,
        "machine": platform.machine(),
        "mlx": mx.__version__,
        "rows": [],
    }
    print(f"layer: hidden {D}, intermediate {I}, {E} experts, top-{k}; {hot_count} hot at 4 bits, the rest at {args.cold_bits}; "
          f"fused kernel {'on' if new.fused else 'off (no Metal)'}", flush=True)

    for kind, tokens in shapes:
        x = mx.random.normal((tokens, D)).astype(mx.bfloat16)
        indices = routing(tokens)
        mx.eval(x, indices)
        counts = {name: kernels(layer(x, indices)) for name, layer in variants.items()}  # before any eval
        outs = {name: layer(x, indices) for name, layer in variants.items()}
        exact = {name: bool(mx.array_equal(outs[name], outs["old-4/2"])) for name in ("new-4/2-mlx", "new-4/2")}
        qmv = [two_bank_kernel.uses_qmv(tokens * k, n, tokens * k >= 64) for n in (hot_count, E - hot_count)]
        if not new.fused or not any(qmv):
            uses = "stock ops"
        elif all(qmv):
            uses = "kernel for both banks"
        else:
            uses = f"sort, kernel for the {'hot' if qmv[0] else 'cold'} bank, gather_qmm_rhs for the other"
        print(f"{kind} {tokens:>4}: new == old bit for bit: mlx {exact['new-4/2-mlx']}, new {exact['new-4/2']} ({uses}); "
              f"kernels per call: " + ", ".join(f"{n} {c}" for n, c in counts.items()), flush=True)
        result["rows"].append({"kind": kind, "tokens": tokens, "bit_exact": exact, "kernels": counts, "new_path": uses})
        if not all(exact.values()):
            print("NOT BIT-EXACT: stopping before timing", flush=True)
            args.check_only = True

    if not args.check_only:
        for row in result["rows"]:
            tokens, layers = row["tokens"], dims["layers"]
            steps = args.steps if row["kind"] == "decode" else max(2, args.steps // 8)
            routes = [routing(tokens) for _ in range(layers * 4)]  # cycled; distinct per layer in a step
            mx.eval(routes)
            x0 = mx.random.normal((tokens, D)).astype(mx.bfloat16)
            mx.eval(x0)

            def run(layer, n_steps):
                x = x0
                t0 = time.perf_counter()
                for s in range(n_steps):
                    for l in range(layers):
                        y = layer(x, routes[(s * layers + l) % len(routes)])
                        x = mx.fast.rms_norm(y.sum(axis=-2), None, 1e-6)
                    mx.async_eval(x)
                mx.eval(x)
                return time.perf_counter() - t0

            for layer in variants.values():
                run(layer, args.warmup)
            times = {name: [] for name in variants}
            for _ in range(args.repeats):
                for name, layer in variants.items():
                    times[name].append(run(layer, steps) / (steps * layers) * 1e6)
            row["us_per_layer"] = {name: statistics.median(t) for name, t in times.items()}
            row["us_per_layer_all"] = times
            base = row["us_per_layer"]["plain-4bit"]
            cells = ", ".join(f"{n} {t:.0f} us ({base / t:.2f}x plain speed)" for n, t in row["us_per_layer"].items())
            print(f"{row['kind']} {tokens:>4}: {cells}", flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
