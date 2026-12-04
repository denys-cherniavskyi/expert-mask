"""Memory over many hot-set switches of one two-bank layer: live arrays stay, MLX's buffer cache grows unless cleared.

    python scripts/swap_cache_check.py            # no clearing, as e4_kl.py before this check
    python scripts/swap_cache_check.py --clear    # mx.clear_cache() after each switch, as e4_kl.py after it

Added on 28.11.2026 after E4 twice filled the disk with swap on Qwen3-30B-A3B (runs/weekend/queue.2026-11-28_part3.log).
A synthetic 4-bit SwitchGLU of 128 experts (512 x 512, bf16 scales, groups of 64), 64 hot experts at 4 bits and the rest
at 2; 30 switches to random hot sets, each followed by a 1-token and a 16-token call. Prints MLX's active and cache memory.
"""

import argparse
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import SwitchGLU

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from expert_mask.mixed import TwoBankExperts, random_experts  # noqa: E402
from expert_mask.swap import set_hot  # noqa: E402
from tests.test_mixed import call_args, synthetic  # noqa: E402
from tests.test_swap import from_module  # noqa: E402


def mb(n):
    return f"{n / 2**20:.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clear", action="store_true")
    parser.add_argument("--switches", type=int, default=30)
    args = parser.parse_args()
    module = synthetic(SwitchGLU, 512, 512, 128, mx.bfloat16, group_size=64)
    layer = TwoBankExperts(module, random_experts(1, 128, 64, 0)[0], 4, 2, fused=True)
    mx.eval(layer.parameters())

    def calls():
        for n in (1, 16):
            x, idx = call_args(module, n, 8, True, seed=n)
            mx.eval(layer(x, idx))

    calls()
    print(f"clear after each switch: {args.clear}; layer {mb(sum(v.nbytes for _, v in tree_flatten(layer.parameters())))} MB")
    print(f"start: active {mb(mx.get_active_memory())} MB, cache {mb(mx.get_cache_memory())} MB")
    for i in range(1, args.switches + 1):
        set_hot(layer, random_experts(1, 128, 64, i)[0], from_module(module))
        if args.clear:
            mx.clear_cache()
        calls()
        if i % 5 == 0:
            print(f"switch {i}: active {mb(mx.get_active_memory())} MB, cache {mb(mx.get_cache_memory())} MB")


if __name__ == "__main__":
    main()
