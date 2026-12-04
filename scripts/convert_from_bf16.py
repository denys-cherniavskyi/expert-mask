"""Uniform low-bit experts made once from the bf16 weights, in the 4-bit source's format everywhere else.

    python scripts/convert_from_bf16.py --bf16 Qwen/Qwen3-30B-A3B-Instruct-2507 --revision <rev> \
        --source4 <folder of the recorded 4-bit source> --expert-bits 3 --out models/qwen-experts3-from-bf16

The paper's uniform baseline ("all-3bit") requantizes the experts of the 4-bit source to 3 bits, so its expert weights
are rounded twice (bf16 -> 4 bits -> 3 bits). This makes the same layout from the bf16 weights with mlx-lm's convert,
rounded once: every routed expert matrix (".switch_mlp.") at --expert-bits with groups of 64, every other module as the
4-bit source stores it (its config's per-module settings, e.g. the routers at 8 bits, and its default otherwise). The
memory then equals that of all-3bit (scripts/checkpoint_size.py checks it), and only the experts' rounding differs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def predicate(source_quantization: dict, expert_bits: int, group_size: int = 64):
    """mlx-lm quant_predicate: the 4-bit source's setting per module, the experts at expert_bits."""
    default = {"bits": source_quantization["bits"], "group_size": source_quantization["group_size"]}
    overrides = {k: v for k, v in source_quantization.items() if isinstance(v, dict)}

    def choose(path: str, module, config=None):
        if not hasattr(module, "to_quantized"):
            return False
        if ".switch_mlp." in path or path.endswith(".switch_mlp"):
            return {"bits": expert_bits, "group_size": group_size}
        if path in overrides:
            setting = overrides[path]
            return {"bits": setting["bits"], "group_size": setting["group_size"]} if setting else False
        return default

    return choose


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bf16", required=True, help="bf16 checkpoint (repo or folder)")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--source4", type=Path, required=True, help="folder of the 4-bit source the runs were recorded with")
    parser.add_argument("--expert-bits", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    from mlx_lm import convert

    quantization = json.loads((args.source4 / "config.json").read_text())["quantization"]
    convert(args.bf16, str(args.out), quantize=True, q_bits=quantization["bits"], q_group_size=quantization["group_size"],
            revision=args.revision, quant_predicate=predicate(quantization, args.expert_bits))
    made = json.loads((args.out / "config.json").read_text())["quantization"]
    experts = {v["bits"] for k, v in made.items() if isinstance(v, dict) and ".switch_mlp." in k}
    print(f"{args.out.name}: experts at {sorted(experts)} bits, other modules as the 4-bit source")


if __name__ == "__main__":
    main()
