"""Size of a checkpoint folder from its safetensors headers alone, and whether it matches a variant's memory.

    python scripts/checkpoint_size.py <folder>
    python scripts/checkpoint_size.py <folder> --name oQ3e --partner <4-bit source folder> --partner-expert-bpw 3.5

Reads only the header of every *.safetensors file in the folder (no weights are loaded), so it runs while another
job holds the GPU. Prints one JSON line: total bytes of all tensors, bytes of the expert tables (tensors under
".experts." or "switch_mlp"), the expert weights the config implies (layers x experts x 3 x hidden x expert width)
and the expert bits per weight (scales and offsets included, as expert_mask/mixed.expert_size counts them).

With --partner, the line also holds the memory of our variant at that expert budget: the partner's tensors outside
the experts (attention, embeddings, norms, router, all as the partner stores them) plus the expert weights at
--partner-expert-bpw. This is what a two-precision variant of the 4-bit source holds in memory (its non-expert
tensors stay at 4 bits). v0.7 pairs each oQ checkpoint with the variant of the same total memory
(prereg/oq_olmoe.md), so the exit code is 1 when the total differs from the partner's by more than --tolerance
(default 1%), and that is checked before any KL is computed. With --closest-hot EXPERTS instead of
--partner-expert-bpw, the line names the hot count whose 4/2 variant of the partner is closest in memory (v0.9 on
Qwen3-30B-A3B, 128 experts: one more hot expert moves the memory by about 0.4%, so some count lands within 1%).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path


def tensor_bytes(folder: Path) -> dict[str, int]:
    """Tensor name -> bytes, from the headers of every *.safetensors file in folder."""
    out: dict[str, int] = {}
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"{folder}: no *.safetensors files")
    for path in files:
        with path.open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            out[name] = end - start
    return out


def is_expert(name: str) -> bool:
    return ".experts." in name or ".switch_mlp." in name


def expert_weights(config: dict) -> int:
    """Weights of all routed expert tables: layers x experts x 3 matrices x hidden x expert width."""
    config = config.get("text_config", config)
    experts = next(config[k] for k in ("num_experts", "num_local_experts", "n_routed_experts") if k in config)
    width = config.get("moe_intermediate_size") or config["intermediate_size"]
    return config["num_hidden_layers"] * experts * 3 * config["hidden_size"] * width


def shown(folder: Path) -> str:
    """The folder as the line names it, with no local path: a Hugging Face cache snapshot as repo@revision, a folder
    under the working directory relative to it, anything else by its last part."""
    parts = folder.resolve().parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3][len("models--"):].replace("--", "/", 1) + "@" + parts[-1]
    try:
        return str(folder.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return folder.name


def size(folder: Path) -> dict:
    sizes = tensor_bytes(folder)
    weights = expert_weights(json.loads((folder / "config.json").read_text()))
    experts = sum(b for name, b in sizes.items() if is_expert(name))
    return {"folder": shown(folder), "bytes": sum(sizes.values()), "expert_bytes": experts, "expert_weights": weights,
            "expert_bits_per_weight": 8 * experts / weights}


def compare(own: dict, partner: dict, partner_bpw: float, tolerance: float) -> dict:
    """own's size against the memory of a variant of partner whose experts are at partner_bpw bits per weight."""
    if own["expert_weights"] != partner["expert_weights"]:
        raise SystemExit(f"{own['folder']} and {partner['folder']}: different expert shapes")
    target = partner["bytes"] - partner["expert_bytes"] + round(partner["expert_weights"] * partner_bpw / 8)
    ratio = own["bytes"] / target
    return {"partner": partner["folder"], "partner_expert_bits_per_weight": partner_bpw, "partner_bytes": target,
            "ratio": ratio, "tolerance": tolerance, "matches": abs(ratio - 1) <= tolerance}


def closest_hot(own: dict, partner: dict, experts: int, tolerance: float, hot_bpw: float = 4.5, cold_bpw: float = 2.5) -> dict:
    """The hot-expert count h whose two-precision variant of partner (h of `experts` per layer at hot_bpw, the rest at
    cold_bpw) holds the memory closest to own's, and how close it is."""
    def memory(h):
        return partner["bytes"] - partner["expert_bytes"] + round(partner["expert_weights"] * (h * hot_bpw + (experts - h) * cold_bpw) / experts / 8)
    h = min(range(experts + 1), key=lambda k: abs(memory(k) - own["bytes"]))
    ratio = own["bytes"] / memory(h)
    return {"partner": partner["folder"], "hot": h, "partner_expert_bits_per_weight": (h * hot_bpw + (experts - h) * cold_bpw) / experts,
            "partner_bytes": memory(h), "ratio": ratio, "tolerance": tolerance, "matches": abs(ratio - 1) <= tolerance}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--name", default=None, help="label written into the line")
    parser.add_argument("--variant", default=None, help="the name a KL run scores the checkpoint under, written into the line")
    parser.add_argument("--partner", type=Path, default=None, help="the 4-bit source the variants are made from")
    parser.add_argument("--partner-expert-bpw", type=float, default=None, help="expert bits per weight of the variant")
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--closest-hot", type=int, default=None, metavar="EXPERTS",
                        help="with --partner: the hot count (of EXPERTS per layer, 4/2 bits) whose memory is closest")
    args = parser.parse_args(argv)
    line = size(args.folder)
    if args.name:
        line = {"name": args.name, **line}
    if args.variant:
        line = {"variant": args.variant, **line}
    if args.partner is not None and args.closest_hot:
        line.update(closest_hot(line, size(args.partner), args.closest_hot, args.tolerance))
    elif args.partner is not None:
        if args.partner_expert_bpw is None:
            parser.error("--partner needs --partner-expert-bpw or --closest-hot")
        line.update(compare(line, size(args.partner), args.partner_expert_bpw, args.tolerance))
    print(json.dumps(line), flush=True)
    return 0 if line.get("matches", True) else 1


if __name__ == "__main__":
    sys.exit(main())
