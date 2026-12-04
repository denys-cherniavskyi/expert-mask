"""Memory of Inkling 2 Mini and of its two-precision variants, from the checkpoint's config and weight index.

    python scripts/inkling_estimate.py --out runs/2026-11-27_inkling_estimate.md

Inputs (data/inkling2-mini/, from mlx-community/Inkling-2-Mini-oQ4e-mtp at revision
3eea042751cd296b7266628a8342c1749242e1fe): config.json (sizes, per-layer quantization) and
model.safetensors.index.json (tensor names, total bytes). No weights are read.

Expert table bytes per weight: NVFP4 4 bits + an 8-bit scale per 16 (+ a float32 tensor scale per expert);
MXFP8 8 bits + an 8-bit scale per 32; affine b bits + a bf16 scale and bias per group. Everything that is not a
routed expert (attention, embedding, head, vision tower) is the index's total minus the expert tables; the draft
model (mtp.safetensors) is not loaded by the scripts and not counted.
"""

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "inkling2-mini"
GB = 1e9


def bits_per_weight(spec):
    mode = spec.get("mode", "affine")
    if mode == "nvfp4":
        return 4 + 8 / 16
    if mode == "mxfp8":
        return 8 + 8 / 32
    return spec["bits"] + 32 / spec["group_size"]


def expert_layers(config, index):
    """Per layer: (format spec of w13, of w2, weights per projection, experts); formats checked against the index."""
    text, quant = config["text_config"], config["quantization"]
    default = {k: quant[k] for k in ("group_size", "bits", "mode")}
    hidden, inter, experts = text["hidden_size"], text["intermediate_size"], text["n_routed_experts"]
    names = set(index["weight_map"])
    out = []
    for layer in range(text["num_hidden_layers"]):
        specs = []
        for which, weights in (("w13", 2 * inter * hidden), ("w2", hidden * inter)):
            spec = quant.get(f"model.layers.{layer}.mlp.experts.{which}", default)
            prefix = f"model.layers.{layer}.mlp.experts.{which}."
            has = {kind for kind in ("biases", "global_scale") if prefix + kind in names}
            expected = {"affine": {"biases"}, "nvfp4": {"global_scale"}, "mxfp8": set()}[spec.get("mode", "affine")]
            if has != expected:
                raise SystemExit(f"layer {layer} {which}: the config says {spec}, the index has {sorted(has)}")
            specs.append((spec, weights))
        out.append((layer, specs, experts))
    return out


def source_bytes(layers):
    total = 0.0
    for _, specs, experts in layers:
        for spec, weights in specs:
            total += experts * weights * bits_per_weight(spec) / 8
            if spec.get("mode") == "nvfp4":
                total += experts * 4
    return total


def variant_bytes(layers, hot, cold_bits, cold_group=64):
    total = 0.0
    for _, specs, experts in layers:
        for spec, weights in specs:
            total += hot * weights * bits_per_weight(spec) / 8 + (spec.get("mode") == "nvfp4") * hot * 4
            total += (experts - hot) * weights * (cold_bits + 32 / cold_group) / 8
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--budgets", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    config = json.loads((args.data / "config.json").read_text())
    index = json.loads((args.data / "model.safetensors.index.json").read_text())
    layers = expert_layers(config, index)
    text = config["text_config"]
    loop = text["loop_config"]
    checkpoint = index["metadata"]["total_size"]
    experts = source_bytes(layers)
    rest = checkpoint - experts
    weights = sum(experts_n * w for _, specs, experts_n in layers for _, w in specs)
    one_layer = experts / len(layers)
    formats = {}
    for layer, specs, _ in layers:
        formats.setdefault(json.dumps(specs[0][0], sort_keys=True), []).append(layer)
    visits = loop["core_start"] + (loop["core_end"] - loop["core_start"]) * loop["num_passes"] + text["num_hidden_layers"] - loop["core_end"]
    lines = [
        "# Inkling 2 Mini: memory of the source model and of the two-precision variants",
        "",
        "Made by `python scripts/inkling_estimate.py --out runs/2026-11-27_inkling_estimate.md` from `data/inkling2-mini/` "
        "(config.json and model.safetensors.index.json of mlx-community/Inkling-2-Mini-oQ4e-mtp, revision 3eea042751cd296b7266628a8342c1749242e1fe). "
        "Estimates from tensor sizes, not measured.",
        "",
        f"- {text['num_hidden_layers']} layers, core {loop['core_start']}-{loop['core_end'] - 1} run {loop['num_passes']} times: {visits} MoE calls per token; "
        f"{text['n_routed_experts']} experts, top-{text['num_experts_per_tok']}, hidden {text['hidden_size']}, expert intermediate {text['intermediate_size']}.",
        "- Expert formats (config, checked against the tensor names of the index): "
        + "; ".join(f"layers {v[0]}-{v[-1]} {json.loads(k)}" for k, v in formats.items()) + ".",
        f"- Checkpoint (index total): {checkpoint / GB:.2f} GB; routed expert tables {experts / GB:.2f} GB "
        f"({weights / 1e9:.2f} G weights, {8 * experts / weights:.2f} bits per weight); everything else {rest / GB:.2f} GB; "
        f"one layer's experts {one_layer / GB:.2f} GB.",
        "",
        "| variant | expert tables, GB | bits per expert weight | model in memory, GB | peak while scoring with --reload, GB (no activations) |",
        "|---|---|---|---|---|",
        f"| source | {experts / GB:.2f} | {8 * experts / weights:.2f} | {checkpoint / GB:.2f} | {checkpoint / GB:.2f} |",
    ]
    for cold in (3, 2):
        size = variant_bytes(layers, 0, cold)
        lines.append(f"| all {cold}-bit | {size / GB:.2f} | {8 * size / weights:.2f} | {(rest + size) / GB:.2f} | {(rest + size + one_layer) / GB:.2f} |")
    for budget in args.budgets:
        size = variant_bytes(layers, budget, 2)
        lines.append(f"| 4/2 hot={budget} | {size / GB:.2f} | {8 * size / weights:.2f} | {(rest + size) / GB:.2f} | {(rest + size + one_layer) / GB:.2f} |")
    lines += [
        "",
        "Peak while scoring with `--reload`: the variant's model plus one layer's source experts, which are read while that "
        "layer's banks are built and then dropped. Without `--reload` the source experts stay too: add "
        f"{experts / GB:.2f} GB. Activations and the MLX buffer cache come on top.",
        "",
    ]
    text_out = "\n".join(lines)
    if args.out:
        args.out.write_text(text_out)
    print(text_out)


if __name__ == "__main__":
    main()
