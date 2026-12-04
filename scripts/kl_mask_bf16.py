"""KL to the bf16 model of masks whose experts are quantized once from the bf16 weights, in oQ's layout elsewhere.

    python scripts/kl_mask_bf16.py runs/2026-11-26_qwen runs/2026-11-28_qwen_more --pick 25 --eval-skip 25 \\
        --bf16 <bf16 folder> --reference runs/2026-12-01_qwen_mask_bf16_kl --out runs/2026-12-01_qwen_mask_bf16_kl \\
        --budgets 64 20 --uniform 3

The paper's masks sit on the 4-bit source: hot experts keep its weights, cold ones are rounded again to 2 bits, and
attention and embeddings stay at its 4 bits. oQ starts from bf16 and keeps attention, embeddings and the output head at
8 bits (its Qwen3-30B-A3B checkpoints: those at 8 bits with groups of 64, the routers in bf16). This scores the same
masks built the other way (prereg/mask_bf16.md): the bf16 model is loaded, attention, embeddings and the head are
quantized to --layout-bits with groups of 64, the routers and norms stay bf16 (oQ's layout), and the experts of every
layer are quantized once from bf16, the mask's hot experts to 4 bits and the rest to 2 (expert_mask/mixed.py on
SwitchLinear experts). --uniform B adds every expert at B bits in the same layout (round to nearest, no calibration).

Masks: per workload, the experts the first --pick requests' answers use most (scripts/kl_eval.py), at each --budget;
the 64-hot masks must be those of runs/2026-11-28_qwen_kl100. Evaluated: the requests after the picking ones, the first
--eval-skip of each workload left out, each mask on its own workload's requests; the uniform variant on all. The
reference is read from <--reference>/reference (scripts/kl_eval.py --reference-model ... --reference-only), never
computed here. Writes <out>/results.jsonl (one line per variant, resumable: variant, expert bits per weight, expert
bytes, total bytes of the model, per request kl/top1/nll) and <out>/mask_bf16_meta.json.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("kl_eval", ROOT / "scripts" / "kl_eval.py")
kl_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kl_eval)

KL100 = ROOT / "runs/2026-11-28_qwen_kl100/meta.json"


def layout_predicate(path: str, module) -> bool:
    """oQ's layout outside the experts: quantize attention, embeddings and the head; keep routers (mlp.gate) in bf16."""
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear

    if isinstance(module, (SwitchLinear, QuantizedSwitchLinear)) or not hasattr(module, "to_quantized"):
        return False
    return not (path.endswith("mlp.gate") or path.endswith("shared_expert_gate"))


def total_bytes(model) -> int:
    from mlx.utils import tree_flatten

    return int(sum(v.nbytes for _, v in tree_flatten(model.parameters())))


def plans(pick, budgets, uniform, num_experts, layers):
    """(name, hot experts per layer or None, hot bits, cold bits): the own masks at each budget, then uniform."""
    out = []
    for name, _, _, mask in kl_eval.variants(pick, budgets, num_experts, layers, 0, ("set",), (2,), False):
        out.append((f"bf16 {name}", mask, 4, 2))
    for bits in uniform:
        out.append((f"bf16 all-{bits}bit", None, bits, bits))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, nargs="+")
    parser.add_argument("--pick", type=int, default=25)
    parser.add_argument("--eval-skip", type=int, default=0)
    parser.add_argument("--bf16", required=True, help="folder of the bf16 checkpoint")
    parser.add_argument("--reference", type=Path, required=True, help="kl_eval.py run folder holding reference/ from the bf16 model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[64])
    parser.add_argument("--uniform", type=int, nargs="*", default=[3])
    parser.add_argument("--layout-bits", type=int, default=8)
    parser.add_argument("--check-masks", type=Path, default=KL100, help="meta.json whose 64-hot masks these must equal")
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load

    from expert_mask.mixed import apply_variant, expert_layers, expert_size, num_experts

    requests = kl_eval.load_requests(args.run)
    names = kl_eval.set_names(requests)
    pick, evaluate = kl_eval.split(requests, args.pick)
    if args.eval_skip:
        evaluate = [r for name in names for r in [x for x in evaluate if x["set"] == name][args.eval_skip :]]
    ref_dir = args.reference / "reference"
    missing = [r["id"] for r in evaluate if not (ref_dir / (r["id"].replace("/", "__") + ".npz")).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} reference files missing in {ref_dir}, e.g. {missing[0]}")

    def build(plan):
        name, mask, hot_bits, cold_bits = plan
        model, _ = load(args.bf16, lazy=True)
        nn.quantize(model, group_size=64, bits=args.layout_bits, class_predicate=layout_predicate)
        layers = [layer for layer, _, _ in expert_layers(model)]
        hot = dict(zip(layers, mask)) if mask is not None else {layer: [] for layer in layers}
        apply_variant(model, hot, hot_bits, cold_bits, keep=False)
        mx.eval(model.parameters())
        return model

    probe, _ = load(args.bf16, lazy=True)
    layers = expert_layers(probe)
    total, n_layers = num_experts(layers[0][2]), len(layers)
    del probe, layers
    gc.collect()
    todo = plans(pick, args.budgets, args.uniform, total, n_layers)
    if 64 in args.budgets and args.check_masks:
        paper = json.loads(args.check_masks.read_text())["masks"]
        for name, mask, _, _ in todo:
            if " hot=64 " in name and paper.get(name.removeprefix("bf16 ")) != mask:
                raise SystemExit(f"{name}: not the mask of {args.check_masks}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mask_bf16_meta.json").write_text(json.dumps({
        "run": [str(r) for r in args.run], "pick": [r["id"] for r in pick], "evaluate": [r["id"] for r in evaluate],
        "bf16": args.bf16, "reference": str(args.reference), "layout_bits": args.layout_bits, "layout_group": 64,
        "routers": "bf16", "masks": {name: mask for name, mask, _, _ in todo if mask is not None}, "versions": {"mlx": mx.__version__},
    }, indent=1))
    results_path = args.out / "results.jsonl"
    done = {json.loads(l)["variant"] for l in results_path.read_text().splitlines()} if results_path.exists() else set()
    for plan in todo:
        name = plan[0]
        if name in done:
            continue
        t0 = time.time()
        model = build(plan)
        size = expert_size(model)
        owner = kl_eval.own_set(name)
        rows = {}
        for request in evaluate:
            if owner is not None and request["set"] != owner:
                continue
            data = np.load(ref_dir / (request["id"].replace("/", "__") + ".npz"))
            trace = request["trace"]
            answer = mx.array(trace.tokens[trace.prompt_len :].astype(np.int32))
            logprobs = kl_eval.answer_logprobs(model, trace)
            rows[request["id"]] = kl_eval.score(mx.array(data["values"]), mx.array(data["indices"]), logprobs, answer)
        line = {"variant": name, "bits_per_weight": size["bits_per_weight"], "bytes": size["bytes"], "total_bytes": total_bytes(model),
                "requests": rows, "seconds": round(time.time() - t0, 1)}
        with results_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"{name}: experts {size['bits_per_weight']:.3f} bits/weight, model {line['total_bytes'] / 1e9:.3f} GB, "
              f"KL {np.mean([r['kl'] for r in rows.values()]):.4f} on {len(rows)} requests, {line['seconds']:.0f} s", flush=True)
        del model
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
