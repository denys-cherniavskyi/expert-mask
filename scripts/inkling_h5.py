"""H5 on a looped MoE run: do the loop passes of a layer pick mostly the same experts, so that one mask serves them all?

    python scripts/inkling_h5.py runs/<date>_inkling [--budgets 16 32 64]

No model is needed (any environment of this repository). For every layer the loop runs more than once:
- token overlap: for each token fed in, the share of the k experts two passes both pick (|S_p & S_q| / k), of all
  passes, and the distinct experts of all passes over k; answers (decode rows) and prompts (prefill rows) apart.
  Random k-of-E picks would share k / E;
- mask recall: on the evaluated half of every set (the split of scripts/kl_eval.py), the share of each pass's
  answer activations a mask of B experts built on the picking half holds: one mask for all passes of the layer
  (what expert_mask/inkling.apply_variant serves), a mask per pass, and pass 0's mask for every pass.

Writes <run>/h5.md and <run>/h5.json (or --out).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kl_eval  # noqa: E402
from expert_mask.loop_analysis import looped_layers, mask_recall, pass_overlap  # noqa: E402


def analyze(requests, num_experts, budgets):
    traces = [r["trace"] for r in requests]
    moe_layers = traces[0].moe_layers
    if not looped_layers(moe_layers):
        raise SystemExit("no layer is visited more than once: not a looped model's run")
    top_k = traces[0].experts.shape[-1]
    out = {"requests": len(requests), "top_k": int(top_k), "num_experts": int(num_experts), "random_overlap": top_k / num_experts}
    for phase in ("decode", "prefill"):
        overlap = pass_overlap(traces, num_experts, phase)
        out[phase] = {
            str(layer): {"pairs": {f"{p}-{q}": v for (p, q), v in e["pairs"].items()}, "all": e["all"], "distinct": e["distinct"]}
            for layer, e in overlap.items()
        }
    pick, evaluate = kl_eval.split(requests)
    out["recall"] = {}
    for budget in budgets:
        recall = mask_recall([r["trace"] for r in pick], [r["trace"] for r in evaluate], num_experts, budget)
        out["recall"][str(budget)] = {str(layer): v for layer, v in recall.items()}
    return out


def report(result, run):
    k, e = result["top_k"], result["num_experts"]
    lines = [
        f"# H5: loop passes and their experts ({run})",
        "",
        f"{result['requests']} requests; top-{k} of {e} experts, so random picks would share {result['random_overlap']:.3f} of them.",
        "",
    ]
    for phase, label in (("decode", "answers (decode rows)"), ("prefill", "prompts (prefill rows)")):
        table = result[phase]
        pairs = list(next(iter(table.values()))["pairs"])
        lines += [
            f"## Token overlap between passes, {label}",
            "",
            "Mean over tokens of |S_p & S_q| / k for each pair of passes, of all passes, and distinct experts of all passes / k.",
            "",
            "| layer | " + " | ".join(f"passes {p}" for p in pairs) + " | all | distinct |",
            "|---|" + "---|" * (len(pairs) + 2),
        ]
        for layer, v in table.items():
            lines.append(f"| {layer} | " + " | ".join(f"{v['pairs'][p]:.3f}" for p in pairs) + f" | {v['all']:.3f} | {v['distinct']:.2f} |")
        mean = {p: np.mean([v["pairs"][p] for v in table.values()]) for p in pairs}
        lines.append("| mean | " + " | ".join(f"{mean[p]:.3f}" for p in pairs) + f" | {np.mean([v['all'] for v in table.values()]):.3f} | {np.mean([v['distinct'] for v in table.values()]):.2f} |")
        lines.append("")
    lines += [
        "## Mask recall per pass (evaluated half, answers)",
        "",
        "Share of a pass's answer activations the mask holds, mean over the looped layers; masks from the picking half.",
        "",
    ]
    for budget, table in result["recall"].items():
        passes = len(next(iter(table.values()))["shared"])
        lines += [f"### {budget} experts per layer", "", "| mask | " + " | ".join(f"pass {p}" for p in range(passes)) + " |", "|---|" + "---|" * passes]
        for kind, label in (("shared", "one for all passes"), ("own", "one per pass"), ("first", "pass 0's for all")):
            cells = [np.mean([v[kind][p] for v in table.values()]) for p in range(passes)]
            lines.append(f"| {label} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path, nargs="+", help="run folder(s) of scripts/record_inkling.py")
    parser.add_argument("--budgets", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--num-experts", type=int, default=None, help="experts per layer (default: num_experts in the run's meta.json)")
    parser.add_argument("--out", type=Path, default=None, help="folder for h5.md and h5.json (default: the first run)")
    args = parser.parse_args(argv)
    requests = kl_eval.load_requests(args.run)
    num_experts = args.num_experts or json.loads((args.run[0] / "meta.json").read_text()).get("num_experts")
    if not num_experts:
        raise SystemExit("give --num-experts (the run's meta.json does not say)")
    result = analyze(requests, num_experts, args.budgets)
    out = args.out or args.run[0]
    out.mkdir(parents=True, exist_ok=True)
    (out / "h5.json").write_text(json.dumps(result, indent=1))
    (out / "h5.md").write_text(report(result, ", ".join(str(r) for r in args.run)))
    print(f"done: {out / 'h5.md'}")


if __name__ == "__main__":
    main()
