"""E3 on OLMoE: paired comparisons over the KL, GSM8K and speed runs, no model needed.

    python scripts/e3_summary.py > runs/2026-11-26_e3_summary.md
    python scripts/e3_summary.py --kl runs/2026-11-26_qwen_e3_kl --gsm runs/2026-11-26_qwen_e3_gsm8k \
        --speed none --budgets 32 64 --title "Qwen3-30B-A3B" > runs/2026-11-26_qwen_e3_summary.md

Uniform 3-bit is compared with every budget (equal memory at half the experts hot).

KL: per prompt set, the mean difference of per-request KL between two variants on the same
evaluated requests, with a 95% bootstrap interval over requests (10 000 resamples, seed 0) and
how many of the requests the first variant wins. GSM8K: accuracy with a 95% Wilson interval;
pairs of variants on the same problems with the exact two-sided McNemar test.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SETS = ("chat", "humaneval", "mbpp", "gsm8k", "agent")


def bootstrap(diff, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def kl_section(results, budgets):
    def per_request(variant, name):
        rows = results[variant]["requests"]
        ids = sorted(k for k in rows if k.startswith(name + "/"))
        return ids, np.array([rows[i]["kl"] for i in ids])

    lines = ["## KL(4-bit ‖ variant), paired by request", ""]
    lines += ["Mean KL per answer token, 25 evaluated requests per set. Δ = first − second (negative: the first drifts less).", ""]
    lines += ["| set | budget | first | second | KL first | KL second | Δ [95% CI] | first wins |", "|---|---|---|---|---|---|---|---|"]
    for name in SETS:
        for budget in budgets:
            own = f"4/2 hot={budget} mask=set:{name}"
            pairs = [(own, f"4/2 hot={budget} mask=random"), (own, f"4/2 hot={budget} mask=all-sets"), (own, "all-3bit")]
            for first, second in pairs:
                ids_a, a = per_request(first, name)
                ids_b, b = per_request(second, name)
                assert ids_a == ids_b
                low, high = bootstrap(a - b)
                lines.append(
                    f"| {name} | {budget} | {first.split('mask=')[1] if 'mask=' in first else first} | "
                    f"{second.split('mask=')[1] if 'mask=' in second else second} | {a.mean():.3f} | {b.mean():.3f} | "
                    f"{(a - b).mean():+.3f} [{low:+.3f}, {high:+.3f}] | {(a < b).sum()}/{len(a)} |"
                )
    lines.append("")

    # Cross-set: which mask is best for each evaluated set at each budget.
    lines += ["### Best mask per evaluated set", "", "| budget | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    for budget in budgets:
        cells = []
        for name in SETS:
            scores = {}
            for mask in [f"set:{s}" for s in SETS] + ["all-sets", "random"]:
                _, values = per_request(f"4/2 hot={budget} mask={mask}", name)
                scores[mask] = values.mean()
            best = min(scores, key=scores.get)
            cells.append(f"{best} ({scores[best]:.3f})")
        lines.append(f"| {budget} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def gsm_section(GSM, budgets):
    summary = [json.loads(line) for line in (GSM / "summary.jsonl").read_text().splitlines()]
    answers = {}
    for item in summary:
        path = GSM / (item["variant"].replace("/", "-").replace(" ", "_").replace("=", "").replace(":", "-") + ".jsonl")
        answers[item["variant"]] = {row["id"]: row["correct"] for row in map(json.loads, path.read_text().splitlines())}
    lines = ["## GSM8K, problems 50–349 of the test split", ""]
    lines += ["| variant | bits/weight | accuracy [95% Wilson] | hit 512 tokens |", "|---|---|---|---|"]
    for item in summary:
        k = sum(answers[item["variant"]].values())
        n = len(answers[item["variant"]])
        low, high = wilson(k, n)
        lines.append(f"| {item['variant']} | {item['bits_per_weight']:.2f} | {k / n:.3f} [{low:.3f}, {high:.3f}] | {item['hit_max_tokens']} |")
    lines += ["", "Paired on the same problems: b = first right and second wrong, c = the reverse.", ""]
    lines += ["| first | second | first − second | b | c | McNemar p |", "|---|---|---|---|---|---|"]
    measured = [b for b in budgets if f"4/2 hot={b} mask=set:gsm8k" in answers]
    small, large = min(measured), max(measured)
    pairs = [
        (f"4/2 hot={large} mask=set:gsm8k", "all-3bit"),
        (f"4/2 hot={large} mask=set:gsm8k", "4-bit"),
        (f"4/2 hot={large} mask=set:gsm8k", f"4/2 hot={large} mask=random"),
        (f"4/2 hot={small} mask=set:gsm8k", "all-3bit"),
        (f"4/2 hot={small} mask=set:gsm8k", f"4/2 hot={small} mask=random"),
        (f"4/2 hot={small} mask=set:gsm8k", f"4/2 hot={small} mask=all-sets"),
        (f"4/2 hot={small} mask=set:gsm8k", f"4/2 hot={small} mask=set:chat"),
        (f"4/2 hot={small} mask=set:chat", "all-2bit"),
        ("all-3bit", "4-bit"),
    ]
    for first, second in pairs:
        if first not in answers or second not in answers:
            continue
        a, s = answers[first], answers[second]
        b = sum(a[i] and not s[i] for i in a)
        c = sum(s[i] and not a[i] for i in a)
        diff = (sum(a.values()) - sum(s.values())) / len(a)
        lines.append(f"| {first} | {second} | {diff:+.3f} | {b} | {c} | {mcnemar(b, c):.3f} |")
    lines.append("")
    return lines


def speed_section(SPEED):
    lines = ["## Speed and memory, batch 1, M1 Pro", ""]
    lines += ["Mean over 3 GSM8K and 3 agent prompts; decode = 256 greedy tokens after the prompt.", ""]
    lines += ["| variant | experts GB | all weights GB | prefill tok/s | decode tok/s |", "|---|---|---|---|---|"]
    for item in map(json.loads, SPEED.read_text().splitlines()):
        prefill = np.mean([p["prefill_tps"] for p in item["prompts"]])
        decode = np.mean([p["decode_tps"] for p in item["prompts"]])
        lines.append(f"| {item['variant']} | {item['expert_gb']:.2f} | {item['weights_gb']:.2f} | {prefill:.0f} | {decode:.1f} |")
    lines.append("")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-11-26_e3_kl")
    parser.add_argument("--gsm", default=str(ROOT / "runs/2026-11-26_e3_gsm8k"), help="'none' to skip")
    parser.add_argument("--speed", default=str(ROOT / "runs/2026-11-26_e3_speed/speed.jsonl"), help="'none' to skip")
    parser.add_argument("--budgets", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--title", default="OLMoE")
    args = parser.parse_args()
    results = {item["variant"]: item for item in map(json.loads, (args.kl / "results.jsonl").read_text().splitlines())}
    lines = [f"# E3 on {args.title}: paired comparisons", "", "Generated by `scripts/e3_summary.py`.", ""]
    lines += kl_section(results, args.budgets)
    if args.gsm != "none" and (Path(args.gsm) / "summary.jsonl").exists():
        lines += gsm_section(Path(args.gsm), args.budgets)
    if args.speed != "none":
        lines += speed_section(Path(args.speed))
    sys.stdout.write("\n".join(lines))


if __name__ == "__main__":
    main()
