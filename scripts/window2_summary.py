"""Window 2 on Qwen3-30B-A3B: paired comparisons over the KL, GSM8K stress and noise runs, no model needed.

    python scripts/window2_summary.py > runs/2026-11-27_qwen_window2_summary.md

Reads runs/2026-11-26_qwen_e3_kl/results.jsonl (every KL variant of windows 1 and 2),
runs/2026-11-26_qwen_e3_stress/ (GSM8K problems 50-149), runs/2026-11-26_qwen_e3_gsm8k/4-bit.jsonl
(the 4-bit answers of window 1, batch 16) and runs/2026-11-27_qwen_noise/4-bit.jsonl (the same model
at batch 8). Variants not run yet are skipped, so it can be run while the queue is still going.

Statistics:
- KL: the unit is the request (tokens of one answer are not independent). Per pair of variants on the
  same evaluated requests: mean difference, 95% bootstrap interval over requests (10 000 resamples,
  seed 0), wins, and a two-sided sign-flip permutation p (100 000 random flips, seed 0). p values of
  one table are Holm-corrected together.
- GSM8K: accuracy with a 95% Wilson interval for each variant alone; pairs on the same problems with
  b (first right, second wrong) and c (the reverse) shown apart and the exact McNemar test: one-sided
  for "worse than 4-bit" (Kübler et al., arXiv 2602.10144), two-sided for own mask vs random;
  Holm-corrected per table. Mean generated tokens and answers that hit the 512-token limit.
- KL compares variants on the same requests only; KL of different prompt sets is never compared.
Also writes <kl>/bytes_curve.csv: memory of the expert tables against KL on GSM8K for every line
(uniform, 4/2, 4/0, with and without Qwen's super experts kept), for the quality-vs-bytes figure.
"""

import argparse
import csv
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


def sign_flip_p(diff, n=100_000, seed=0):
    """Two-sided p of the mean paired difference under random sign flips (+1 smoothing)."""
    rng = np.random.default_rng(seed)
    observed = abs(diff.mean())
    signs = rng.choice((-1.0, 1.0), size=(n, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    return (1 + (null >= observed - 1e-15).sum()) / (n + 1)


def holm(ps):
    """Holm-Bonferroni adjusted p values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar(b, c, one_sided=False):
    """Exact McNemar. one_sided: p of seeing c or fewer of the b + c discordant pairs going the second's way
    when both are equally likely, i.e. evidence that the first is worse (b small, c large) is p(b or fewer)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(b + 1)) / 2**n if one_sided else sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, tail if one_sided else 2 * tail)


def short(variant):
    """'4/0 hot=32 mask=set:gsm8k' -> '4/0 hot=32 set:gsm8k'."""
    return variant.replace(" mask=", " ")


class KL:
    def __init__(self, path):
        self.results = {r["variant"]: r for r in map(json.loads, path.read_text().splitlines())}

    def has(self, variant, name):
        return variant in self.results and any(k.startswith(name + "/") for k in self.results[variant]["requests"])

    def values(self, variant, name):
        rows = self.results[variant]["requests"]
        ids = sorted(k for k in rows if k.startswith(name + "/"))
        return ids, np.array([rows[i]["kl"] for i in ids])

    def gb(self, variant):
        return self.results[variant]["bytes"] / 1e9


def paired_table(kl, title, rows, note=""):
    """rows: (set, first, second). Holm over the rows that exist."""
    found = []
    for name, first, second in rows:
        if not (kl.has(first, name) and kl.has(second, name)):
            continue
        ids_a, a = kl.values(first, name)
        ids_b, b = kl.values(second, name)
        assert ids_a == ids_b, (first, second, name)
        found.append((name, first, second, a, b, sign_flip_p(a - b)))
    if not found:
        return []
    adjusted = holm([row[-1] for row in found])
    lines = [f"## {title}", ""]
    if note:
        lines += [note, ""]
    lines += ["Δ = first − second, negative: the first drifts less. ratio = KL second / KL first. p: sign-flip permutation, Holm over this table.", ""]
    lines += ["| set | first | second | KL first | KL second | Δ [95% CI] | ratio | first wins | p (Holm) |", "|---|---|---|---|---|---|---|---|---|"]
    for (name, first, second, a, b, _), p in zip(found, adjusted):
        low, high = bootstrap(a - b)
        lines.append(
            f"| {name} | {short(first)} | {short(second)} | {a.mean():.3f} | {b.mean():.3f} | "
            f"{(a - b).mean():+.3f} [{low:+.3f}, {high:+.3f}] | {b.mean() / a.mean():.2f} | {(a < b).sum()}/{len(a)} | {p:.4f} |"
        )
    return lines + [""]


def sensitivity_section(kl):
    rows = []
    for budget in (32, 64):
        for name in SETS:
            own = f"4/2 hot={budget} mask=set:{name}"
            rows += [(name, f"4/2 hot={budget} mask=fs:{name}", own), (name, f"4/2 hot={budget} mask=s:{name}", own)]
    lines = paired_table(kl, "Frequency × sensitivity and sensitivity alone against frequency, own sets", rows,
                         "Masks of the same size on the set's own evaluated requests; cold experts at 2 bits.")
    # The counts the paper cites: workload and budget pairs where each kind is significantly better or worse.
    found = [(first, kl.values(first, name)[1] - kl.values(second, name)[1]) for name, first, second in rows
             if kl.has(first, name) and kl.has(second, name)]
    if found:
        adjusted = holm([sign_flip_p(d) for _, d in found])
        lines += ["| mask | pairs | significantly less drift than frequency | significantly more |", "|---|---|---|---|"]
        for kind, label in (("fs:", "frequency × sensitivity"), ("s:", "sensitivity alone")):
            sel = [(d, p) for (first, d), p in zip(found, adjusted) if f"mask={kind}" in first]
            better = sum(1 for d, p in sel if p < 0.05 and d.mean() < 0)
            worse = sum(1 for d, p in sel if p < 0.05 and d.mean() > 0)
            lines.append(f"| {label} | {len(sel)} | {better} | {worse} |")
        lines.append("")
    return lines


def budget_section(kl):
    lines = ["## Own mask by number of hot experts, KL on each set's own requests", ""]
    lines += ["| variant | GB (experts) | " + " | ".join(SETS) + " |", "|---|---|" + "---|" * len(SETS)]
    variants = ["all-2bit"] + [f"4/2 hot={b}" for b in (8, 16, 24, 32, 48, 64)] + ["4/3 hot=64", "all-3bit"]
    for v in variants:
        cells, gbs = [], []
        for name in SETS:
            full = v if v.startswith("all-") else f"{v} mask=set:{name}"
            if kl.has(full, name):
                cells.append(f"{kl.values(full, name)[1].mean():.3f}")
                gbs.append(kl.gb(full))
            else:
                cells.append("—")
        if gbs:
            gb = f"{min(gbs):.2f}" if max(gbs) - min(gbs) < 0.005 else f"{min(gbs):.2f}–{max(gbs):.2f}"
            lines.append(f"| {v} | {gb} | " + " | ".join(cells) + " |")
    lines.append("")
    rows = []
    for name in SETS:
        for v in ("4/2 hot=24", "4/2 hot=48", "4/2 hot=64", "4/3 hot=64"):
            rows.append((name, f"{v} mask=set:{name}", "all-3bit"))
        rows.append((name, f"4/3 hot=64 mask=set:{name}", f"4/2 hot=64 mask=set:{name}"))
    return lines + paired_table(kl, "Paired: 24, 48, 64 hot and 4/3 against uniform 3 bits (64 hot at 2 bits has the bytes of uniform 3 bits)", rows)


LINES = (
    ("uniform", lambda v: v in ("all-2bit", "all-3bit", "4-bit")),
    ("4/2 own", lambda v: v.startswith("4/2") and v.endswith("mask=set:gsm8k")),
    ("4/2 random", lambda v: v.startswith("4/2") and v.endswith("mask=random")),
    ("4/0 own", lambda v: v.startswith("4/0") and v.endswith("mask=set:gsm8k")),
    ("4/0 own +se", lambda v: v.startswith("4/0") and v.endswith("mask=set:gsm8k+se")),
    ("4/0 random", lambda v: v.startswith("4/0") and v.endswith("mask=random")),
    ("4/0 random +se", lambda v: v.startswith("4/0") and v.endswith("mask=random+se")),
    ("4/3 own", lambda v: v.startswith("4/3") and v.endswith("mask=set:gsm8k")),
)


def hot_of(variant):
    return int(variant.split("hot=")[1].split()[0]) if "hot=" in variant else None


def stress_section(kl, csv_path):
    points = []
    for variant in kl.results:
        line = next((name for name, test in LINES if test(variant)), None)
        if line is None or not kl.has(variant, "gsm8k"):
            continue
        values = kl.values(variant, "gsm8k")[1]
        low, high = bootstrap(values - values.mean()) + values.mean() if len(values) > 1 else (values.mean(), values.mean())
        points.append((line, variant, hot_of(variant), kl.gb(variant), kl.results[variant]["bits_per_weight"], values.mean(), low, high))
    points.sort(key=lambda p: (p[0], p[3]))
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["line", "variant", "hot", "expert_gb", "bits_per_weight", "kl_mean", "kl_low", "kl_high"])
        for p in points:
            writer.writerow([p[0], p[1], p[2] if p[2] is not None else "", f"{p[3]:.4f}", f"{p[4]:.4f}", f"{p[5]:.5f}", f"{p[6]:.5f}", f"{p[7]:.5f}"])
    lines = ["## Quality against memory, KL on GSM8K requests", ""]
    lines += [f"All lines on the same 25 GSM8K requests; data for the figure: `{csv_path.relative_to(ROOT)}`.", ""]
    lines += ["| line | variant | GB (experts) | bits/weight | KL [95% CI of the mean] |", "|---|---|---|---|---|"]
    for line, variant, _, gb, bpw, mean, low, high in points:
        lines.append(f"| {line} | {short(variant)} | {gb:.2f} | {bpw:.2f} | {mean:.3f} [{low:.3f}, {high:.3f}] |")
    lines.append("")
    rows = []
    for hot in (8, 16, 32, 64):
        rows += [("gsm8k", f"4/0 hot={hot} mask=set:gsm8k", f"4/0 hot={hot} mask=random"),
                 ("gsm8k", f"4/0 hot={hot} mask=set:gsm8k+se", f"4/0 hot={hot} mask=random+se"),
                 ("gsm8k", f"4/0 hot={hot} mask=set:gsm8k+se", f"4/0 hot={hot} mask=set:gsm8k"),
                 ("gsm8k", f"4/0 hot={hot} mask=random+se", f"4/0 hot={hot} mask=random"),
                 ("gsm8k", f"4/2 hot={hot} mask=set:gsm8k", f"4/2 hot={hot} mask=random")]
    for hot in (71, 85):
        rows.append(("gsm8k", f"4/0 hot={hot} mask=set:gsm8k+se", f"4/0 hot={hot} mask=random+se"))
    rows += [("gsm8k", "4/0 hot=71 mask=set:gsm8k+se", "all-2bit"), ("gsm8k", "4/0 hot=85 mask=set:gsm8k+se", "4/2 hot=32 mask=set:gsm8k")]
    lines += paired_table(kl, "Paired on GSM8K requests: own vs random, super experts kept vs not, equal bytes", rows,
                          "71 hot removed ≈ the bytes of all-2bit; 85 hot removed ≈ the bytes of 4/2 at 32 hot (see the GB column above).")
    rows = []
    for name in SETS:
        rows.append((name, f"4/2 hot=32 mask=set:{name}+se", f"4/2 hot=32 mask=set:{name}"))
    lines += paired_table(kl, "Super experts kept at 4 bits, cold at 2 bits, 32 hot, own sets", rows)
    return lines


def equal_bytes_section(kl, eq):
    """Removal at 85 hot (+se) against 4/2 at 32 hot, every mask on every set: same bytes (10.83 vs 10.87 GB)."""
    if eq is None:
        return []
    lines = ["## Equal bytes on all five workloads: drop (85 hot, super experts kept) against squeeze (32 hot, rest at 2 bits)", ""]
    lines += ["Expert tables 10.83 GB against 10.87 GB. Cell: KL drop / KL squeeze on that set's 25 requests; ✓ marks the",
              "cells where dropping drifts less (Holm over the whole table, sign-flip p < 0.05).", ""]
    masks = [f"set:{s}" for s in SETS] + ["all-sets", "random"]
    rows, tests = [], []
    for mask in masks:
        cells = []
        for name in SETS:
            drop, squeeze = f"4/0 hot=85 mask={mask}+se", f"4/2 hot=32 mask={mask}"
            if not (eq.has(drop, name) and kl.has(squeeze, name)):
                cells.append(None)
                continue
            ids_a, a = eq.values(drop, name)
            ids_b, b = kl.values(squeeze, name)
            assert ids_a == ids_b, (drop, squeeze, name)
            tests.append(sign_flip_p(a - b))
            cells.append((a.mean(), b.mean(), len(tests) - 1))
        rows.append((mask, cells))
    if not tests:
        return []
    adjusted = holm(tests)
    lines += ["| mask | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    for mask, cells in rows:
        out = []
        for cell in cells:
            if cell is None:
                out.append("—")
            else:
                a, b, i = cell
                mark = " ✓" if a < b and adjusted[i] < 0.05 else (" ✗" if a > b and adjusted[i] < 0.05 else "")
                out.append(f"{a:.3f} / {b:.3f}{mark}")
        lines.append(f"| {mask} | " + " | ".join(out) + " |")
    lines += ["", "✗: dropping drifts more (significant). Own-mask cells are on the diagonal.", ""]
    # The counts the paper cites (Section "Squeeze versus Drop"): significant cells by own and other masks.
    # "not own" is split by kind too: another workload's mask, the all-workload mask, a random one.
    kinds = ("own", "not own", "other workload", "all workloads", "random")
    count = {(kind, mark): 0 for kind in kinds for mark in "✓✗"}
    cells_by = {kind: 0 for kind in kinds}
    for mask, cells in rows:
        for name, cell in zip(SETS, cells):
            if cell is None:
                continue
            own = mask == f"set:{name}"
            split = "all workloads" if mask == "all-sets" else "random" if mask == "random" else "other workload"
            for kind in (("own",) if own else ("not own", split)):
                cells_by[kind] += 1
                a, b, i = cell
                if adjusted[i] < 0.05:
                    count[(kind, "✓" if a < b else "✗")] += 1
    lines += ["| masks | cells | dropping drifts less (✓) | dropping drifts more (✗) |", "|---|---|---|---|"]
    lines += [f"| {kind} | {cells_by[kind]} | {count[(kind, '✓')]} | {count[(kind, '✗')]} |" for kind in kinds] + [""]
    own = []
    for name in SETS:
        drop71 = f"4/0 hot=71 mask=set:{name}+se"
        if eq.has(drop71, name) and kl.has("all-2bit", name):
            own.append((name, eq.values(drop71, name)[1].mean(), kl.values("all-2bit", name)[1].mean()))
    if own:
        lines += ["Drop to 71 hot (own mask, super experts kept, 9.05 GB) against all experts at 2 bits (9.06 GB):", ""]
        lines += ["| set | drop 71 | all-2bit |", "|---|---|---|"] + [f"| {n} | {a:.3f} | {b:.3f} |" for n, a, b in own] + [""]
    return lines


def file_of(variant):
    return variant.replace("/", "-").replace(" ", "_").replace("=", "").replace(":", "-") + ".jsonl"


def load_answers(path, ids=None):
    if not path.exists():
        return None
    rows = {row["id"]: row for row in map(json.loads, path.read_text().splitlines())}
    if ids is not None:
        rows = {i: rows[i] for i in ids if i in rows}
    return rows


def gsm_section(stress, window1, max_tokens=512):
    summary = [json.loads(line) for line in (stress / "summary.jsonl").read_text().splitlines()] if (stress / "summary.jsonl").exists() else []
    answers = {item["variant"]: load_answers(stress / file_of(item["variant"])) for item in summary}
    answers = {k: v for k, v in answers.items() if v}
    if not answers:
        return []
    ids = sorted(next(iter(answers.values())), key=lambda i: int(i.split("/")[1]))
    reference = load_answers(window1 / "4-bit.jsonl", ids)
    if reference and len(reference) == len(ids):
        answers = {"4-bit": reference, **answers}
    lines = [f"## GSM8K, problems {ids[0].split('/')[1]}–{ids[-1].split('/')[1]}, growing damage", ""]
    lines += ["The 4-bit row is window 1's run (batch 16) on the same problems.", ""]
    lines += ["| variant | accuracy [95% Wilson] | mean generated tokens | hit 512 tokens |", "|---|---|---|---|"]
    for variant, rows in answers.items():
        k, n = sum(r["correct"] for r in rows.values()), len(rows)
        low, high = wilson(k, n)
        generated = [r["generated"] for r in rows.values()]
        lines.append(f"| {variant} | {k / n:.2f} [{low:.2f}, {high:.2f}] | {np.mean(generated):.0f} | {sum(g >= max_tokens for g in generated)} |")
    lines.append("")
    pairs = [(v, "4-bit", True) for v in answers if v != "4-bit"]
    for v in answers:
        if "mask=set:gsm8k" in v:
            rival = v.replace("mask=set:gsm8k", "mask=random")
            if rival in answers:
                pairs.append((v, rival, False))
    found = []
    for first, second, one_sided in pairs:
        if first not in answers or second not in answers:
            continue
        a, s = answers[first], answers[second]
        b = sum(a[i]["correct"] and not s[i]["correct"] for i in a)
        c = sum(s[i]["correct"] and not a[i]["correct"] for i in a)
        found.append((first, second, one_sided, b, c, mcnemar(b, c, one_sided)))
    adjusted = holm([row[-1] for row in found])
    lines += ["b = first right and second wrong, c = the reverse. Against 4-bit the test is one-sided (is the variant worse);",
              "own mask against random is two-sided. Holm over this table.", ""]
    lines += ["| first | second | b | c | McNemar p (Holm) | sided |", "|---|---|---|---|---|---|"]
    for (first, second, one_sided, b, c, _), p in zip(found, adjusted):
        lines.append(f"| {first} | {second} | {b} | {c} | {p:.2g} | {'one' if one_sided else 'two'} |")
    return lines + [""]


def noise_section(noise, window1):
    rows = load_answers(noise / "4-bit.jsonl")
    if not rows:
        return []
    reference = load_answers(window1 / "4-bit.jsonl", sorted(rows))
    same_text = sum(rows[i]["text"] == reference[i]["text"] for i in rows)
    b = sum(reference[i]["correct"] and not rows[i]["correct"] for i in rows)
    c = sum(rows[i]["correct"] and not reference[i]["correct"] for i in rows)
    k_a, k_b, n = sum(r["correct"] for r in reference.values()), sum(r["correct"] for r in rows.values()), len(rows)
    return [
        "## Noise floor: the same 4-bit model, batch 16 (window 1) against batch 8", "",
        f"{n} problems. Same answer text: {same_text}/{n}. Accuracy {k_a / n:.2f} vs {k_b / n:.2f};"
        f" right only at batch 16: {b}, right only at batch 8: {c} (exact McNemar two-sided p = {mcnemar(b, c):.2g}).",
        "Any variant whose b and c against 4-bit are of this size cannot be told from the 4-bit model on this set.", "",
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kl", type=Path, default=ROOT / "runs/2026-11-26_qwen_e3_kl")
    parser.add_argument("--stress", type=Path, default=ROOT / "runs/2026-11-26_qwen_e3_stress")
    parser.add_argument("--window1", type=Path, default=ROOT / "runs/2026-11-26_qwen_e3_gsm8k")
    parser.add_argument("--noise", type=Path, default=ROOT / "runs/2026-11-27_qwen_noise")
    parser.add_argument("--equal-bytes", type=Path, default=ROOT / "runs/2026-11-27_qwen_equal_bytes")
    args = parser.parse_args()
    kl = KL(args.kl / "results.jsonl")
    lines = ["# Window 2 on Qwen3-30B-A3B: paired comparisons", "", "Generated by `scripts/window2_summary.py`. KL(4-bit ‖ variant) in nats per answer token,",
             "on the 4-bit model's own recorded answers (top-128 + rest bucket, a lower bound of the full KL). The reference is",
             "the 4-bit model, not BF16: this is damage on top of 4 bits. Lower KL means behaviour closer to the 4-bit model,",
             "not necessarily better answers.", ""]
    lines += sensitivity_section(kl)
    lines += budget_section(kl)
    lines += stress_section(kl, args.kl / "bytes_curve.csv")
    eq_results = args.equal_bytes / "results.jsonl"
    lines += equal_bytes_section(kl, KL(eq_results) if eq_results.exists() else None)
    lines += gsm_section(args.stress, args.window1)
    lines += noise_section(args.noise, args.window1)
    sys.stdout.write("\n".join(lines))


if __name__ == "__main__":
    main()
