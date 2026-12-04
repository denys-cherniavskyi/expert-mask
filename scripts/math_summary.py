"""MATH level 5 on Qwen3-30B-A3B: KL of every mask on the MATH requests and accuracy, no model needed.

    python scripts/math_summary.py > runs/2026-11-27_qwen_math_summary.md

Reads runs/<date>_qwen_math_kl/results.jsonl (scripts/qwen_math.sh), runs/<date>_qwen_math_acc<cap>/ and
runs/<date>_qwen_math_template/ (scripts/math_template.sh).
Statistics as in scripts/window2_summary.py: KL paired by request (bootstrap interval, sign-flip p, Holm per
table); accuracy with Wilson intervals, b and c apart, exact McNemar one-sided against 4-bit and two-sided between
masks, Holm per table; answers cut at the token cap and answers without a box. Variants not run yet are skipped.
The question of the GSM8K mask on MATH: is the own-mask advantage the workload (math) or the template (GSM8K's)?
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("window2_summary", ROOT / "scripts" / "window2_summary.py")
w2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w2)


def kl_section(kl):
    lines = ["## KL(4-bit ‖ variant) on the 25 evaluated MATH requests", ""]
    lines += ["| variant | GB (experts) | KL [95% CI of the mean] |", "|---|---|---|"]
    order = ["all-2bit", "all-3bit"] + [f"4/{c} hot={h} mask={m}" for c in (2, 0) for h in (64, 32)
                                         for m in ("set:math", "set:gsm8k", "all-sets", "random",
                                                   "set:math+se", "set:gsm8k+se", "all-sets+se", "random+se")]
    for v in order:
        if not kl.has(v, "math"):
            continue
        values = kl.values(v, "math")[1]
        low, high = w2.bootstrap(values - values.mean()) + values.mean()
        lines.append(f"| {w2.short(v)} | {kl.gb(v):.2f} | {values.mean():.3f} [{low:.3f}, {high:.3f}] |")
    lines.append("")
    rows = []
    for c, suffix in ((2, ""), (0, "+se")):
        for h in (64, 32):
            own = f"4/{c} hot={h} mask=set:math{suffix}"
            for rival in ("set:gsm8k", "all-sets", "random"):
                rows.append(("math", own, f"4/{c} hot={h} mask={rival}{suffix}"))
    for h in (64, 32):
        rows.append(("math", f"4/2 hot={h} mask=set:gsm8k", "all-3bit"))
        rows.append(("math", f"4/2 hot={h} mask=set:math", "all-3bit"))
    return lines + w2.paired_table(kl, "Paired on the MATH requests: the math mask against the GSM8K mask, all-sets, random, uniform 3 bits", rows,
                                   "If the GSM8K mask is as close as the math mask, the own-mask advantage on GSM8K was the workload, not its template.")


PAIRS = (("set:gsm8k", "set:math"), ("set:math", "all-sets"), ("set:gsm8k", "random"), ("set:math", "random"))
BOX_PAIRS = (("set:gsm8kbox", "set:gsm8k"), ("set:gsm8kbox", "set:math"))


def overlap_section(masks, pairs=PAIRS, title="Hot experts shared by two masks"):
    """Share of hot experts two masks have in common, per layer, from the masks kl_eval stored in meta.json."""
    lines = [f"## {title} (mean over the 48 layers [min, max]; chance = hot / 128)", ""]
    lines += ["| hot | pair | shared | chance |", "|---|---|---|---|"]
    for h in (64, 32):
        for first, second in pairs:
            a, b = masks.get(f"4/2 hot={h} mask={first}"), masks.get(f"4/2 hot={h} mask={second}")
            if a is None or b is None:
                continue
            shared = np.array([len(set(x) & set(y)) / h for x, y in zip(a, b)])
            lines.append(f"| {h} | {first} & {second} | {shared.mean():.3f} [{shared.min():.3f}, {shared.max():.3f}] | {h / 128:.3f} |")
    return lines + [""]


def template_section(kl, kl_dir, template_dir):
    """The GSM8K prompts recorded with the MATH suffix (scripts/math_template.sh): their mask against the plain GSM8K and the MATH masks."""
    tpl = w2.KL(template_dir / "results.jsonl")
    lines = ["## Template or task: a mask from the GSM8K prompts with the MATH suffix (set:gsm8kbox), on the MATH requests", ""]
    for v in tpl.results:
        if v in kl.results and kl.has(v, "math") and tpl.has(v, "math"):
            diff = np.abs(tpl.values(v, "math")[1] - kl.values(v, "math")[1]).max()
            lines.append(f"Reproducibility: {w2.short(v)} scored again in this run, largest difference on a request {diff:.2g}.")
    merged = w2.KL.__new__(w2.KL)
    merged.results = {**tpl.results, **kl.results}
    rows = []
    for c, suffix in ((2, ""), (0, "+se")):
        for h in (64, 32):
            box = f"4/{c} hot={h} mask=set:gsm8kbox{suffix}"
            rows.append(("math", box, f"4/{c} hot={h} mask=set:gsm8k{suffix}"))
            rows.append(("math", box, f"4/{c} hot={h} mask=set:math{suffix}"))
    lines += [""] + w2.paired_table(merged, "Paired on the MATH requests: the suffixed-GSM8K mask against the plain GSM8K mask and the MATH mask", rows,
                                    "Close to the MATH mask: the prompt template carried the own-mask gain; close to the plain GSM8K mask: the task did.")
    masks = {**json.loads((kl_dir / "meta.json").read_text())["masks"], **json.loads((template_dir / "meta.json").read_text())["masks"]}
    return lines + overlap_section(masks, BOX_PAIRS, "Hot experts shared with the suffixed-GSM8K mask")


def accuracy_section(acc):
    summary = [json.loads(line) for line in (acc / "summary.jsonl").read_text().splitlines()] if (acc / "summary.jsonl").exists() else []
    answers = {item["variant"]: w2.load_answers(acc / w2.file_of(item["variant"])) for item in summary}
    answers = {k: v for k, v in answers.items() if v}
    if not answers:
        return []
    cap = summary[0].get("max_tokens")
    n = len(next(iter(answers.values())))
    lines = [f"## MATH level 5 accuracy, {n} problems, up to {cap} tokens", ""]
    lines += ["| variant | accuracy [95% Wilson] | mean generated tokens | cut at the cap | no box |", "|---|---|---|---|---|"]
    for variant, rows in answers.items():
        k = sum(r["correct"] for r in rows.values())
        low, high = w2.wilson(k, len(rows))
        generated = [r["generated"] for r in rows.values()]
        cut = sum(r.get("hit_max_tokens", g >= cap) for r, g in zip(rows.values(), generated))
        nobox = sum(r.get("answer") in (None, "") for r in rows.values())
        lines.append(f"| {variant} | {k / len(rows):.2f} [{low:.2f}, {high:.2f}] | {np.mean(generated):.0f} | {cut} | {nobox} |")
    lines.append("")
    pairs = [(v, "4-bit", True) for v in answers if v != "4-bit"]
    for v in answers:
        if "mask=set:math" in v:
            for rival in ("mask=set:gsm8k", "mask=random"):
                other = v.replace("mask=set:math", rival)
                if other in answers:
                    pairs.append((v, other, False))
        if v.startswith("4/2 hot=64 mask=set:math"):
            pairs.append((v, "all-3bit", False))
        if v.startswith("4/2/0 "):  # squeeze and drop together (scripts/tiers_acc.py): against squeeze alone and uniform 3 bits
            pairs += [(v, "4/2 hot=64 mask=set:math", False), (v, "all-3bit", False)]
    found = []
    for first, second, one_sided in pairs:
        if first not in answers or second not in answers:
            continue
        a, s = answers[first], answers[second]
        common = [i for i in a if i in s]
        b = sum(a[i]["correct"] and not s[i]["correct"] for i in common)
        c = sum(s[i]["correct"] and not a[i]["correct"] for i in common)
        found.append((first, second, one_sided, b, c, w2.mcnemar(b, c, one_sided)))
    if not found:
        return lines
    adjusted = w2.holm([row[-1] for row in found])
    lines += ["b = first right and second wrong, c = the reverse. One-sided against 4-bit (is the variant worse), two-sided otherwise; Holm.", ""]
    lines += ["| first | second | b | c | McNemar p (Holm) | sided |", "|---|---|---|---|---|---|"]
    for (first, second, one_sided, b, c, _), p in zip(found, adjusted):
        lines.append(f"| {first} | {second} | {b} | {c} | {p:.2g} | {'one' if one_sided else 'two'} |")
    return lines + [""]


MORE_VARIANTS = ("4/2 hot=64 mask=set:math", "4/2 hot=64 mask=set:gsm8k", "all-3bit", "4/2/0 hot=72 warm=24 mask=set:math+se", "4-bit",
                 "4/2/0 hot=88 warm=21 mask=set:math+se")
# (first, second, one-sided): one-sided against 4-bit (is the variant worse), two-sided otherwise.
MORE_PAIRS = ((MORE_VARIANTS[0], MORE_VARIANTS[1], False), (MORE_VARIANTS[0], MORE_VARIANTS[2], False), (MORE_VARIANTS[1], MORE_VARIANTS[2], False),
              (MORE_VARIANTS[3], MORE_VARIANTS[0], False), (MORE_VARIANTS[3], MORE_VARIANTS[2], False),
              (MORE_VARIANTS[3], MORE_VARIANTS[4], True), (MORE_VARIANTS[0], MORE_VARIANTS[4], True),
              (MORE_VARIANTS[5], MORE_VARIANTS[0], False), (MORE_VARIANTS[5], MORE_VARIANTS[2], False), (MORE_VARIANTS[5], MORE_VARIANTS[4], True))


def more_section(acc, more):
    """Problems from 200 on (scripts/math_more.sh, then 200-599 in scripts/weekend/50_math_more.sh; chunks of 200 in more/<start>-<end>/) for the pairs 0-199 could not separate.

    Reported twice: on the new problems alone (an independent test of the direction seen on 0-199) and pooled with
    0-199. Two-sided McNemar on the problems both variants have, Holm over the pairs within each scope.
    """
    chunks = sorted((p for p in more.iterdir() if p.is_dir()), key=lambda p: int(p.name.split("-")[0])) if more.exists() else []
    new = {}
    for variant in MORE_VARIANTS:
        rows = {}
        for chunk in chunks:
            rows.update(w2.load_answers(chunk / w2.file_of(variant)) or {})
        if rows:
            new[variant] = rows
    if not new:
        return []
    old = {v: w2.load_answers(acc / w2.file_of(v)) or {} for v in MORE_VARIANTS}
    pooled = {v: {**old[v], **new.get(v, {})} for v in MORE_VARIANTS if old[v] or v in new}
    lines = [f"## More MATH problems: {', '.join(p.name for p in chunks)} (scripts/math_more.sh), up to 2048 tokens", ""]
    lines += ["Chunks run in order; a variant without a chunk yet has fewer problems. Pairs use the problems both have.", ""]
    lines += ["| scope | variant | problems | accuracy [95% Wilson] | cut at the cap | no box |", "|---|---|---|---|---|---|"]
    for scope, answers in (("new only", new), ("pooled with 0-199", pooled)):
        for variant, rows in answers.items():
            k = sum(r["correct"] for r in rows.values())
            low, high = w2.wilson(k, len(rows))
            cut = sum(r.get("hit_max_tokens", r["generated"] >= 2048) for r in rows.values())
            nobox = sum(r.get("answer") in (None, "") for r in rows.values())
            lines.append(f"| {scope} | {variant} | {len(rows)} | {k / len(rows):.3f} [{low:.3f}, {high:.3f}] | {cut} | {nobox} |")
    lines += ["", "b = first right and second wrong, c = the reverse; exact McNemar, one-sided against 4-bit, two-sided otherwise; Holm over the pairs per scope.", ""]
    lines += ["| scope | first | second | problems | b | c | McNemar p (Holm) | sided |", "|---|---|---|---|---|---|---|---|"]
    for scope, answers in (("new only", new), ("pooled with 0-199", pooled)):
        found = []
        for first, second, one_sided in MORE_PAIRS:
            if first not in answers or second not in answers:
                continue
            a, s = answers[first], answers[second]
            common = [i for i in a if i in s]
            b = sum(a[i]["correct"] and not s[i]["correct"] for i in common)
            c = sum(s[i]["correct"] and not a[i]["correct"] for i in common)
            found.append((first, second, one_sided, len(common), b, c, w2.mcnemar(b, c, one_sided)))
        for (first, second, one_sided, n, b, c, _), p in zip(found, w2.holm([row[-1] for row in found]) if found else []):
            lines.append(f"| {scope} | {first} | {second} | {n} | {b} | {c} | {p:.2g} | {'one' if one_sided else 'two'} |")
    return lines + [""]


def main():
    parser = argparse.ArgumentParser()
    date = (ROOT / "runs" / "qwen_math.date").read_text().strip() if (ROOT / "runs" / "qwen_math.date").exists() else "2026-11-27"
    parser.add_argument("--kl", type=Path, default=ROOT / f"runs/{date}_qwen_math_kl")
    parser.add_argument("--acc", type=Path, default=ROOT / f"runs/{date}_qwen_math_acc2048")
    parser.add_argument("--template", type=Path, default=ROOT / f"runs/{date}_qwen_math_template")
    parser.add_argument("--more", type=Path, default=ROOT / f"runs/{date}_qwen_math_more")
    args = parser.parse_args()
    lines = ["# MATH level 5 on Qwen3-30B-A3B", "", "Generated by `scripts/math_summary.py`. KL in nats per answer token on the 4-bit model's own",
             "recorded answers (up to 1024 tokens); the reference is the 4-bit model. Accuracy with the cap of the accuracy run.", ""]
    if (args.kl / "results.jsonl").exists():
        lines += kl_section(w2.KL(args.kl / "results.jsonl"))
    if (args.kl / "meta.json").exists():
        lines += overlap_section(json.loads((args.kl / "meta.json").read_text())["masks"])
    if (args.template / "results.jsonl").exists():
        lines += template_section(w2.KL(args.kl / "results.jsonl"), args.kl, args.template)
    lines += accuracy_section(args.acc)
    lines += more_section(args.acc, args.more)
    sys.stdout.write("\n".join(lines))


if __name__ == "__main__":
    main()
