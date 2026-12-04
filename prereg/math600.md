+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On MATH level-5 problems 200-599, which no run has scored yet: (H1) uniform 3 bits solve fewer problems
than 4 bits; (H2) the mixed point 88:21 and (H3) the mixed point 72:24 are not worse than 4 bits by more than 5
points; (H4) 88:21 solves more problems than uniform 3 bits at the same memory; (H5) the MATH mask at 64 hot solves
more problems than the GSM8K mask at 64 hot."""
null = """McNemar: discordant problems are equally likely in both directions. Non-inferiority (H2, H3): the 4-bit model
solves more than 5 points more problems than the mixed point."""
statistic = """Per variant the problems solved of 400 (scripts/gsm8k_eval.py --task math and scripts/tiers_acc.py, greedy,
up to 2048 tokens, last boxed answer, expert_mask/math_answer.py). H1: exact one-sided McNemar test, uniform 3 bits
against 4 bits. H4, H5: exact two-sided McNemar tests. H2, H3: the 95% confidence interval of the paired difference
in accuracy (Wald interval of the McNemar difference, (c - b) / n with its standard error from the discordant
counts) must lie above -0.05. Holm over the three McNemar tests (m = 3), alpha 0.05; the two non-inferiority
intervals are 95% each, not corrected."""
go = """H1, H4, H5: significant after Holm with the predicted sign. H2, H3: the lower end of the interval above -0.05."""
stop = """A McNemar test that is not significant, or a non-inferiority interval that reaches below -0.05, withdraws that
claim; the paper reports the 400-problem result and the 200-problem one side by side."""
disaster = """A variant is missing for one of the two chunks, or the 4-bit model solves a share of 200-599 that differs
from that of 0-199 by more than 15 points (a sign that the problems or the checker changed): no test is read until
it is explained."""
experiments = ["scripts/weekend/50_math_more.sh", "scripts/gsm8k_eval.py", "scripts/tiers_acc.py", "scripts/math_summary.py", "expert_mask/math_answer.py", "scripts/math600_confirm.py", "scripts/window2_summary.py"]
data = ["data/eval/math.jsonl", "runs/2026-11-27_qwen_math_more"]
alpha = 0.05
m = 3
correction = "holm"
[[amendments]]
date = "2026-11-28"
data_seen = false
what = "scripts/math600_confirm.py added to the experiments: it computes the registered statistic and writes the JSON results file that osaudit run --prereg needs (the summary scripts print tables). scripts/window2_summary.py is listed because the statistic uses its sign_flip_p, mcnemar and holm."
why = "Written and tested on made-up data (tests/test_confirm.py) before any data of the registered runs existed; nothing in the hypotheses, data, tests, alpha or m changed."
+++

# MATH problems 200-599: accuracy of the mixed points, confirmed on new problems

Registered on 28 November 2026, before stage 50 of the queue has scored any problem of 200-599
(`runs/2026-11-27_qwen_math_more` holds no results). The stage was cut from 200-999 to 200-599 on 28 November at
03:16, before it started. Variants: squeeze with the MATH mask at 64 hot, 72:24 and 88:21 by the MATH mask, the
GSM8K mask at 64 hot, 4 bits, uniform 3 bits.

On problems 0-199 (seen): 88:21 solved 120 against 121 at 4 bits, 72:24 116, uniform 3 bits 107, the MATH mask 112
and the GSM8K mask 107. Those numbers chose nothing in this registration except the margin: 5 points is the size of
a difference the paper would call a loss.
