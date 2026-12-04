+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On OLMoE-1B-7B-0125-Instruct, oMLX's enhanced mixed-precision quantizer (oQe) is compared with our
two-precision variants of the 4-bit source at the same total memory. (Q1) oQ level 3 (oQ3e) against our own-workload
mask at 40 of 64 experts hot (4/2, 3.29 GB; 32 hot before the amendment of 1 December 2026) and (Q2) oQ level 2.5 (oQ2.5e) against our own mask at 16 hot (2.68 GB):
which drifts less from the 4-bit model, per workload; no direction is predicted. (H3) oQ3e drifts less than uniform
3 bits on every workload: the check that the competitor is a strong one (since the amendment, oQ3e holds 6.6% more
memory than uniform 3 bits). (Q4, Q5) the same two
pairs on GSM8K accuracy, with the GSM8K mask (Q4 at 40 hot); no direction is predicted."""
null = """KL: for each pair and workload, the per-request KL difference is symmetric around zero. Accuracy: discordant
problems are equally likely in both directions."""
statistic = """KL(4-bit || variant) per answer token on the reference's top-128 tokens plus a rest bucket (scripts/kl_eval.py),
per request, on the 25 evaluated requests of each of the five workloads of runs/2026-11-25_olmoe (24 on chat: the
one evaluated request found in oQe's calibration texts is scored but left out of the tests,
runs/2026-11-29_oqe_calib_overlap.txt); per pair and workload the mean paired difference oQ - ours, two-sided sign-flip permutation test (100,000 flips, seed 0,
scripts/window2_summary.py sign_flip_p): Q1, Q2 and H3, 15 tests. GSM8K accuracy on problems 50-349 (300, greedy, up
to 512 tokens, scripts/gsm8k_eval.py), exact two-sided McNemar (scripts/window2_summary.py mcnemar): Q4, Q5. Holm
over all 17 tests, alpha 0.05 (scripts/oq_olmoe_confirm.py)."""
go = """Q1, Q2, Q4, Q5: a test significant after Holm names the side that drifts less (or solves more) on that workload;
the paper states the winner only there. H3: confirmed on a workload when significant after Holm with oQ3e lower."""
stop = """A Q test that is not significant after Holm: the paper says no difference was shown on that workload at 25
requests (or 300 problems) and claims neither side. H3 not confirmed or reversed on a workload: the paper says oQ3e
did not beat uniform 3 bits there, so the comparison on that workload is against a weak competitor."""
disaster = """Checked before any test is read (scripts/oq_olmoe_confirm.py): an oQ checkpoint whose total bytes differ from
its partner variant's by more than 1% (scripts/checkpoint_size.py, before any KL; the run stops there); a variant,
a request or a problem missing; the KL of any of our variants, per workload, more than 5% off its earlier exact KL
(runs/2026-11-26_e3_kl; the top-128 KL of the new run was 0.5% below the exact one on average,
runs/2026-11-26_e3_kl_topk_check); our GSM8K counts off their earlier ones (runs/2026-11-26_e3_gsm8k) by more than 3
problems at 4 bits or 6 for a variant. Then the pipeline is broken and no test is read until it is fixed."""
experiments = ["scripts/weekend/70_oq_olmoe.sh", "scripts/v07_oq_olmoe.sh", "scripts/checkpoint_size.py", "scripts/calib_overlap.py", "scripts/kl_eval.py", "scripts/gsm8k_eval.py", "scripts/oq_olmoe_confirm.py", "scripts/window2_summary.py"]
data = ["runs/2026-11-29_olmoe_oq_kl", "runs/2026-11-29_olmoe_oq_gsm8k"]
alpha = 0.05
m = 17
correction = "holm"
[[amendments]]
date = "2026-12-01"
data_seen = false
what = "Q1 and Q4 pair oQ3e with our variant at 40 of 64 experts hot (4/2, 3.75 bits per expert weight, 3,288,240,128 B) instead of 32 hot (3,086,913,536 B); H3 stays against uniform 3 bits, now at 6.6% less memory than oQ3e. scripts/v07_oq_olmoe.sh adds 40 hot to the KL and GSM8K runs (32 hot stays, reported) and checks oQ3e's size against the 40-hot memory; scripts/oq_olmoe_confirm.py tests the new pairs and compares GSM8K counts with an earlier run only for variants that have one (40 hot has none)."
why = "The registered size check stopped stage 70 on 30 November 2026 before any KL: oQ3e came out at 3,289,878,528 B, 6.6% over its partner. oQ level 3 keeps every expert at its base 3 bits and raises attention, embeddings and the head, so it cannot reach 3.09 GB at any target; moving the target, the remedy the registration names, cannot help. 40 hot is the budget of ours closest to oQ3e's memory (ratio 1.0005). The authors chose this pairing on 1 December 2026. Nothing of the registered runs existed then except sizes.jsonl, the size check itself: no KL or accuracy of oQ, and no KL or accuracy of ours at 40 hot on OLMoE."
+++

# oQe against two precisions on OLMoE, at equal memory

Registered on 29 November 2026, before any oQ checkpoint of OLMoE exists: the bf16 checkpoint is not downloaded yet,
and `runs/2026-11-29_olmoe_oq_kl` and `runs/2026-11-29_olmoe_oq_gsm8k` do not exist. Stage 70 of the queue makes
them (`scripts/v07_oq_olmoe.sh`).

## Why equal total memory

oQ spends its bit budget on every matrix of the model, not only on the experts: it raises sensitive attention and
embedding matrices toward 8 bits until the whole model reaches its target (`omlx/oq.py`, `_build_quant_plan`). Our
variants keep everything outside the experts at the 4 bits of the source. A pairing by expert bits alone would give
oQ more memory, so each oQ checkpoint is paired with the variant that holds the same total bytes. From the headers of
the two checkpoints (read on 29 November 2026 at the pinned revisions):

| | tensors outside the experts | experts | total |
|---|---|---|---|
| 4-bit source | 268,341,248 B | 3,623,878,656 B (4.5 bits per weight) | 3,892,219,904 B |
| 4/2 at 32 hot, uniform 3 bits | 268,341,248 B | 2,818,572,288 B (3.5) | 3,086,913,536 B |
| 4/2 at 16 hot | 268,341,248 B | 2,415,919,104 B (3.0) | 2,684,260,352 B |

oQ's `target_bpw` counts all 6,919,028,736 weights of the model's matrices with their scales and offsets
(`_estimate_effective_bpw`); the norms (266,240 B) are outside it. The targets are therefore 3.569 for oQ3e and 3.103
for oQ2.5e. oQ's own defaults for these levels are 3.6 and 3.1 (`_OQ_BPW_TARGETS`), so neither level is pushed far
from what it was made for. oQ boosts until it reaches the target, so it lands at or slightly above it: within the
1% tolerance, the difference goes in oQ's favour.

## What is seen and what is not

Our side is seen: the KL and GSM8K accuracy of our variants on these requests and problems are in the paper (E3,
`runs/2026-11-26_e3_kl`, `runs/2026-11-26_e3_gsm8k`). The new run scores them again against a top-128 reference, as
every other KL of the paper is scored, so that both sides of a pair are measured by the same reference. oQ's side is
not seen. No earlier result says which side should win at equal memory, so Q1, Q2, Q4 and Q5 predict no direction;
the registration fixes the pairs, the tests and the threshold before oQ is run, so that the comparison cannot be
chosen after the fact. H3 predicts a direction because oQ is built to beat uniform rounding.

The masks were picked on the other 25 requests of each workload, as in the paper.

## oQe's calibration texts

oQe builds its importance matrix from oMLX's own texts (`omlx/oqe_calibration_data.json`, sha256 9c3a3c03…, last
changed in oMLX commit 6bfbe19 of 23 November 2026): chat, code, tool calling, reasoning and several languages, close
to our workloads. `scripts/calib_overlap.py` looked for every request of ours (all 50 per workload) and every GSM8K
problem of 50-349 in them (`runs/2026-11-29_oqe_calib_overlap.txt`). None of the HumanEval, MBPP, GSM8K and agent
requests and none of the 300 problems is there. Three chat requests are, all from OpenAssistant, which both sets
draw on: two are picking requests (they chose our chat mask, which is our side) and one,
`chat/1d46e985-6a5a-4072-bf0d-a9628eea212e`, is evaluated. That one is left out of the chat tests on both sides, so
the chat tests run on 24 requests; its KL is reported with the rest.

## Amendment of 1 December 2026: oQ3e against 40 hot

The size check of step 1c stopped stage 70 on 30 November 2026 at 21:59, before any KL (`sizes.jsonl`): oQ2.5e holds
1.002 of its partner's memory, oQ3e 1.066. oQ level 3 keeps all experts at its base 3 bits (groups of 64, 3.5 bits
per weight), exactly what our 3.09 GB variants hold in their experts, and then raises attention matrices to 6 and 8
bits, the embeddings to 8 and the head to 6 (`omlx/oq.py`); outside the experts it holds 471 MB against the source's
268 MB. It landed at 3.80 bits per weight, its ceiling for level 3, not at the target. So no target can bring oQ3e
to 3.09 GB, and the remedy the registration names (move the target and quantize again) does not apply.

oQ3e is therefore paired with the variant of ours whose memory it does hold: 4/2 at 40 of 64 experts hot, the
experts at (40 x 4.5 + 24 x 2.5) / 64 = 3.75 bits per weight.

| | tensors outside the experts | experts | total |
|---|---|---|---|
| 4/2 at 40 hot | 268,341,248 B | 3,019,898,880 B (3.75) | 3,288,240,128 B |
| oQ3e (oq3e-t3.569) | | | 3,289,878,528 B (1.0005 of 40 hot) |

39 and 41 hot are also within 1% (1.008 and 0.993); 40 is the closest. Q1 and Q4 now test oQ3e against our own mask
and the GSM8K mask at 40 hot. H3 is kept as registered, oQ3e against uniform 3 bits, but uniform 3 bits now hold 6.6%
less memory than oQ3e, so a confirmed H3 says less about oQ than it would at equal memory; the paper says so. Q2,
Q5, the tests, alpha, m and the disaster checks are unchanged, except that GSM8K counts are compared with an
earlier run only for the variants that have one: our variants at 40 hot were never run on OLMoE. 32 hot stays in
both runs and is reported. The pairing was chosen by memory alone, by the authors, before any KL or accuracy of oQ or of
40 hot existed.

## Reported, not tested

The KL of both oQ checkpoints on every workload against uniform 2 and 3 bits and both mask budgets; expert bits per
weight and total bytes of each checkpoint (`sizes.jsonl`); the time to quantize.
