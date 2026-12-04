+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On Inkling 2 Mini, at the memory of uniform 3 bits (3.5 bits per expert weight), the own-workload mask
with 64 of 128 experts hot (in the source format, the rest at 2 bits) drifts less from the source model than uniform 3
bits on each of the five workloads (J1 chat, J2 HumanEval, J3 MBPP, J4 GSM8K, J5 agent), as it does on Qwen3-30B-A3B."""
null = "For each workload, the per-request KL difference own mask - uniform 3 bits is symmetric around zero."
statistic = """KL(source || variant) per answer token on the source's top-128 tokens plus a rest bucket
(scripts/kl_eval_inkling.py, as in prereg/inkling.md), per request, on all 25 evaluated requests of each workload of
the recording runs/2026-11-29_inkling (the second 25 of each workload's 50; the first 25 pick the masks, as before).
Per workload the mean paired difference own - uniform 3 bits over its 25 requests, two-sided sign-flip permutation test
(100,000 flips, seed 0, scripts/window2_summary.py sign_flip_p), Holm over the 5 tests, alpha 0.05
(scripts/inkling64_confirm.py)."""
go = """A test significant after Holm with the own mask lower: at equal memory the own mask is closer to the source than
uniform 3 bits on that workload of Inkling, and the paper says so beside the Qwen result."""
stop = """Not significant: the paper says the own mask's lead at equal memory was not shown on that workload of Inkling.
Significant the other way: the paper says uniform 3 bits are closer there, and the claim "on every workload" stays
with the models where it held."""
disaster = """Checked before any test is read (scripts/inkling64_confirm.py): a variant or a request missing (the five
own masks on their own 25 requests, uniform 3 bits on all 125); the own masks not at the memory of uniform 3 bits
(bits per expert weight off by more than 0.01); uniform 3 bits on the first 10 evaluated requests of a workload off
their KL in runs/2026-11-29_inkling_e3_kl by more than 1e-4 relative (same reference, same code and MLX 0.32.5); the
own mask at 64 hot drifting more than the same workload's mask at 32 hot on those 10 requests (its hot experts are a
superset, so it cannot unless the masks are not applied). Then the pipeline is broken and no test is read until it is
fixed."""
experiments = ["scripts/weekend/87_inkling64.sh", "scripts/kl_eval_inkling.py", "scripts/inkling64_confirm.py", "scripts/window2_summary.py"]
data = ["runs/2026-12-01_inkling_64hot_kl"]
alpha = 0.05
m = 5
correction = "holm"
+++

# Inkling 2 Mini at equal memory: the own mask at 64 hot against uniform 3 bits

Registered on 1 December 2026, before any variant with 64 hot experts was run on Inkling:
`runs/2026-12-01_inkling_64hot_kl` does not exist. Stage 87 of the queue makes it (`scripts/weekend/87_inkling64.sh`).

## Why

The second blind review asked for it. On Inkling only 32 of 128 experts were kept hot (`prereg/inkling.md`), at 3.0
bits per expert weight, and there uniform 3 bits, with more memory (3.5), drift less than the own mask on four
workloads of five. The paper's main comparison is at equal memory: 64 hot at 4 bits (4.5 bits per weight with scales)
and 64 at 2 (2.5) is 3.5 bits, the memory of uniform 3 bits. On Qwen3-30B-A3B the own mask at 64 hot drifts less than
uniform 3 bits on every workload, 1.3 to 8.8 times (`prereg/kl100.md`, H1, 75 new requests per workload); on OLMoE
at its equal-memory budget too. The predictions take that direction on every workload.

## What has been seen

All KL of `runs/2026-11-29_inkling_e3_kl`: on the first 10 evaluated requests of each workload, uniform 3 bits, uniform
2 bits and the masks at 32 hot. On those requests uniform 3 bits drift less than the own mask at 32 hot on chat,
HumanEval, MBPP and the agent prompts, and more on GSM8K. Not seen: any variant with 64 hot experts on Inkling, and
any KL on the other 15 evaluated requests of each workload (their answers are recorded and were not scored).

## Run

The reference files of the first 10 requests per workload are copied from `runs/2026-11-29_inkling_e3_kl/reference`;
those of the other 15 are computed. Variants: uniform 3 bits, and the five own masks at 64 hot, each scored on its own
workload's requests only (`--own-only`). About an hour.

## Reported, not tested

Per workload the mean KL of both variants and their ratio; the own mask at 64 hot against uniform 3 bits on the first
10 requests beside the 32-hot comparison of the paper.
