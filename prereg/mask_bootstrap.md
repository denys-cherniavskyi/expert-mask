+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On Qwen3-30B-A3B, a workload mask with 64 of 128 experts hot does not owe its lead over uniform 3 bits
to the particular 25 requests that picked it: on each workload (S1 chat, S2 HumanEval, S3 MBPP, S4 GSM8K, S5 agent),
of four masks picked on bootstrap resamples of those 25 requests, even the one that drifts most stays closer to the
4-bit model than uniform 3 bits at the same memory."""
null = "For each workload, the per-request KL difference worst resampled mask - uniform 3 bits is symmetric around zero."
statistic = """Masks: scripts/mask_bootstrap.py (seed 0) resamples each workload's 25 picking requests with replacement
and picks a mask from each resample as the paper does; the first four resamples' masks at 64 hot are scored.
KL(4-bit || variant) per answer token on the reference's top-128 tokens plus a rest bucket (scripts/kl_eval.py), per
request, on the 75 new evaluated requests of each workload (runs/2026-11-28_qwen_more), each mask on its own workload
only. Uniform 3 bits: its KL on the same requests in runs/2026-11-28_qwen_kl100 (same reference files). Per workload,
the resampled mask with the largest mean KL over the 75 requests is tested: mean paired difference it - uniform 3 bits,
two-sided sign-flip permutation test (100,000 flips, seed 0, scripts/window2_summary.py sign_flip_p), Holm over the 5
tests, alpha 0.05 (scripts/mask_bootstrap_confirm.py)."""
go = """A test significant after Holm with the resampled mask lower: on that workload the lead over uniform 3 bits
survives a different draw of the picking requests, and the paper says so beside the spread of KL across the draws."""
stop = """Not significant: the paper says that on that workload some draws of 25 picking requests give a mask whose lead
over uniform 3 bits is not shown. Significant the other way: some draws lose to uniform 3 bits there, and the paper
says the lead on that workload depends on the picking requests."""
disaster = """Checked before any test is read (scripts/mask_bootstrap_confirm.py): the paper's masks recomputed by
scripts/mask_bootstrap.py not equal to those of runs/2026-11-28_qwen_kl100; the paper's GSM8K mask at 64 hot, scored
again in this run, off its kl100 KL by more than 1e-6 relative on some request (the reference or the pipeline
changed); a resampled mask or a request missing; a resampled mask not at 64 hot in every layer. Then no test is read
until it is fixed."""
experiments = ["scripts/weekend/89_mask_bootstrap.sh", "scripts/mask_bootstrap.py", "scripts/kl_eval.py", "scripts/mask_bootstrap_confirm.py", "scripts/window2_summary.py"]
data = ["runs/2026-12-01_qwen_mask_bootstrap", "runs/2026-12-01_qwen_mask_bootstrap_kl"]
alpha = 0.05
m = 5
correction = "holm"
+++

# How much the masks depend on the 25 requests that picked them

Registered on 1 December 2026, before any resampled mask was made: `runs/2026-12-01_qwen_mask_bootstrap` and
`runs/2026-12-01_qwen_mask_bootstrap_kl` do not exist. Stage 89 of the queue makes them
(`scripts/weekend/89_mask_bootstrap.sh`).

## Why

The second blind review asked how stable the masks are to the choice of the 25 picking requests. Every mask of the
paper comes from one draw of 25 requests per workload; the 75 new requests per workload show that a mask carries to
requests it did not see (`prereg/kl100.md`), but not how different a mask from another 25 requests would be, nor
whether its lead would survive. A bootstrap resample of the 25 requests stands in for another draw from the same
workload.

## What has been seen

Every KL of `runs/2026-11-28_qwen_kl100`, including the paper's masks and uniform 3 bits on these 75 new requests per
workload: there the paper's mask at 64 hot leads uniform 3 bits on every workload, by 1.3 times on chat (its smallest
lead) up to 8.8 times on the agent prompts. Not seen: any resampled mask, its overlap with the paper's mask or its KL.

## Run

`scripts/mask_bootstrap.py` with 1,000 resamples per workload (CPU); the first four resamples' masks at 64 hot are
scored with `scripts/kl_eval.py --extra-masks --own-only --eval-skip 25`, beside the paper's GSM8K mask as the
pipeline check. The reference files are copied from `runs/2026-11-28_qwen_kl100/reference`. About two hours.

## Reported, not tested

Per workload and budget (64 and 32 hot), over the 1,000 resamples: the overlap of a resampled mask with the paper's
mask (shared hot experts per layer over the budget, mean over layers) and the share of the new requests' answer
activations it holds beside the paper's mask's share, with 95% percentile intervals. Per workload the mean KL of the
four resampled masks beside the paper's mask and uniform 3 bits, and how far apart the four are.
