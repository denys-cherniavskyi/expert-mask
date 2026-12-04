+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On Qwen3-30B-A3B-Instruct-2507, with the bf16 model as the reference instead of the 4-bit source, on the 75
new requests per workload of prereg/kl100.md: (H1-H5) the 25 comparisons of prereg/kl100.md hold with the same
predictions; (U1) our own mask at 64 of 128 experts hot against uniform 3 bits made once from the bf16 weights at the
same memory (scripts/convert_from_bf16.py), no direction predicted; (U2) uniform 3 bits made from bf16 drift less from
the bf16 model than uniform 3 bits requantized from the 4-bit source, on every workload."""
null = "For each pair and workload, the per-request difference of KL to the bf16 model is symmetric around zero."
statistic = """KL(bf16 || variant) per answer token on the bf16 model's top-128 tokens plus a rest bucket
(scripts/kl_eval.py --reference-model Qwen/Qwen3-30B-A3B-Instruct-2507 at revision
0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe; the reference computed with --reference-only on a machine that holds the bf16
weights, the same reference folder linked into the tiers run of scripts/tiers_kl.py), per request, on the recorded
answers (by the 4-bit model) of the 75 new requests per workload (runs/2026-11-28_qwen_more); per pair and workload
the mean paired difference first - second, two-sided sign-flip permutation test (100,000 flips, seed 0,
scripts/window2_summary.py sign_flip_p); Holm over the 35 tests, alpha 0.05 (scripts/qwen_bf16_confirm.py)."""
go = """H1-H5, U2: confirmed on a workload when significant after Holm with the predicted sign; the paper states the Qwen
claims against bf16 only where confirmed. U1: a test significant after Holm names the side that drifts less from the
bf16 model on that workload."""
stop = """H1-H5, U2 not significant or reversed: against bf16 that claim is not shown on that workload, and the paper says
so beside the 4-bit result. U1 not significant: no difference shown, neither side claimed."""
disaster = """Checked before any test is read (scripts/qwen_bf16_confirm.py): the reference not the bf16 model at the pinned
revision; the tiers run on another reference folder; a mask not that of runs/2026-11-28_qwen_kl100 or its tiers run;
the 4-bit source at KL 0 on every request (the reference would be the source); uniform 3 bits from bf16 not at the
memory of all-3bit within 0.1% (scripts/checkpoint_size.py); a variant or a request missing. Then the pipeline is
broken and no test is read until it is fixed."""
experiments = ["scripts/v09_rented.sh", "scripts/kl_eval.py", "scripts/tiers_kl.py", "scripts/convert_from_bf16.py", "scripts/checkpoint_size.py", "scripts/qwen_bf16_confirm.py", "scripts/kl100_confirm.py", "scripts/window2_summary.py", "scripts/rented_setup.sh", "scripts/parity_check.py", "scripts/weekend/84_qwen_bf16_mac.sh"]
data = ["runs/2026-12-01_qwen_bf16_kl100", "runs/2026-12-01_qwen_bf16_tiers_kl100", "runs/2026-12-01_qwen_bf16_kl100_mac"]
alpha = 0.05
m = 35
correction = "holm"
[[amendments]]
date = "2026-12-01"
data_seen = false
what = """The rented machine is Linux with an NVIDIA GPU (Vast), MLX on its CUDA backend (scripts/rented_setup.sh); the reference and the scores of this registration are computed there. Before the long run, a parity gate: a few requests scored there against the 4-bit reference must match the Mac's KL within 5% (scripts/parity_check.py). scripts/rented_setup.sh and scripts/parity_check.py added to the experiments."""
why = """The machine is rented on Vast, which has no Macs. No data of this registration exists."""
[[amendments]]
date = "2026-12-01"
data_seen = false
what = """The parity gate compares pooled means: per kind of variant (uniform 3 bits; the own masks at 64 hot), the mean KL to the 4-bit reference over the parity requests, scored on the rented machine, within 10% of the Mac's (scripts/parity_check.py --pooled). The first gate, every request within 5%, failed (relative differences up to 24% in both directions; pooled ratios 0.954 and 0.965). runs/2026-12-01_qwen_backend_noise is reported with the results: the KL of the CUDA 4-bit model to the Mac's 4-bit reference."""
why = """Measured before any data of this registration: the same 4-bit model differs between the two backends by a KL of 0.001-0.006 per workload, routing choices flipping on small numerical differences, so per-request KL carries backend noise of that size in both directions; the pooled means agree. Every test of this registration compares variants scored on the same machine against the same reference, so the gate only has to catch a broken pipeline, which would shift the means one way."""
[[amendments]]
date = "2026-12-01"
data_seen = true
what = """H3, H4 and H5 are scored on the Mac (MLX on Metal) against the bf16 reference files computed on the rented machine (the same files, copied): the tiers run (scripts/tiers_kl.py, runs/2026-12-01_qwen_bf16_tiers_kl100) and the partners of those tests, the own masks at 64 and 32 hot, scored again on the Mac in runs/2026-12-01_qwen_bf16_kl100_mac, so that both sides of each of these tests come from one machine. H1, H2, U1 and U2 use the rented machine's run, where uniform 3 bits from bf16 can only be scored. scripts/weekend/84_qwen_bf16_mac.sh added to the experiments, runs/2026-12-01_qwen_bf16_kl100_mac to the data."""
why = """The rented hours go to the parts that need the bf16 weights; KL of variants of the 4-bit file needs only the reference files. Scored on two backends, the two sides of a pair would differ by the backend's own noise (KL 0.001-0.006 per workload, runs/2026-12-01_qwen_backend_noise). No KL of a tier against bf16 existed when this was written; the KL of H1, H2, U1 and U2 variants had been printed in the run's log and seen."""
+++

# The Qwen comparisons against the bf16 model, and a baseline rounded once

Registered on 1 December 2026, before any KL of Qwen3-30B-A3B to its bf16 weights exists and before those weights are
downloaded: they need a machine larger than ours (61 GB), to be rented. The path was checked on a tiny random
qwen3_moe model (`scripts/qwen_bf16_tiny_check.py`, `runs/2026-12-01_qwen_bf16_tiny_check.txt`): reference files only
on one machine, the same folder reused to score variants, uniform 3 bits from bf16 at exactly the memory of all-3bit.

## Why, and what has been seen

Every Qwen number of the paper is a KL to the 4-bit source. That reference favours our variants: their hot experts are
the source's weights bit for bit, and the uniform baseline is the source's experts rounded a second time. On OLMoE
both effects were measured (`results/olmoe_bf16_kl_confirm.json`): against bf16 our lead over uniform 3 bits shrinks
from 2.3-2.9 to about 1.7 times, and oQ, which rounds once from bf16, comes out ahead at the larger budget. A
reviewer asked for the same on the main model. This registration scores the comparisons the paper confirmed on new
requests (`prereg/kl100.md`) against the bf16 model, with the same predictions, and adds the baseline rounded once:
uniform 3 bits made from the bf16 weights, the 4-bit source's format elsewhere (routers at 8 bits), the memory of
all-3bit exactly.

Seen: everything in `results/kl100_confirm.json` (KL to the 4-bit model on these requests) and the OLMoE results
above. Not seen: any KL to the bf16 Qwen model, any output of the 3-bit-from-bf16 checkpoint.

## Reported, not tested

The 4-bit source's own KL to the bf16 model per workload; every variant's mean KL to bf16; the 25 old evaluated
requests per workload, scored too.
