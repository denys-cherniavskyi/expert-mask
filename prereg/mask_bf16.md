+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On Qwen3-30B-A3B-Instruct-2507, against the bf16 model, when the workload masks are built the way oQ builds
its checkpoints (experts quantized once from bf16; attention, embeddings and the output head at 8 bits; routers in
bf16): (M1) the own mask with 64 of 128 experts hot (4 bits, the rest 2) drifts less than every expert at 3 bits in the
same layout and memory, on MBPP, GSM8K and the agent prompts, with no direction predicted on chat and HumanEval;
(M2) the own mask at 64 hot against oQ3e at the same memory, and (M3) the own mask at 20 hot against oQ2.5e at the
nearest memory, no direction predicted: whether a workload mask adds anything on top of a calibrated quantizer."""
null = "For each pair and workload, the per-request difference of KL to the bf16 model is symmetric around zero."
statistic = """KL(bf16 || variant) per answer token on the bf16 model's top-128 tokens plus a rest bucket, per request, on
the 75 new requests per workload of prereg/kl100.md (runs/2026-11-28_qwen_more; --pick 25 --eval-skip 25), the bf16
reference computed by scripts/kl_eval.py --reference-only on the rented machine. Masks from bf16: scripts/kl_mask_bf16.py
(the paper's masks at 64 hot, the same picking at 20 hot), each on its own workload; uniform 3 bits in the same layout
by the same script. oQ3e and oQ2.5e rebuilt on the rented machine as in the first rental (scripts/oq_linux.py) and
scored by scripts/kl_eval.py --variant-model on the same reference folder. Per pair and workload the mean paired
difference first - second, two-sided sign-flip permutation test (100,000 flips, seed 0, scripts/window2_summary.py
sign_flip_p), Holm over the 15 tests, alpha 0.05 (scripts/mask_bf16_confirm.py)."""
go = """M1 where a direction is predicted: confirmed on a workload when significant after Holm with the own mask lower,
and the paper says the mask's lead holds when both sides are built from bf16 in oQ's layout. M2, M3: a test significant
after Holm names the side that drifts less on that workload; the paper reports which side, workload by workload."""
stop = """M1 not significant or reversed: the mask's lead over uniform 3 bits is not shown in that layout on that workload.
M2, M3 not significant: no difference shown between the mask and oQ there."""
disaster = """Checked before any test is read (scripts/mask_bf16_confirm.py): the reference not the bf16 model at the
pinned revision; the 64-hot masks not those of runs/2026-11-28_qwen_kl100; the own mask at 64 hot or uniform 3 bits in
oQ's layout off oQ3e's total bytes by more than 0.1%, or the own mask at 20 hot off oQ2.5e's by more than 0.5%; the
rebuilt oQ3e or oQ2.5e drifting, pooled over the 375 requests, more than 10% away from the first rental's checkpoints on
the same requests (runs/2026-12-01_qwen_bf16_kl100: a broken rebuild); a variant or a request missing. Then no test is
read until it is fixed."""
experiments = ["scripts/v10_rented.sh", "scripts/rented_setup.sh", "scripts/parity_check.py", "scripts/kl_eval.py", "scripts/kl_mask_bf16.py", "expert_mask/mixed.py", "scripts/oq_linux.py", "scripts/checkpoint_size.py", "scripts/mask_bf16_confirm.py", "scripts/window2_summary.py"]
data = ["runs/2026-12-01_qwen_mask_bf16_kl", "runs/2026-12-01_qwen_mask_bf16"]
alpha = 0.05
m = 15
correction = "holm"
+++

# Workload masks built from bf16 in oQ's layout, against oQ

Registered on 1 December 2026, before the second rental: neither run folder exists. `scripts/v10_rented.sh` makes them.

## Why

The second blind review: oQ beats our masks at the larger budget, but oQ also starts from bf16 and keeps attention and
embeddings at 8 bits, while our masks requantize the 4-bit file's experts and keep its 4-bit attention. Whether the
workload mask adds anything on top of a good quantizer is open; the review says this measurement would decide it. Here
the mask variants are built like oQ's checkpoints: same layout outside the experts (attention, embeddings and the head
at 8 bits with groups of 64, routers in bf16, as oQ3e and oQ2.5e are stored), experts rounded once from bf16, the
mask's hot ones to 4 bits and the rest to 2. At 64 hot the experts take 3.5 bits per weight, as oQ3e's, so the whole
model has oQ3e's bytes; 20 hot (2.81 bits) is the count nearest oQ2.5e's experts (2.82). Uniform 3 bits in the same
layout is round to nearest without calibration: the gap between it and oQ3e is what oQ's calibration gives, the gap
between it and the mask what the mask gives.

## What has been seen

Every KL of the first rental (`runs/2026-12-01_qwen_bf16_kl100`, `results/oq_qwen_confirm.json`,
`results/qwen_bf16_explore.json`) on these requests: oQ3e drifts less than our 4-bit-file masks at the nearest memory
(78 hot) on every workload; at the tight budget our masks at 34 hot drift less than oQ2.5e on three workloads of five;
our 64-hot masks drift less than uniform 3 bits made from bf16 (4-bit layout) on MBPP, GSM8K and the agent prompts and
show no difference on chat and HumanEval. M1's predictions come from the last. Not seen: any variant built from bf16 in
oQ's layout. The 20-hot masks have not been built.

## Reported, not tested

Per workload the mean KL of every variant; the paper's 4-bit-file mask at 64 hot scored on the same machine beside the
mask built from bf16 (what the layout and the single rounding give); oQ3e against uniform 3 bits in its layout (what its
calibration gives); the rebuilt oQ checkpoints against the first rental's.
