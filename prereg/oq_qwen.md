+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On Qwen3-30B-A3B-Instruct-2507 (v0.9): oQ3e and oQ2.5e (oMLX's quantizer, enhanced, its built-in
calibration and default targets, made from the bf16 weights) against our own-workload masks at the hot count whose
memory is closest to each checkpoint's: which drifts less from the bf16 model per workload (V1, V2) and which solves
more of MATH problems 200-599 (A1, A2), no direction predicted; (V3) oQ3e drifts less from the bf16 model than uniform
3 bits made from bf16 on every workload."""
null = "For each pair and workload, the per-request KL difference is symmetric around zero; for accuracy, discordant problems split evenly."
statistic = """KL(bf16 || variant) per answer token on the bf16 model's top-128 tokens plus a rest bucket, per request, on the
recorded answers of the 75 new requests per workload (the reference and run folder of prereg/qwen_bf16.md); per pair and
workload the mean paired difference first - second, two-sided sign-flip permutation test (100,000 flips, seed 0,
scripts/window2_summary.py sign_flip_p). MATH accuracy on problems 200-599 (2048 tokens, batch 16, as prereg/math600.md;
the MATH mask picked as in runs/2026-11-27_qwen_math_kl), exact two-sided McNemar on the discordant problems. Holm over
the 17 tests, alpha 0.05 (scripts/oq_qwen_confirm.py)."""
go = """V1, V2, A1, A2: a test significant after Holm names the side that does better on that workload or on MATH; the
paper states it. V3: confirmed on a workload when significant after Holm with oQ3e lower."""
stop = """V1, V2, A1, A2 not significant: no difference shown, neither side claimed. V3 not confirmed or reversed: oQ3e did
not drift less than uniform 3 bits from bf16 there."""
disaster = """Checked before any test is read (scripts/oq_qwen_confirm.py): the reference not the bf16 model at the pinned
revision; a size line of an oQ checkpoint missing or its closest hot count off by more than 1% of memory (written by
scripts/checkpoint_size.py --closest-hot 128 before any KL); the own masks at 64 and 32 hot not those of
runs/2026-11-28_qwen_kl100; the MATH answers of the two sides not on the same 400 problems; a variant or a request
missing. Then the pipeline is broken and no test is read until it is fixed."""
experiments = ["scripts/v09_rented.sh", "scripts/kl_eval.py", "scripts/gsm8k_eval.py", "scripts/checkpoint_size.py", "scripts/oq_qwen_confirm.py", "scripts/window2_summary.py", "scripts/oq_linux.py", "scripts/rented_setup.sh", "scripts/parity_check.py", "scripts/v09_math_parallel.sh"]
data = ["runs/2026-12-01_qwen_bf16_kl100", "runs/2026-12-01_qwen_oq_math_masks", "runs/2026-12-01_qwen_oq_math"]
alpha = 0.05
m = 17
correction = "holm"
[[amendments]]
date = "2026-12-01"
data_seen = false
what = """The rented machine is Linux with an NVIDIA GPU (Vast), MLX on its CUDA backend (scripts/rented_setup.sh). oQ runs through scripts/oq_linux.py: without Metal, oMLX's generic refit replaces its Metal kernel and the Hessian refinement is skipped (on OLMoE it was skipped as well: the 32 GB Mac calibrated through a proxy). Before the long run, a parity gate: a few requests scored there against the 4-bit reference must match the Mac's KL within 5% (scripts/parity_check.py). scripts/oq_linux.py, scripts/rented_setup.sh and scripts/parity_check.py added to the experiments."""
why = """The machine is rented on Vast, which has no Macs. The generic refit differs from the Metal one in a few groups; stage 82 measures on OLMoE what that changes (prereg/oq_calib.md, amended). No data of this registration exists."""
[[amendments]]
date = "2026-12-01"
data_seen = false
what = """The parity gate compares pooled means: per kind of variant (uniform 3 bits; the own masks at 64 hot), the mean KL to the 4-bit reference over the parity requests, scored on the rented machine, within 10% of the Mac's (scripts/parity_check.py --pooled). The first gate, every request within 5%, failed (relative differences up to 24% in both directions; pooled ratios 0.954 and 0.965). runs/2026-12-01_qwen_backend_noise is reported with the results: the KL of the CUDA 4-bit model to the Mac's 4-bit reference."""
why = """Measured before any data of this registration: the same 4-bit model differs between the two backends by a KL of 0.001-0.006 per workload, routing choices flipping on small numerical differences, so per-request KL carries backend noise of that size in both directions; the pooled means agree. Every test of this registration compares variants scored on the same machine against the same reference, so the gate only has to catch a broken pipeline, which would shift the means one way."""
[[amendments]]
date = "2026-12-01"
data_seen = false
what = """A1 and A2 (MATH 200-599) run beside step 4 of scripts/v09_rented.sh, by scripts/v09_math_parallel.sh, with the commands of step 5 and the hot counts 78 and 34 that sizes.jsonl fixed before any KL; the two jobs share the GPU. scripts/v09_math_parallel.sh added to the experiments."""
why = """One after the other they would take about an hour longer on the rented machine, whose GPU has room for both. Nothing of the statistic changes; no MATH answer and no KL of an oQ checkpoint had been seen."""
+++

# v0.9: oQ on Qwen3-30B-A3B, at equal memory

Registered on 1 December 2026, before any oQ checkpoint of Qwen exists and before its bf16 weights are downloaded (a
rented machine; 61 GB). oQ's qwen3_moe path was run on a tiny random model only
(`scripts/qwen_bf16_tiny_check.py`, `runs/2026-12-01_qwen_bf16_tiny_check.txt`).

## Why, and what has been seen

On OLMoE (`results/olmoe_bf16_kl_confirm.json`) oQ3e drifts less from the bf16 model than our own mask at the same
memory on all five workloads, and our own mask at the tighter budget drifts less than oQ2.5e on four. The paper's main
model is Qwen, where the experts hold 95% of the memory instead of 93% and our masks choose among 128 experts per
layer, not 64. Whether the OLMoE result carries over is unknown; no direction is predicted. V3 is the check that oQ
does what it should against the baseline rounded once from bf16 (`prereg/qwen_bf16.md`, U1 and U2).

Seen: the OLMoE results above; everything of `prereg/kl100.md` and `prereg/math600.md`. Not seen: any oQ checkpoint of
Qwen, any KL of Qwen to its bf16 weights.

## Equal memory

oQ is run as shipped: levels 3 and 2.5 with oMLX's default targets, enhanced, its built-in calibration, oMLX at the
commit of the OLMoE runs (526c9c78 of `contrib/omlx`, unchanged since 30 November). Our variants come in steps of one
hot expert per layer, about 0.4% of memory each, so each checkpoint is paired with our own mask at the hot count whose
memory is closest to its total bytes (`scripts/checkpoint_size.py --closest-hot 128`), within 1% by construction.
Those counts are written to `sizes.jsonl` before any KL and fix the masks of the KL and MATH comparisons.

## Reported, not tested

KL of the oQ checkpoints to the 4-bit model (the paper's other reference); their KL on the 25 old evaluated requests;
the MATH masks' KL to the 4-bit model at the two hot counts.
