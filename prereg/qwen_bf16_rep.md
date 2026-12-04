+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On Qwen3-30B-A3B-Instruct-2507, with the bf16 model as the reference, on 239 requests no run has used (data/prompts_rep:
50 per workload, 39 for HumanEval): (H1-H5) the 25 comparisons of prereg/kl100.md hold with the same predictions;
(U1) our own mask at 64 of 128 hot drifts less than uniform 3 bits made once from the bf16 weights at the same memory on
MBPP, GSM8K and the agent prompts, with no direction predicted on chat and HumanEval; (U2) uniform 3 bits made from bf16
drift less than uniform 3 bits requantized from the 4-bit source, on every workload. A confirmatory repeat of the
exploratory check of prereg/qwen_bf16.md, all of it scored on one machine."""
null = "For each pair and workload, the per-request difference of KL to the bf16 model is symmetric around zero."
statistic = """KL(bf16 || variant) per answer token on the bf16 model's top-128 tokens plus a rest bucket (scripts/kl_eval.py
--reference-model Qwen/Qwen3-30B-A3B-Instruct-2507 at revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe), per request,
on the answers the 4-bit model gave to the new requests (runs/2026-12-01_qwen_rep). The masks and tiers are the
paper's (picked on the first 25 requests per workload of runs/2026-11-26_qwen, --pick 25). Every variant and the
reference are computed on the rented machine (MLX on CUDA), the tiers by scripts/tiers_kl.py on the same reference
folder. Per pair and workload the mean paired difference first - second over the workload's new requests, two-sided
sign-flip permutation test (100,000 flips, seed 0, scripts/window2_summary.py sign_flip_p), Holm over the 35 tests,
alpha 0.05 (scripts/qwen_bf16_rep_confirm.py, which applies scripts/qwen_bf16_confirm.py with these predictions and
one machine)."""
go = """H1-H5, U1, U2 where a direction is predicted: confirmed on a workload when significant after Holm with the
predicted sign; the paper then states the Qwen claims against bf16 as confirmed there, no longer exploratory. U1 on chat
and HumanEval: a test significant after Holm names the side that drifts less."""
stop = """Not significant or reversed where a direction is predicted: that claim against bf16 is not confirmed on that
workload, and the paper says so beside the exploratory result."""
disaster = """Checked before any test is read (scripts/qwen_bf16_rep_confirm.py): the reference not the bf16 model at
the pinned revision; the tiers run on another reference folder; a mask or tier not that of runs/2026-11-28_qwen_kl100
or its tiers run; the 4-bit source at KL 0 on every request; uniform 3 bits from bf16 not at the memory of all-3bit
within 0.1% (scripts/checkpoint_size.py); a variant or a new request missing; the new requests not those of
data/prompts_rep. Then no test is read until it is fixed."""
experiments = ["scripts/build_prompts.py", "scripts/weekend/89a_record_rep.sh", "scripts/record.py", "scripts/v10_rented.sh", "scripts/rented_setup.sh", "scripts/parity_check.py", "scripts/kl_eval.py", "scripts/tiers_kl.py", "scripts/convert_from_bf16.py", "scripts/checkpoint_size.py", "scripts/qwen_bf16_rep_confirm.py", "scripts/qwen_bf16_confirm.py", "scripts/kl100_confirm.py", "scripts/window2_summary.py"]
data = ["data/prompts_rep", "runs/2026-12-01_qwen_rep", "runs/2026-12-01_qwen_bf16_rep_kl", "runs/2026-12-01_qwen_bf16_rep_tiers_kl"]
alpha = 0.05
m = 35
correction = "holm"
[[amendments]]
date = "2026-12-02"
data_seen = false
what = """Requests longer than 4,096 tokens run through the model in pieces of 4,096 tokens with a KV cache when a variant is scored (scripts/kl_eval.py hidden_states). Two of the new requests are that long (agent/matplotlib__matplotlib-26020, 7,415 tokens; agent/pylint-dev__pylint-7080, 8,916); every other request scored in this work is under 3,200 tokens and takes the whole pass as before. The test and its data are unchanged."""
why = """On the rented machine the first variant failed on the 8,916-token request: MLX's CUDA backend launches the quantized expert matmul with one grid row per (token, expert) slot, and 8,916 x 8 slots exceed CUDA's 65,535. The bf16 reference, which has no quantized matmul, was computed whole. On a tiny model the pieces give the whole pass exactly (tests/test_kl_eval.py). No KL of any variant on the new requests existed: the run stopped at its first score."""
+++

# The Qwen comparisons against bf16, repeated on new requests as a confirmatory test

Registered on 1 December 2026, before the new requests were answered: `runs/2026-12-01_qwen_rep` does not exist. The
prompts are built (`data/prompts_rep`, the rows of each source after those of `data/prompts_more`; none repeats an
earlier prompt); nothing has been generated from them. Stage 89a of the laptop queue records them; the second rental
(`scripts/v10_rented.sh`) scores them.

## Why

The check of the paper's Qwen comparisons against the bf16 model (`prereg/qwen_bf16.md`) became exploratory: an
amendment moved some tests to the laptop after part of the data had been seen. The second blind review asked for a
confirmatory repeat on new requests. This registration repeats it with fresh requests and with every variant scored on
one machine, so no amendment of that kind can be needed.

## What has been seen

`results/qwen_bf16_explore.json`: on the 75 new requests per workload of `prereg/kl100.md`, every predicted comparison
of H1-H5 and U2 held; U1 (own mask against uniform 3 bits from bf16, no direction then) put the own mask lower on MBPP,
GSM8K and the agent prompts and showed no difference on chat and HumanEval. The predictions of U1 here come from that.
Not seen: any answer to the new prompts.

## Reported, not tested

Every variant's mean KL to bf16 per workload, the 4-bit source's included, and the 25 earlier evaluated requests per
workload of `runs/2026-11-26_qwen`, scored too.
