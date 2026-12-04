+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On OLMoE-1B-7B-0125-Instruct, with the bf16 model as the reference instead of the 4-bit source, the pairs
of prereg/oq_olmoe.md (as amended on 1 December 2026) are scored again. (B1) oQ3e against our own-workload mask at 40
of 64 experts hot and (B2) oQ2.5e against our own mask at 16 hot, at the same total memory: which drifts less from
the bf16 model, per workload; no direction is predicted. (B3) oQ3e drifts less from the bf16 model than uniform 3 bits
on every workload."""
null = "For each pair and workload, the per-request difference of KL to the bf16 model is symmetric around zero."
statistic = """KL(bf16 || variant) per answer token on the bf16 model's top-128 tokens plus a rest bucket
(scripts/kl_eval.py --reference-model allenai/OLMoE-1B-7B-0125-Instruct at revision
b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e), per request, on the recorded answers of the 25 evaluated requests of each
of the five workloads of runs/2026-11-25_olmoe (24 on chat: the request found in oQe's calibration texts is scored but
not tested, as in prereg/oq_olmoe.md); per pair and workload the mean paired difference first - second, two-sided
sign-flip permutation test (100,000 flips, seed 0, scripts/window2_summary.py sign_flip_p); Holm over the 15 tests,
alpha 0.05 (scripts/bf16_kl_confirm.py)."""
go = """B1, B2: a test significant after Holm names the side that drifts less from the bf16 model on that workload; the
paper states it there. B3: confirmed on a workload when significant after Holm with oQ3e lower."""
stop = """B1, B2 not significant: no difference shown on that workload at 25 requests, neither side claimed. B3 not
confirmed or reversed: oQ3e did not drift less than uniform 3 bits from the bf16 model there."""
disaster = """Checked before any test is read (scripts/bf16_kl_confirm.py): a variant or a request missing; the run's
reference not the bf16 model at the pinned revision; our variants' masks not those of runs/2026-11-29_olmoe_oq_kl
(the same picking requests must give the same masks); the 4-bit source scoring KL 0 on every request (the reference
would then be the source). Then the pipeline is broken and no test is read until it is fixed."""
experiments = ["scripts/weekend/77_olmoe_bf16_kl.sh", "scripts/kl_eval.py", "scripts/bf16_kl_confirm.py", "scripts/window2_summary.py"]
data = ["runs/2026-12-01_olmoe_bf16_kl"]
alpha = 0.05
m = 15
correction = "holm"
+++

# oQe against two precisions on OLMoE, with the bf16 model as the reference

Registered on 1 December 2026, before any KL to the bf16 model exists: `runs/2026-12-01_olmoe_bf16_kl` does not
exist, and `kl_eval.py --reference-model` was checked on a tiny random model only
(`runs/2026-12-01_bf16_ref_tiny_check.txt`).

## Why, and what has been seen

`prereg/oq_olmoe.md` was run on 1 December 2026 (`results/oq_olmoe_confirm.json`). With the 4-bit source as the
reference, our variants drift less than oQ at equal memory on HumanEval, MBPP, GSM8K and the agent prompts, with no
difference on chat; on GSM8K accuracy neither side was shown better (182 against 182, 171 against 166 of 300). That
reference favours our variants by construction: their hot experts are the 4-bit source's weights bit for bit and their
cold experts are requantized from those weights, while oQ quantizes from the bf16 weights and does not share the
source's rounding errors. So the KL comparison of `prereg/oq_olmoe.md` cannot say which variant is closer to the
model itself. This registration measures that, with the bf16 model, the input of oQ, as the reference.

These results have been seen, and they motivate the test; the KL of any variant to the bf16 model has not been seen.
No direction is predicted for B1 and B2: the 4-bit source is itself some distance from the bf16 model, and our
variants inherit that distance while oQ does not, but how large it is against the differences above is unknown. B3
predicts oQ3e lower, as H3 of `prereg/oq_olmoe.md` did; there it was confirmed on two workloads of five with the 4-bit
reference.

The variants and requests are those of `runs/2026-11-29_olmoe_oq_kl`: the same recorded answers (by the 4-bit model),
the same masks (picked on the same requests), the same oQ checkpoints. Only the reference changes.

## Reported, not tested

The KL to the bf16 model of the 4-bit source itself, of uniform 2 bits and of our variants at 32 hot (the memory of
uniform 3 bits, 6.6% less than oQ3e) on every workload, beside the tested pairs.
