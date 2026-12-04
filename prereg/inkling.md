+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On Inkling 2 Mini, a third model whose middle layers run three times per token, the mask comparisons found
on OLMoE and Qwen3-30B-A3B hold at 32 of 128 experts hot (the hot experts in the source format, the rest at 2 bits):
(I1) the own-workload mask drifts less from the source model than a random mask, over all five workloads; (I2) the
own mask drifts less than one mask of all workloads, over chat, GSM8K and agent requests."""
null = "The per-request KL difference between the own mask and the other mask is symmetric around zero."
statistic = """KL(source || variant) per answer token on the source's top-128 tokens plus a rest bucket
(scripts/kl_eval_inkling.py), per request, on the first 10 evaluated requests of each workload of the recording
runs/2026-11-29_inkling (its second 25 requests per workload; the first 25 pick the masks). Mean paired difference
own - other: I1 over all 50 requests, I2 over the 30 of chat, GSM8K and agent; two-sided sign-flip permutation test
(100,000 flips, seed 0, scripts/window2_summary.py sign_flip_p), Holm over the two tests, alpha 0.05
(scripts/inkling_confirm.py)."""
go = """A hypothesis is confirmed when its test is significant after Holm with the own mask lower; the paper then says
that the comparison holds on a third model, with the per-workload differences beside it."""
stop = """A test that is not significant: the paper says the comparison was not shown on Inkling at 10 requests per
workload. Significant the other way: the paper says the comparison reverses on Inkling and keeps the claim to the two
models where it held."""
disaster = """A variant or a request missing, other than 10 evaluated requests on a workload, or the own mask drifting
more than all experts at 2 bits on a workload (it keeps 32 experts of every layer in the source format and stores the
rest as all-2bit does, so it cannot drift more unless the masks are not applied): the pipeline is broken and no test
is read until it is fixed (scripts/inkling_confirm.py)."""
experiments = ["scripts/weekend/75_inkling.sh", "scripts/record_inkling.py", "scripts/kl_eval_inkling.py", "scripts/inkling_confirm.py", "scripts/window2_summary.py"]
data = ["runs/2026-11-29_inkling_e3_kl"]
alpha = 0.05
m = 2
correction = "holm"
+++

# The mask comparisons on a third model: Inkling 2 Mini

Registered on 29 November 2026, before Inkling 2 Mini is downloaded: `runs/2026-11-29_inkling` and
`runs/2026-11-29_inkling_e3_kl` do not exist. Stage 75 of the queue makes them (`scripts/weekend/75_inkling.sh`).

## Where the predictions come from

Both earlier models, at every expert budget scored, on the requests the masks were not picked on:

- the own mask drifted less than a random mask on all five workloads (OLMoE at 8, 16 and 32 of 64 hot,
  `runs/2026-11-26_e3_kl`; Qwen3-30B-A3B at 32 and 64 of 128 hot, `runs/2026-11-26_qwen_e3_kl`);
- the own mask drifted less than one mask of all workloads on chat, GSM8K and agent requests; on HumanEval the mask
  of all workloads drifted less on both models, and on MBPP on OLMoE. So I2 is registered for chat, GSM8K and agent
  only, as H2 of `prereg/kl100.md` was on Qwen's new requests.

Nothing of Inkling has been seen. Its masks are picked the same way (the experts the picking requests' answers use
most, per layer); one mask per layer serves all three passes of a looped layer, because each layer has one table of
experts (`expert_mask/inkling.py`, `MixedExperts`).

## What differs on this model

- Answers are recorded with the chat template's default reasoning effort (chosen on 28 November 2026), so most of each
  512-token answer is the model's thinking; KL is scored on all recorded answer tokens, thinking included.
- The source model is itself an oQ quantization (oQ4e: NVFP4 experts in layers 0-19, affine 4 bits in 20-23); KL is
  to that source, as KL is to the 4-bit model on OLMoE and Qwen.
- 10 evaluated requests per workload, fewer than the 25 of the other models: the run is a day of the machine. The
  tests pool workloads so that each has 30 or 50 requests.

## Reported, not tested

The differences per workload (with unadjusted p), uniform 3 and 2 bits, and H5 of `scripts/inkling_h5.py`: how much
the passes of a looped layer share their experts, and how many activations of each pass one mask per layer holds
against a mask per pass.
