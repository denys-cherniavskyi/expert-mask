+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On Qwen3-30B-A3B on the laptop, one request at a time, on the 25 evaluated agent prompts (1,100 to 2,267
tokens), the 4/2 model with the agent mask at 64 hot (the two-bank layer) takes longer than (L1) the 4-bit model and
(L2) uniform 3 bits to its first token, and (L3) longer than the 4-bit model to a whole answer of 360 tokens (the mean
length of the recorded answers to these prompts), because it reads prompts slower and decodes about as fast."""
null = "For each pair, the per-prompt difference in seconds is symmetric around zero."
statistic = """scripts/speed_eval.py, batch 1, greedy, one untimed warm-up prompt per variant, the model loaded afresh
per variant: per prompt the time to the first token (prefill in steps of 512 tokens and the first argmax) and the
time of the 359 tokens after it; whole answer = both. Variants in this order: 4-bit, the agent mask at 64 hot, uniform 3
bits, 4-bit again (a drift check only). Per pair the mean paired difference over the 25 prompts, two-sided sign-flip
permutation test (100,000 flips, seed 0, scripts/window2_summary.py sign_flip_p), Holm over the 3 tests, alpha 0.05
(scripts/agent_latency_confirm.py). The first 4-bit pass is the one tested."""
go = """A test significant after Holm with the agent mask slower: the paper gives the extra seconds to the first token
(and to the whole answer) on agent prompts as a cost of the two-bank layer."""
stop = """Not significant: the paper says no difference was shown for that pair. Significant the other way: the paper
says the two-bank layer is not slower there, and drops "reads prompts slower" for agent prompts."""
disaster = """Checked before any test is read (scripts/agent_latency_confirm.py): a variant or a prompt missing, the
prompts not the 25 evaluated agent requests of runs/2026-11-26_qwen in their order, the mask not the agent mask at 64
hot of runs/2026-11-28_qwen_kl100, or the two 4-bit passes differing by more than 10% in mean time to the first token
or in mean whole-answer time (the machine's speed drifted, e.g. heat). Then no test is read until it is rerun."""
experiments = ["scripts/weekend/88_agent_latency.sh", "scripts/speed_eval.py", "scripts/agent_latency_confirm.py", "scripts/window2_summary.py"]
data = ["runs/2026-12-01_qwen_agent_latency"]
alpha = 0.05
m = 3
correction = "holm"
+++

# Time to the first token and to a whole answer on agent prompts

Registered on 1 December 2026, before the run: `runs/2026-12-01_qwen_agent_latency` does not exist. Stage 88 of the
queue makes it (`scripts/weekend/88_agent_latency.sh`).

## Why

The second blind review asked for it. The paper says the two-bank layer decodes at least as fast as 4 bits but reads
prompts slower (106.3 to 109.5 against 135.3 tokens per second). Agent prompts are long (the mini-swe-agent wrapper
and an issue, about 1,360 tokens on average here), so a reader of the paper wants the cost in seconds where it matters
most: the time to the first token and to a whole answer.

## What has been seen

`runs/2026-11-27_qwen_speed/speed.jsonl` (MLX 0.32.4, as now): on the first 3 agent prompts (picking requests), prefill
182 to 187 tokens per second with 64 hot experts against 272 to 280 at 4 bits and 271 to 275 for uniform 2 bits;
decoding 43.0 to 44.5 against 42.0 to 43.2. Those numbers set the predictions: about 2.5 seconds more to the first
token, about the same decoding, so a whole answer is slower too. Nothing of the 25 evaluated prompts has been timed.

## Reported, not tested

Per variant the mean time to the first token, to a whole answer, prefill and decode tokens per second, weights and peak
memory; the second 4-bit pass beside the first.
