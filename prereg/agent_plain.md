+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On Qwen3-30B-A3B, the agent mask at 64 of 128 experts hot, picked on the 25 agent picking requests inside
mini-swe-agent's wrapper (the paper's mask), still drifts less from the 4-bit model on the 75 new SWE-bench Lite issues
of runs/2026-11-28_qwen_kl100 when they are asked plainly, without that wrapper (scripts/build_agent_plain.py), than
(P1) uniform 3 bits, (P2) the mask of all workloads, (P3) the HumanEval mask and (P4) the chat mask, all at the same
memory."""
null = "For each pair, the per-issue KL difference is symmetric around zero."
statistic = """KL(4-bit || variant) per answer token on the reference's top-128 tokens plus a rest bucket
(scripts/kl_eval.py, as every Qwen KL of the paper), per issue, on the answers the 4-bit model gives to the plain
prompts (runs/2026-12-01_qwen_agent_plain); per pair the mean paired difference agent mask - other over the 75 issues,
two-sided sign-flip permutation test (100,000 flips, seed 0, scripts/window2_summary.py sign_flip_p), Holm over the 4
tests, alpha 0.05 (scripts/agent_plain_confirm.py)."""
go = """A test significant after Holm with the agent mask lower: the agent mask keeps that lead without the wrapper, and
the paper says the agent mask holds for the work, not only for one wrapper, against that rival."""
stop = """Not significant or reversed: without the wrapper the agent mask's lead over that rival is not shown; the paper
then says the agent result holds for prompts inside the wrapper the mask was picked on."""
disaster = """Checked before any test is read (scripts/agent_plain_confirm.py): a mask not the paper's (the agent and
all-workload masks of runs/2026-11-28_qwen_kl100, the HumanEval and chat masks of runs/2026-11-26_qwen_e3_kl); the 25
evaluated wrapped agent requests of runs/2026-11-26_qwen, scored again in this run, off their earlier KL by more than
1e-6 relative; the plain issues not the 75 new agent requests of kl100; a variant or an issue missing. Then the
pipeline is broken and no test is read until it is fixed."""
experiments = ["scripts/weekend/81_agent_plain.sh", "scripts/build_agent_plain.py", "scripts/record.py", "scripts/kl_eval.py", "scripts/agent_plain_confirm.py", "scripts/window2_summary.py"]
data = ["data/prompts_agent_plain", "runs/2026-12-01_qwen_agent_plain", "runs/2026-12-01_qwen_agent_plain_kl"]
alpha = 0.05
m = 4
correction = "holm"
+++

# The agent mask without the agent wrapper

Registered on 1 December 2026, before the plain prompts were recorded: `runs/2026-12-01_qwen_agent_plain` does not
exist. The prompts are built (`data/prompts_agent_plain/agent.jsonl`); nothing has been generated from them.

## Why, and what has been seen

On the agent prompts the own mask has the largest lead of the paper over uniform 3 bits (`prereg/kl100.md`, H1). Every
agent prompt is one SWE-bench Lite issue inside one fixed wrapper: mini-swe-agent's system prompt and about 4,400
characters of instructions (a shell to use, a response format, how to submit a patch). The mask is picked on the
answers, but those answers follow the wrapper's format, so the lead may belong to the wrapper rather than to the work
of fixing an issue. A reviewer raised this. Here the same 75 issues are asked plainly ("Fix this issue in the <repo>
repository. Explain the cause briefly, then give the fix as a patch in unified diff format."), with no system prompt;
the 4-bit model answers them anew, and the paper's masks, picked inside the wrapper, are scored on those answers.

The answers change kind: prose and a diff instead of shell commands, so the chat and HumanEval masks are the natural
rivals besides uniform 3 bits and the mask of all workloads. Seen: every KL of `runs/2026-11-28_qwen_kl100` and
`runs/2026-11-26_qwen_e3_kl`, including the agent mask's lead on these 75 issues inside the wrapper. Not seen: any
answer to the plain prompts.

## Reported, not tested

The mean KL of each variant on the plain issues and, for the same issues, inside the wrapper; per issue the log ratio
of uniform 3 bits to the agent mask in both, and its mean: how much of the lead remains.
