# Expert choices, masks and scores of mixture-of-experts models

The data of the paper "Squeeze or Drop? Per-Workload Expert Masks for Mixture-of-Experts Models on a Laptop": which
experts Qwen3-30B-A3B and OLMoE-1B-7B route each token to on six workloads, the expert masks built from those counts,
and how far each compressed model drifts from the 4-bit model (KL per answer token) and how accurate it is (per
problem). The code that made every file, and the audit that traces every number of the paper to these files, are in
the code repository, [expert-mask](https://github.com/denys-cherniavskyi/expert-mask).

## How the data were made

- **Models.** `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` and `mlx-community/OLMoE-1B-7B-0125-Instruct-4bit`, at
  the revisions in each run's `meta.json`, run with MLX and mlx-lm on one Apple M1 Pro with 32 GB. Two checks use more
  models: `mlx-community/Inkling-2-Mini-oQ4e-mtp`, run in oMLX (`runs/2026-11-29_inkling*`), and, for the comparison
  with oMLX's quantizer oQ, the BF16 checkpoint `allenai/OLMoE-1B-7B-0125-Instruct`, the reference of
  `runs/2026-12-01_olmoe_bf16_kl` and the input of the two oQ checkpoints scored in `runs/2026-11-29_olmoe_oq_*` and
  `runs/2026-12-01_olmoe_oq_calib_kl`; and the BF16 checkpoint `Qwen/Qwen3-30B-A3B-Instruct-2507`, run on one rented
  NVIDIA H200 with MLX's CUDA backend: the reference of `runs/2026-12-01_qwen_bf16_*` (copied to the laptop for the
  runs named `_mac` and the tiers) and the input of uniform 3 bits made from BF16 and of two oQ checkpoints, scored in
  `runs/2026-12-01_qwen_bf16_kl100` and `runs/2026-12-01_qwen_oq_math`. A second rental of the same machine scored
  the registered repeat on new requests (`runs/2026-12-01_qwen_bf16_rep_kl`, `runs/2026-12-01_qwen_bf16_rep_tiers_kl`,
  on the answers of `runs/2026-12-01_qwen_rep`) and masks built from BF16 in oQ's layout against oQ checkpoints
  rebuilt there (`runs/2026-12-01_qwen_mask_bf16`, `runs/2026-12-01_qwen_mask_bf16_kl`).
- **Prompts.** The first rows, in dataset order, of five open sets (chat, two code sets, grade-school math, agent
  prompts), and MATH level 5 problems in an order fixed by the hash of each problem id (`data/`, below).
- **Recording.** Greedy decoding, one request at a time. For every token, the experts the router picked in every
  mixture-of-experts layer.
- **Masks.** For each workload, per layer, the experts its picking requests route to most, at a given number of hot
  experts (some runs also rank experts by measured sensitivity). Each KL run lists its masks in its `meta.json`.
- **Scores.** KL divergence of each compressed model to the 4-bit model on the recorded answers of the evaluated
  requests (teacher-forced, on the 4-bit model's most likely tokens plus a bucket for the rest), and accuracy on held-out
  problems by the final answer (GSM8K; MATH with an equivalence check) or by running the tests (HumanEval, MBPP).

The picking and evaluated requests of a run are disjoint and listed in its `meta.json` (`pick`, `evaluate`).

## Files

### `runs/<date>_<model>[...]`: expert-choice records (`scripts/record.py`)

| file | content |
|---|---|
| `meta.json` | model and revision, prompt files, decoding settings, the mixture-of-experts layers, library versions, start time |
| `outputs.jsonl` | one line per request: `id` (`<set>/<row id>`), `source`, `prompt_len`, `generated_len`, `stop` (`eos` or `length`), `prefill_s`, `decode_s`, `text` (the model's answer) |
| `traces/<id>.npz` | `tokens` (prompt and answer token ids), `prompt_len`, `experts` (uint16, positions × layers × experts per token: the router's picks), `moe_layers`, `stop`, `prefill_s`, `decode_s`; with `--logits` also `logits` (float16, the full router logits) |

### KL runs (`scripts/kl_eval.py`, `scripts/tiers_kl.py`, `scripts/e4_kl.py`)

| file | content |
|---|---|
| `meta.json` | the recorded run, model and revision, the `pick` and `evaluate` request ids, budgets, seed, `topk`, `masks` (variant name → per layer, the ids of the hot experts), library versions, the command lines (`calls`) |
| `results.jsonl` | one line per variant: `variant`, `bits_per_weight` and `bytes` of the expert weights, and `requests`: request id → `kl`, `top1` (the variant's top token is the 4-bit model's), `nll` (of the recorded answer), and for the 4-bit model itself `greedy_agrees` and `topk_mass` |
| `reference/<id>.npz` | where kept: the 4-bit model's `values` (log-probabilities) and `indices` (token ids) of its most likely tokens at each answer position, and `nll` |
| `report.md`, `*.csv` | the tables made from `results.jsonl` |

Variant names: `4-bit`, `all-3bit` and `all-2bit` are uniform. `4/c hot=H mask=M` keeps the `H` experts of mask `M`
per layer at 4 bits and the rest at `c` bits; `c = 0` drops them, and the router then picks among the hot ones only.
`4/2/0 hot=H warm=W mask=M` keeps `H` experts at 4 bits and `W` at 2 bits and drops the rest. Masks: `set:<workload>`,
the experts the workload's picking requests use most on their answers; `fs:<workload>`, the largest damage at 2 bits
summed over the workload's answer tokens (frequency times sensitivity); `s:<workload>`, the largest damage per routed
token; `all-sets`, the experts all picking requests use most; `random`, seeded. A `+se` suffix marks masks that always
keep Qwen3-30B-A3B's super experts. In the per-request runs (`scripts/e4_kl.py`) a line is named `<workload>@<hot
experts>` and holds the workload's own mask, the blend of it with the prompt's routing, and the answer's own mask. `oQ3e` and `oQ2.5e` are
checkpoints made by oMLX's quantizer oQ (enhanced, levels 3 and 2.5) from the BF16 model and scored whole
(`--variant-model`); their lines also hold `model_bytes`, the checkpoint's total. `oQ3e cal:<workload>` and `oQ2.5e cal:<workload>` are oQ
calibrated on that workload's picking requests instead of oMLX's own texts (`scripts/oq_calibrate.py`); `3-bit from
bf16` is every expert at 3 bits made once from the BF16 weights, the rest as the 4-bit file. In a run with another reference
(`meta.json`, `reference`), `4-bit` is scored as a variant like the others. In `runs/2026-12-01_qwen_mask_bf16`,
`bf16 4/2 hot=H mask=M` and `bf16 all-3bit` are built from the BF16 weights in oQ's layout: attention, embeddings and
the output head at 8 bits, routers in BF16, experts rounded once (the mask's hot ones to 4 bits, the rest to 2, or all
to 3); `mask_bf16_meta.json` lists their masks and `results.jsonl` their KL and `total_bytes`.

### Accuracy runs (`scripts/gsm8k_eval.py`, `scripts/code_eval.py`, `scripts/tiers_acc.py`)

| file | content |
|---|---|
| `<variant>.jsonl` | one line per problem: `id`, for GSM8K and MATH `gold`, `answer` (extracted) and `correct`; for code `passed` and `reason`; `generated` (tokens), `hit_max_tokens`, `text` (the model's answer) |
| `summary.jsonl` | one line per variant: problems, accuracy, bits per weight, seconds, generated tokens, speed, peak memory, batch size |

### Other files in `runs/`

Speed measurements (`*_speed*`, `*_layer_bench.jsonl`, `*_b16_*`; the time to the first token on agent prompts in
`*_agent_latency`, with the first run that failed its drift check in `*_agent_latency_drift1`), the per-expert
sensitivity of Qwen3-30B-A3B (`*_sensitivity.npz`), masks picked on resampled picking requests
(`runs/2026-12-01_qwen_mask_bootstrap`, scored in `*_mask_bootstrap_kl`), MATH answers that reached 2048 tokens
continued up to 4096 (`runs/2026-12-01_qwen_math4096`), the small files of the checkpoints made on the rented machine
(`*_rented_models`, `*_rented2_models`: configurations, no weights), checks the paper cites (`*_check*`, `*_verify`, `*_noise`, `*_swap_cache.txt`), the summaries
(`*_summary.md`), the compute added up from the runs (`compute_time.md`), and the logs of the runs.

### `data/`: prompt and problem sets

| file | content | source |
|---|---|---|
| `prompts/chat.jsonl` | opening user turns of English conversations | `OpenAssistant/oasst2` |
| `prompts/humaneval.jsonl` | functions to complete, signature and docstring | `openai/openai_humaneval` |
| `prompts/mbpp.jsonl` | task descriptions with their tests | `google-research-datasets/mbpp` |
| `prompts/gsm8k.jsonl`, `prompts/gsm8k_boxed.jsonl` | grade-school math problems; the second file ends them with the MATH prompt's request for a boxed answer | `openai/gsm8k` |
| `prompts/agent.jsonl` | GitHub issues in mini-swe-agent's SWE-bench prompt | `SWE-bench/SWE-bench_Lite`, `SWE-agent/mini-swe-agent` |
| `prompts_more/*.jsonl` | the next rows of the same sets, for the confirmatory KL test | as above |
| `prompts_agent_plain/agent.jsonl` | the issues of `prompts_more/agent.jsonl` asked plainly, without mini-swe-agent's wrapper | `SWE-bench/SWE-bench_Lite` |
| `prompts_rep/*.jsonl` | the rows after those of `prompts_more`, for the registered repeat against BF16 | as above |
| `eval/gsm8k.jsonl`, `eval/humaneval.jsonl`, `eval/mbpp.jsonl` | held-out problems with gold answers or tests | as above |

Every line records its `source`, the source's `revision` and `license`. MATH problems are not included: the code
repository's `scripts/build_math.py` rebuilds `data/prompts/math.jsonl` and `data/eval/math.jsonl` from
`EleutherAI/hendrycks_math` by problem id. For the same reason the MATH records keep `outputs.jsonl` and `meta.json`
but not `traces/`, whose token ids include the problem text. The model answers to MATH problems are included.

## Licenses and attribution

This dataset is under CC-BY-4.0. It contains text from other sources, which keeps their licenses:

- chat prompts from OpenAssistant Conversations, `OpenAssistant/oasst2` (Apache-2.0);
- HumanEval, `openai/openai_humaneval` (MIT);
- MBPP, Austin et al., "Program Synthesis with Large Language Models", `google-research-datasets/mbpp` (CC-BY-4.0);
- GSM8K, `openai/gsm8k` (MIT);
- SWE-bench Lite, `SWE-bench/SWE-bench_Lite`: the dataset card states no license; the issue texts come from each
  project's public issue tracker; the agent system prompt is from `SWE-agent/mini-swe-agent` (MIT);
- MATH, `EleutherAI/hendrycks_math` (MIT), by problem id only.

The answers were generated by Qwen3-30B-A3B-Instruct-2507, OLMoE-1B-7B-0125-Instruct and Inkling-2-Mini (all
Apache-2.0).

## Limitations

- The reference is the 4-bit model, not BF16, except in the runs whose `meta.json` names another `reference`
  (`runs/2026-12-01_olmoe_*`, `runs/2026-12-01_qwen_bf16_*` and `runs/2026-12-01_qwen_mask_bf16*`): elsewhere the KL shows how far a compressed model moves
  from the 4-bit one.
- KL is computed on the 4-bit model's most likely tokens plus one bucket for the rest, a lower bound of the full KL.
- Every recording is greedy with one prompt template per workload; other templates or sampling route differently.
- The answers are model outputs and may be wrong; on the agent prompts they are single turns, not agent runs.
- All runs are from one machine and one library version (in each `meta.json`), except those of the rented machine
  (`runs/2026-12-01_qwen_bf16_kl100`, `runs/2026-12-01_qwen_oq_math*`, `runs/2026-12-01_qwen_rented*`,
  `runs/2026-12-01_qwen_bf16_rep_*`, `runs/2026-12-01_qwen_mask_bf16*`), where MLX
  ran on CUDA; the same 4-bit model differs between the two backends by a KL of 0.001–0.006 per workload
  (`runs/2026-12-01_qwen_backend_noise`).

## Citation

Added with the preprint.
