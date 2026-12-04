# Squeeze or Drop? Per-Workload Expert Masks for Mixture-of-Experts Models on a Laptop

Code, checks and paper source of the paper of the same title, by Denys Cherniavskyi (independent researcher). The
recorded expert choices, masks and scores are a separate dataset on Hugging Face,
[expert-mask-data](https://huggingface.co/datasets/denys-cherniavskyi/expert-mask-data) (CC-BY-4.0); this repository
has everything needed to make them again and to check every number of the paper against them. The paper's PDF is
`paper/squeeze-or-drop.pdf`; the arXiv link is added with the preprint.

## What the paper asks

On a laptop, most of the memory of a mixture-of-experts model goes to experts that a given workload rarely uses. At
equal memory, is it better to squeeze those experts from 4 to 2 bits or to drop them? The masks are built per workload
from routing counts: which experts the model routes a workload's tokens to, and how often. The models are
Qwen3-30B-A3B and OLMoE-1B-7B, with two checks on Inkling 2 Mini. The workloads are chat, two code sets, grade-school math, agent prompts and MATH. Every
run is on one Apple M1 Pro with 32 GB, with MLX, except the parts of Qwen3-30B-A3B that need its BF16 weights, which ran on
one rented NVIDIA H200 with MLX's CUDA backend.

Main results, at the memory of uniform 3 bits on Qwen3-30B-A3B (the paper has the full tables, intervals and tests):

- Keeping the workload's 64 most used of 128 experts per layer at 4 bits and the rest at 2 bits stays 1.3–8.8 times
  closer to the 4-bit model than uniform 3 bits requantized from the same file, on every workload, on 75 new requests
  per workload in a pre-registered test, and on the agent prompts it keeps its lead without the agent's prompt
  wrapper. Closeness is the KL divergence per answer token to the 4-bit model, which favours variants that keep its
  weights: against the BF16 model the lead is 1.18–1.98 times on those requests (exploratory), and in a registered
  repeat on 50 further requests per workload it holds on every workload but HumanEval; against uniform 3 bits rounded
  once from BF16 it holds on MBPP, GSM8K and the agent prompts, in both. Masks picked on resampled picking requests
  keep the lead.
- Whether dropping beats squeezing depends on the mask. With the workload's own mask, dropping mostly drifts less;
  with another workload's mask or a random one, it drifts more in 20 of 25 cases.
- Doing both helps. The most used experts stay at 4 bits, the middle ones go to 2 bits and the rarest are dropped. With
  a third less expert memory than 4 bits, this model stays within a pre-registered 5-point margin of the 4-bit model on
  400 unseen MATH problems, also when the answers may run to 4096 tokens instead of 2048; on HumanEval and MBPP no
  difference to 4 bits is shown.
- A two-bank expert layer in MLX (one Metal kernel for both precisions) lets the 4/2 model with 64 hot experts decode
  at least as fast as the 4-bit model, alone and in batches of 16. It reads prompts slower: on the agent prompts the
  first token comes 2.1–2.4 s later than with 4 bits or uniform 3 bits.

Two more checks, both pre-registered:

- On Inkling 2 Mini, whose middle layers run three times per token, the workload's own mask drifts less than a random
  mask and than one mask of all workloads, and at the memory of uniform 3 bits it drifts less than uniform 3 bits on
  every workload.
- Against oQ, the calibrated mixed-precision quantizer of [oMLX](https://github.com/jundot/omlx), which starts from
  the BF16 weights, at equal memory on both models, measured against the BF16 model: oQ is closer than our masks made
  from the 4-bit file at the larger budget on every workload. At a tight budget our masks are closer on most workloads (four of five on OLMoE, three of five on
  Qwen), yet on Qwen oQ solves more of 400 MATH problems (248 against 223). On OLMoE, calibrating oQ on the same 25
  requests per workload our masks are picked on improves it on four workloads of five. Built the way oQ builds its
  checkpoints (from BF16, with attention and embeddings at 8 bits), our Qwen masks drift less than oQ at the same
  memory on MBPP, GSM8K and the agent prompts, and at the tight budget on every workload but chat; oQ stays closer on
  HumanEval at the larger budget. These masks were compared in KL only. The paper's section "Against a Calibrated
  Quantizer" has the tables.

Except in the comparisons with oQ and with BF16, the reference is the 4-bit model, and that reference favours variants
of the 4-bit file: against BF16 the lead of two precisions over uniform 3 bits shrinks, from 2.3–2.9 to 1.7 times on
OLMoE and from 1.3–8.8 to 1.18–1.98 times on Qwen (exploratory; the registered repeat holds on four workloads of
five). The masks and mixed points were picked on the requests their KL is first measured on; a pre-registered
test on 75 new requests per workload confirms every predicted KL comparison (the paper's section "Confirmation on New
Requests"), and a second one checks accuracy on new MATH problems.
<!-- src: results/kl100_confirm.json ("tests");
     runs/2026-11-27_qwen_window2_summary.md ("Paired: 24, 48, 64 hot and 4/3 against uniform 3 bits"; "Equal bytes on all five workloads");
     runs/2026-11-27_qwen_math_summary.md ("MATH level 5 accuracy"); runs/2026-11-27_qwen_code_summary.md (as the abstract of paper/main.tex);
     results/inkling_confirm.json ("tests"); results/oq_olmoe_confirm.json ("tests"); results/olmoe_bf16_kl_confirm.json ("tests");
     results/qwen_bf16_explore.json ("tests"); results/oq_qwen_confirm.json ("tests"); results/oq_calib_confirm.json ("tests");
     results/agent_plain_confirm.json ("tests"); results/qwen_bf16_rep_confirm.json ("tests"; "new_requests_per_set");
     results/mask_bf16_confirm.json ("tests"); results/agent_latency_confirm.json ("tests");
     results/inkling64_confirm.json ("tests"); results/mask_bootstrap_confirm.json ("tests");
     results/math4096_confirm.json ("tests"; "non_inferiority") -->

## Layout

| path | what |
|---|---|
| `expert_mask/` | the package: routing records, two-precision and squeeze-and-drop expert layers, the Metal kernel, in-place switching of hot experts, MATH answer checking, sandboxed code tests |
| `scripts/` | recording, masks and KL, accuracy, speed, summaries, figures, pre-registered analyses, the number audit, the release build |
| `scripts/reproduce.sh` | every step of the paper in the order it ran, with its exact command line |
| `tests/` | unit tests of the package and the scripts, on small models with random weights where a model is needed |
| `paper/` | LaTeX source, bibliography, figures, the paper checklist, and the checks of numbers (`numbers_report.md`), claims about other works (`claims.md`) and sources and licenses (`sources.md`) |
| `prereg/` | the pre-registrations of the confirmatory tests |
| `osaudit.toml`, `results/`, `tools/osaudit/` | the number audit: every number of the paper traced to a results file |
| `runs/*_summary.md` | the small summaries the paper cites; the runs themselves are in the dataset |
| `DATASET_CARD.md` | the card of the dataset (its README there), kept here so that its numbers are audited with the paper's |

The main package modules:

| module | what |
|---|---|
| `record.py` | records which experts a model routes every token to |
| `mixed.py` | two precisions: hot experts keep more bits, the rest get fewer |
| `tiers.py` | squeeze and drop in one layer: hot, warm and dropped experts |
| `two_bank_kernel.py` | one Metal kernel per projection for both banks of the two-precision layer |
| `swap.py` | changes which experts a two-bank layer holds at the hot width, in place |
| `sensitivity.py` | how much each expert loses at a lower precision, weighted by the inputs it sees |
| `batching.py` | greedy batch generation |
| `math_answer.py` | final answers of MATH solutions and their equivalence |
| `code_check.py` | runs generated code against the HumanEval and MBPP tests in a separate sandboxed process |
| `inkling.py`, `loop_analysis.py` | the same experiments on a looped mixture-of-experts model (Inkling 2) |

## Install

An Apple silicon Mac and Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins MLX, mlx-lm and the other libraries the runs used; `requirements-lock.txt` is the full
environment of the machine. The models are downloaded from Hugging Face at the revisions in each run's `meta.json`.

## Run

Tests (no model download):

```bash
.venv/bin/python -m pytest -q
```

Record which experts the 4-bit OLMoE routes each token to, then score masks by KL to the 4-bit model:

```bash
.venv/bin/python scripts/build_prompts.py
.venv/bin/python scripts/record.py --model mlx-community/OLMoE-1B-7B-0125-Instruct-4bit \
    --prompts data/prompts/chat.jsonl data/prompts/gsm8k.jsonl --out runs/my_olmoe --allow-download
.venv/bin/python scripts/kl_eval.py runs/my_olmoe --out runs/my_olmoe_kl --budgets 16 32 --kinds set --own-only
```

`scripts/reproduce.sh` lists every step of the paper. Run as a whole it takes days on the laptop; each step resumes
where a stopped run left off. MATH problems are not redistributed: `scripts/build_math.py` rebuilds the problem sets
from `EleutherAI/hendrycks_math` by problem id.

## Checking the numbers

```bash
bash scripts/audit.sh --check
```

This runs [osaudit](https://github.com/ASSERT-KTH/osaudit) (a copy is in `tools/osaudit`, MIT; set `OSAUDIT_PY` to a
Python 3.12 interpreter). Every number printed in `paper/main.tex` must be a value of a results file the paragraph
cites, a derivation from such values, or allowed with a stated reason (a setting, a size, a model name).
`results/paper_numbers.json` holds the cited values with the sha256 of each input file;
`paper/numbers_report.md` shows where each number comes from. With the dataset unpacked into `runs/` and `data/`,
the same check runs against the released files.

## Pre-registration

The confirmatory tests of the last runs were written down before their data existed: hypotheses, statistics, the
significance level, the correction and the go, stop and disaster criteria are in `prereg/`, in osaudit's
pre-registration format:

| registration | what | analysis | output |
|---|---|---|---|
| `prereg/kl100.md` | KL on new requests | `scripts/kl100_confirm.py` | `results/kl100_confirm.json` |
| `prereg/math600.md` | accuracy on new MATH problems | `scripts/math600_confirm.py` | `results/math600_confirm.json` |
| `prereg/inkling.md` | own masks on Inkling 2 Mini | `scripts/inkling_confirm.py` | `results/inkling_confirm.json` |
| `prereg/oq_olmoe.md` | oQ against our masks, KL to the 4-bit model and GSM8K | `scripts/oq_olmoe_confirm.py` | `results/oq_olmoe_confirm.json` |
| `prereg/olmoe_bf16_kl.md` | the same pairs, KL to the BF16 model | `scripts/bf16_kl_confirm.py` | `results/olmoe_bf16_kl_confirm.json` |
| `prereg/agent_plain.md` | the agent mask without the agent's wrapper | `scripts/agent_plain_confirm.py` | `results/agent_plain_confirm.json` |
| `prereg/oq_calib.md` | oQ calibrated on the workload, and against the mask of all workloads (OLMoE) | `scripts/oq_calib_confirm.py` | `results/oq_calib_confirm.json` |
| `prereg/oq_qwen.md` | oQ on Qwen against our masks, KL to BF16 and MATH | `scripts/oq_qwen_confirm.py` | `results/oq_qwen_confirm.json` |
| `prereg/qwen_bf16.md` | the Qwen comparisons against BF16, and uniform 3 bits from BF16 | `scripts/qwen_bf16_confirm.py` | `results/qwen_bf16_explore.json` (exploratory) |
| `prereg/qwen_bf16_rep.md` | the same comparisons, repeated on new requests | `scripts/qwen_bf16_rep_confirm.py` | `results/qwen_bf16_rep_confirm.json` |
| `prereg/mask_bf16.md` | masks built from BF16 in oQ's layout, against oQ (Qwen) | `scripts/mask_bf16_confirm.py` | `results/mask_bf16_confirm.json` |
| `prereg/inkling64.md` | Inkling 2 Mini at the memory of uniform 3 bits | `scripts/inkling64_confirm.py` | `results/inkling64_confirm.json` |
| `prereg/mask_bootstrap.md` | masks picked on resampled picking requests | `scripts/mask_bootstrap_confirm.py` | `results/mask_bootstrap_confirm.json` |
| `prereg/agent_latency.md` | time to the first token on agent prompts | `scripts/agent_latency_confirm.py` | `results/agent_latency_confirm.json` |
| `prereg/math4096.md` | the MATH claims with answers of up to 4096 tokens | `scripts/math4096_confirm.py` | `results/math4096_confirm.json` |

Each analysis was committed before its data, with tests on made-up data (`tests/test_confirm*.py`). Each output is
written by `osaudit run --prereg`, which records the command, the inputs' sha256 and the commit. The BF16 test was
registered after the oQ results with the 4-bit reference were seen; its registration says so. The Qwen BF16
registration was amended after part of its data was seen (its tiers moved to the laptop when the rented hours ran
short), so its tests were run once as exploration, with `osaudit run --explore` and the log `explore/qwen_bf16.md`; the
registered repeat on new requests (`prereg/qwen_bf16_rep.md`) is the confirmatory test. The first run of the latency
test failed its drift check and was repeated once, unchanged, as its registration prescribes.

## Licenses

The code is under Apache-2.0 (`LICENSE`); `tools/osaudit` keeps its MIT license. The dataset is under CC-BY-4.0. The
models and the prompt sets keep their own licenses, listed in `paper/sources.md`. MATH appears by problem id only.

## Use of AI tools

An AI assistant was used to write code, run and log the experiments, and draft text. Every number of the paper is
traced to a results file, every claim about another work was checked against that work, and the tests of the final
runs were pre-registered.

## Citation

Added with the preprint.
