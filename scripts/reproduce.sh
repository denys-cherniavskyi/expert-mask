#!/bin/bash
# Every step of this work in the order it ran (written by scripts/make_reproduce.py; do not edit by hand).
# Requirements: requirements-lock.txt (Python 3.12), an Apple silicon Mac with 32 GB, the models of Hugging Face
# at the revisions below. Each step resumes where a stopped run left off; the whole is days of computing.
set -euo pipefail
cd "$(dirname "$0")/.."

## Prompt and problem sets
python scripts/build_prompts.py
python scripts/build_prompts.py --n 75 --offset 50 --out data/prompts_more
python scripts/build_eval_sets.py
python scripts/build_code_eval.py
python scripts/build_math.py

## OLMoE: recording (E1)
python scripts/record.py --model mlx-community/OLMoE-1B-7B-0125-Instruct-4bit --revision e23844197887b031e7ddddbb0b8959c5a6853a7b --prompts data/prompts/chat.jsonl data/prompts/humaneval.jsonl data/prompts/mbpp.jsonl data/prompts/gsm8k.jsonl data/prompts/agent.jsonl --out runs/2026-11-25_olmoe --max-tokens 512 --logits
python scripts/analyze.py runs/2026-11-25_olmoe

## OLMoE: two precisions (E3) (scripts/e3_queue.sh)
python scripts/kl_eval.py runs/2026-11-25_olmoe --out runs/2026-11-26_e3_kl
python scripts/gsm8k_eval.py --masks runs/2026-11-26_e3_kl/meta.json --out runs/2026-11-26_e3_gsm8k --variants 4-bit all-3bit all-2bit "4/2 hot=16 mask=set:gsm8k" "4/2 hot=16 mask=all-sets" "4/2 hot=16 mask=set:chat" "4/2 hot=16 mask=random" "4/2 hot=32 mask=set:gsm8k" "4/2 hot=32 mask=random"
python scripts/speed_eval.py --masks runs/2026-11-26_e3_kl/meta.json --out runs/2026-11-26_e3_speed --variants 4-bit all-3bit all-2bit "4/2 hot=16 mask=set:gsm8k" "4/2 hot=32 mask=set:gsm8k"

## Qwen3-30B-A3B: recording, routing analysis, KL of the masks, GSM8K accuracy (scripts/qwen_queue.sh)
python scripts/kl_eval.py runs/2026-11-25_olmoe --out runs/2026-11-26_e3_kl_topk_check --only all-2bit "4/2 hot=16 mask=set:gsm8k"
python scripts/topk_check.py runs/2026-11-26_e3_kl runs/2026-11-26_e3_kl_topk_check
python scripts/check_real_model.py --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --revision e9675aa3ca5f900ccef55267914466d55ab325fa
python scripts/record.py --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --revision e9675aa3ca5f900ccef55267914466d55ab325fa --out runs/2026-11-26_qwen --prompts data/prompts/*.jsonl
python scripts/analyze.py runs/2026-11-26_qwen --budgets 8 16 32 48 64 --lru-budgets 8 16 32 64
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_e3_kl --budgets 32 64 --reload
python scripts/gsm8k_eval.py --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-26_qwen_e3_gsm8k --reload --batch 16 --variants 4-bit all-3bit all-2bit "4/2 hot=32 mask=set:gsm8k" "4/2 hot=32 mask=all-sets" "4/2 hot=32 mask=set:chat" "4/2 hot=32 mask=random" "4/2 hot=64 mask=set:gsm8k" "4/2 hot=64 mask=random"

## Qwen3-30B-A3B, window 2: budgets, sensitivity, removal until it breaks, super experts (scripts/qwen_window2.sh)
python scripts/sensitivity.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_sensitivity.npz
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_e3_kl --reload --budgets 32 64 --kinds fs s --no-uniform --own-only --sensitivity runs/2026-11-26_qwen_sensitivity.npz
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_e3_kl --reload --budgets 64 32 16 8 --kinds set random --cold-bits 2 0 --no-uniform --mask-sets gsm8k --eval-sets gsm8k
python scripts/gsm8k_eval.py --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-26_qwen_e3_stress --start 50 --end 150 --reload --batch 16 --variants "4/2 hot=16 mask=set:gsm8k" "4/2 hot=16 mask=random" "4/2 hot=8 mask=set:gsm8k" "4/2 hot=8 mask=random" "4/0 hot=64 mask=set:gsm8k" "4/0 hot=64 mask=random" "4/0 hot=32 mask=set:gsm8k" "4/0 hot=32 mask=random" "4/0 hot=16 mask=set:gsm8k" "4/0 hot=16 mask=random" "4/0 hot=8 mask=set:gsm8k" "4/0 hot=8 mask=random"
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_e3_kl --reload --budgets 24 48 --kinds set --no-uniform --own-only
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_e3_kl --reload --budgets 64 --kinds set --cold-bits 3 --no-uniform --own-only
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_e3_kl --reload --budgets 64 32 16 8 --kinds set random --cold-bits 0 --no-uniform --mask-sets gsm8k --eval-sets gsm8k --keep 1:68 2:92 3:82 --keep-label se
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_e3_kl --reload --budgets 32 --kinds set --no-uniform --own-only --keep 1:68 2:92 3:82 --keep-label se
python scripts/gsm8k_eval.py --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-26_qwen_e3_stress --start 50 --end 150 --reload --batch 16 --variants "4/0 hot=32 mask=set:gsm8k+se" "4/0 hot=32 mask=random+se" "4/0 hot=64 mask=random+se"
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-26_qwen_e3_kl --reload --budgets 71 85 --kinds set random --cold-bits 0 --no-uniform --mask-sets gsm8k --eval-sets gsm8k --keep 1:68 2:92 3:82 --keep-label se
python scripts/gsm8k_eval.py --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-27_qwen_noise --start 50 --end 150 --reload --batch 8 --variants 4-bit

## MATH level 5: recording, KL, accuracy on problems 0-199 (scripts/qwen_math.sh)
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-27_qwen_equal_bytes --reload --budgets 85 --kinds set all-sets random --cold-bits 0 --no-uniform --keep 1:68 2:92 3:82 --keep-label se
python scripts/kl_eval.py runs/2026-11-26_qwen --out runs/2026-11-27_qwen_equal_bytes --reload --budgets 71 --kinds set --cold-bits 0 --no-uniform --own-only --keep 1:68 2:92 3:82 --keep-label se
python scripts/gsm8k_eval.py --task math --masks runs/2026-11-26_qwen/meta.json --out runs/2026-11-27_qwen_math_pilot2048 --max-tokens 2048 --start 0 --end 50 --reload --batch 16 --variants 4-bit
python scripts/record.py --model "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit" --revision "e9675aa3ca5f900ccef55267914466d55ab325fa" --prompts data/prompts/math.jsonl --out runs/2026-11-27_qwen_math --max-tokens 1024
python scripts/kl_eval.py runs/2026-11-26_qwen runs/2026-11-27_qwen_math --sets gsm8k math --eval-sets math --out runs/2026-11-27_qwen_math_kl --reload --budgets 64 32 --kinds set all-sets random --cold-bits 2 0
python scripts/kl_eval.py runs/2026-11-26_qwen runs/2026-11-27_qwen_math --sets gsm8k math --eval-sets math --out runs/2026-11-27_qwen_math_kl --reload --budgets 64 32 --kinds set all-sets random --cold-bits 0 --no-uniform --keep 1:68 2:92 3:82 --keep-label se
python scripts/gsm8k_eval.py --task math --masks runs/2026-11-27_qwen_math_kl/meta.json --out runs/2026-11-27_qwen_math_acc2048 --max-tokens 2048 --start 0 --end 300 --reload --batch 16 --variants "4-bit" "all-3bit" "4/2 hot=64 mask=set:math"
python scripts/gsm8k_eval.py --task math --masks runs/2026-11-27_qwen_math_kl/meta.json --out runs/2026-11-27_qwen_math_acc2048 --max-tokens 2048 --start 0 --end 300 --reload --batch 16 --variants "4/2 hot=64 mask=set:gsm8k" "4/2 hot=64 mask=random"
python scripts/gsm8k_eval.py --task math --masks runs/2026-11-27_qwen_math_kl/meta.json --out runs/2026-11-27_qwen_math_acc2048 --max-tokens 2048 --start 0 --end 300 --reload --batch 16 --variants "4/0 hot=64 mask=set:math+se" "4/0 hot=64 mask=random+se"
python scripts/gsm8k_eval.py --task math --masks runs/2026-11-27_qwen_math_kl/meta.json --out runs/2026-11-27_qwen_math_acc2048 --max-tokens 2048 --start 0 --end 300 --reload --batch 16 --variants "4/2 hot=32 mask=set:math" "4/2 hot=32 mask=set:gsm8k" "4/2 hot=32 mask=random" "all-2bit"

## MATH: template or task (scripts/math_template.sh)
python scripts/record.py --model "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit" --revision "e9675aa3ca5f900ccef55267914466d55ab325fa" --prompts data/prompts/gsm8k_boxed.jsonl --out runs/2026-11-27_qwen_gsm8kbox --max-tokens 512
python scripts/kl_eval.py runs/2026-11-27_qwen_gsm8kbox runs/2026-11-27_qwen_math --sets gsm8kbox math --mask-sets gsm8kbox math --eval-sets math --out runs/2026-11-27_qwen_math_template --reload --budgets 64 32 --kinds set --cold-bits 2 --no-uniform
python scripts/kl_eval.py runs/2026-11-27_qwen_gsm8kbox runs/2026-11-27_qwen_math --sets gsm8kbox math --mask-sets gsm8kbox --eval-sets math --out runs/2026-11-27_qwen_math_template --reload --budgets 64 32 --kinds set --cold-bits 0 --no-uniform --keep 1:68 2:92 3:82 --keep-label se
python -I scripts/math_summary.py

## Squeeze and drop together: KL along the lines of equal memory (scripts/tiers_run.sh)
python scripts/tiers_kl.py runs/2026-11-26_qwen --sets gsm8k --out runs/2026-11-27_qwen_tiers_kl --points 32:96 --keep 1:68 2:92 3:82 --own-only --reload
python scripts/tiers_kl.py runs/2026-11-27_qwen_math --sets math --out runs/2026-11-27_qwen_tiers_math_kl --points 72:50 80:35 88:21 96:6 99:0 48:67 64:38 72:24 85:0 --random 80:35 64:38 --keep 1:68 2:92 3:82 --own-only --reload
python scripts/tiers_kl.py runs/2026-11-26_qwen --out runs/2026-11-27_qwen_tiers_kl --points 72:50 80:35 88:21 96:6 99:0 48:67 64:38 72:24 --random 80:35 64:38 --keep 1:68 2:92 3:82 --own-only --reload

## The two-bank layer: speed and the bit-for-bit check (scripts/night_speed_then_math.sh)
python scripts/layer_bench.py --model qwen3-30b-a3b --hot 32 --batch 1 16 --prefill 512 --out runs/2026-11-27_layer_bench.jsonl
python scripts/layer_bench.py --model olmoe --hot 16 --batch 1 16 --prefill 512 --out runs/2026-11-27_layer_bench.jsonl
python scripts/layer_bench.py --model olmoe --hot 32 --batch 1 16 --out runs/2026-11-27_layer_bench.jsonl
python scripts/speed_eval.py --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-27_qwen_speed --variants 4-bit all-2bit "4/2 hot=64 mask=set:gsm8k" "4/2 hot=32 mask=set:gsm8k"
python scripts/gsm8k_eval.py --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-27_qwen_b16_new --start 50 --end 146 --batch 16 --reload --variants "4/2 hot=64 mask=set:gsm8k" "4/2 hot=32 mask=set:gsm8k"

## Code accuracy (HumanEval, MBPP) (scripts/code_queue.sh)
python scripts/code_eval.py --task "$task" --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-27_qwen_code/"$task" --reload --batch 16 --variants "$@"
python -I scripts/code_summary.py
python -I scripts/code_eval.py --check-references --out runs/2026-11-27_qwen_code

## Weekend queue, stage 05_tiers_finish (scripts/weekend/05_tiers_finish.sh)
python scripts/tiers_kl.py runs/2026-11-26_qwen --out runs/2026-11-27_qwen_tiers_kl --points 72:50 80:35 88:21 96:6 99:0 48:67 64:38 72:24 --random 80:35 64:38 --keep 1:68 2:92 3:82 --own-only --reload
python -I scripts/tiers_summary.py

## Weekend queue, stage 10_tiers_math (scripts/weekend/10_tiers_math.sh)
python scripts/tiers_acc.py --task math --tiers runs/2026-11-27_qwen_tiers_math_kl/meta.json --out runs/2026-11-27_qwen_math_acc2048 --start 0 --end 200 --max-tokens 2048 --reload --variants "4/2/0 hot=72 warm=24 mask=set:math+se" "4/2/0 hot=88 warm=21 mask=set:math+se"

## Weekend queue, stage 20_code_triad (scripts/weekend/20_code_triad.sh)
python -I scripts/code_eval.py --check-references --out runs/2026-11-27_qwen_code
for task in humaneval mbpp; do
    python scripts/code_eval.py --task $task --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-27_qwen_code/$task --reload --chunk 150 --batch 16 --variants "4-bit" "all-3bit" "4/2 hot=64 mask=set:$task"
    python scripts/tiers_acc.py --task $task --tiers runs/2026-11-27_qwen_tiers_kl/meta.json --out runs/2026-11-27_qwen_code/$task --reload --chunk 150 --variants "4/2/0 hot=72 warm=24 mask=set:$task+se" "4/2/0 hot=88 warm=21 mask=set:$task+se"
done

## Weekend queue, stage 40_speed (scripts/weekend/40_speed.sh)
python scripts/gsm8k_eval.py --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-27_qwen_b16_4bit --start 50 --end 146 --batch 16 --reload --variants "4-bit"

## Weekend queue, stage 45_e4_kl (scripts/weekend/45_e4_kl.sh)
for b in 64 32; do
    python scripts/e4_kl.py runs/2026-11-26_qwen --estimate runs/2026-11-27_qwen_e4_estimate/results.json --e3 runs/2026-11-26_qwen_e3_kl --out runs/2026-11-27_qwen_e4_kl --budgets $b
    code=$?
done

## Weekend queue, stage 47_kl100 (scripts/weekend/47_kl100.sh)
python scripts/record.py --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --revision e9675aa3ca5f900ccef55267914466d55ab325fa --out runs/2026-11-28_qwen_more --prompts data/prompts_more/chat.jsonl data/prompts_more/humaneval.jsonl data/prompts_more/mbpp.jsonl data/prompts_more/gsm8k.jsonl data/prompts_more/agent.jsonl
python scripts/kl_eval.py runs/2026-11-26_qwen runs/2026-11-28_qwen_more --pick 25 --out runs/2026-11-28_qwen_kl100 --reload --budgets 64 32 --kinds set all-sets --own-only
python scripts/tiers_kl.py runs/2026-11-26_qwen runs/2026-11-28_qwen_more --pick 25 --out runs/2026-11-28_qwen_tiers_kl100 --points 88:21 72:24 99:0 85:0 --keep 1:68 2:92 3:82 --own-only --reload

## Weekend queue, stage 50_math_more (scripts/weekend/50_math_more.sh)
for start in 200 400; do
    end=$((start + 200)); dir=runs/2026-11-27_qwen_math_more/$start-$((end - 1))
    python scripts/gsm8k_eval.py --task math --masks runs/2026-11-27_qwen_math_kl/meta.json --out $dir --max-tokens 2048 --start $start --end $end --reload --batch 16 --variants "4/2 hot=64 mask=set:math"
    python scripts/tiers_acc.py --task math --tiers runs/2026-11-27_qwen_tiers_math_kl/meta.json --out $dir --start $start --end $end --max-tokens 2048 --reload --variants "4/2/0 hot=72 warm=24 mask=set:math+se" "4/2/0 hot=88 warm=21 mask=set:math+se"
    python scripts/gsm8k_eval.py --task math --masks runs/2026-11-27_qwen_math_kl/meta.json --out $dir --max-tokens 2048 --start $start --end $end --reload --batch 16 --variants "4/2 hot=64 mask=set:gsm8k" "4-bit"
done
for start in 200 400; do
    end=$((start + 200)); dir=runs/2026-11-27_qwen_math_more/$start-$((end - 1))
    python scripts/gsm8k_eval.py --task math --masks runs/2026-11-27_qwen_math_kl/meta.json --out $dir --max-tokens 2048 --start $start --end $end --reload --batch 16 --variants "all-3bit"
done

## Weekend queue, stage 55_math_rest (scripts/weekend/55_math_rest.sh)
python scripts/gsm8k_eval.py --task math --masks runs/2026-11-27_qwen_math_kl/meta.json --out runs/2026-11-27_qwen_math_acc2048 --max-tokens 2048 --start 0 --end 200 --reload --batch 16 --variants "4/0 hot=64 mask=set:math+se" "4/0 hot=64 mask=random+se"

## Weekend queue, stage 60_code_rest (scripts/weekend/60_code_rest.sh)
python scripts/code_eval.py --task humaneval --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-27_qwen_code/humaneval --reload --chunk 150 --batch 16 --variants "4/2 hot=64 mask=set:mbpp" "4/2 hot=64 mask=random"
python scripts/code_eval.py --task humaneval --masks runs/2026-11-26_qwen_e3_kl/meta.json --out runs/2026-11-27_qwen_code/humaneval --reload --chunk 150 --batch 16 --variants "4/2 hot=32 mask=set:humaneval" "all-2bit"

## Weekend queue, stage 70_oq_olmoe (scripts/weekend/70_oq_olmoe.sh)
# oQe is made by oMLX: OMLX_PY is the python of an environment with oMLX 0.8.4; the bf16 checkpoint is its input.
BF16=$(python -c "from huggingface_hub import snapshot_download as s; print(s('allenai/OLMoE-1B-7B-0125-Instruct', revision='b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e'))" | tail -1)
OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX 0.8.4} BF16=$BF16 PY=python bash scripts/v07_oq_olmoe.sh

## Weekend queue, stage 75_inkling (scripts/weekend/75_inkling.sh)
# Inkling 2 exists only in oMLX: run these with the python of an environment that has oMLX 0.8.4
# and its pinned mlx-lm (runs/2026-11-29_inkling/meta.json, "versions").
python scripts/record_inkling.py --model mlx-community/Inkling-2-Mini-oQ4e-mtp --revision 3eea042751cd296b7266628a8342c1749242e1fe --prompts data/prompts/chat.jsonl data/prompts/humaneval.jsonl data/prompts/mbpp.jsonl data/prompts/gsm8k.jsonl data/prompts/agent.jsonl --limit 1 --max-tokens 64 --reasoning-effort default --out runs/2026-11-29_inkling_smoke
python scripts/record_inkling.py --model mlx-community/Inkling-2-Mini-oQ4e-mtp --revision 3eea042751cd296b7266628a8342c1749242e1fe --prompts data/prompts/chat.jsonl data/prompts/humaneval.jsonl data/prompts/mbpp.jsonl data/prompts/gsm8k.jsonl data/prompts/agent.jsonl --max-tokens 512 --reasoning-effort default --out runs/2026-11-29_inkling
python scripts/inkling_h5.py runs/2026-11-29_inkling --budgets 16 32 64
python scripts/kl_eval_inkling.py runs/2026-11-29_inkling --out runs/2026-11-29_inkling_e3_kl --reload --budgets 32 --limit 10

## Weekend queue, stage 77_olmoe_bf16_kl (scripts/weekend/77_olmoe_bf16_kl.sh)
python scripts/kl_eval.py runs/2026-11-25_olmoe --out runs/2026-12-01_olmoe_bf16_kl --reload --budgets 16 32 40 --kinds set --own-only --reference-model allenai/OLMoE-1B-7B-0125-Instruct --reference-revision b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e --variant-model oQ3e models/olmoe-oq3e-t3.569 --variant-model oQ2.5e models/olmoe-oq25e-t3.103

## Weekend queue, stage 80_math_32hot (scripts/weekend/80_math_32hot.sh)
python scripts/gsm8k_eval.py --task math --masks runs/2026-11-27_qwen_math_kl/meta.json --out runs/2026-11-27_qwen_math_acc2048 --max-tokens 2048 --start 0 --end 200 --reload --batch 16 --variants "4/2 hot=32 mask=set:math" "4/2 hot=32 mask=set:gsm8k" "4/2 hot=32 mask=random" "all-2bit"

## Weekend queue, stage 81_agent_plain (scripts/weekend/81_agent_plain.sh)
python scripts/record.py --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --revision e9675aa3ca5f900ccef55267914466d55ab325fa --out runs/2026-12-01_qwen_agent_plain --prompts data/prompts_agent_plain/agent.jsonl
python scripts/kl_eval.py runs/2026-11-26_qwen runs/2026-12-01_qwen_agent_plain --pick 25 --out runs/2026-12-01_qwen_agent_plain_kl --reload --budgets 64 --kinds set all-sets --mask-sets chat humaneval agent --eval-sets agent --only all-3bit "4/2 hot=64"

## Weekend queue, stage 82_oq_calib (scripts/weekend/82_oq_calib.sh)
BF16=$(python -c "from huggingface_hub import snapshot_download as s; print(s('allenai/OLMoE-1B-7B-0125-Instruct', revision='b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e'))" | tail -1)
OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX 0.8.4} BF16=$BF16 PY=python bash scripts/v07c_oq_calib.sh

## The first rental: the BF16 reference of the Qwen comparisons and oQ on Qwen (scripts/v09_rented.sh)
# Needs Qwen3-30B-A3B's BF16 weights (61.1 GB): run on Linux with one NVIDIA GPU of 80 GB or more and MLX's CUDA
# backend (environments: scripts/rented_setup.sh); OMLX_PY is the python of an environment with oMLX 0.8.4.
OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX 0.8.4} bash scripts/v09_rented.sh

## Weekend queue, stage 84_qwen_bf16_mac (scripts/weekend/84_qwen_bf16_mac.sh)
# The BF16 reference is that of the first rental: link runs/2026-12-01_qwen_bf16_kl100/reference into
# runs/2026-12-01_qwen_bf16_kl100_mac and runs/2026-12-01_qwen_bf16_tiers_kl100 first.
python scripts/kl_eval.py runs/2026-11-26_qwen runs/2026-11-28_qwen_more --pick 25 --out runs/2026-12-01_qwen_bf16_kl100_mac --reload --budgets 64 32 --kinds set --own-only --no-uniform --reference-model Qwen/Qwen3-30B-A3B-Instruct-2507 --reference-revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe
python scripts/tiers_kl.py runs/2026-11-26_qwen runs/2026-11-28_qwen_more --pick 25 --out runs/2026-12-01_qwen_bf16_tiers_kl100 --points 88:21 72:24 99:0 85:0 --keep 1:68 2:92 3:82 --own-only --reload

## Weekend queue, stage 85_agent_plain_bf16 (scripts/weekend/85_agent_plain_bf16.sh)
# The BF16 reference of these answers comes from the first rental (scripts/v09_rented.sh).
python scripts/kl_eval.py runs/2026-11-26_qwen runs/2026-12-01_qwen_agent_plain --pick 25 --out runs/2026-12-01_qwen_bf16_agent_plain_kl --reload --budgets 64 --kinds set all-sets --mask-sets chat humaneval agent --eval-sets agent --only all-3bit "4/2 hot=64" --reference-model Qwen/Qwen3-30B-A3B-Instruct-2507 --reference-revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe

## Weekend queue, stage 87_inkling64 (scripts/weekend/87_inkling64.sh)
# Inkling 2 exists only in oMLX: run this with the python of an environment that has oMLX 0.8.4
# and its pinned mlx-lm; it reuses the reference of runs/2026-11-29_inkling_e3_kl.
python scripts/kl_eval_inkling.py runs/2026-11-29_inkling --out runs/2026-12-01_inkling_64hot_kl --reload --budgets 64 --kinds set --own-only --only all-3bit "4/2 hot=64 mask=set:"

## Weekend queue, stage 88_agent_latency (scripts/weekend/88_agent_latency.sh)
python scripts/speed_eval.py --masks runs/2026-11-28_qwen_kl100/meta.json --out runs/2026-12-01_qwen_agent_latency --prompts data/prompts/agent.jsonl --skip 25 --n 25 --tokens 360 --variants "4-bit" "4/2 hot=64 mask=set:agent" "all-3bit" "4-bit"

## Weekend queue, stage 89_mask_bootstrap (scripts/weekend/89_mask_bootstrap.sh)
python scripts/mask_bootstrap.py --out runs/2026-12-01_qwen_mask_bootstrap
python scripts/kl_eval.py runs/2026-11-26_qwen runs/2026-11-28_qwen_more --pick 25 --eval-skip 25 --out runs/2026-12-01_qwen_mask_bootstrap_kl --reload --budgets 64 --kinds set --mask-sets gsm8k --own-only --no-uniform --extra-masks runs/2026-12-01_qwen_mask_bootstrap/masks.json --only "4/2 hot=64 mask=set:gsm8k" "4/2 hot=64 mask=boot"

## Weekend queue, stage 89a_record_rep (scripts/weekend/89a_record_rep.sh)
python scripts/record.py --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --revision e9675aa3ca5f900ccef55267914466d55ab325fa --out runs/2026-12-01_qwen_rep --prompts data/prompts_rep/chat.jsonl data/prompts_rep/humaneval.jsonl data/prompts_rep/mbpp.jsonl data/prompts_rep/gsm8k.jsonl data/prompts_rep/agent.jsonl

## The second rental: the repeat against BF16 and masks built from BF16 against oQ (scripts/v10_rented.sh)
# Needs Qwen3-30B-A3B's BF16 weights (61.1 GB): run on Linux with one NVIDIA GPU of 80 GB or more and MLX's CUDA
# backend (environments: scripts/rented_setup.sh); OMLX_PY is the python of an environment with oMLX 0.8.4.
# Its step 5 waits for runs/2026-12-01_qwen_rep (stage 89a above).
OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX 0.8.4} bash scripts/v10_rented.sh

## Weekend queue, stage 90_math4096 (scripts/weekend/90_math4096.sh)
python scripts/math_continue.py --from runs/2026-11-27_qwen_math_more/200-399 runs/2026-11-27_qwen_math_more/400-599 --out runs/2026-12-01_qwen_math4096 --masks runs/2026-11-27_qwen_math_kl/meta.json --tiers runs/2026-11-27_qwen_tiers_math_kl/meta.json --reload --batch 8 --variants "4-bit" "all-3bit" "4/2/0 hot=88 warm=21 mask=set:math+se" "4/2/0 hot=72 warm=24 mask=set:math+se"

## Summaries, figures and the audit of every number
python scripts/e3_summary.py > runs/2026-11-26_e3_summary.md
python scripts/window2_summary.py > runs/2026-11-27_qwen_window2_summary.md
python scripts/tiers_summary.py > runs/2026-11-27_qwen_tiers_summary.md
python scripts/math_summary.py > runs/2026-11-27_qwen_math_summary.md
python scripts/code_summary.py > runs/2026-11-27_qwen_code_summary.md
python scripts/e4_summary.py > runs/2026-11-27_qwen_e4_kl_summary.md
python scripts/kl100_summary.py > runs/2026-11-28_qwen_kl100_summary.md
python scripts/tiers_figure.py > paper/fig_tiers.tex
bash scripts/audit.sh
