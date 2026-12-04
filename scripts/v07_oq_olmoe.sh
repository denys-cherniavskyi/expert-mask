#!/bin/bash
# v0.7: oQ (oMLX's mixed-precision quantizer, enhanced: oQe) on OLMoE against our 4/2 variants at equal total memory.
# The pipeline was checked on a tiny random model (scripts/oq_tiny_check.py, runs/2026-11-28_oq_tiny_check.txt).
# Needs two downloads, each over 1 GB (approved on 28.11.2026 for when the queue reaches them):
# allenai/OLMoE-1B-7B-0125-Instruct (bf16, the input of oQ, about 14 GB) and mlx-community/OLMoE-1B-7B-0125-Instruct-4bit
# at revision e23844197887b031e7ddddbb0b8959c5a6853a7b (the recorded source, about 3.9 GB).
#   OMLX_PY=<python with oMLX> BF16=<folder of the bf16 checkpoint> bash scripts/v07_oq_olmoe.sh
# The comparison and its tests are registered in prereg/oq_olmoe.md before any oQ checkpoint exists; the registered
# statistic is scripts/oq_olmoe_confirm.py.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX}
BF16=${BF16:?set BF16 to the folder of allenai/OLMoE-1B-7B-0125-Instruct}
MODELS=${MODELS:-models}  # oQ writes here, never into a Hugging Face cache folder: it removes its own temporary 4-bit proxy
RUN=runs/2026-11-25_olmoe
# Output folders are named by the day the comparison was registered (prereg/oq_olmoe.md lists them as its data); a
# restart reuses them (kl_eval and gsm8k_eval skip done variants).
KL=runs/2026-11-29_olmoe_oq_kl
ACC=runs/2026-11-29_olmoe_oq_gsm8k
mkdir -p "$MODELS" "$KL"

# 1. oQe at the memory of two of our variants, one imatrix for both. oQ's target_bpw counts every quantizable matrix
#    with its scales and offsets (omlx/oq.py _estimate_effective_bpw), so a target is the total memory of our variant
#    over the 6,919,028,736 weights of OLMoE's matrices: the 4-bit source's tensors outside the experts (268,341,248
#    bytes, norms included) plus the experts at 3.5 bits per weight (4/2 at 32 of 64 hot, and uniform 3 bits; 3.569)
#    or at 3.0 (4/2 at 16 hot; 3.103); the norms (266,240 bytes) are outside the matrices. Level 3 aims at 3.6 by
#    default and level 2.5 at 3.1 (omlx/oq.py _OQ_BPW_TARGETS), so the two levels fit the two budgets. Each folder name
#    holds its target: a new target never overwrites an earlier checkpoint.
#    name : oQ options : expert bits per weight of the variant of the same memory
#    Amended on 1.12.2026 (prereg/oq_olmoe.md): oQ level 3 keeps every expert at its base 3 bits and raises attention,
#    embeddings and head, so it lands at 3.80 bits per weight whatever the target; oQ3e is paired with 4/2 at 40 of 64
#    hot, (40 x 4.5 + 24 x 2.5) / 64 = 3.75 bits per expert weight, the budget of ours closest to its memory.
SPECS=("oq3e-t3.569:oq_level=3, target_bpw=3.569:3.75" "oq25e-t3.103:oq_level=2.5, target_bpw=3.103:3.0")
for spec in "${SPECS[@]}"; do
    name=${spec%%:*}; rest=${spec#*:}; opts=${rest%:*}
    [ -e "$MODELS/olmoe-$name/config.json" ] || "$OMLX_PY" -c "from omlx.oq import quantize_oq_streaming as q; q('$BF16', '$MODELS/olmoe-$name', $opts, enhanced=True, imatrix_cache_path='$MODELS/olmoe-imatrix.safetensors')"
done

# 1b. GSM8K formats each prompt with the loaded model's chat template, so every oQ output must format a prompt exactly
#     as the recorded 4-bit source does (its chat_template.jinja is copied in when the output has none).
SRC4=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('mlx-community/OLMoE-1B-7B-0125-Instruct-4bit', revision='e23844197887b031e7ddddbb0b8959c5a6853a7b', local_files_only=True))" | tail -1)
for spec in "${SPECS[@]}"; do
    name=${spec%%:*}
    out="$MODELS/olmoe-$name"
    [ -e "$out/chat_template.jinja" ] || [ ! -e "$SRC4/chat_template.jinja" ] || cp "$SRC4/chat_template.jinja" "$out/"
    $PY -I -c "
from transformers import AutoTokenizer
m = [{'role': 'user', 'content': 'What is 2 + 2?'}]
a, b = (AutoTokenizer.from_pretrained(p).apply_chat_template(m, tokenize=False, add_generation_prompt=True) for p in ('$SRC4', '$out'))
assert a == b, (a, b)
print('$name: prompts formatted as by the source')"
done

# 1c. Equal memory, checked before any KL (prereg/oq_olmoe.md): each oQ checkpoint holds within 1% of the bytes of
#     its variant. A miss stops here; the target is then moved and the checkpoint made anew under the new name.
: > "$KL/sizes.jsonl"
for spec in "${SPECS[@]}"; do
    name=${spec%%:*}; bpw=${spec##*:}
    $PY scripts/checkpoint_size.py "$MODELS/olmoe-$name" --name "$name" --partner "$SRC4" --partner-expert-bpw "$bpw" \
        | tee -a "$KL/sizes.jsonl"
done
$PY scripts/checkpoint_size.py "$SRC4" --name 4-bit | tee -a "$KL/sizes.jsonl"

# 2. KL to the 4-bit model on the 125 evaluated requests of the OLMoE recording, in one run with our own-mask variants at
#    16, 32 and 40 hot and uniform 3 and 2 bits (top-128 reference, as in every KL of the paper).
$PY scripts/kl_eval.py $RUN --out $KL --reload --budgets 16 32 40 --kinds set --own-only \
    --variant-model oQ3e "$MODELS/olmoe-oq3e-t3.569" --variant-model oQ2.5e "$MODELS/olmoe-oq25e-t3.103"

# 3. GSM8K accuracy on the problems of runs/2026-11-26_e3_gsm8k (the OLMoE accuracy of the paper).
$PY scripts/gsm8k_eval.py --masks $KL/meta.json --out $ACC \
    --variants 4-bit all-3bit "4/2 hot=40 mask=set:gsm8k" "4/2 hot=32 mask=set:gsm8k" "4/2 hot=16 mask=set:gsm8k" \
    --variant-model oQ3e "$MODELS/olmoe-oq3e-t3.569" --variant-model oQ2.5e "$MODELS/olmoe-oq25e-t3.103"
