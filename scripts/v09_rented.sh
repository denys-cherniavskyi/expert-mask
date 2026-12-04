#!/bin/bash
# v0.9 and the Qwen bf16 reference, on a rented machine that holds Qwen3-30B-A3B's bf16 weights (61.1 GB): Linux with
# one NVIDIA GPU of 80 GB or more and MLX's CUDA backend (environments: scripts/rented_setup.sh), or an Apple-silicon Mac:
# prereg/qwen_bf16.md (the paper's Qwen comparisons against bf16, uniform 3 bits made from bf16) and prereg/oq_qwen.md
# (oQe on Qwen at equal memory). Both were registered on 1.12.2026 before the weights were downloaded.
#   OMLX_PY=$PWD/.venv-omlx/bin/python nohup bash scripts/v09_rented.sh > v09.log 2>&1 &
# Needs: this repository with runs/2026-11-26_qwen, runs/2026-11-28_qwen_more, runs/2026-11-27_qwen_math (and, if made,
# runs/2026-12-01_qwen_agent_plain); about 200 GB free; 80 GB of GPU memory (96 GB of unified memory on a Mac) or more. Downloads two checkpoints (bf16 61.1 GB,
# the recorded 4-bit source 17.2 GB). One job at a time; a restart skips what is done (kl_eval, tiers_kl and gsm8k_eval
# skip finished variants, the checkpoints are made once). At the end the run folders are packed into
# rented_results.tgz, the only thing to bring back (the reference files are in it; the checkpoints are not).
# The path was checked on a tiny random qwen3_moe model (scripts/qwen_bf16_tiny_check.py).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX}
MODELS=${MODELS:-models}
MIN_FREE_GB=${MIN_FREE_GB:-10}
SE="1:68 2:92 3:82"
QWEN=runs/2026-11-26_qwen
MORE=runs/2026-11-28_qwen_more
MATH_RUN=runs/2026-11-27_qwen_math
PLAIN_RUN=runs/2026-12-01_qwen_agent_plain
KL=runs/2026-12-01_qwen_bf16_kl100
TIERS=runs/2026-12-01_qwen_bf16_tiers_kl100
PLAIN=runs/2026-12-01_qwen_bf16_agent_plain_kl
MASKS=runs/2026-12-01_qwen_oq_math_masks
MATH=runs/2026-12-01_qwen_oq_math
REF=(--reference-model Qwen/Qwen3-30B-A3B-Instruct-2507 --reference-revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe)
step() { echo; echo "=== $(date '+%d.%m %H:%M:%S') $*"; df -h . | tail -1; }
mkdir -p "$MODELS" "$KL"
touch "$KL/sizes.jsonl"

step "0. download the bf16 weights and the recorded 4-bit source"
BF16=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-30B-A3B-Instruct-2507', revision='0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe'))" | tail -1)
SRC4=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit', revision='e9675aa3ca5f900ccef55267914466d55ab325fa'))" | tail -1)

step "0b. parity: two requests per workload scored here against the 4-bit reference, as on the Mac (runs/2026-11-26_qwen_e3_kl)"
$PY scripts/kl_eval.py $QWEN --pick 25 --out runs/2026-12-01_qwen_rented_parity --limit 2 --budgets 64 --kinds set --own-only \
    --only all-3bit "4/2 hot=64"
$PY scripts/parity_check.py runs/2026-12-01_qwen_rented_parity runs/2026-11-26_qwen_e3_kl --tolerance 0.10 --pooled

step "1. the bf16 reference of the 500 evaluated requests (and of the plain agent prompts), nothing else"
$PY scripts/kl_eval.py $QWEN $MORE --pick 25 --out $KL --reload --budgets 64 32 --kinds set all-sets --own-only "${REF[@]}" --reference-only
if [ -e $PLAIN_RUN/meta.json ]; then
    $PY scripts/kl_eval.py $QWEN $PLAIN_RUN --pick 25 --out $PLAIN --reload --budgets 64 --kinds set all-sets \
        --mask-sets chat humaneval agent --eval-sets agent "${REF[@]}" --reference-only
fi

sized() {  # folder variant [size options...]: one line in sizes.jsonl per variant (a restart keeps the first)
    local folder=$1 variant=$2; shift 2
    grep -qF "\"variant\": \"$variant\"" "$KL/sizes.jsonl" && return 0
    $PY scripts/checkpoint_size.py "$folder" --name "$(basename "$folder")" --variant "$variant" --partner "$SRC4" "$@" \
        | tee -a "$KL/sizes.jsonl"
}
template() {  # the chat template of the recorded source, and the same formatted prompt
    [ -e "$1/chat_template.jinja" ] || [ ! -e "$SRC4/chat_template.jinja" ] || cp "$SRC4/chat_template.jinja" "$1/"
    $PY -I -c "
from transformers import AutoTokenizer
m = [{'role': 'user', 'content': 'What is 2 + 2?'}]
a, b = (AutoTokenizer.from_pretrained(p).apply_chat_template(m, tokenize=False, add_generation_prompt=True) for p in ('$SRC4', '$1'))
assert a == b, (a, b)"
}

step "2. uniform 3 bits made once from bf16 (prereg/qwen_bf16.md U1, U2), at the memory of all-3bit"
FROM=$MODELS/qwen-experts3-from-bf16
[ -e $FROM/config.json ] || $PY scripts/convert_from_bf16.py --bf16 "$BF16" --source4 "$SRC4" --expert-bits 3 --out $FROM
template $FROM
sized $FROM "3-bit from bf16" --partner-expert-bpw 3.5 --tolerance 0.001

step "3. v0.9: oQ3e and oQ2.5e from bf16, as shipped; each paired with the closest hot count by memory"
for spec in "oQ3e:3:oq3e" "oQ2.5e:2.5:oq25e"; do
    IFS=: read -r variant level tag <<< "$spec"
    out=$MODELS/qwen-$tag
    [ -e "$out/config.json" ] || "$OMLX_PY" scripts/oq_linux.py --source "$BF16" --out "$out" --oq-level "$level" \
        --imatrix-cache "$MODELS/qwen-imatrix.safetensors"
    template "$out"
    sized "$out" "$variant" --closest-hot 128
done
hot() { $PY -c "import json, sys; print(next(json.loads(l)['hot'] for l in open('$KL/sizes.jsonl') if json.loads(l).get('variant') == sys.argv[1]))" "$1"; }
H3=$(hot oQ3e); H25=$(hot oQ2.5e)
echo "oQ3e pairs with $H3 hot, oQ2.5e with $H25 hot"

step "4. KL to bf16: the variants of prereg/kl100.md, uniform 3 bits from bf16, the oQ checkpoints, own masks at $H3 and $H25 hot"
$PY scripts/kl_eval.py $QWEN $MORE --pick 25 --out $KL --reload --min-free-gb $MIN_FREE_GB --budgets 64 32 --kinds set all-sets \
    --own-only "${REF[@]}" --variant-model "3-bit from bf16" $FROM --variant-model oQ3e $MODELS/qwen-oq3e --variant-model oQ2.5e $MODELS/qwen-oq25e
$PY scripts/kl_eval.py $QWEN $MORE --pick 25 --out $KL --reload --min-free-gb $MIN_FREE_GB --budgets $H3 $H25 --kinds set \
    --own-only --no-uniform "${REF[@]}"
mkdir -p $TIERS
[ -e $TIERS/reference ] || ln -s ../$(basename $KL)/reference $TIERS/reference
$PY scripts/tiers_kl.py $QWEN $MORE --pick 25 --out $TIERS --points 88:21 72:24 99:0 85:0 --keep $SE --own-only --reload \
    --min-free-gb $MIN_FREE_GB
if [ -e $PLAIN_RUN/meta.json ]; then  # reported: the plain agent prompts against bf16 (prereg/agent_plain.md is against 4 bits)
    $PY scripts/kl_eval.py $QWEN $PLAIN_RUN --pick 25 --out $PLAIN --reload --min-free-gb $MIN_FREE_GB --budgets 64 --kinds set \
        all-sets --mask-sets chat humaneval agent --eval-sets agent --only all-3bit "4/2 hot=64" "${REF[@]}" \
        --variant-model "3-bit from bf16" $FROM --variant-model oQ3e $MODELS/qwen-oq3e
fi

step "5. MATH 200-599: oQ against our MATH mask at the same memory (prereg/oq_qwen.md A1, A2)"
$PY scripts/kl_eval.py $QWEN $MATH_RUN --sets gsm8k math --eval-sets math --out $MASKS --reload --min-free-gb $MIN_FREE_GB \
    --budgets $H3 $H25 --kinds set --mask-sets math --own-only --no-uniform
$PY scripts/gsm8k_eval.py --task math --masks $MASKS/meta.json --out $MATH --max-tokens 2048 --start 200 --end 600 --reload \
    --min-free-gb $MIN_FREE_GB --batch 16 --variants "4/2 hot=$H3 mask=set:math" "4/2 hot=$H25 mask=set:math" \
    --variant-model oQ3e $MODELS/qwen-oq3e --variant-model oQ2.5e $MODELS/qwen-oq25e

step "6. pack the run folders to bring back"
tar czf rented_results.tgz --dereference $KL $TIERS $MASKS $MATH runs/2026-12-01_qwen_rented_parity $( [ -d $PLAIN ] && echo $PLAIN ) \
    runs/2026-12-01_qwen_backend_noise $(ls $MODELS/*/oq_linux.json 2>/dev/null) $(ls runs/2026-12-01_qwen_bf16_tiny_check_rented.txt 2>/dev/null)
ls -la rented_results.tgz
