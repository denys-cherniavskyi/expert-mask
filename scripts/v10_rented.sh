#!/bin/bash
# The second rental (the second blind review's measurements that need Qwen3-30B-A3B's bf16 weights, 61.1 GB), on Linux
# with one NVIDIA GPU of 80 GB or more and MLX's CUDA backend (environments: scripts/rented_setup.sh), registered on
# 1.12.2026 before the rental:
# - prereg/qwen_bf16_rep.md: the Qwen comparisons against bf16 repeated as a confirmatory test on 239 new requests
#   (runs/2026-12-01_qwen_rep, recorded on the laptop), every variant scored here;
# - prereg/mask_bf16.md: the workload masks built from bf16 in oQ's layout, against oQ3e and oQ2.5e rebuilt here.
#   OMLX_PY=$PWD/.venv-omlx/bin/python nohup bash scripts/v10_rented.sh > v10.log 2>&1 &
# Needs: this repository with runs/2026-11-26_qwen, runs/2026-11-28_qwen_more and, by step 7, runs/2026-12-01_qwen_rep
# (step 5 waits for its 239 requests); about 200 GB
# free. Downloads two checkpoints (bf16 61.1 GB, the recorded 4-bit source 17.2 GB). One job at a time; a restart skips
# what is done. At the end the run folders are packed into rented2_results.tgz, the only thing to bring back.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX}
MODELS=${MODELS:-models}
MIN_FREE_GB=${MIN_FREE_GB:-10}
SE="1:68 2:92 3:82"
QWEN=runs/2026-11-26_qwen
MORE=runs/2026-11-28_qwen_more
REP=runs/2026-12-01_qwen_rep
RKL=runs/2026-12-01_qwen_bf16_rep_kl
RTIERS=runs/2026-12-01_qwen_bf16_rep_tiers_kl
PARITY=runs/2026-12-01_qwen_rented2_parity
MBKL=runs/2026-12-01_qwen_mask_bf16_kl
MB=runs/2026-12-01_qwen_mask_bf16
REF=(--reference-model Qwen/Qwen3-30B-A3B-Instruct-2507 --reference-revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe)
step() { echo; echo "=== $(date '+%d.%m %H:%M:%S') $*"; df -h . | tail -1; }
mkdir -p "$MODELS" "$RKL" "$MBKL"
touch "$RKL/sizes.jsonl" "$MBKL/sizes.jsonl"

step "0. download the bf16 weights and the recorded 4-bit source"
BF16=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-30B-A3B-Instruct-2507', revision='0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe'))" | tail -1)
SRC4=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit', revision='e9675aa3ca5f900ccef55267914466d55ab325fa'))" | tail -1)

step "0b. parity: two requests per workload scored here against the 4-bit reference, as on the Mac (runs/2026-11-26_qwen_e3_kl)"
$PY scripts/kl_eval.py $QWEN --pick 25 --out $PARITY --limit 2 --budgets 64 --kinds set --own-only --only all-3bit "4/2 hot=64"
$PY scripts/parity_check.py $PARITY runs/2026-11-26_qwen_e3_kl --tolerance 0.10 --pooled

sized() {  # folder variant sizes.jsonl [size options...]: one line per variant (a restart keeps the first)
    local folder=$1 variant=$2 out=$3; shift 3
    grep -qF "\"variant\": \"$variant\"" "$out" && return 0
    $PY scripts/checkpoint_size.py "$folder" --name "$(basename "$folder")" --variant "$variant" --partner "$SRC4" "$@" | tee -a "$out"
}

step "1. prereg/mask_bf16.md: the bf16 reference of the 75 new requests per workload of prereg/kl100.md"
$PY scripts/kl_eval.py $QWEN $MORE --pick 25 --eval-skip 25 --out $MBKL --reload --budgets 64 --kinds set --own-only "${REF[@]}" \
    --reference-only

step "2. prereg/mask_bf16.md: oQ3e and oQ2.5e rebuilt from bf16 as in the first rental"
for spec in "oQ3e:3:oq3e" "oQ2.5e:2.5:oq25e"; do
    IFS=: read -r variant level tag <<< "$spec"
    out=$MODELS/qwen-$tag
    [ -e "$out/config.json" ] || "$OMLX_PY" scripts/oq_linux.py --source "$BF16" --out "$out" --oq-level "$level" \
        --imatrix-cache "$MODELS/qwen-imatrix.safetensors"
    [ -e "$out/chat_template.jinja" ] || [ ! -e "$SRC4/chat_template.jinja" ] || cp "$SRC4/chat_template.jinja" "$out/"
    sized "$out" "$variant" $MBKL/sizes.jsonl --closest-hot 128
done

step "3. prereg/mask_bf16.md: KL to bf16 of oQ3e, oQ2.5e and the paper's 64-hot masks, then the masks built from bf16"
$PY scripts/kl_eval.py $QWEN $MORE --pick 25 --eval-skip 25 --out $MBKL --reload --min-free-gb $MIN_FREE_GB --budgets 64 --kinds set \
    --own-only --no-uniform "${REF[@]}" --variant-model oQ3e $MODELS/qwen-oq3e --variant-model oQ2.5e $MODELS/qwen-oq25e
$PY scripts/kl_mask_bf16.py $QWEN $MORE --pick 25 --eval-skip 25 --bf16 "$BF16" --reference $MBKL --out $MB --budgets 64 20 \
    --uniform 3

step "4. prereg/qwen_bf16_rep.md: uniform 3 bits made once from bf16, at the memory of all-3bit"
FROM=$MODELS/qwen-experts3-from-bf16
[ -e $FROM/config.json ] || $PY scripts/convert_from_bf16.py --bf16 "$BF16" --source4 "$SRC4" --expert-bits 3 --out $FROM
[ -e "$FROM/chat_template.jinja" ] || [ ! -e "$SRC4/chat_template.jinja" ] || cp "$SRC4/chat_template.jinja" "$FROM/"
sized $FROM "3-bit from bf16" $RKL/sizes.jsonl --partner-expert-bpw 3.5 --tolerance 0.001

step "5. wait for the 239 new requests (recorded on the laptop and copied here while the steps above ran)"
until [ -s $REP/outputs.jsonl ] && [ "$(wc -l < $REP/outputs.jsonl)" -eq 239 ] && [ "$(ls $REP/traces | wc -l)" -eq 239 ]; do sleep 60; done

step "6. prereg/qwen_bf16_rep.md: the bf16 reference of the new requests (and of the 25 earlier evaluated per workload)"
$PY scripts/kl_eval.py $QWEN $REP --pick 25 --out $RKL --reload --budgets 64 32 --kinds set all-sets --own-only "${REF[@]}" --reference-only

step "7. prereg/qwen_bf16_rep.md: KL to bf16 of the variants of prereg/kl100.md and uniform 3 bits from bf16, then the tiers"
$PY scripts/kl_eval.py $QWEN $REP --pick 25 --out $RKL --reload --min-free-gb $MIN_FREE_GB --budgets 64 32 --kinds set all-sets \
    --own-only "${REF[@]}" --variant-model "3-bit from bf16" $FROM
mkdir -p $RTIERS
[ -e $RTIERS/reference ] || ln -s ../$(basename $RKL)/reference $RTIERS/reference
$PY scripts/tiers_kl.py $QWEN $REP --pick 25 --out $RTIERS --points 88:21 72:24 99:0 85:0 --keep $SE --own-only --reload \
    --min-free-gb $MIN_FREE_GB

step "8. pack the run folders to bring back"
tar czf rented2_results.tgz --dereference $RKL $RTIERS $MBKL $MB $PARITY $(ls $MODELS/*/oq_linux.json $MODELS/*/config.json 2>/dev/null)
ls -la rented2_results.tgz
