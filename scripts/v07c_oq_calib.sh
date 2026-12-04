#!/bin/bash
# prereg/oq_calib.md: oQ calibrated on each workload's picking requests, oQ at the memory of uniform 3 bits, and our mask
# of all workloads, all scored on OLMoE against the bf16 model.
#   OMLX_PY=<python with oMLX> BF16=<folder of the bf16 checkpoint> bash scripts/v07c_oq_calib.sh
# Every oQ checkpoint is sized (scripts/checkpoint_size.py) and scored right after it is made, so they need not exist
# together. With DELETE_AFTER_KL=1 each new checkpoint is removed once scored (scripts/oq_calibrate.py remakes it);
# without it the run stops before a checkpoint that would leave less than MIN_FREE_GB free. A restart skips scored
# variants.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX}
BF16=${BF16:?set BF16 to the folder of allenai/OLMoE-1B-7B-0125-Instruct}
MODELS=${MODELS:-models}
MIN_FREE_GB=${MIN_FREE_GB:-3}
DELETE_AFTER_KL=${DELETE_AFTER_KL:-0}
RUN=runs/2026-11-25_olmoe
EARLIER=runs/2026-12-01_olmoe_bf16_kl
KL=runs/2026-12-01_olmoe_oq_calib_kl
SETS=(chat humaneval mbpp gsm8k agent)
COMMON=(--reload --budgets 16 32 40 --kinds set all-sets --own-only
        --reference-model allenai/OLMoE-1B-7B-0125-Instruct --reference-revision b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e
        --min-free-gb "$MIN_FREE_GB")
SRC4=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('mlx-community/OLMoE-1B-7B-0125-Instruct-4bit', revision='e23844197887b031e7ddddbb0b8959c5a6853a7b', local_files_only=True))" | tail -1)
mkdir -p "$MODELS" "$KL/calibration"
[ -d "$KL/reference" ] || cp -R "$EARLIER/reference" "$KL/reference"  # the bf16 reference of stage 77, not recomputed
touch "$KL/sizes.jsonl"

# 1. The 4-bit source, uniform 3 and 2 bits, our own masks and the mask of all workloads at 16, 32 and 40 hot, and oQ
#    with the built-in calibration (the checkpoints of stage 70).
$PY scripts/kl_eval.py $RUN --out $KL "${COMMON[@]}" \
    --variant-model oQ3e "$MODELS/olmoe-oq3e-t3.569" --variant-model oQ2.5e "$MODELS/olmoe-oq25e-t3.103"

scored() { [ -e "$KL/results.jsonl" ] && grep -qF "\"variant\": \"$1\"" "$KL/results.jsonl"; }
free_gb() { df -k / | tail -1 | awk '{print int($4 / 1048576)}'; }

# 2. One oQ checkpoint: make (unless there), size, score. Arguments: variant, level, target, partner's expert bits
#    per weight, folder tag, workload (empty: the built-in calibration). A miss of the memory beyond 1% is made once
#    more with the target moved by the miss (prereg/oq_calib.md); a second miss leaves the variant unscored.
one() {
    local variant=$1 level=$2 target=$3 bpw=$4 tag=$5 set=${6:-}
    scored "$variant" && return 0
    for attempt in 1 2; do
        local out="$MODELS/olmoe-$tag-t$target"
        if [ ! -e "$out/config.json" ]; then
            if [ "$(free_gb)" -lt $((MIN_FREE_GB + 8)) ]; then  # the checkpoint and a possible 4-bit calibration proxy of oQ
                echo "stop: $(free_gb) GB free, not enough for $out without removing scored checkpoints (DELETE_AFTER_KL=1)"
                exit 1
            fi
            if [ "$set" = "@no-metal" ]; then  # built-in calibration, made as without Metal (scripts/oq_linux.py)
                "$OMLX_PY" scripts/oq_linux.py --source "$BF16" --out "$out" --oq-level "$level" --target-bpw "$target" \
                    --imatrix-cache "$MODELS/olmoe-imatrix.safetensors" --as-if-no-metal
            elif [ -n "$set" ]; then
                "$OMLX_PY" scripts/oq_calibrate.py --source "$BF16" --run $RUN --pick-meta "$EARLIER/meta.json" --set "$set" \
                    --variant "$variant" --oq-level "$level" --target-bpw "$target" \
                    --imatrix-cache "$MODELS/olmoe-imatrix-cal-$set.safetensors" --out "$out"
            else
                "$OMLX_PY" -c "from omlx.oq import quantize_oq_streaming as q; q('$BF16', '$out', oq_level=$level, target_bpw=$target, enhanced=True, imatrix_cache_path='$MODELS/olmoe-imatrix.safetensors')"
            fi
        fi
        [ -e "$out/chat_template.jinja" ] || [ ! -e "$SRC4/chat_template.jinja" ] || cp "$SRC4/chat_template.jinja" "$out/"
        local line
        line=$($PY scripts/checkpoint_size.py "$out" --name "$tag-t$target" --variant "$variant" --partner "$SRC4" \
               --partner-expert-bpw "$bpw" || true)
        echo "$line" | tee -a "$KL/sizes.jsonl"
        if echo "$line" | grep -qF '"matches": true'; then
            $PY scripts/kl_eval.py $RUN --out $KL "${COMMON[@]}" --variant-model "$variant" "$out"
            [ -z "$set" ] || [ "$set" = "@no-metal" ] || cp "$out/calibration_calls.json" "$KL/calibration/$tag-t$target.json"
            if [ "$DELETE_AFTER_KL" = 1 ] || [ -e runs/weekend/oq_calib.delete_ok ]; then rm -rf "$out"; fi
            return 0
        fi
        target=$(echo "$line" | $PY -c "import json, sys; print(round($target / json.load(sys.stdin)['ratio'], 3))")
    done
    echo "$variant: missed its partner's memory twice, not tested (prereg/oq_calib.md)"
}

one "oQ2.5e-u3" 2.5 3.569 3.5 oq25e-u3
# Reported, not tested (prereg/oq_calib.md, amended before any data): oQ3e as v0.9 makes it on Linux, oMLX's generic
# refit and no refinement, from stage 70's imatrix, beside stage 70's oQ3e (Metal refit; refinement skipped there too).
one "oQ3e no-Metal" 3 3.569 3.75 oq3e-nometal @no-metal
for s in "${SETS[@]}"; do
    one "oQ3e cal:$s" 3 3.569 3.75 "oq3e-cal-$s" "$s"
    one "oQ2.5e cal:$s" 2.5 3.103 3.0 "oq25e-cal-$s" "$s"
done
echo "done: $KL"
