#!/bin/bash
# Step 5 of scripts/v09_rented.sh (prereg/oq_qwen.md A1, A2: MATH 200-599, oQ against our MATH mask at the same memory),
# started beside its step 4 on 1.12.2026: the GPU of the rented machine (141 GB) had room for both, and one after the
# other would have taken an hour longer. The commands are those of step 5. Two writers must not share the MATH folder:
# if v09_rented.sh reaches its own step 5 while this still runs, it is stopped there with its children, and this script
# packs the results (its step 6) at the end. If this finishes first, step 5 of v09_rented.sh finds every variant done.
#   OMLX_PY is not needed here.   setsid nohup bash scripts/v09_math_parallel.sh > /workspace/math.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODELS=${MODELS:-models}
MIN_FREE_GB=${MIN_FREE_GB:-10}
QWEN=runs/2026-11-26_qwen
MATH_RUN=runs/2026-11-27_qwen_math
KL=runs/2026-12-01_qwen_bf16_kl100
TIERS=runs/2026-12-01_qwen_bf16_tiers_kl100
PLAIN=runs/2026-12-01_qwen_bf16_agent_plain_kl
MASKS=runs/2026-12-01_qwen_oq_math_masks
MATH=runs/2026-12-01_qwen_oq_math
LOG=${V09_LOG:-/workspace/v09.log}
hot() { $PY -c "import json, sys; print(next(json.loads(l)['hot'] for l in open('$KL/sizes.jsonl') if json.loads(l).get('variant') == sys.argv[1]))" "$1"; }
H3=$(hot oQ3e); H25=$(hot oQ2.5e)
echo "=== $(date '+%d.%m %H:%M:%S') MATH 200-599 beside step 4: oQ3e against $H3 hot, oQ2.5e against $H25 hot"

guard() {  # stop v09_rented.sh at its step 5 while this script's MATH still runs
    while ! grep -q "^=== .* 5\. MATH" "$LOG"; do sleep 5; done
    if [ -e /tmp/v09_math_parallel.running ]; then
        for pid in $(pgrep -f "^bash scripts/v09_rented.sh"); do pkill -P "$pid" || true; kill "$pid" || true; done
        echo "=== $(date '+%d.%m %H:%M:%S') v09_rented.sh stopped at its step 5: this script runs it"
    fi
}
touch /tmp/v09_math_parallel.running
guard &
GUARD=$!
trap 'kill $GUARD 2>/dev/null || true' EXIT

$PY scripts/kl_eval.py $QWEN $MATH_RUN --sets gsm8k math --eval-sets math --out $MASKS --reload --min-free-gb $MIN_FREE_GB \
    --budgets $H3 $H25 --kinds set --mask-sets math --own-only --no-uniform
$PY scripts/gsm8k_eval.py --task math --masks $MASKS/meta.json --out $MATH --max-tokens 2048 --start 200 --end 600 --reload \
    --min-free-gb $MIN_FREE_GB --batch 16 --variants "4/2 hot=$H3 mask=set:math" "4/2 hot=$H25 mask=set:math" \
    --variant-model oQ3e $MODELS/qwen-oq3e --variant-model oQ2.5e $MODELS/qwen-oq25e
rm -f /tmp/v09_math_parallel.running
echo "=== $(date '+%d.%m %H:%M:%S') MATH done"

# Step 6 of v09_rented.sh, once it no longer runs (it may still be in step 4)
while pgrep -f "^bash scripts/v09_rented.sh" > /dev/null; do sleep 30; done
if ! grep -q "^=== .* 5\. MATH" "$LOG"; then
    echo "v09_rented.sh ended before its step 5: not packing (see $LOG)"; exit 1
fi
tar czf rented_results.tgz --dereference $KL $TIERS $MASKS $MATH runs/2026-12-01_qwen_rented_parity runs/2026-12-01_qwen_backend_noise \
    $( [ -d $PLAIN ] && echo $PLAIN ) $(ls $MODELS/*/oq_linux.json 2>/dev/null) $(ls runs/2026-12-01_qwen_bf16_tiny_check_rented.txt 2>/dev/null)
ls -la rented_results.tgz
echo "=== $(date '+%d.%m %H:%M:%S') packed"
