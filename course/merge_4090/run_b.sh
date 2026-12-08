#!/usr/bin/env bash
# Each call is a foreground command under job.sh and both queue locks.
set -euo pipefail
source "$(dirname "$0")/env.sh"
stage=$1
presets=stacked_balanced_sage2,stacked_fast_sage2,stacked_balanced_naive
if [[ $stage == sage2 || $stage == pilot || $stage == full ]]; then
    export PYTHONPATH="$assets/sage2-20261207/SageAttention-2.2.0:$PYTHONPATH"
fi
case $stage in
    sage|sage2)
        exec python "$batch/ops/check_backends.py" "$stage" ;;
    pilot|full)
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        cmd=accel/run_batch.py
        count=16
        warm=1
        dest=$batch/runs
        if [[ $stage == pilot ]]; then
            cmd=$batch/ops/pilot.py
            count=2
            warm=0
            presets=stacked_balanced_sage2
            dest=$batch/attempts/pilot
        fi
        for name in ${presets//,/ }; do
            [[ ! -L "$dest/$name" ]]
            if [[ -d "$dest/$name" && ! -e "$dest/$name/aggregate.json" ]]; then
                echo "Keep interrupted run at $dest/$name" >&2
                exit 1
            fi
        done
        exec python "$cmd" --presets "$presets" --max_prompts "$count" --seed 2026 \
            --num_output_frames 51 --warmup_runs "$warm" --output_root "$dest" --skip_existing ;;
    eval)
        exec python accel/eval_accel.py --results_root "$batch/runs" \
            --output_dir "$batch/eval_new" --presets "$presets" ;;
    *) exit 2 ;;
esac
