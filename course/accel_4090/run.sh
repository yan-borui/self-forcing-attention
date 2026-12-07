#!/usr/bin/env bash
# Call one stage at a time after checking the previous exit status and outputs.
set -euo pipefail
cd "$(dirname "$0")/.."
batch=$PWD
presets=baseline,taehv_compile,stacked_balanced,stacked_fast,stacked_balanced_sage,stacked_fast_sage
stage=$1
job() { bash "$batch/ops/job.sh" "${2:-$stage}" "$1" "$limit" "${cmd[@]}"; }
limit=0
case $stage in
    manifest|vae_sage2|accel)
        cmd=(python "$batch/ops/inputs.py" "$stage")
        job cpu "${2:-$stage}" ;;
    pair|a_vae|a_scale)
        case $stage in
            pair) key=pair; dest="attempts/${2:-pair}"; limit=300 ;;
            a_vae) key=vae_sage2; dest=eval_vae_sage2 ;;
            a_scale) key=scale201; dest=eval_scale201 ;;
        esac
        cmd=(python accel/eval_ybr_videos.py --manifest "$batch/inputs/$key.json" --skip_vlm
             --output_dir "$batch/$dest")
        job gpu "${2:-$stage}" ;;
    kv)
        limit=300
        cmd=(python "$batch/ops/check_kv.py")
        job gpu "${2:-$stage}" ;;
    pilot|full)
        count=16; warm=1; dest=runs
        if [[ $stage == pilot ]]; then
            count=2; warm=0; dest="attempts/${2:-pilot}"; presets=stacked_balanced_sage; limit=300
        fi
        cmd=(env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python accel/run_batch.py
             --presets "$presets" --max_prompts "$count" --seed 2026 --num_output_frames 51
             --warmup_runs "$warm" --output_root "$batch/$dest" --skip_existing)
        job gpu "${2:-$stage}" ;;
    eval_b)
        cmd=(python accel/eval_accel.py --results_root "$batch/runs"
             --output_dir "$batch/eval_accel" --presets "$presets")
        job gpu "${2:-$stage}" ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
