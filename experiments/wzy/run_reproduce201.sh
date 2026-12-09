#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/self-forcing-attention
trap 'echo $? > logs/wzy/reproduce201.exit; date -Is > logs/wzy/reproduce201.end' EXIT
source experiments/wzy/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
exec 9>experiments/wzy/gpu.lock
flock -n 9
date -Is > logs/wzy/reproduce201.start
python accel/run_batch.py --presets baseline,taehv_compile,stacked_balanced,stacked_fast,stacked_balanced_sage,stacked_fast_sage --data_path accel/prompts_scale201.txt --max_prompts 4 --num_output_frames 51 --seed 2026 --warmup_runs 1 --output_root outputs/wzy/reproduce201 --skip_existing 2>&1 | tee logs/wzy_reproduce201.log
