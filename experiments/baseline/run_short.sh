#!/bin/bash
set -euo pipefail
source /root/self-forcing-setup/activate.sh
export CUDA_VISIBLE_DEVICES=0
run_stage() {
    local name="$1"; shift
    date -Is > "logs/${name}.start"
    printf '%q ' "$@" > "logs/${name}.command"; printf '\n' >> "logs/${name}.command"
    set +e
    "$@" 2>&1 | tee "logs/${name}.log"
    status=${PIPESTATUS[0]}
    set -e
    echo "$status" > "logs/${name}.exit"
    date -Is > "logs/${name}.end"
    return "$status"
}
run_stage baseline_smoke python -u inference.py --config_path configs/self_forcing_dmd.yaml --checkpoint_path checkpoints/self_forcing_dmd.pt --data_path experiments/baseline/smoke_prompt.txt --output_folder videos/baseline_smoke --num_output_frames 21 --num_samples 1 --seed 0 --save_with_index --use_ema
run_stage baseline_16 python -u inference.py --config_path configs/self_forcing_dmd.yaml --checkpoint_path checkpoints/self_forcing_dmd.pt --data_path experiments/baseline/prompts16.txt --output_folder videos/baseline_16 --num_output_frames 21 --num_samples 1 --seed 2026 --save_with_index --use_ema
