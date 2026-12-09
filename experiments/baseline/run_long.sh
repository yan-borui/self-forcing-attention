#!/bin/bash
set -euo pipefail
source /root/self-forcing-setup/activate.sh
while test ! -f logs/baseline_16.exit; do sleep 10; done
test "$(cat logs/baseline_16.exit)" = 0
export CUDA_VISIBLE_DEVICES=0
date -Is > logs/baseline_201.start
set +e
python -u inference.py --config_path experiments/baseline/self_forcing_dmd_rolling.yaml --checkpoint_path checkpoints/self_forcing_dmd.pt --data_path experiments/baseline/prompts16.txt --output_folder videos/baseline_201 --num_output_frames 51 --num_samples 1 --seed 2026 --save_with_index --use_ema 2>&1 | tee logs/baseline_201.log
status=${PIPESTATUS[0]}
echo "$status" > logs/baseline_201.exit
date -Is > logs/baseline_201.end
exit "$status"
