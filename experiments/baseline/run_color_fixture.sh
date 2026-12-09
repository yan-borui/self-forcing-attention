#!/bin/bash
set -euo pipefail
source /root/self-forcing-setup/activate.sh
python -u inference.py --config_path configs/self_forcing_dmd.yaml --checkpoint_path checkpoints/self_forcing_dmd.pt --data_path experiments/baseline/color_prompt.txt --extended_prompt_path experiments/baseline/color_extended.txt --output_folder videos/vbench_color_check --num_output_frames 21 --num_samples 1 --seed 0 --save_with_index --use_ema
