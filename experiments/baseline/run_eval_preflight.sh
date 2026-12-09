#!/bin/bash
set -euo pipefail
SF_ROOT=/root/autodl-tmp/self-forcing-attention
cd "$SF_ROOT"
while test ! -f logs/vbench_pilot.exit; do sleep 10; done
test "$(cat logs/vbench_pilot.exit)" = 0
while test "$(cat /root/self-forcing-setup/vbench-deps.exit 2>/dev/null || true)" != 0; do sleep 15; done
source /root/self-forcing-setup/activate-vbench.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
for dim in subject_consistency background_consistency motion_smoothness dynamic_degree aesthetic_quality imaging_quality; do
 python -u "$SF_ROOT/experiments/baseline/evaluate_dimension.py" --dimension "$dim" --videos "$SF_ROOT/videos/baseline_smoke" --output "$SF_ROOT/experiments/baseline/vbench_preflight" --custom 2>&1 | tee "$SF_ROOT/logs/vbench_preflight_${dim}.log"
done
while test "$(cat /root/self-forcing-setup/detectron.exit 2>/dev/null || true)" != 0; do sleep 15; done
for dim in object_class multiple_objects human_action color spatial_relationship scene temporal_style appearance_style overall_consistency temporal_flickering; do
 python -u "$SF_ROOT/experiments/baseline/technical_dimension.py" "$dim" 2>&1 | tee "$SF_ROOT/logs/vbench_technical_${dim}.log"
done
