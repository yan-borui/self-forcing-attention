#!/bin/bash
set -euo pipefail
SF_ROOT=/root/autodl-tmp/self-forcing-attention
while test ! -f "$SF_ROOT/logs/color_fixture.exit"; do sleep 10; done
test "$(cat "$SF_ROOT/logs/color_fixture.exit")" = 0
source /root/self-forcing-setup/activate-vbench.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
for dim in color spatial_relationship scene temporal_style appearance_style overall_consistency temporal_flickering; do
 python -u "$SF_ROOT/experiments/baseline/technical_dimension.py" "$dim" 2>&1 | tee "$SF_ROOT/logs/vbench_technical_${dim}.log"
done
python -u static_filter.py --videos_path "$SF_ROOT/videos/vbench_dmd" --result_path "$SF_ROOT/experiments/baseline/static_filter_technical" 2>&1 | tee "$SF_ROOT/logs/static_filter_technical.log"
