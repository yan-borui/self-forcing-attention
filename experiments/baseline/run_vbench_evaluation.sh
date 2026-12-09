#!/bin/bash
set -euo pipefail
SF_ROOT=/root/autodl-tmp/self-forcing-attention
cd "$SF_ROOT"
while test ! -f logs/vbench_dmd.exit; do sleep 30; done
test "$(cat logs/vbench_dmd.exit)" = 0
/root/miniconda3/envs/self_forcing/bin/python experiments/baseline/validate_vbench_set.py
for task in vbench-deps vbench-models detectron; do
    marker="/root/self-forcing-setup/${task}.exit"
    while test ! -f "$marker"; do sleep 30; done
    status=$(cat "$marker")
    if test "$status" != 0; then echo "Dependency failed: $task (exit $status)" >&2; exit 1; fi
done
source /root/self-forcing-setup/activate-vbench.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
out="$SF_ROOT/experiments/baseline/vbench_results"
mkdir -p "$out"
dimensions='subject_consistency background_consistency motion_smoothness dynamic_degree aesthetic_quality imaging_quality object_class multiple_objects human_action color spatial_relationship scene temporal_style appearance_style overall_consistency'
for dim in $dimensions; do
    python -u "$SF_ROOT/experiments/baseline/evaluate_dimension.py" --dimension "$dim" --videos "$SF_ROOT/videos/vbench_dmd" --output "$out" 2>&1 | tee "$SF_ROOT/logs/vbench_eval_${dim}.log"
done
python -u static_filter.py --videos_path "$SF_ROOT/videos/vbench_dmd" --result_path "$SF_ROOT/experiments/baseline/static_filter" 2>&1 | tee "$SF_ROOT/logs/vbench_static_filter.log"
python -u "$SF_ROOT/experiments/baseline/evaluate_dimension.py" --dimension temporal_flickering --videos "$SF_ROOT/experiments/baseline/static_filter/filtered_videos" --output "$out" 2>&1 | tee "$SF_ROOT/logs/vbench_eval_temporal_flickering.log"
python - "$out" <<'PY'
import json,sys,zipfile
from pathlib import Path
p=Path(sys.argv[1]);files=list(p.glob('*_eval_results.json'));assert len(files)==16,len(files)
with zipfile.ZipFile(p/'evaluation_results.zip','w') as z:
 for f in files:z.write(f,arcname=f.name)
PY
python scripts/cal_final_score.py --zip_file "$out/evaluation_results.zip" --model_name "$out/aggregate" 2>&1 | tee "$out/aggregate.log"
date -Is > "$SF_ROOT/logs/vbench_evaluation.end"
