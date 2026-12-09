#!/bin/bash
set -euo pipefail
SF_ROOT=/root/autodl-tmp/self-forcing-attention
cd "$SF_ROOT"
mkdir -p logs
trap 'rc=$?; date -Is > "$SF_ROOT/logs/vbench_today.end"; echo "$rc" > "$SF_ROOT/logs/vbench_today.exit"' EXIT
date -Is > logs/vbench_today.start
source /root/self-forcing-setup/activate.sh
export CUDA_VISIBLE_DEVICES=0
python -u experiments/baseline/vbench_today_generate.py 2>&1 | tee -a logs/vbench_today_generation.log
python experiments/baseline/validate_today_set.py
date -Is > logs/vbench_today_generation.end
echo 0 > logs/vbench_today_generation.exit
source /root/self-forcing-setup/activate-vbench.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
out="$SF_ROOT/experiments/baseline/vbench_today/results"
mkdir -p "$out"
date -Is > "$SF_ROOT/logs/vbench_today_evaluation.start"
dimensions='subject_consistency background_consistency motion_smoothness dynamic_degree aesthetic_quality imaging_quality object_class multiple_objects human_action color spatial_relationship scene temporal_style appearance_style overall_consistency'
failures=0
for dim in $dimensions; do
    date -Is > "$SF_ROOT/logs/vbench_today_${dim}.start"
    if python -u "$SF_ROOT/experiments/baseline/evaluate_today_dimension.py" --dimension "$dim" --videos "$SF_ROOT/videos/vbench_today" --output "$out" 2>&1 | tee "$SF_ROOT/logs/vbench_today_${dim}.log"; then
        echo 0 > "$SF_ROOT/logs/vbench_today_${dim}.exit"
    else
        echo 1 > "$SF_ROOT/logs/vbench_today_${dim}.exit"
        failures=$((failures+1))
    fi
    date -Is > "$SF_ROOT/logs/vbench_today_${dim}.end"
done
if python -u static_filter.py --videos_path "$SF_ROOT/videos/vbench_today" --result_path "$SF_ROOT/experiments/baseline/vbench_today/static_filter" 2>&1 | tee "$SF_ROOT/logs/vbench_today_static_filter.log"; then
    if python -u "$SF_ROOT/experiments/baseline/evaluate_today_dimension.py" --dimension temporal_flickering --videos "$SF_ROOT/experiments/baseline/vbench_today/static_filter/filtered_videos" --output "$out" 2>&1 | tee "$SF_ROOT/logs/vbench_today_temporal_flickering.log"; then
        echo 0 > "$SF_ROOT/logs/vbench_today_temporal_flickering.exit"
    else
        echo 1 > "$SF_ROOT/logs/vbench_today_temporal_flickering.exit"
        failures=$((failures+1))
    fi
else
    echo 1 > "$SF_ROOT/logs/vbench_today_static_filter.exit"
    failures=$((failures+1))
fi
python - "$out" "$failures" <<'PY'
import json,sys,zipfile
from pathlib import Path
p=Path(sys.argv[1])
files=list(p.glob('*_eval_results.json'))
summary={'label':'EXPLORATORY 40-PROMPT SUBSET; NOT FULL VBENCH OR PAPER TABLE 1','failed_stages':int(sys.argv[2]),'dimensions':{}}
for f in files:
    for name, value in json.loads(f.read_text()).items():
        summary['dimensions'][name]={'score':value[0],'scored_videos':len(value[1]),'verified':(p/f'{name}.provenance.json').exists()}
(p/'subset_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
assert int(sys.argv[2])==0 and len(files)==16, 'Some subset dimensions failed; inspect logs, no complete score claimed.'
with zipfile.ZipFile(p/'subset_evaluation_results.zip','w') as z:
    for f in files:z.write(f,arcname=f.name)
PY
python scripts/cal_final_score.py --zip_file "$out/subset_evaluation_results.zip" --model_name "$out/SUBSET_ONLY_40_PROMPTS" 2>&1 | tee "$out/SUBSET_ONLY_aggregate.log"
date -Is > "$SF_ROOT/logs/vbench_today_evaluation.end"
echo 0 > "$SF_ROOT/logs/vbench_today_evaluation.exit"
