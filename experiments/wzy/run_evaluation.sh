#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/self-forcing-attention
stage_exit_marker="$PWD/logs/wzy/study_evaluation.exit"
stage_end_marker="$PWD/logs/wzy/study_evaluation.end"
for marker in "$stage_exit_marker" "$stage_end_marker"; do
 if test -f "$marker"; then mv "$marker" "$marker.previous-$(date +%s%N)"; fi
done
source experiments/wzy/trap_exit.sh
for marker in study_generation eval_dependencies eval_models; do
    while test ! -f "logs/wzy/$marker.exit"; do sleep 15; done
    test "$(cat "logs/wzy/$marker.exit")" = 0
done
exec 9>experiments/wzy/gpu.lock
flock 9
source /root/self-forcing-setup/activate-vbench.sh
cd /root/autodl-tmp/self-forcing-attention
export PYTHONPATH="$PWD:$PWD/third_party/taehv"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
date -Is > logs/wzy/study_evaluation.start
PRESETS=baseline,taehv_compile,sink0_uniform,sink0_hybrid,sink3_uniform,sink3_hybrid
for RGB in 201 405; do
 for SEED in 2026 3026; do
  ROOT="outputs/wzy/heldout_${RGB}/seed_${SEED}"
  python accel/eval_accel.py --results_root "$ROOT" --presets "$PRESETS" --output_dir "$ROOT/eval" 2>&1 | tee "logs/wzy/eval_${RGB}_${SEED}.log"
  python experiments/wzy/verify_eval.py "$ROOT" --presets "$PRESETS" --count 8 --data_path experiments/wzy/heldout8.txt
  python experiments/wzy/window_metrics.py --root "$ROOT" --presets "$PRESETS" 2>&1 | tee "logs/wzy/windows_${RGB}_${SEED}.log"
 done
done
python experiments/wzy/paired_analysis.py
python experiments/wzy/build_report.py
echo 0 > logs/wzy/core_evaluation.exit
source experiments/wzy/optional_stage.sh
for SEED in 2026 3026; do
 if test -f "logs/wzy/sage405_${SEED}.exit" && test "$(cat "logs/wzy/sage405_${SEED}.exit")" = 0; then
  run_optional_stage "logs/wzy/eval_sage_${SEED}.exit" bash experiments/wzy/evaluate_sage_one.sh "$SEED"
 fi
done
python experiments/wzy/build_report.py
