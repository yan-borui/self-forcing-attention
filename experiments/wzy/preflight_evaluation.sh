#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/self-forcing-attention
for marker in eval_dependencies eval_models; do
 while test ! -f "logs/wzy/$marker.exit"; do sleep 10; done
 test "$(cat "logs/wzy/$marker.exit")" = 0
done
source /root/self-forcing-setup/activate-vbench.sh
cd /root/autodl-tmp/self-forcing-attention
export PYTHONPATH="$PWD:$PWD/third_party/taehv"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
python accel/eval_accel.py --results_root outputs/wzy/pilot405 --presets baseline,sink3_hybrid --output_dir outputs/wzy/pilot405/eval
python experiments/wzy/verify_eval.py outputs/wzy/pilot405 --presets baseline,sink3_hybrid --count 1 --data_path experiments/wzy/heldout8.txt
python experiments/wzy/window_metrics.py --root outputs/wzy/pilot405 --presets baseline,sink3_hybrid
