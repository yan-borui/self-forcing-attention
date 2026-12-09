#!/bin/bash
set -euo pipefail
source /root/self-forcing-setup/activate-vbench.sh
cd /root/autodl-tmp/self-forcing-attention
trap 'echo $? > logs/wzy/eval_models.exit' EXIT
source /etc/network_turbo >/dev/null 2>&1
python -u experiments/wzy/download_eval_models.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -u experiments/wzy/prepare_eval_models.py
