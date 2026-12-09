#!/bin/bash
set -euo pipefail
source /root/self-forcing-setup/activate-vbench.sh
cd /root/autodl-tmp/self-forcing-attention
trap 'echo $? > logs/wzy/eval_models.exit' EXIT
source /etc/network_turbo >/dev/null 2>&1
export HF_HUB_DISABLE_XET=1 HF_HUB_ETAG_TIMEOUT=120 HF_HUB_DOWNLOAD_TIMEOUT=120
export XDG_CACHE_HOME=/root/autodl-tmp/evaluation/cache
export OMP_NUM_THREADS=4
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
python -u experiments/wzy/prepare_eval_models.py
