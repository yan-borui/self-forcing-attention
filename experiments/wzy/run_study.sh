#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/self-forcing-attention
source experiments/wzy/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
python -u experiments/wzy/study_pipeline.py 2>&1 | tee logs/wzy/study_driver.log
