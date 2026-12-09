#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/self-forcing-attention
trap 'echo $? > logs/wzy/eval_dependencies.exit' EXIT
source /etc/network_turbo >/dev/null 2>&1
export PIP_CONFIG_FILE=/dev/null
unset PIP_EXTRA_INDEX_URL
export TMPDIR="$PWD/experiments/wzy/tmp"
/root/autodl-tmp/conda-envs/vbench/bin/python -m pip install --only-binary=:all: --no-deps --cache-dir experiments/wzy/cache/pip --index-url https://pypi.tuna.tsinghua.edu.cn/simple av==13.1.0 lpips==0.1.4 open_clip_torch==2.32.0
/root/autodl-tmp/conda-envs/vbench/bin/python -m pip check
