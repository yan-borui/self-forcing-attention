#!/bin/bash
set -euo pipefail
source /root/self-forcing-setup/activate.sh
if test -f logs/vbench_dmd.exit; then mv logs/vbench_dmd.exit "logs/vbench_dmd.previous-$(date +%s).exit"; fi
trap 'status=$?; echo "$status" > logs/vbench_dmd.exit' EXIT
while test ! -f logs/baseline_201.exit; do sleep 10; done
test "$(cat logs/baseline_201.exit)" = 0
while test ! -f logs/vbench_preflight.exit; do sleep 15; done
test "$(cat logs/vbench_preflight.exit)" = 0
export CUDA_VISIBLE_DEVICES=0
date -Is > logs/vbench_dmd.start
set +e
python -u experiments/baseline/vbench_generate.py 2>&1 | tee -a logs/vbench_dmd.log
status=${PIPESTATUS[0]}
echo "$status" > logs/vbench_dmd.exit
date -Is > logs/vbench_dmd.end
exit "$status"
