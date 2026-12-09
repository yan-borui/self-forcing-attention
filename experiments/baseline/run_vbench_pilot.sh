#!/bin/bash
set -euo pipefail
source /root/self-forcing-setup/activate.sh
while test ! -f logs/baseline_201.exit; do sleep 10; done
test "$(cat logs/baseline_201.exit)" = 0
python -u experiments/baseline/vbench_generate.py --limit 1 2>&1 | tee logs/vbench_pilot.log
