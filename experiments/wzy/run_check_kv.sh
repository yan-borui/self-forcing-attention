#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/self-forcing-attention
trap 'echo $? > experiments/wzy/check_kv.exit' EXIT
source experiments/wzy/env.sh
while test ! -f experiments/wzy/dependencies.exit; do sleep 2; done
test "$(cat experiments/wzy/dependencies.exit)" = 0
date -Is
python experiments/wzy/check_kv.py
date -Is
