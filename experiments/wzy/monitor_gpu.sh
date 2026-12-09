#!/bin/bash
cd /root/autodl-tmp/self-forcing-attention
while test ! -f logs/wzy/study_evaluation.exit; do
 printf '%s,' "$(date -Is)"
 nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits
 sleep 10
done
