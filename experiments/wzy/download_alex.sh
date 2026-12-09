#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/self-forcing-attention
trap 'echo $? > logs/wzy/alex_model.exit' EXIT
source /etc/network_turbo >/dev/null 2>&1
dest=/root/autodl-tmp/evaluation/cache/torch/hub/checkpoints
mkdir -p "$dest"
aria2c --continue=true --file-allocation=none --auto-file-renaming=false -x 8 -s 8 --max-tries=3 --connect-timeout=20 --timeout=30 --dir="$dest" --out=alexnet-owt-7be5be79.pth.download https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
/root/miniconda3/envs/self_forcing/bin/python - <<'PY'
import hashlib
from pathlib import Path
p=Path('/root/autodl-tmp/evaluation/cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth.download');digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest.startswith('7be5be79');p.replace(p.with_suffix(''));print('ALEXNET_SHA256',digest)
PY
