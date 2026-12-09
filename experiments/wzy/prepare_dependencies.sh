#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/self-forcing-attention
trap 'echo $? > experiments/wzy/dependencies.exit' EXIT
source /etc/network_turbo >/dev/null 2>&1
mkdir -p third_party/taehv experiments/wzy/cache/pip experiments/wzy/tmp
export TMPDIR="$PWD/experiments/wzy/tmp"
TAE_REV=9055eee0391548d1787938d040a161cbe396bf98
for file in taehv.py taew2_1.pth; do
    curl -fL --retry 3 --connect-timeout 30 --max-time 600 "https://raw.githubusercontent.com/madebyollin/taehv/$TAE_REV/$file" -o "third_party/taehv/$file.part"
    mv "third_party/taehv/$file.part" "third_party/taehv/$file"
done
printf '%s\n' "$TAE_REV" > third_party/taehv/REVISION
sha256sum third_party/taehv/taehv.py third_party/taehv/taew2_1.pth > experiments/wzy/taehv-sha256.txt
/root/miniconda3/envs/self_forcing/bin/python -m pip install --no-deps --cache-dir experiments/wzy/cache/pip --index-url https://pypi.tuna.tsinghua.edu.cn/simple sageattention==1.0.6
/root/miniconda3/envs/self_forcing/bin/python -m pip check
date -Is
