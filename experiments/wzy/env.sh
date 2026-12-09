#!/bin/bash
source /root/self-forcing-setup/activate.sh
export PYTHONPATH="$PWD/third_party/taehv:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TAEW_WEIGHTS="$PWD/third_party/taehv/taew2_1.pth"
export TMPDIR="$PWD/experiments/wzy/tmp"
export TORCHINDUCTOR_CACHE_DIR="$PWD/experiments/wzy/cache/inductor"
export TRITON_CACHE_DIR="$PWD/experiments/wzy/cache/triton"
export CUDA_CACHE_PATH="$PWD/experiments/wzy/cache/cuda"
export TORCHINDUCTOR_COMPILE_THREADS=4
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
