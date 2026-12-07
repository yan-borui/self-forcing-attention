#!/usr/bin/env bash
set -euo pipefail
export TZ=Asia/Shanghai
batch=$(cd "$(dirname "$0")/.." && pwd -P)
root=/home/shinku/projects/video-inference-course
assets=/data/video-inference-assets
deps=$assets/accel-4090-20261207
export PATH="$root/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$batch/tmp" XDG_CACHE_HOME="$batch/cache" TORCH_HOME="$batch/cache/torch"
export HF_HOME="$deps/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$batch/cache/inductor" TRITON_CACHE_DIR="$batch/cache/triton"
export CUDA_CACHE_PATH="$batch/cache/cuda" MPLCONFIGDIR="$batch/cache/matplotlib"
export TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$batch/src:$batch/ops:$deps/packages:$root/.course/eval/length/packages:$root/.course/eval/packages:$assets/taehv"
export TAEW_WEIGHTS="$assets/taehv/taew2_1.pth"
cd "$batch/src"
health() {
    date -Is
    df -h / /data
    nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv
}
