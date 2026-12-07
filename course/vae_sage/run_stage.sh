#!/usr/bin/env bash
# Run from a fresh /data batch containing course/{run_stage.sh,*.py}.
set -euo pipefail
export TZ=Asia/Shanghai
study=$(cd "$(dirname "$0")/.." && pwd -P)
root=${PROJECT_ROOT:-/home/shinku/projects/video-inference-course}
assets=${ASSETS:-/data/video-inference-assets}
queue=${QUEUE:-/data/course-queue-20261207-0045}
early=$root/runs/early-repeat-20261205
snapshot=$root/runs/profile-bottleneck-20261126/provenance/source
src=$study/provenance/source
export PROJECT_ROOT="$root" ASSETS="$assets"
export PATH="$root/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$study/tmp" XDG_CACHE_HOME="$study/cache" TORCH_HOME="$study/cache/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$study/cache/hf"
export TRITON_CACHE_DIR="$study/cache/triton" TORCHINDUCTOR_CACHE_DIR="$study/cache/inductor"
export CUDA_CACHE_PATH="$study/cache/cuda" MPLCONFIGDIR="$study/cache/matplotlib"
export TAEW_WEIGHTS="$assets/taehv/taew2_1.pth"
unset PYTHONPATH
cd "$study"
case "$1" in
prepare)
    df -h / /data
    test ! -e "$src"
    cmp "$early/provenance/base/inference.py" "$snapshot/inference_payload.py"
    for file in pipeline/causal_inference.py wan/modules/causal_model.py; do
        cmp "$early/provenance/base/$file" "$snapshot/$file"
    done
    mkdir -p "$src" "$study"/{logs,tmp,summary,inputs,cache/torch/hub/checkpoints}
    cp -RL "$snapshot"/{inference_payload.py,model,pipeline,utils,wan,configs,demo_utils} "$src/"
    ln -s "$root/checkpoints" "$src/checkpoints"
    ln -s "$root/wan_models" "$src/wan_models"
    cp "$root"/runs/scale-201-20261126/provenance/{score_length.py,summarize_pilot.py} provenance/
    cp "$early"/{prompts.txt,long.yaml,provenance/prompt_indices.txt,provenance/implementation.patch} inputs/
    cp "$root/runs/profile-bottleneck-20261126/short.yaml" inputs/
    head -n 1 inputs/prompts.txt > inputs/one.txt
    head -n 2 inputs/prompts.txt > inputs/two.txt
    head -n 3 inputs/prompts.txt > inputs/three.txt
    sed -n '6p' "$root/runs/length-201-20261124/seed-2026/prompts.txt" > inputs/table-tennis.txt
    cp "$root/.course/cache/torch/hub/checkpoints/"alexnet-*.pth "$TORCH_HOME/hub/checkpoints/"
    cp -R "$root/.course/cache/triton" "$study/cache/"
    test -s "$TAEW_WEIGHTS"
    test -s "$assets/taehv/taehv.py"
    test -x "$HOME/.local/bin/with-gpu"
    test -s "$root/checkpoints/self_forcing_dmd.pt"
    test "$(wc -l < inputs/prompt_indices.txt)" -eq 16
    git -C "$root" rev-parse HEAD > provenance/base.txt
    cp "$root/runs/length-201-20261124/provenance/models.txt" provenance/
    ;;
wait)
    exec 7>"$study/driver.lock"
    flock -n 7
    test ! -e "$queue/3.done"
    test ! -e "$study/acquired.txt"
    final=$(date -d '2026-12-07 14:45:00' +%s)
    for phase in 1 2; do
        until_time=05:15
        if [[ $phase == 2 ]]; then until_time=10:45; fi
        cutoff=$(date -d "2026-12-07 $until_time" +%s)
        echo "$(date -Is) waiting on stage $phase until $until_time or its done marker"
        while [[ ! -e "$queue/$phase.done" && $(date +%s) -lt $cutoff ]]; do sleep 30; done
        if [[ -e "$queue/$phase.done" ]]; then
            echo "$(date -Is) observed $phase.done"
        else
            echo "$(date -Is) stage $phase cutoff"
        fi
    done
    finish() {
        rc=$?
        echo "$(date -Is) released stage 3 rc=$rc"
        echo "$rc" > "$study/driver.exit"
        printf 'stage=3 released=%s rc=%d\n' "$(date -Is)" "$rc" > "$queue/.3.done.$$"
        mv -T "$queue/.3.done.$$" "$queue/3.done"
    }
    trap finish EXIT
    df -h / /data
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv
    remaining=$((final - $(date +%s) - 5))
    if (( remaining <= 0 )); then exit 124; fi
    timeout -k 4 "$remaining" flock -x /tmp/pku-coursework-4090.lock "$HOME/.local/bin/with-gpu" \
        python "$study/course/run.py" "$final"
    ;;
*)
    echo 'Use prepare or wait.' >&2
    exit 2
    ;;
esac
