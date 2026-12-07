#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$study/../.." && pwd -P)
source_dir="$root/runs/profile-bottleneck-20261126/provenance/source"
previous="$root/runs/seed-replication-20261201"
export PATH="$root/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$root/.course/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TMPDIR="$root/.course/tmp" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
unset PYTHONPATH
cd "$source_dir"
if [[ ${1:-} == work ]]; then
    seed=$2
    policy=$3
    echo "$(date -Is) acquired $seed $policy"
    if [[ $policy == score ]]; then
        export PYTHONPATH="$root/runs/scale-201-20261126/provenance:$root/.course/eval/length/packages:$root/.course/eval/packages:$root/.course/eval/VBench"
        exec python "$study/score_early_repeat.py" "$study" "$seed" "$root/.course/eval"
    fi
    dest="$study/seed-$seed/$policy"
    mkdir -p "$dest"
    cmd=(python inference_payload.py --config_path "$study/long.yaml" --checkpoint_path checkpoints/self_forcing_dmd.pt
        --use_ema --num_samples 1 --seed "$seed" --save_with_index --save_latents --report_latency
        --output_folder "$dest/videos" --data_path "$study/prompts.txt" --attention_policy "$policy" --num_output_frames 51)
    printf '%q ' "${cmd[@]}" > "$dest/command.txt"
    exec "${cmd[@]}" > "$dest/inference.log" 2>&1
fi
exec 7>"$study/driver.lock"
flock -n 7
trap 'echo "$?" > "$study/driver.exit"' EXIT
for name in long.yaml prompts.txt provenance/prompt_indices.txt provenance/implementation.patch; do
    cmp "$study/$name" "$previous/$name"
done
mkdir -p "$study/seed-2027" "$study/seed-2028"
for policy in native native_write native_last_denoise; do
    ref="$previous/seed-2027/$policy"
    [[ $(cat "$ref/exit.txt") == 0 ]]
    for ((i=0;i<16;i++)); do
        test -s "$ref/videos/$i-0_ema.mp4" && test -s "$ref/videos/$i-0_ema.pt" || exit 1
    done
    if [[ ! -e "$study/seed-2027/$policy" ]]; then ln -s "$ref" "$study/seed-2027/$policy"; fi
done
for seed in 2027 2028; do
    roles=(sage early_write score)
    if [[ $seed == 2028 ]]; then roles=(native sage early_write score); fi
    for policy in "${roles[@]}"; do
        donefile="$study/seed-$seed/$policy.exit"
        if [[ -f $donefile && $(cat "$donefile") == 0 ]]; then continue; fi
        echo "$(date -Is) queued $seed $policy"
        rc=0
        flock -x /tmp/pku-coursework-4090.lock "$HOME/.local/bin/with-gpu" bash "$study/run_early_repeat.sh" work "$seed" "$policy" || rc=$?
        echo "$(date -Is) released $seed $policy rc=$rc"
        echo "$rc" > "$donefile"
        if (( rc )); then exit "$rc"; fi
    done
done
