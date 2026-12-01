#!/usr/bin/env bash
set -euo pipefail
root=${PROJECT_ROOT:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
study=$root/runs/scale-201-20261126
profile=$root/runs/profile-bottleneck-20261126
src=$profile/provenance/source
cd "$src"
exec 9>"$study/driver.lock"
flock -n 9
trap 'echo "$?" > "$study/driver.exit"' EXIT
test "$(cat "$profile/driver.exit")" = 0
test -s "$profile/README.md"
export PATH="$root/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$root/.course/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TMPDIR="$root/.course/tmp"
unset PYTHONPATH
py=$root/.venv/bin/python
gpu="$HOME/.local/bin/with-gpu"
entry=inference.py
if [[ -f inference_payload.py ]]; then entry=inference_payload.py; fi
mkdir -p "$study/seed-2026" "$study/summary"
printf '%s\n' 17 56 91 120 151 167 169 178 192 273 296 321 550 579 850 877 > "$study/provenance/prompt_indices.txt"
awk 'NR==FNR {keep[$1]=1;next} FNR in keep' "$study/provenance/prompt_indices.txt" prompts/MovieGenVideoBench_extended.txt > "$study/prompts.txt"
test "$(wc -l < "$study/prompts.txt")" = 16
cp "$profile/long.yaml" "$study/long.yaml"
cp "$profile/provenance/implementation.patch" "$study/provenance/"
cp "$profile/environment.txt" "$study/environment.txt"
for policy in native sage native_write native_last_denoise early_write periodic_write; do (
    dest="$study/seed-2026/$policy"
    mkdir -p "$dest"
    if [[ -f "$dest/success" ]]; then exit 0; fi
    echo "$(date -Is) queued $policy"
    cmd=("$gpu" "$py" "$entry" --config_path "$study/long.yaml" --checkpoint_path checkpoints/self_forcing_dmd.pt
        --use_ema --num_samples 1 --seed 2026 --save_with_index --save_latents --report_latency
        --output_folder "$dest/videos" --data_path "$study/prompts.txt" --attention_policy "$policy" --num_output_frames 51)
    printf '%q ' "${cmd[@]}" > "$dest/command.txt"
    "${cmd[@]}" > "$dest/inference.log" 2>&1
    touch "$dest/success"
); done
(
    echo "$(date -Is) queued evaluation"
    export PYTHONPATH="$root/.course/eval/length/packages:$root/.course/eval/packages:$root/.course/eval/VBench"
    "$gpu" "$py" "$study/provenance/score_scale.py" "$study" "$root/.course/eval" > "$study/analysis.log" 2>&1
)
