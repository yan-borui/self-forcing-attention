#!/usr/bin/env bash
set -euo pipefail
study=$(cd "${1:?study directory}" && pwd -P)
root=$(cd "$study/../.." && pwd -P)
[[ "$study" == "$root"/runs/* ]]
py=$root/.venv/bin/python
export PATH="$root/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$root/.course/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TMPDIR="$root/.course/tmp"
unset PYTHONPATH
cd "$study/provenance/source"

if [[ ${2:-} == --generate ]]; then
    mkdir -p "$study/attempts"
    # Reverse the policy order in the separate profiling pass.
    for label in standard spare spare-profile standard-profile; do
        [[ ! -f "$study/$label/exit.txt" ]] || continue
        attempt=$(mktemp -d "$study/attempts/$label.XXXXXX")
        prompts="$study/prompts.txt"
        options=()
        if [[ "$label" == spare* ]]; then options+=(--spare_cache_block); fi
        if [[ "$label" == *-profile ]]; then
            options+=(--profile_stages)
            prompts="$study/profile-prompts.txt"
        fi
        cmd=("$py" inference.py --config_path "$study/long.yaml" --checkpoint_path checkpoints/self_forcing_dmd.pt
             --use_ema --num_samples 1 --seed 2026 --save_with_index --save_latents --report_latency
             --output_folder "$attempt/videos" --data_path "$prompts" --attention_policy sage
             --num_output_frames 51 "${options[@]}")
        printf '%q ' "${cmd[@]}" > "$attempt/command.txt"
        echo "$(date -Is) start $label $attempt"
        rc=0
        "${cmd[@]}" > "$attempt/inference.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" > "$attempt/exit.txt"
        echo "$(date -Is) end $label status=$rc"
        if (( rc )); then exit "$rc"; fi
        ln -s "attempts/${attempt##*/}" "$study/$label"
    done
    exit 0
fi

exec 7>"$study/driver.lock"
flock -n 7
trap 'echo "$?" > "$study/driver.exit"' EXIT
echo "$(date -Is) queued"
"$HOME/.local/bin/with-gpu" bash "$study/provenance/run_cache_roll.sh" "$study" --generate
echo "$(date -Is) GPU released"
CUDA_VISIBLE_DEVICES= "$py" "$study/provenance/measure_cache_roll.py" "$study"
echo "$(date -Is) finished"
