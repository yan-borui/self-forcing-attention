#!/usr/bin/env bash
set -euo pipefail
study=$(cd "${1:?study directory}" && pwd -P)
root=$(cd "$study/../.." && pwd -P)
[[ "$study" == "$root"/runs/* ]]
src=$study/provenance/source
py=$root/.venv/bin/python
export PATH="$root/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$root/.course/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TMPDIR="$root/.course/tmp"
unset PYTHONPATH
cd "$src"

if [[ ${2:-} == --generate ]]; then
    for label in keep omit; do
        dest="$study/$label"
        if [[ -f "$dest/exit.txt" ]] && [[ $(cat "$dest/exit.txt") == 0 ]]; then continue; fi
        mkdir -p "$dest"
        options=()
        if [[ "$label" == omit ]]; then options+=(--skip_terminal_write); fi
        cmd=("$py" inference.py --config_path "$study/long.yaml" --checkpoint_path checkpoints/self_forcing_dmd.pt
             --use_ema --num_samples 1 --seed 2026 --save_with_index --save_latents --report_latency
             --output_folder "$dest/videos" --data_path "$study/prompts.txt" --attention_policy sage
             --num_output_frames 51 "${options[@]}")
        printf '%q ' "${cmd[@]}" > "$dest/command.txt"
        echo "$(date -Is) start $label"
        rc=0
        "${cmd[@]}" > "$dest/inference.log" 2>&1 || rc=$?
        echo "$rc" > "$dest/exit.txt"
        echo "$(date -Is) end $label status=$rc"
        if (( rc )); then exit "$rc"; fi
    done
    exit 0
fi

exec 7>"$study/driver.lock"
flock -n 7
trap 'echo "$?" > "$study/driver.exit"' EXIT
echo "$(date -Is) queued"
"$HOME/.local/bin/with-gpu" bash "$study/provenance/run_terminal.sh" "$study" --generate
CUDA_VISIBLE_DEVICES= "$py" "$study/provenance/measure_terminal.py" "$study"
echo "$(date -Is) finished"

