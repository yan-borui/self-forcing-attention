#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$1" && pwd -P)
root=$(cd "$study/../.." && pwd -P)
previous="$root/runs/scale-201-20261126"
source_dir="$root/runs/profile-bottleneck-20261126/provenance/source"
script="$study/provenance/run_seed_repeat.sh"
[[ "$study" == "$root"/runs/seed-replication-* ]]

if [[ $2 == --submit ]]; then
    nohup bash "$script" "$study" --driver </dev/null >>"$study/driver.log" 2>&1 &
    echo "Driver PID $!"
    exit 0
fi

py="$root/.venv/bin/python"
export PATH="$root/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$root/.course/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TMPDIR="$root/.course/tmp"
unset PYTHONPATH
cd "$source_dir"

if [[ $2 == --work ]]; then
    echo "$(date -Is) acquired GPU"
    for role in native native_write native_last_denoise; do
        target="$study/seed-2027/$role"
        if [[ -f "$target/exit.txt" && $(cat "$target/exit.txt") == 0 ]]; then continue; fi
        attempt=$(mktemp -d "$study/attempts/$role.XXXXXX")
        cmd=("$py" inference_payload.py --config_path "$study/long.yaml" --checkpoint_path checkpoints/self_forcing_dmd.pt
             --use_ema --num_samples 1 --seed 2027 --save_with_index --save_latents --report_latency
             --output_folder "$attempt/videos" --data_path "$study/prompts.txt" --attention_policy "$role" --num_output_frames 51)
        printf '%q ' "${cmd[@]}" > "$attempt/command.txt"
        echo "$(date -Is) start $role $attempt"
        rc=0
        "${cmd[@]}" >"$attempt/inference.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" > "$attempt/exit.txt"
        echo "$(date -Is) end $role status=$rc"
        if (( rc )); then exit "$rc"; fi
        ln -s "../attempts/${attempt##*/}" "$target"
    done
    export PYTHONPATH="$previous/provenance:$root/.course/eval/length/packages:$root/.course/eval/packages:$root/.course/eval/VBench"
    echo "$(date -Is) start scoring"
    "$py" "$study/provenance/score_seed_repeat.py" "$study" "$previous" >"$study/score.log" 2>&1
    exit 0
fi

[[ $2 == --driver ]]
exec 7>"$study/driver.lock"
flock -n 7
if [[ -f "$study/driver.exit" && $(cat "$study/driver.exit") == 0 ]]; then exit 0; fi
mkdir -p "$study/attempts" "$study/seed-2027"
if [[ -e "$study/driver.exit" ]]; then
    mv "$study/driver.exit" "$(mktemp "$study/attempts/driver.XXXXXX.exit")"
fi
trap 'echo "$?" > "$study/driver.exit"' EXIT
echo "$$" > "$study/driver.pid"
[[ $(cat "$previous/driver.exit") == 0 ]]
test -s "$source_dir/inference_payload.py"
for name in prompts.txt long.yaml provenance/prompt_indices.txt provenance/implementation.patch; do
    if [[ -f "$study/$name" ]]; then cmp "$previous/$name" "$study/$name"
    else cp "$previous/$name" "$study/$name"; fi
done
[[ $(wc -l < "$study/prompts.txt") == 16 && $(wc -l < "$study/provenance/prompt_indices.txt") == 16 ]]
{
    printf 'source=%s\nscorer=%s\n' "$source_dir" "$previous/provenance/score_length.py"
    "$py" -V
    /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    "$py" -c 'from importlib.metadata import version; print("\n".join(f"{n}=={version(n)}" for n in ("torch", "torchvision", "sageattention", "flash-attn", "av", "triton")))'
    stat -Lc '%n %s bytes %y' checkpoints/self_forcing_dmd.pt wan_models/Wan2.1-T2V-1.3B/{Wan2.1_VAE,models_t5_umt5-xxl-enc-bf16}.pth
} > "$study/environment.txt"
echo "$(date -Is) queued"
"$HOME/.local/bin/with-gpu" bash "$script" "$study" --work
echo "$(date -Is) GPU released"
