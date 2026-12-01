#!/usr/bin/env bash
set -euo pipefail
root=${PROJECT_ROOT:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
study=$root/runs/profile-bottleneck-20261126
src=$study/provenance/source
cd "$src"
exec 9>"$study/driver.lock"
flock -n 9
trap 'echo "$?" > "$study/driver.exit"' EXIT
export PATH="$root/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$root/.course/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TMPDIR="$root/.course/tmp"
unset PYTHONPATH
py=$root/.venv/bin/python
smi=/usr/lib/wsl/lib/nvidia-smi
head -n 3 prompts/MovieGenVideoBench_extended.txt > "$study/prompts.txt"
head -n 1 "$study/prompts.txt" > "$study/one.txt"
cp "$root/runs/length-201-20261124/long.yaml" "$study/long.yaml"
cp configs/self_forcing_dmd.yaml "$study/short.yaml"
run_case() (
    label=$1; frames=$2; policy=$3; prompts=$4; shift 4
    dest="$study/$label"
    if [[ -f "$dest/success" ]]; then return; fi
    mkdir -p "$dest"
    echo "$(date -Is) queued $label"
    cfg=$study/long.yaml
    if [[ $frames == 21 ]]; then cfg=$study/short.yaml; fi
    local entry=inference.py
    if [[ -f inference_payload.py ]]; then entry=inference_payload.py; fi
    cmd=("$HOME/.local/bin/with-gpu" "$py" "$entry" --config_path "$cfg" --checkpoint_path checkpoints/self_forcing_dmd.pt --use_ema
         --num_samples 1 --seed 2026 --save_with_index --save_latents --report_latency --output_folder "$dest/videos"
         --data_path "$prompts" --attention_policy "$policy" --num_output_frames "$frames" "$@")
    printf '%q ' "${cmd[@]}" > "$dest/command.txt"
    "${cmd[@]}" > "$dest/inference.log" 2>&1
    touch "$dest/success"
)
for frames in 21 51; do
    for policy in native sage native_write native_last_denoise; do
        run_case "$frames-$policy" "$frames" "$policy" "$study/prompts.txt" --profile_self_attention --profile_stages
    done
done
run_case check-buffer 51 sage "$study/one.txt" --reuse_k_buffer
"$py" - "$study" <<'PY'
import sys, torch, json
from pathlib import Path
s = Path(sys.argv[1])
def latent(folder):
    return torch.load(s / folder / "videos/0-0_ema.pt", weights_only=True, map_location="cpu").float()
a, b = latent("51-sage"), latent("check-buffer")
diff = (a-b).norm().item() / a.norm().item()
(s/"latent_check.json").write_text(json.dumps({"relative_l2":diff,"equal":torch.equal(a,b)}))
PY
if "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["equal"])' "$study/latent_check.json"; then
    run_case latency-original 51 sage "$study/prompts.txt"
    run_case latency-buffer 51 sage "$study/prompts.txt" --reuse_k_buffer
fi
