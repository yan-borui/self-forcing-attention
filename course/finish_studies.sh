#!/usr/bin/env bash
set -euo pipefail
root=${PROJECT_ROOT:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
p=$root/runs/profile-bottleneck-20261126
s=$root/runs/scale-201-20261126
cd "$root"
exec 7>"$s/sequence.lock"
flock -n 7
trap 'echo "$?" > "$s/sequence.exit"' EXIT
export PYTHONPATH="$root/.course/eval/length/packages:$root/.course/eval/packages:$root/.course/eval/VBench"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR="$root/.course/cache/matplotlib"
py=$root/.venv/bin/python
while [[ ! -f "$p/driver.exit" ]]; do sleep 15; done
test "$(cat "$p/driver.exit")" = 0
"$py" "$p/provenance/profile_summary.py" "$p"
cat "$p/README.md"
bash "$s/provenance/run_scale.sh"
"$py" "$s/provenance/scale_summary.py" "$s"
"$py" "$s/provenance/report_assets.py" "$root"
git status --short --branch > "$s/provenance/git-status.txt"
git ls-files '*.pt' > "$s/provenance/tracked-latents.txt"
git check-attr filter -- runs/scale-201-20261126/seed-2026/native/videos/0-0_ema.pt > "$s/provenance/latent-attributes.txt"
echo "$(date -Is) COMPLETE"
