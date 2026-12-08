#!/usr/bin/env bash
# From the fresh batch, use bash ops/job.sh study gpu 0 bash "$PWD/ops/run_a.sh".
set -euo pipefail
source "$(dirname "$0")/env.sh"
base=$batch/seed-2028
v2=$assets/sage2-20261207/SageAttention-2.2.0
ev=$root/.course/eval
step() {
    local stem=$1 rc=0
    shift
    health
    if [[ -f $stem.exit && $(cat "$stem.exit") == 0 ]]; then
        echo "Already complete $stem"
        return
    fi
    if [[ -f $stem.log ]]; then echo "Preserve interrupted run at $stem" >&2; return 1; fi
    printf '%q ' "$@" >"$stem.cmd"
    echo >>"$stem.cmd"
    echo "Starting $stem $(date -Is)"
    "$@" >"$stem.log" 2>&1 || rc=$?
    echo "$rc" >"$stem.exit.tmp"
    mv "$stem.exit.tmp" "$stem.exit"
    echo "Finished $stem rc=$rc $(date -Is)"
    if ((rc)); then tail -35 "$stem.log"; return "$rc"; fi
}
for role in sage2 sage2_early_write sage2_tae; do
    policy=sage
    decoder=native
    if [[ $role == sage2_early_write ]]; then policy=early_write; fi
    if [[ $role == sage2_tae ]]; then decoder=taew2_1; fi
    folder=$base/$role
    mkdir -p "$folder"
    step "$folder/inference" env "PYTHONPATH=$v2:$batch/src:$assets/taehv" ATTENTION_IMPL=sage2 DECODER="$decoder" \
        python "$batch/ops/variant.py" --config_path "$batch/inputs/long.yaml" \
        --checkpoint_path checkpoints/self_forcing_dmd.pt --use_ema --num_samples 1 \
        --seed 2028 --save_with_index --save_latents --report_latency --profile_stages \
        --profile_self_attention --attention_policy "$policy" --num_output_frames 51 \
        --data_path "$batch/inputs/prompts.txt" --output_folder "$folder/videos"
    step "$folder/score" env "PYTHONPATH=$batch/provenance:$ev/length/packages:$ev/packages:$ev/VBench:$batch/src" \
        python "$batch/ops/score.py" "$base" "$ev" 2028 16 "$role"
done
