#!/usr/bin/env bash
# Called inside job.sh's foreground GPU lock. Allow 60 minutes for both repairs.
set -euo pipefail
source "$(dirname "$0")/env.sh"
orig=/data/vae-sage2-20261207
iso=$assets/sage2-20261207
v2=$iso/SageAttention-2.2.0
out=$batch/repairs
mkdir "$out"
end=$(( $(date +%s) + 3570 ))
base=(--config_path "$orig/inputs/long.yaml" --checkpoint_path checkpoints/self_forcing_dmd.pt
      --use_ema --num_samples 1 --seed 2028 --save_with_index --save_latents --report_latency
      --profile_stages --profile_self_attention --attention_policy sage --num_output_frames 51)
run() {
    local name=$1 cap=$2 start rc prefix
    shift 2
    start=$(date +%s)
    prefix=$out/$name
    mkdir -p "$prefix"
    if (( start + cap > end )); then cap=$((end - start)); fi
    printf 'Start %s (up to %s s) %s\n' "$name" "$cap" "$(date -Is)"
    health
    printf '%q ' "$@" > "$prefix/inference.cmd"
    printf '\n' >> "$prefix/inference.cmd"
    rc=0
    if (( cap > 0 )); then
        timeout -k 5s "$cap" "$@" >"$prefix/inference.log" 2>&1 || rc=$?
    else
        echo "Repair deadline reached" >"$prefix/inference.log"
        rc=124
    fi
    echo "$rc" >"$prefix/inference.exit"
    echo "$(( $(date +%s) - start ))" >"$prefix/wall_s"
    printf 'Finish %s rc=%s %s\n' "$name" "$rc" "$(date -Is)"
    if (( rc )); then
        {
            printf '## %s (exit %s)\n\n~~~text\n' "$name" "$rc"
            sed -E 's/((password|api_key|token)=)[^ ]+/\1[redacted]/gi; s@(https?://)[^/ ]+:\S+\@@\1[redacted]\@@g' \
                "$prefix/inference.cmd" "$prefix/inference.log"
            printf '\n~~~\n\n'
        } >>"$out/FAILED.md"
    fi
    return "$rc"
}
(
    cd "$v2"
    export CUDA_HOME="$iso/cuda-12.8" MAX_JOBS=3 EXT_PARALLEL=1 TORCH_CUDA_ARCH_LIST=8.9
    export CXX_APPEND_FLAGS=-g0 PATH="$iso/bin:$iso/cuda-12.8/bin:$PATH"
    unset PYTHONPATH
    CPATH=$(printf '%s:' "$root"/.course/lib/base/nvidia/*/include)
    export CPATH=${CPATH%:}
    printf '%s\n' "$CUDA_HOME" "$TORCH_CUDA_ARCH_LIST" "$CPATH" >"$out/toolchain.txt"
    if run header 30 python "$batch/ops/prepare_repair.py" header &&
        run compile 1494 python setup.py build_ext --inplace egg_info &&
        run setup_sage 40 python "$batch/ops/prepare_repair.py" sage; then
        cd "$out/sage_source"
        export PYTHONPATH="$v2:$PWD:$assets/taehv" ATTENTION_IMPL=sage2 DECODER=native
        run sage2 294 python "$orig/course/variant.py" "${base[@]}" --data_path "$orig/inputs/one.txt" \
            --output_folder "$out/sage2/videos" || :
    fi
)
(
    if run setup_resident 40 python "$batch/ops/prepare_repair.py" resident; then
        cd "$out/source"
        export PYTHONPATH="$PWD:$assets/taehv:$batch/ops" ATTENTION_IMPL=sage DECODER=taew2_1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        run resident 3570 python "$orig/course/variant.py" "${base[@]}" --data_path "$out/four.txt" \
            --output_folder "$out/resident/videos" || :
    fi
)
health
