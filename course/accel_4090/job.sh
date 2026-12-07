#!/usr/bin/env bash
# From the batch root: bash ops/job.sh NAME cpu|gpu TIMEOUT_SECONDS COMMAND [ARGS...]
set -euo pipefail
source "$(dirname "$0")/env.sh"
name=$1
device=$2
limit=$3
shift 3
[[ $name =~ ^[a-zA-Z0-9_-]+$ && $limit =~ ^[0-9]+$ ]]
log=$batch/logs/$name
if [[ ! -v RUN_INSIDE_JOB ]]; then
    ( set -C; : >"$log.log" )
    RUN_INSIDE_JOB=1 nohup setsid bash "$batch/ops/job.sh" "$name" "$device" "$limit" "$@" \
        </dev/null >>"$log.log" 2>&1 &
    echo "$!" >"$log.pid"
    echo "$name pid=$!"
    exit
fi
trap 'rc=$?; date -Is; echo exit="$rc"; echo "$rc" >"$log.exit.tmp"; mv "$log.exit.tmp" "$log.exit"' EXIT
health
printf '%q ' "$@"
printf '\n'
if [[ $device == gpu ]]; then
    flock -x /tmp/pku-coursework-4090.lock "$HOME/.local/bin/with-gpu" \
        timeout -k 8s "$limit" "$@"
elif [[ $device == cpu ]]; then
    CUDA_VISIBLE_DEVICES='' timeout -k 8s "$limit" "$@"
else
    exit 2
fi
