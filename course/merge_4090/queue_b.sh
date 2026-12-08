#!/usr/bin/env bash
# Launch from this batch root. Check the two pilot clips before requesting 'measure'.
set -euo pipefail
cd "$(dirname "$0")/.."
batch=$PWD
study=$2
phase=$1
[[ $phase == checks || $phase == measure ]]
log=$batch/logs/queue_$phase
if [[ ! -v QUEUE_CHILD ]]; then
    ( set -C; : >"$log.log" )
    QUEUE_CHILD=1 nohup setsid bash "$batch/ops/queue_b.sh" "$phase" "$study" \
        </dev/null >>"$log.log" 2>&1 &
    echo "$!" >"$log.pid"
    echo "$phase queue pid=$!"
    exit
fi
trap 'rc=$?; date -Is; echo "exit=$rc"; echo "$rc" >"$log.exit.tmp"; mv "$log.exit.tmp" "$log.exit"' EXIT
done_ok() {
    local stem=$1
    while [[ ! -s $stem.exit ]]; do sleep 5; done
    echo "$(date -Is) $stem rc=$(cat "$stem.exit")"
    [[ $(cat "$stem.exit") == 0 ]]
}
start() {
    local name=$1 device=$2
    shift 2
    if [[ ! -e logs/$name.log ]]; then
        bash ops/job.sh "$name" "$device" 0 "$@"
    fi
}
gpu() {
    start "$1" gpu bash "$batch/ops/run_b.sh" "$1"
    done_ok "logs/$1"
}
date -Is
df -h / /data
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
done_ok "$study/logs/study"
done_ok "$study/logs/gate"
done_ok logs/audit
if [[ $phase == checks ]]; then
    start_a="$study/ops/summarize_a.py"
    if [[ ! -e "$study/logs/summary.log" ]]; then
        (cd "$study" && bash ops/job.sh summary cpu 0 python "$start_a")
    fi
    gpu sage
    gpu sage2
    gpu pilot
    start pilot_colors cpu python "$batch/ops/inspect_video.py" "$batch/attempts/pilot" --preview
    done_ok logs/pilot_colors
else
    done_ok logs/queue_checks
    gpu full
    start visuals cpu python "$batch/ops/summarize_b.py" visuals
    gpu eval
    start summary cpu python "$batch/ops/summarize_b.py" summarize
    done_ok logs/summary
    done_ok logs/visuals
fi
