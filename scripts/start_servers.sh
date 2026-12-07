#!/usr/bin/env bash
# Start all resident model servers for the Phase 2 runs (models stay loaded on every device,
# so a placement switch never pays a model load). Ports must match SERVERS in ecpipe/multiagent.py.
# Usage (repo root, venv active):  bash scripts/start_servers.sh     stop:  pkill -f ov_server
set -u
cd "$(dirname "$0")/.."

VLM=../models/qwen25vl_3b_int4
LLM=/data/models/qwen25_1_5b_ov_int8
LOGS=results/nuc16/logs
mkdir -p "$LOGS"

start() {
    # $1 name  $2 port  $3.. ov_server args
    local name=$1 port=$2
    shift 2
    python scripts/ov_server.py --port "$port" "$@" > "$LOGS/resident_$name.log" 2>&1 &
    echo "$!" > "$LOGS/resident_$name.pid"
    for _ in $(seq 1 600); do
        if curl -s "http://127.0.0.1:$port/v1/models" > /dev/null 2>&1; then
            echo "== $name ready on :$port  $(grep -o 'in [0-9.]*s' "$LOGS/resident_$name.log")"
            return 0
        fi
        if ! kill -0 "$(cat "$LOGS/resident_$name.pid")" 2>/dev/null; then
            echo "== $name FAILED (see $LOGS/resident_$name.log)"
            return 1
        fi
        sleep 1
    done
    echo "== $name timed out"
}

start ground_gpu  8011 --model "$VLM" --vlm --device GPU
start ground_cpu  8012 --model "$VLM" --vlm --device CPU
start planner_cpu 8021 --model "$LLM" --device CPU
start planner_gpu 8022 --model "$LLM" --device GPU
start planner_npu 8023 --model "$LLM" --device NPU --npu-max-prompt-len 5120 --npu-min-response-len 64

echo "== server pids: $(cat "$LOGS"/resident_*.pid | tr '\n' ' ')"
