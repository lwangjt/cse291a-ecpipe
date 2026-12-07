#!/usr/bin/env bash
# Controlled cold vs warm model load/compile time per device.
# cold = fresh, empty OpenVINO compile cache; warm = second start with the same cache.
# Run with the resident servers STOPPED (pkill -f ov_server) so loads do not compete.
# Usage (repo root, venv active): bash scripts/compile_cold_warm.sh
set -u
cd "$(dirname "$0")/.."
OUT=results/nuc16/verify
mkdir -p "$OUT"
CACHE=../.cache/ov_compile_test
rm -rf "$CACHE"
VLM=../models/qwen25vl_3b_int4
LLM=/data/models/qwen25_1_5b_ov_int8

load_once() {
    # $1 name  $2 phase  $3.. ov_server args ; prints load_s
    local name=$1 phase=$2
    shift 2
    python scripts/ov_server.py --port 8031 --cache-dir "$CACHE/$name" "$@" > "$OUT/compile_${name}_$phase.log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 900); do
        if curl -s http://127.0.0.1:8031/v1/models > "$OUT/compile_${name}_$phase.json" 2>/dev/null; then break; fi
        if ! kill -0 $pid 2>/dev/null; then echo "$name $phase FAILED"; return; fi
        sleep 1
    done
    echo "$name $phase $(grep -o '"load_s": [0-9.]*' "$OUT/compile_${name}_$phase.json")"
    kill $pid; wait $pid 2>/dev/null; sleep 2
}

for spec in "planner_cpu --model $LLM --device CPU" \
            "planner_gpu --model $LLM --device GPU" \
            "planner_npu --model $LLM --device NPU --npu-max-prompt-len 5120 --npu-min-response-len 64" \
            "ground_cpu --model $VLM --vlm --device CPU" \
            "ground_gpu --model $VLM --vlm --device GPU"; do
    read -r name args <<< "$spec"
    load_once $name cold $args
    load_once $name warm $args
done | tee "$OUT/compile_cold_warm.txt"
