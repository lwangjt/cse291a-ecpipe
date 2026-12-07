#!/usr/bin/env bash
# Per-device stage profiles on the NUC16 (Phase 2 profiling).
# For each (stage, device): start ov_server, save its load/compile time, run the sweep, stop it.
# Usage (from the repo root, venv active):  bash scripts/run_nuc_profiles.sh
set -u
cd "$(dirname "$0")/.."

OUT=results/nuc16/profiles
LOGS=results/nuc16/logs
mkdir -p "$OUT" "$LOGS"

VLM=../models/qwen25vl_3b_int4                 # grounding: Qwen2.5-VL-3B, standard INT4
LLM=/data/models/qwen25_1_5b_ov_int8           # planner: Qwen2.5-1.5B INT8 (runs on CPU/GPU/NPU)
PORT=8001

start_server() {
    # $1 model  $2 device  $3 name  $4.. extra args
    local model=$1 device=$2 name=$3
    shift 3
    python scripts/ov_server.py --model "$model" --device "$device" --port $PORT "$@" \
        > "$LOGS/server_$name.log" 2>&1 &
    SPID=$!
    # wait until the server answers (NPU compiles can take minutes)
    for _ in $(seq 1 600); do
        if curl -s "http://127.0.0.1:$PORT/v1/models" > "$OUT/server_$name.json" 2>/dev/null; then
            echo "== $name ready: $(grep -o '"load_s": [0-9.]*' "$OUT/server_$name.json")"
            return 0
        fi
        if ! kill -0 $SPID 2>/dev/null; then
            echo "== $name FAILED to start (see $LOGS/server_$name.log)"
            return 1
        fi
        sleep 1
    done
    echo "== $name timed out"
    kill $SPID
    return 1
}

stop_server() {
    kill $SPID 2>/dev/null
    wait $SPID 2>/dev/null
    sleep 3
}

# ---------- grounding: pixel sweep on GPU and CPU (NPU does not run the VLM) ----------
for DEVICE in GPU CPU; do
    if [ "$DEVICE" = GPU ]; then N=50; PASSES=2; else N=20; PASSES=1; fi
    if start_server "$VLM" "$DEVICE" "ground_${DEVICE,,}" --vlm; then
        for PX in 125000 250000 500000; do
            python -m ecpipe.stage_bench --stage grounding --base-url http://127.0.0.1:$PORT/v1 \
                --model vlm --data data/dev.jsonl --data-root data --n $N --passes $PASSES \
                --max-pixels $PX --coord-space pixel --prompt structured \
                --label nuc-${DEVICE,,}-ground-$((PX / 1000))k --out-dir "$OUT" --server-pid $SPID
        done
        stop_server
    fi
done

# ---------- planner: context sweep on CPU, GPU and NPU ----------
for DEVICE in CPU GPU NPU; do
    EXTRA=()
    if [ "$DEVICE" = NPU ]; then EXTRA=(--npu-max-prompt-len 5120 --npu-min-response-len 64); fi
    if start_server "$LLM" "$DEVICE" "planner_${DEVICE,,}" "${EXTRA[@]}"; then
        for CTX in 500 2000 4000; do
            python -m ecpipe.stage_bench --stage planner --base-url http://127.0.0.1:$PORT/v1 \
                --model planner --n 10 --passes 2 --ctx-tokens $CTX --max-tokens 48 \
                --label nuc-${DEVICE,,}-planner-ctx$CTX --out-dir "$OUT" --server-pid $SPID
        done
        stop_server
    fi
done

echo "== all profiles done"
python -m ecpipe.analyze --results "$OUT"
