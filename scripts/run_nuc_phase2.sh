#!/usr/bin/env bash
# Phase 2 experiments on the NUC16. Needs the resident servers (scripts/start_servers.sh)
# and, for part B, results/nuc16/profile_table.json (scripts/build_profile_table.py).
#
#   bash scripts/run_nuc_phase2.sh A   # fixed placements on the dev mix (single agent + concurrency)
#   bash scripts/run_nuc_phase2.sh B   # policy on dev; best static vs policy on the new mix
set -u
cd "$(dirname "$0")/.."
OUT=results/nuc16/phase2
PIDS=$(cat results/nuc16/logs/resident_*.pid | sed 's/^/--server-pid /' | tr '\n' ' ')
run() { python -m ecpipe.multiagent --out-dir "$OUT" $PIDS "$@"; }

if [ "${1:-}" = A ]; then
    # all six fixed placements, one agent
    for G in GPU CPU; do
        for P in CPU GPU NPU; do
            run --mix dev --agents 1 --steps 16 --policy fixed --ground-device $G --planner-device $P \
                --label dev-fix-g${G}-p${P}-a1
        done
    done
    # concurrency for the GPU-grounding placements (CPU grounding is too slow to be competitive)
    for A in 2 4; do
        for P in CPU GPU NPU; do
            run --mix dev --agents $A --steps 24 --policy fixed --ground-device GPU --planner-device $P \
                --label dev-fix-gGPU-p${P}-a$A
        done
    done
fi

if [ "${1:-}" = B ]; then
    # policy on the dev mix
    for A in 1 2 4; do
        run --mix dev --agents $A --steps $([ $A = 1 ] && echo 16 || echo 24) --policy profile \
            --label dev-policy-a$A
    done

    # best static placement = lowest mean step latency on the dev mix, averaged over 1/2/4 agents
    BEST=$(python - <<'EOF'
import glob, os, re
from collections import defaultdict
from ecpipe.analyze import summarize
lat = defaultdict(list)
for f in glob.glob("results/nuc16/phase2/dev-fix-gGPU-*__pipeline/records.jsonl"):
    row = summarize(os.path.dirname(f))
    m = re.match(r"dev-fix-g(\w+)-p(\w+)-a\d", row["label"])
    if row["failed"] == 0:
        lat[m.groups()].append(row["warm_mean_s"])
best = min((v for v in lat.items() if len(v[1]) == 3), key=lambda kv: sum(kv[1]) / 3)
print(best[0][0], best[0][1])
EOF
)
    read -r BG BP <<< "$BEST"
    echo "== best static on dev: grounding=$BG planner=$BP"

    # held-out new mix: best static vs policy
    for A in 1 2 4; do
        S=$([ $A = 1 ] && echo 16 || echo 24)
        run --mix new --agents $A --steps $S --policy fixed --ground-device $BG --planner-device $BP \
            --label new-beststatic-g${BG}-p${BP}-a$A
        run --mix new --agents $A --steps $S --policy profile --label new-policy-a$A
    done
fi

python -m ecpipe.analyze --results "$OUT"
