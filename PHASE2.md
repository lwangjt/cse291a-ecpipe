# Phase 2: CPU/GPU/NPU Placement on the Edge Machine

Where should the planner and grounding stages of a computer-use agent run on an edge machine with a
CPU, an integrated GPU and an NPU, and when should that choice change with workload or load?
Report: `reports/final_report.pdf`. Phase 1 (cloud pilot, harness, workload): `PHASE1.md`.

## 1. Machine and software

| | |
|---|---|
| Machine | ASUS NUC 16 Pro (course lab machine `wuklab-NUC16`) |
| CPU | Intel Core Ultra 7 356H: 4 P + 8 E + 4 LP-E cores, no SMT |
| GPU | Intel Xe3 integrated GPU (driver `xe`) |
| NPU | Intel NPU 5 (driver `intel_vpu`) |
| Memory | 96 GB DDR5-5600, shared by CPU, GPU and NPU |
| OS | Ubuntu 24.04.4, kernel 6.17 |
| Runtime | OpenVINO 2026.3.1, OpenVINO GenAI 2026.3.1 (Python 3.12 venv) |

Full environment of every run: `meta.json` in each result folder and `results/nuc16/verify/`.

Layout used on the machine (team folder `/data/project-05`):
```
/data/project-05/
  .venv/                       python venv
  models/qwen25vl_3b_int4/     grounding model (downloaded, see below)
  cse291a-ecpipe/              this repo (run everything from here)
/data/models/qwen25_1_5b_ov_int8   planner model (provided on the lab machine)
```

## 2. Setup

```bash
cd /data/project-05
python3 -m venv .venv && source .venv/bin/activate
pip install "openvino-genai==2026.3.*" pillow requests "huggingface_hub[cli]"
pip install -r cse291a-ecpipe/requirements.txt
python -c "import openvino as ov; print(ov.Core().available_devices)"      # ['CPU', 'GPU', 'NPU']

# grounding model: Qwen2.5-VL-3B-Instruct, INT4 language weights / INT8 vision weights
hf download helenai/Qwen2.5-VL-3B-Instruct-ov-int4 --local-dir models/qwen25vl_3b_int4

# data: same ScreenSpot split as Phase 1 (381 dev / 891 eval, hashes in PHASE1.md)
cd cse291a-ecpipe
python scripts/prepare_screenspot.py --hf-id rootsautomation/ScreenSpot --out data --dev-frac 0.3
```

Planner: `/data/models/qwen25_1_5b_ov_int8` (Qwen2.5-1.5B-Instruct, INT8). It is the largest planner
that runs on all three devices with the same file, so model and precision are matched across devices.

## 3. Components

| File | Role |
|---|---|
| `scripts/ov_server.py` | OpenAI-compatible streaming server for one OpenVINO model on one device. Records load/compile time, streams tokens (for TTFT), returns queue and generation time. One request at a time, so concurrent requests queue like on a real device. |
| `ecpipe/` | Phase 1 harness, unchanged except the new `multiagent.py`: client, stage benchmark, workloads, system monitor, analysis. |
| `ecpipe/multiagent.py` | K concurrent agents; each step = preprocess -> planner -> grounding. Placement is fixed or chosen by the profile policy. |
| `scripts/build_profile_table.py` | Builds the policy's lookup table (`results/nuc16/profile_table.json`) from the device profiles. Failed configurations are left out. |
| Policy (in `multiagent.py`, class `Router`) | Per stage, picks the device with the lowest *queued work + predicted time*. Predictions interpolate the lookup table over input size; queue estimates are kept per physical device; all models stay resident. |
| `scripts/check_planner_devices.py`, `scripts/check_vlm_devices.py` | Support-matrix probes: try one model on each device and report OK / error. Edit `MODEL_DIR` and the device list for each model tested. |

## 4. Reproduce, in order

All commands from the repo root with the venv active. Runtimes are on the NUC16.

```bash
# 1. device profiles (~45 min): grounding on GPU/CPU at 125k/250k/500k px, planner on CPU/GPU/NPU at 500/2k/4k tokens
bash scripts/run_nuc_profiles.sh

# 2. policy lookup table (seconds)
python scripts/build_profile_table.py

# 3. keep all five servers resident (grounding GPU/CPU, planner CPU/GPU/NPU)
bash scripts/start_servers.sh

# 4. fixed placements on the dev mix: 6 placements x 1 agent, GPU-grounding placements x 2/4 agents (~45 min)
bash scripts/run_nuc_phase2.sh A

# 5. policy on dev; best static (picked automatically on dev) vs policy on the held-out new mix (~10 min)
bash scripts/run_nuc_phase2.sh B

# 6. two more seeds of static vs policy at 2 and 4 agents (~20 min)
PIDS=$(cat results/nuc16/logs/resident_*.pid | sed 's/^/--server-pid /' | tr '\n' ' ')
for S in 1 2; do for MIX in dev new; do for A in 2 4; do
  python -m ecpipe.multiagent --mix $MIX --agents $A --steps 24 --seed $S --policy fixed \
      --ground-device GPU --planner-device GPU --label rep-$MIX-static-a$A-s$S --out-dir results/nuc16/repeats $PIDS
  python -m ecpipe.multiagent --mix $MIX --agents $A --steps 24 --seed $S --policy profile \
      --label rep-$MIX-policy-a$A-s$S --out-dir results/nuc16/repeats $PIDS
done; done; done

# 7. verify where computation runs (NPU busy, GPU idle residency, server CPU time) and memory
python scripts/verify_devices.py > results/nuc16/verify/devices.txt

# 8. cold vs warm compile (stop resident servers first)
pkill -f ov_server; bash scripts/compile_cold_warm.sh

# 9. report numbers and figures (runs anywhere, no machine needed)
python scripts/analyze_phase2.py > results/nuc16/report_numbers.txt
python scripts/make_figures.py
```

## 5. Workloads

| Mix | Data | Pixel budget | Planner context | Used for |
|---|---|---|---|---|
| dev | `data/dev.jsonl` | {250k, 500k} | {500, 2000, 4000} | fixed placements; selecting the best static configuration; policy on dev |
| new | `data/eval.jsonl` | {125k, 500k} | {2000, 4000} | held-out comparison of best static vs policy |

Each step draws its sizes from the mix with a fixed seed. Static and policy runs of the same seed
use the same steps, so comparisons are paired by seed.

## 6. Results map

| Folder in `results/` | Content | Report |
|---|---|---|
| `nuc16/profiles/nuc-{cpu,gpu}-ground-*` | grounding profiles | Fig. 1a, Table 2 |
| `nuc16/profiles/nuc-{cpu,gpu,npu}-planner-*` | planner profiles | Fig. 1b, Table 2 |
| `nuc16/profiles/server_*.json` | load time and config of each profiled server | Sec. 5.5 |
| `nuc16/profile_table.json` | policy lookup table | Sec. 3.4 |
| `nuc16/phase2/dev-fix-*` | six fixed placements, 1/2/4 agents (seed 0) | Table 4, Fig. 2a |
| `nuc16/phase2/dev-policy-*`, `new-*` | policy and best static (seed 0) | Table 5, Fig. 2 |
| `nuc16/repeats/` | seeds 1 and 2 of static vs policy | Table 5, Fig. 2b |
| `nuc16/verify/devices.txt` | placement verification and memory | Table 3, Sec. 5.5 |
| `nuc16/verify/compile_*` | cold vs warm compile | Sec. 5.5 |
| `nuc16/report_numbers.txt` | output of `analyze_phase2.py` | Sec. 5.5, 6 |
| `nuc16/nuc-gpu-*__grounding` | format/prompt checks: NPU-style INT4 vs group-wise INT4, structured vs native prompt | Sec. 5.2 |
| `support/` | NPU error log for the grounding model | Table 1 |
| `nuc16/logs/` | server and run logs | provenance |

## 7. Known issues

- Energy is not reported: RAPL counters were not readable from the lab account.
- Planner servers do not return server-side timings (OpenVINO GenAI returns a plain string for text
  pipelines, so `perf_metrics` is unavailable); client-side TTFT and decode rate are recorded instead.
- GPU/NPU device memory does not appear in process RSS; `verify/devices.txt` also records system memory.
- The NPU needs `MAX_PROMPT_LEN=5120` for 4k-token planner prompts; this static size also slows NPU decode.
