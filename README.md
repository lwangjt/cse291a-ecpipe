# ecpipe: CPU/GPU/NPU-aware placement of a computer-use agent pipeline

CSE 291A (Fall 2026), Option 2, Team 2-05

A computer-use agent repeats one step: a **planner** LLM decides the next action, and a **grounding**
vision-language model turns that action and a screenshot into a click. This project asks:

> **On an edge machine with a CPU, an integrated GPU and an NPU, which device should each stage use,
> and when should that choice change with workload or load?**

We built a measurement harness, profiled both stages on every device, verified where computation actually
runs, and built a profile-driven placement policy that we compare against every fixed placement.

| Document | What it covers |
|---|---|
| [`reports/final_report.pdf`](reports/final_report.pdf) | **Final report** (Phase 1 + Phase 2) |
| [`PHASE2.md`](PHASE2.md) | Phase 2 on the edge machine: setup, exact commands, workloads, results map, known issues |
| [`PHASE1.md`](PHASE1.md) | Phase 1 pilot: harness, workload, cloud CPU/GPU measurements |
| [`reports/cse291a_report.pdf`](reports/cse291a_report.pdf) | Phase 1 report |

---

## Key results (ASUS NUC 16 Pro, Intel Core Ultra 7 356H)

| Finding | Evidence |
|---|---|
| **The integrated GPU is the best device for both stages** | 4.1-5.0x faster than the CPU for grounding, 2.2-7.5x for the planner, 13-22x faster than the NPU |
| **The CPU loses on prefill, the NPU on decode** | CPU decodes almost as fast as the GPU (31-38 vs 42-48 tok/s) but prefill is 5.7-15x slower; NPU decodes at 2.1 tok/s |
| **NPU support is limited** | NPU runs the 0.5B/1.5B planner only; the 3B planner and the grounding VLM fail, and the NPU-friendly INT4 format breaks grounding accuracy (0.74 -> 0.15-0.20) |
| **No silent fallback** | NPU busy-time, GPU idle-residency and CPU-time counters confirm every server runs where we placed it |
| **A bottleneck model predicts fixed placements** | throughput <= 1 / busiest device time per step: predicts 0.40 / 0.124 / 0.082 steps/s, measured 0.36-0.39 / 0.12 / 0.082 |
| **The policy helps only under load** | ties the best static placement (all-GPU) at 1 agent; **+6.7% +- 0.7% throughput at 4 agents** on both the dev and a held-out mix (3 seeds, paired); 40-52 us per decision |

Negative results are reported too: the NPU never helps, dynamic placement gives no gain at low load, and
latency gains are not robust across seeds.

---

## How the project evolved

| Phase | Hardware | What we did |
|---|---|---|
| **Phase 1** (pilot) | UCSD DataHub CPU, AWS `g6.2xlarge` (NVIDIA L4) | Built the harness, pinned the ScreenSpot dev/eval split, measured both stages and three placements with llama.cpp. Found that prefill dominates on CPU (90-97%) and caught several measurement pitfalls (prompt caching made runs look 27x faster, wrong coordinate format, context split across slots). |
| **Phase 2** (final) | Course edge machine: ASUS NUC 16 Pro with CPU + Xe3 iGPU + NPU 5 | Feedback: Option 2 requires an edge machine with CPU, GPU and NPU. Moved to OpenVINO GenAI to reach the NPU, kept the harness unchanged, built the support matrix, device profiles, hardware-counter verification and the placement policy, and evaluated it against fixed placements under concurrent load. |

---

## Architecture (Phase 2)

```
                    lookup table (from device profiles)
                                  |
 agents 1..K  --->  router: predicted time + per-device queue  --->  resident OpenVINO servers
 (steps from a                                                         grounding @ GPU   :8011
  workload mix)                                                        grounding @ CPU   :8012
                                                                       planner   @ CPU   :8021
                                                                       planner   @ GPU   :8022
                                                                       planner   @ NPU   :8023
```

- Each (model, device) pair runs in its own `scripts/ov_server.py` process behind an OpenAI-compatible
  streaming API, so the same measurement code drives every device.
- Before each stage, the router picks the device with the lowest *queued work + predicted time*.
  Predictions interpolate the measured profiles over input size; unsupported devices are never chosen.
- All five models stay loaded (12.3 GiB), so switching devices never pays a model load.

---

## Repository layout

```
ecpipe/                    measurement harness (Python)
  client.py                streaming OpenAI-compatible client: TTFT, decode rate, failures recorded
  workloads.py             prompts, coordinate parsing, hit/distance scoring, synthetic planner context
  stage_bench.py           one stage on one server, N samples x P passes
  pipeline.py              Phase 1 end-to-end step with per-stage breakdown (placement from configs/)
  multiagent.py            Phase 2: K concurrent agents, fixed placement or profile policy (Router)
  sysmon.py                CPU utilization, server memory, GPU power (NVIDIA), RAPL energy
  analyze.py               summary tables (first request separate, failures counted)
scripts/
  prepare_screenspot.py    builds the pinned dev/eval split
  serve_llamacpp.sh        Phase 1 llama.cpp launcher (cpu | gpu | split modes)
  ov_server.py             Phase 2 OpenVINO server for one model on one device
  run_nuc_profiles.sh      Phase 2 device profiles (grounding GPU/CPU, planner CPU/GPU/NPU)
  build_profile_table.py   profiles -> policy lookup table
  start_servers.sh         starts the five resident servers
  run_nuc_phase2.sh        fixed placements (A); policy and best static on dev/new mixes (B)
  verify_devices.py        NPU / GPU / CPU counters: where computation actually runs
  compile_cold_warm.sh     cold vs warm model compile time
  check_*_devices.py       support-matrix probes (does model X run on device Y?)
  analyze_phase2.py        numbers used in the final report
  make_figures.py          figures used in the final report
configs/                   Phase 1 placement configs (B1 all-CPU, B2 split, B3 all-GPU)
results/                   all raw results (records.jsonl + meta.json per run)
  nuc16/                   Phase 2 edge-machine results (profiles, phase2, repeats, verify, logs)
  support/                 NPU error logs for the support matrix
reports/                   Phase 1 report, final report (PDF + LaTeX), figures
tests/smoke_test.py        end-to-end harness test against a mock server (no models needed)
```

---

## Quickstart

```bash
pip install -r requirements.txt
PYTHONPATH=. python tests/smoke_test.py          # harness check, no models or hardware needed

# rebuild the report's numbers and figures from the committed raw results (no hardware needed)
python scripts/analyze_phase2.py
python scripts/make_figures.py
```

To rerun the experiments:
- **Phase 2 (edge machine):** follow [`PHASE2.md`](PHASE2.md), section 4 (nine commands in order, about 2.5 hours on the NUC).
- **Phase 1 (cloud pilot):** follow [`PHASE1.md`](PHASE1.md).

---

## Measurement rules used throughout

- Tune and select on `data/dev.jsonl`; use `data/eval.jsonl` only for held-out checks.
- Same model file and precision on every device for a given stage; format changes are reported separately.
- Prompt caching off and one server slot (both distorted Phase 1 numbers before we fixed them).
- First request reported separately from warm requests; repeated passes or seeds for variance.
- Failures and timeouts count as misses and appear in the `failed` column; nothing is silently dropped.
- Every run saves its settings, versions and per-request records, so any table can be recomputed.

## Limitations

- Energy is not reported on the edge machine: RAPL counters were not readable from the lab account.
- Planner inputs are synthetic and grounding uses ground-truth instructions, to separate cost from planner quality.
- Runs have 16-24 steps, so accuracy differences of a few points are within noise.
- See [`PHASE2.md`](PHASE2.md) "Known issues" for tool-level caveats.
