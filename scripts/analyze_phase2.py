"""Numbers for the Phase 2 report, computed from the raw results.

Prints:
  1. prompt-cache check: planner latency in pass 0 vs pass 1 (same prompts)
  2. overhead breakdown per profile: client latency vs server generation time
  3. policy overhead and placement choices per pipeline run
  4. policy vs best static over seeds 0-2, paired by seed

Usage (repo root): python scripts/analyze_phase2.py > results/nuc16/report_numbers.txt
"""
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecpipe.analyze import summarize  # noqa: E402

ROOT = "results/nuc16"


def records(run_dir):
    return [json.loads(line) for line in open(os.path.join(run_dir, "records.jsonl"))]


def run_dirs(pattern):
    return sorted(d.rstrip("/") for d in glob.glob(f"{ROOT}/{pattern}/") if os.path.exists(d + "records.jsonl"))


def cache_check():
    print("== 1. prompt-cache check (planner, median warm latency, s)")
    for d in run_dirs("profiles/*planner*"):
        by_pass = {0: [], 1: []}
        for r in records(d):
            if r["ok"] and r["phase"] == "warm":
                by_pass[r["pass"]].append(r["latency_s"])
        print(f"  {os.path.basename(d).split('__')[0]:28s} pass0 {st.median(by_pass[0]):6.2f}  pass1 {st.median(by_pass[1]):6.2f}")


def overheads():
    print("\n== 2. overhead breakdown (warm, median): latency = server generation + queue + transfer/serialization")
    for d in run_dirs("profiles/*__*"):
        recs = [r for r in records(d) if r["ok"] and r["phase"] == "warm"
                and (r.get("server_timings") or {}).get("generate_ms")]
        name = os.path.basename(d).split("__")[0]
        if not recs:
            print(f"  {name:28s} (server did not report generation time)")
            continue
        lat = st.median(r["latency_s"] for r in recs)
        gen = st.median(r["server_timings"]["generate_ms"] / 1000 for r in recs)
        extra = st.median(r["latency_s"] - r["server_timings"]["generate_ms"] / 1000
                          - (r["server_timings"].get("queue_s") or 0) for r in recs)
        pre = st.median(r.get("preprocess_s", 0) for r in recs)
        print(f"  {name:28s} latency {lat:6.2f}s  server {gen:6.2f}s  transfer {extra * 1000:5.1f}ms "
              f"({100 * extra / lat:3.1f}%)  preprocess {pre * 1000:5.1f}ms")


def policy_overhead():
    print("\n== 3. routing overhead and placement choices")
    for d in run_dirs("phase2/*") + run_dirs("repeats/*"):
        recs = records(d)
        meta = json.load(open(os.path.join(d, "meta.json")))
        overhead_us = 1e6 * st.mean(r["policy_s"] for r in recs)
        print(f"  {os.path.basename(d).replace('__pipeline', ''):32s} {overhead_us:5.1f}us  {dict(meta['placement_counts'])}")


def run_path(mix, kind, agents, seed):
    if seed == 0:   # seed 0 runs come from run_nuc_phase2.sh part A/B
        label = {("dev", "static"): f"dev-fix-gGPU-pGPU-a{agents}", ("dev", "policy"): f"dev-policy-a{agents}",
                 ("new", "static"): f"new-beststatic-gGPU-pGPU-a{agents}", ("new", "policy"): f"new-policy-a{agents}"}
        return f"{ROOT}/phase2/{label[(mix, kind)]}__pipeline"
    return f"{ROOT}/repeats/rep-{mix}-{kind}-a{agents}-s{seed}__pipeline"


def paired_seeds(seeds=(0, 1, 2)):
    print("\n== 4. policy vs best static (all-GPU), paired by seed")
    print("  mix  A | thr static  thr policy  gain%      | p50 static  p50 policy  change%    | acc static/policy")
    for mix in ["dev", "new"]:
        for agents in [2, 4]:
            rows = []
            for seed in seeds:
                pair = {}
                for kind in ["static", "policy"]:
                    path = run_path(mix, kind, agents, seed)
                    s = summarize(path)
                    pair[kind] = dict(thr=json.load(open(path + "/meta.json"))["throughput_rps"],
                                      p50=s["warm_p50_s"], acc=s["acc_all"])
                rows.append(pair)
            gain = [100 * (r["policy"]["thr"] / r["static"]["thr"] - 1) for r in rows]
            lat = [100 * (r["policy"]["p50"] / r["static"]["p50"] - 1) for r in rows]
            mean = lambda kind, key: st.mean(r[kind][key] for r in rows)
            print(f"  {mix:4s} {agents} | {mean('static', 'thr'):10.3f}  {mean('policy', 'thr'):10.3f}  "
                  f"{st.mean(gain):+5.1f}+-{st.stdev(gain):3.1f} | {mean('static', 'p50'):10.2f}  "
                  f"{mean('policy', 'p50'):10.2f}  {st.mean(lat):+5.1f}+-{st.stdev(lat):3.1f} | "
                  f"{mean('static', 'acc'):.3f}/{mean('policy', 'acc'):.3f}")


if __name__ == "__main__":
    cache_check()
    overheads()
    policy_overhead()
    paired_seeds()
