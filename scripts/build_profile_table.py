"""Build the placement policy's lookup table from the per-device profile runs.

Reads results/nuc16/profiles/<label>__<stage>/ produced by scripts/run_nuc_profiles.sh, with
labels like nuc-gpu-ground-500k and nuc-npu-planner-ctx2000, and writes the warm median
latency per (stage, device, input size):

  {"grounding": {"GPU": {"125000": 1.1, "250000": 1.6, "500000": 2.4}, "CPU": {...}},
   "planner":   {"CPU": {"500": 0.9, ...}, "GPU": {...}, "NPU": {...}}}

A (stage, device, size) whose run failed (any failed request) is left out, so the policy
never routes to an unsupported configuration.

Usage: python scripts/build_profile_table.py [--profiles results/nuc16/profiles]
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecpipe.analyze import summarize  # noqa: E402

LABEL = re.compile(r"nuc-(cpu|gpu|npu)-(ground|planner)-(?:(\d+)k|ctx(\d+))$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profiles", default="results/nuc16/profiles")
    p.add_argument("--out", default="results/nuc16/profile_table.json")
    a = p.parse_args()

    table = {"grounding": {}, "planner": {}}
    for rec_file in sorted(glob.glob(f"{a.profiles}/*/records.jsonl")):
        row = summarize(os.path.dirname(rec_file))
        m = LABEL.match(row["label"])
        if not m:
            continue
        device = m.group(1).upper()
        stage = "grounding" if m.group(2) == "ground" else "planner"
        size = int(m.group(3)) * 1000 if m.group(3) else int(m.group(4))
        status = "ok"
        if row["failed"] > 0 or row["warm_p50_s"] != row["warm_p50_s"]:   # NaN check
            status = f"excluded ({row['failed']}/{row['n']} failed)"
        else:
            table[stage].setdefault(device, {})[str(size)] = round(row["warm_p50_s"], 4)
        print(f"{stage:9s} {device} {size:>7}  p50={row['warm_p50_s']:.3f}s  {status}")

    json.dump(table, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
