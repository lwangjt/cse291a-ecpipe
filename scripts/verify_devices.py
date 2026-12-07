"""Verify where computation actually runs, and record the memory cost of resident models.

For each resident server (scripts/start_servers.sh), send one request and compare, before vs
after, three independent counters:
  - NPU busy time      /sys/class/accel/accel0/device/npu_busy_time_us   (intel_vpu driver)
  - GPU busy time      wall time minus the change in xe GT idle residency (gtidle/idle_residency_ms)
  - server CPU time    user+system CPU seconds of the server process (psutil)
A request that really runs on the NPU moves the NPU counter; one on the GPU moves GPU busy time;
one on the CPU burns many CPU-seconds in the server process (all cores). A small CPU time on
GPU/NPU servers is the host thread that feeds the device.

Usage (repo root, venv active, servers running):
  python scripts/verify_devices.py > results/nuc16/verify/devices.txt
"""
import glob
import json
import os
import subprocess
import sys
import time

import psutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecpipe.client import chat_stream, encode_image  # noqa: E402
from ecpipe.workloads import PROMPTS, load_jsonl, make_history_text  # noqa: E402

SERVERS = [  # name, port, kind
    ("ground_gpu", 8011, "vlm"), ("ground_cpu", 8012, "vlm"),
    ("planner_cpu", 8021, "llm"), ("planner_gpu", 8022, "llm"), ("planner_npu", 8023, "llm"),
]
LOGS = "results/nuc16/logs"


def read_int(path):
    try:
        return int(open(path).read().strip())
    except (OSError, ValueError):
        return None


def npu_busy_us():
    return read_int("/sys/class/accel/accel0/device/npu_busy_time_us")


def gpu_idle_ms():
    # idle residency per GT of the xe device (render GT and media GT); None if not readable
    files = sorted(glob.glob("/sys/class/drm/card*/device/tile*/gt*/gtidle/idle_residency_ms"))
    vals = [read_int(f) for f in files]
    if not vals or None in vals:
        return None, len(files)
    return vals, len(vals)


def send(port, kind):
    if kind == "vlm":
        item = load_jsonl("data/dev.jsonl", 1)[0]
        url, _, _ = encode_image(os.path.join("data", item["image"]), 250000)
        msgs = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": PROMPTS["structured"].format(instruction=item["instruction"])}]}]
        return chat_stream(f"http://127.0.0.1:{port}/v1", "vlm", msgs, 64, timeout=600)
    msgs = [{"role": "user", "content": f"History:\n{make_history_text(2000, 0)}\n\n"
             "Decide the next action. Answer in one short sentence."}]
    return chat_stream(f"http://127.0.0.1:{port}/v1", "planner", msgs, 48, timeout=600)


def main():
    print("== counters available:",
          f"npu_busy={'yes' if npu_busy_us() is not None else 'no'}",
          f"gpu_idle={'yes (%d GTs)' % gpu_idle_ms()[1] if gpu_idle_ms()[0] is not None else 'no'}")
    print(f"{'server':12s} {'ok':3s} {'wall_s':>7s} {'npu_busy_s':>10s} {'gpu_busy_s':>10s} "
          f"{'server_cpu_s':>12s}")
    total_rss = 0
    for name, port, kind in SERVERS:
        pid = int(open(f"{LOGS}/resident_{name}.pid").read())
        proc = psutil.Process(pid)
        total_rss += proc.memory_info().rss
        time.sleep(2)                                     # let counters settle
        n0, (g0, _), c0 = npu_busy_us(), gpu_idle_ms(), sum(proc.cpu_times()[:2])
        t0 = time.time()
        r = send(port, kind)
        wall = time.time() - t0
        n1, (g1, _), c1 = npu_busy_us(), gpu_idle_ms(), sum(proc.cpu_times()[:2])
        npu_s = (n1 - n0) / 1e6 if None not in (n0, n1) else float("nan")
        # GPU busy = wall time not spent idle, per GT; report the busiest GT (the render GT)
        if g0 is not None and g1 is not None:
            gpu_s = max(max(0.0, wall - (b - a) / 1000) for a, b in zip(g0, g1))
        else:
            gpu_s = float("nan")
        print(f"{name:12s} {str(r['ok'])[0]:3s} {wall:7.2f} {npu_s:10.2f} {gpu_s:10.2f} {c1 - c0:12.2f}")

    print(f"\n== total RSS of the 5 resident servers: {total_rss / 2**30:.1f} GiB")
    print("== free -m with all 5 models resident:")
    print(subprocess.run(["free", "-m"], capture_output=True, text=True).stdout)
    info = {n: json.load(open(f)) for n, f in
            [(os.path.basename(f), f) for f in glob.glob("results/nuc16/profiles/server_*.json")]}
    print("== model load/compile times from the profile runs (s):")
    for n, d in sorted(info.items()):
        dd = d["data"][0]
        print(f"   {n:28s} {dd['device']}  load_s={dd['load_s']}")


if __name__ == "__main__":
    main()
