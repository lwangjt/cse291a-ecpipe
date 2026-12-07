"""Multi-agent pipeline runner with fixed or profile-driven stage placement (Phase 2).

K agents run at the same time. Each agent repeatedly takes the next step from a shared
workload and runs it: preprocess -> planner -> grounding. Before each stage, a Router picks
the device:

  fixed    : always the same device per stage (the static placements we compare against)
  profile  : the device with the lowest predicted finish time =
             predicted work already queued on that device + predicted time of this request,
             where predictions come from the measured per-device profiles (lookup table with
             linear interpolation over input size). Devices with no profile entry
             (unsupported) are never chosen.

The GPU is one physical device shared by grounding and planner servers, so the router keeps
one queue estimate per physical device, not per server.

Output: <out-dir>/<label>__pipeline/{records.jsonl, meta.json}, readable by ecpipe.analyze.

Example:
  python -m ecpipe.multiagent --mix dev --agents 2 --steps 24 --policy fixed \
      --ground-device GPU --planner-device NPU --label fix-gG-pN-a2 --out-dir results/nuc16/phase2
"""
import argparse
import json
import os
import random
import threading
import time
from collections import Counter, defaultdict

from .client import chat_stream, encode_image
from .sysmon import Monitor, capture_env
from .workloads import PROMPTS, load_jsonl, make_history_text, parse_output, score

# one resident server per (stage, device); started by scripts/start_servers.sh
SERVERS = {
    ("grounding", "GPU"): "http://127.0.0.1:8011/v1",
    ("grounding", "CPU"): "http://127.0.0.1:8012/v1",
    ("planner", "CPU"): "http://127.0.0.1:8021/v1",
    ("planner", "GPU"): "http://127.0.0.1:8022/v1",
    ("planner", "NPU"): "http://127.0.0.1:8023/v1",
}

# workload mixes: dev is used to pick the best static placement, new is held out
MIXES = {
    "dev": dict(data="data/dev.jsonl", pixels=[250000, 500000], ctx=[500, 2000, 4000]),
    "new": dict(data="data/eval.jsonl", pixels=[125000, 500000], ctx=[2000, 4000]),
}


class Router:
    def __init__(self, policy, fixed, table):
        self.policy = policy
        self.fixed = fixed            # {"grounding": "GPU", "planner": "NPU"} for policy=fixed
        self.table = table            # {"grounding": {"GPU": {"125000": 1.2, ...}}, "planner": {...}}
        self.lock = threading.Lock()
        self.queued = defaultdict(float)   # physical device -> predicted seconds of work in flight

    def predict(self, stage, device, size):
        """Predicted service time (s) from the profile table, or None if unsupported."""
        points = self.table.get(stage, {}).get(device)
        if not points:
            return None
        xs = sorted(int(k) for k in points)
        ys = [points[str(x)] for x in xs]
        if size > xs[-1]:
            return None            # larger than anything that worked on this device: unsupported
        if len(xs) == 1:
            return ys[0]
        # linear interpolation (and extrapolation below the smallest measured size)
        for i in range(len(xs) - 1):
            if size <= xs[i + 1] or i == len(xs) - 2:
                x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
                return max(0.0, y0 + (y1 - y0) * (size - x0) / (x1 - x0))

    def choose(self, stage, size):
        t0 = time.perf_counter()
        with self.lock:
            if self.policy == "fixed":
                device = self.fixed[stage]
                est = self.predict(stage, device, size) or 0.0
            else:
                best = None
                for (st, device), _ in SERVERS.items():
                    if st != stage:
                        continue
                    est = self.predict(stage, device, size)
                    if est is None:
                        continue
                    finish = self.queued[device] + est
                    if best is None or finish < best[0]:
                        best = (finish, device, est)
                _, device, est = best
            self.queued[device] += est
        return device, est, time.perf_counter() - t0

    def release(self, device, est):
        with self.lock:
            self.queued[device] = max(0.0, self.queued[device] - est)


def run_step(router, step, data_root, seed):
    item, pixels, ctx = step["item"], step["pixels"], step["ctx"]
    rec = dict(sample_id=item["id"], pixels=pixels, ctx_tokens=ctx, ok=False, error=None,
               stage_times={}, devices={}, policy_s=0.0, queue_s={})
    t_all = time.perf_counter()

    # preprocess (always on CPU)
    t = time.perf_counter()
    url, sent, orig = encode_image(os.path.join(data_root, item["image"]), pixels)
    rec["stage_times"]["preprocess"] = time.perf_counter() - t

    # planner
    device, est, decide_s = router.choose("planner", ctx)
    rec["devices"]["planner"], rec["policy_s"] = device, rec["policy_s"] + decide_s
    hist = make_history_text(ctx, seed + step["idx"])
    msgs = [{"role": "user", "content":
             f"You control a computer.\nHistory:\n{hist}\n\nGoal: {item['instruction']}\n"
             "Describe in one short sentence the UI element to interact with next."}]
    r = chat_stream(SERVERS[("planner", device)], "planner", msgs, 48, timeout=600)
    router.release(device, est)
    rec["stage_times"]["planner"] = r["latency_s"]
    rec["queue_s"]["planner"] = (r.get("server_timings") or {}).get("queue_s")
    if not r["ok"]:
        rec["error"] = f"planner@{device}: {r['error']}"
        rec["latency_s"] = time.perf_counter() - t_all
        return rec

    # grounding (gold instruction, so cost is not mixed with planner quality)
    device, est, decide_s = router.choose("grounding", pixels)
    rec["devices"]["grounding"], rec["policy_s"] = device, rec["policy_s"] + decide_s
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": PROMPTS["structured"].format(instruction=item["instruction"])}]}]
    r2 = chat_stream(SERVERS[("grounding", device)], "vlm", msgs, 64, timeout=600)
    router.release(device, est)
    rec["stage_times"]["grounding"] = r2["latency_s"]
    rec["grounding_ttft_s"] = r2["ttft_s"]
    rec["queue_s"]["grounding"] = (r2.get("server_timings") or {}).get("queue_s")
    if not r2["ok"]:
        rec["error"] = f"grounding@{device}: {r2['error']}"
        rec["latency_s"] = time.perf_counter() - t_all
        return rec

    pt, kind = parse_output(r2["text"], "pixel", orig, sent)
    rec["hit"], rec["dist_px"] = score(pt, item["bbox"])
    rec["parsed"], rec["kind"], rec["ok"] = pt is not None, kind, True
    rec["latency_s"] = time.perf_counter() - t_all
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mix", choices=list(MIXES), required=True)
    p.add_argument("--agents", type=int, default=1, help="concurrent agents")
    p.add_argument("--steps", type=int, default=20, help="total steps across all agents")
    p.add_argument("--policy", choices=["fixed", "profile"], required=True)
    p.add_argument("--ground-device", choices=["GPU", "CPU"], default="GPU")
    p.add_argument("--planner-device", choices=["CPU", "GPU", "NPU"], default="GPU")
    p.add_argument("--table", default="results/nuc16/profile_table.json")
    p.add_argument("--label", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--server-pid", type=int, action="append", default=[])
    p.add_argument("--out-dir", default="results/nuc16/phase2")
    a = p.parse_args()

    mix = MIXES[a.mix]
    items = load_jsonl(mix["data"])
    rng = random.Random(a.seed)
    steps = [dict(idx=i, item=items[i % len(items)], pixels=rng.choice(mix["pixels"]),
                  ctx=rng.choice(mix["ctx"])) for i in range(a.steps)]

    table = json.load(open(a.table)) if os.path.exists(a.table) else {}
    if a.policy == "profile" and not table:
        raise SystemExit(f"profile policy needs {a.table} (run scripts/build_profile_table.py)")
    router = Router(a.policy, {"grounding": a.ground_device, "planner": a.planner_device}, table)

    recs, next_step, lock = [], [0], threading.Lock()

    def agent(agent_id):
        while True:
            with lock:
                if next_step[0] >= len(steps):
                    return
                step = steps[next_step[0]]
                next_step[0] += 1
            r = run_step(router, step, a.data_root, a.seed)
            r.update(label=a.label, stage="pipeline", agent=agent_id, idx=step["idx"], **{"pass": 0},
                     phase="first" if step["idx"] == 0 else "warm")
            with lock:
                recs.append(r)
                done = len(recs)
            print(f"[{done}/{len(steps)}] agent {agent_id} P@{r['devices'].get('planner')} "
                  f"G@{r['devices'].get('grounding')} ok={r['ok']} {r['latency_s']:.1f}s", flush=True)

    with Monitor(pids=a.server_pid) as mon:
        t0 = time.perf_counter()
        threads = [threading.Thread(target=agent, args=(k,)) for k in range(a.agents)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0

    out = os.path.join(a.out_dir, f"{a.label}__pipeline")
    os.makedirs(out, exist_ok=True)
    recs.sort(key=lambda r: r["idx"])
    with open(os.path.join(out, "records.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    choices = Counter(f"P@{r['devices'].get('planner')}/G@{r['devices'].get('grounding')}" for r in recs)
    meta = dict(args=vars(a), mix=mix, env=capture_env(), monitor=mon.summary(), wall_s=wall,
                n_requests=len(recs), throughput_rps=len(recs) / wall, placement_counts=choices)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    ok = sum(r["ok"] for r in recs)
    print(f"[{a.label}] {ok}/{len(recs)} steps ok, wall {wall:.1f}s, "
          f"{len(recs) / wall:.3f} steps/s, placements {dict(choices)} -> {out}")


if __name__ == "__main__":
    main()
