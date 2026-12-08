"""Figures for the final report, drawn from the raw results.

  reports/figures/fig_profiles.{png,pdf}   device profiles (grounding vs pixels, planner vs context)
  reports/figures/fig_placement.{png,pdf}  fixed placements vs policy; paired gain over 3 seeds

Usage (repo root): python scripts/make_figures.py
"""
import glob
import json
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecpipe.analyze import summarize  # noqa: E402

ROOT = "results/nuc16"
OUT = "reports/figures"
# one color and marker per device, fixed order; colorblind-checked; every line is also labeled
COLOR = {"CPU": "#257de0", "GPU": "#f47230", "NPU": "#00b894", "Policy": "#f2a600"}
MARKER = {"CPU": "o", "GPU": "s", "NPU": "^", "Policy": "D"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6})


def throughput(run_dir):
    return json.load(open(os.path.join(run_dir, "meta.json")))["throughput_rps"]


def line(ax, x, y, key, label=None, dashed=False):
    ax.plot(x, y, color=COLOR[key], marker=MARKER[key], lw=2, ls="--" if dashed else "-",
            ms=5 if dashed else 6, mec="white", mew=1, label=label, zorder=3 if dashed else 2)


def fig_profiles():
    rows = {}
    for f in glob.glob(f"{ROOT}/profiles/*/records.jsonl"):
        s = summarize(os.path.dirname(f))
        rows[s["label"]] = s

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    pixels = [125, 250, 500]
    for dev in ["CPU", "GPU"]:
        y = [rows[f"nuc-{dev.lower()}-ground-{p}k"]["warm_p50_s"] for p in pixels]
        line(a, pixels, y, dev)
        a.annotate(dev, (pixels[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color="#333")
        for p, yy in zip(pixels, y):
            acc = rows[f"nuc-{dev.lower()}-ground-{p}k"]["acc_all"]
            a.annotate(f"acc {acc:.2f}", (p, yy), xytext=(0, 7), textcoords="offset points",
                       ha="center", fontsize=6.5, color="#666")
    a.set_xlabel("Screenshot pixel budget (thousands)")
    a.set_ylabel("Warm p50 latency (s)")
    a.set_title("(a) Grounding (NPU: unsupported)", fontsize=8, loc="left")
    a.set_xticks(pixels)
    a.set_xlim(100, 580)
    a.set_ylim(0, 13)

    contexts = [500, 2000, 4000]
    for dev in ["CPU", "GPU", "NPU"]:
        y = [rows[f"nuc-{dev.lower()}-planner-ctx{c}"]["warm_p50_s"] for c in contexts]
        line(b, contexts, y, dev)
        b.annotate(dev, (contexts[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color="#333")
    b.set_yscale("log")
    b.set_xlabel("Planner context length (tokens)")
    b.set_ylabel("Warm p50 latency (s, log)")
    b.set_title("(b) Planner (48 output tokens)", fontsize=8, loc="left")
    b.set_xticks(contexts)
    b.set_xlim(200, 4700)
    save(fig, "fig_profiles")


def run_path(mix, kind, agents, seed):
    if seed == 0:
        label = {("dev", "static"): f"dev-fix-gGPU-pGPU-a{agents}", ("dev", "policy"): f"dev-policy-a{agents}",
                 ("new", "static"): f"new-beststatic-gGPU-pGPU-a{agents}", ("new", "policy"): f"new-policy-a{agents}"}
        return f"{ROOT}/phase2/{label[(mix, kind)]}__pipeline"
    return f"{ROOT}/repeats/rep-{mix}-{kind}-a{agents}-s{seed}__pipeline"


def fig_placement():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    agents = [1, 2, 4]
    for key, name, pattern, dashed in [("GPU", "Fixed: all GPU (best static)", "dev-fix-gGPU-pGPU-a{}", False),
                                       ("CPU", "Fixed: planner CPU", "dev-fix-gGPU-pCPU-a{}", False),
                                       ("NPU", "Fixed: planner NPU", "dev-fix-gGPU-pNPU-a{}", False),
                                       ("Policy", "Profile policy", "dev-policy-a{}", True)]:
        y = [throughput(f"{ROOT}/phase2/{pattern.format(k)}__pipeline") for k in agents]
        line(a, agents, y, key, label=name, dashed=dashed)
    a.set_xticks(agents)
    a.set_xlabel("Concurrent agents")
    a.set_ylabel("Throughput (steps/s)")
    a.set_ylim(0, 0.45)
    a.set_title("(a) Dev mix, seed 0: fixed placements vs policy", fontsize=8, loc="left")
    a.legend(frameon=False, fontsize=6.5, loc="center right")

    conditions = [("dev", 2), ("dev", 4), ("new", 2), ("new", 4)]
    means, sds = [], []
    for mix, k in conditions:
        gains = [100 * (throughput(run_path(mix, "policy", k, s)) / throughput(run_path(mix, "static", k, s)) - 1)
                 for s in range(3)]
        means.append(st.mean(gains))
        sds.append(st.stdev(gains))
    x = list(range(len(conditions)))
    b.bar(x, means, width=0.55, color=COLOR["Policy"], yerr=sds, capsize=3,
          error_kw={"elinewidth": 1, "ecolor": "#555"})
    for i, (m, sd) in enumerate(zip(means, sds)):
        b.annotate(f"+{m:.1f}%", (i, m + sd), xytext=(0, 3), textcoords="offset points",
                   ha="center", fontsize=7, color="#333")
    b.axhline(0, color="#9c9c9c", lw=0.8)
    b.set_xticks(x)
    b.set_xticklabels([f"{m}\n{k} agents" for m, k in conditions])
    b.set_ylabel("Throughput gain vs best static (%)")
    b.set_ylim(0, 9.5)
    b.grid(axis="x", visible=False)
    b.set_title("(b) Paired gain, mean ± std over 3 seeds", fontsize=8, loc="left")
    save(fig, "fig_placement")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=300)
    fig.savefig(f"{OUT}/{name}.pdf")
    print(f"-> {OUT}/{name}.png / .pdf")


if __name__ == "__main__":
    fig_profiles()
    fig_placement()
