#!/usr/bin/env python3
"""Plot the per-round transition of the proposed-question distribution.

Each subplot (series x round) is the kept solver-training questions of that
round on the plane:
  x = direct-mode accuracy (7B-SFT base, avg@4, temp 1.0)  -- fixed ruler
  y = tool-mode (pyvision) accuracy (the run's own served solver at
      collection time, filter_k=4)                          -- collection read

Points sit on a quarter grid (k=4 both axes), so we draw a count-sized
bubble per (x, y) cell, the y=x diagonal, and the [0.25, 0.75] collection
band edges on y.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

ROOT = "/root/slime-rzero"
PROBE = f"{ROOT}/evals/probe_direct_difficulty"
RUNS = {
    "acc_margin": f"{ROOT}/checkpoints/rzero-v2-qwen3vl4b-sft-pyvision-official-acc-margin-3r-pyvisionpool",
    "uncertainty": f"{ROOT}/checkpoints/rzero-v2-qwen3vl4b-sft-pyvision-official-uncertainty-3r-pyvisionpool",
}
PROBE_PREFIX = {"acc_margin": "", "uncertainty": "unc_"}
GRID = [0.0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0]


def cell_xy(series, rnd):
    base = RUNS[series]
    m = json.load(open(f"{base}/data/metrics/round_{rnd}.json"))
    kept = [e["pass_rate"] for e in m["per_mcq"] if e["kept"]]
    with open(f"{PROBE}/{PROBE_PREFIX[series]}base_x_r{rnd}.jsonl") as f:
        f.readline()  # aggregate line
        direct = [json.loads(l)["pass_rate"] for l in f]
    assert len(kept) == len(direct), (len(kept), len(direct))
    return np.array(direct), np.array(kept)


fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), sharex=True, sharey=True)
for row, series in enumerate(["acc_margin", "uncertainty"]):
    for col, rnd in enumerate([1, 2, 3]):
        ax = axes[row][col]
        x, y = cell_xy(series, rnd)
        # bubble counts per grid cell
        counts = {}
        for xi, yi in zip(x, y):
            key = (round(float(xi), 4), round(float(yi), 4))
            counts[key] = counts.get(key, 0) + 1
        xs = [k[0] for k in counts]
        ys = [k[1] for k in counts]
        ss = [counts[k] * 3 for k in counts]
        ax.scatter(xs, ys, s=ss, alpha=0.45, color="tab:blue",
                   edgecolors="tab:blue", linewidths=0.5)
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="gray", zorder=0)
        for b in (0.25, 0.75):
            ax.axhline(b, ls=":", lw=1, color="tab:red", alpha=0.7, zorder=0)
        # mean marker
        ax.scatter([x.mean()], [y.mean()], marker="X", s=120,
                   color="tab:orange", edgecolors="k", zorder=5)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_title(f"{series} — round {rnd}", fontsize=12)
        if col == 0:
            ax.set_ylabel(r"$\pi_\theta^{\mathcal{H}}(y|x,I)$  (tool acc)", fontsize=12)
        if row == 1:
            ax.set_xlabel(r"$\pi_\theta^{\varnothing}(y|x,I)$  (direct acc)", fontsize=12)
        ax.text(0.03, 0.97,
                f"mean=({x.mean():.3f}, {y.mean():.3f})",
                transform=ax.transAxes, fontsize=9, va="top", color="tab:orange")

fig.suptitle(
    "Proposed-question distribution per round (kept solver-training MCQs)\n"
    "x: direct acc, 7B-SFT base avg@4  ·  y: pyvision acc, collecting solver (k=4)  ·  "
    "bubble size = #questions  ·  red dotted = collection band [0.25, 0.75]",
    fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = f"{PROBE}/question_distribution_transition.png"
fig.savefig(out, dpi=140)
print("saved", out)
