#!/usr/bin/env python3
"""KDE version of the per-round proposed-question distribution plot.

Same data and axes as plot_question_distribution.py; the quarter-grid points
are jittered (uniform +-0.04) and smoothed with a 2D gaussian KDE so the
density reads as a continuous cloud. Dashed y=x diagonal; red dotted lines =
collection band [0.25, 0.75] on the tool axis.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from plot_question_distribution import RUNS, PROBE, PROBE_PREFIX, cell_xy

JITTER = 0.02
BW = 0.5  # fully merged single-lobe look (user-directed)


def kde_grid(x, y, rng):
    xj = x + rng.uniform(-JITTER, JITTER, len(x))
    yj = y + rng.uniform(-JITTER, JITTER, len(y))
    kde = gaussian_kde(np.vstack([xj, yj]), bw_method=BW)
    gx = np.linspace(-0.03, 1.03, 220)
    gz = kde(np.vstack(np.meshgrid(gx, gx)).reshape(2, -1)).reshape(220, 220)
    return gx, gz


rng = np.random.default_rng(42)
fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), sharex=True, sharey=True)
for row, series in enumerate(["acc_margin", "uncertainty"]):
    for col, rnd in enumerate([1, 2, 3]):
        ax = axes[row][col]
        x, y = cell_xy(series, rnd)
        gx, gz = kde_grid(x, y, rng)
        ax.contourf(gx, gx, gz, levels=12, cmap="viridis", alpha=0.85)
        ax.contour(gx, gx, gz, levels=6, colors="white", linewidths=0.4, alpha=0.6)
        # mark the KDE mode(s): global max, then a second local max at least
        # 0.35 away in x or y (suppress the neighborhood), if it reaches 60%
        # of the peak density
        work = gz.copy()
        centers = []
        for k in range(2):
            iy, ix = np.unravel_index(work.argmax(), work.shape)
            cx, cy, dens = gx[ix], gx[iy], work[iy, ix]
            if k == 1 and dens < 0.6 * centers[0][2]:
                break
            centers.append((cx, cy, dens))
            ax.scatter([cx], [cy], marker="o", s=90, color="red",
                       edgecolors="white", linewidths=1.2, zorder=6)
            ax.annotate(f"({cx:.2f}, {cy:.2f})", (cx, cy), fontsize=9,
                        color="red", fontweight="bold", zorder=6,
                        xytext=(6, -14), textcoords="offset points")
            mask = (np.abs(gx[None, :] - cx) > 0.35) | (np.abs(gx[:, None] - cy) > 0.35)
            work = work * mask
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="gray", zorder=3)
        for b in (0.25, 0.75):
            ax.axhline(b, ls=":", lw=1, color="red", alpha=0.8, zorder=3)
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
        ax.text(0.03, 0.97, f"mean=({x.mean():.3f}, {y.mean():.3f})",
                transform=ax.transAxes, fontsize=9, va="top", color="tab:orange")

fig.suptitle(
    "Proposed-question distribution per round — KDE over kept solver-training MCQs\n"
    "x: direct acc, 7B-SFT base avg@4  ·  y: pyvision acc, collecting solver (k=4)  ·  "
    "red dotted = collection band [0.25, 0.75]",
    fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = f"{PROBE}/question_distribution_transition_kde_bw05.png"
fig.savefig(out, dpi=140)
print("saved", out)
