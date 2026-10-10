#!/usr/bin/env python3
"""Change of the uncertainty gate and logit difference across rounds.

paper/method.tex Eq. (margin-logodds):
    r_acc-mgn  ~  p_H (1 - p_H)  *  ( logit(p_H) - logit(p_direct) )

Per kept question: p_H = pyvision pass_rate (collecting solver, k=4);
p_direct = 7B-SFT base avg@4 (fixed ruler). Logits clipped to the n=4
Laplace bounds [1/(2n), 1-1/(2n)].
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_question_distribution import PROBE, cell_xy

EPS = 1 / 8  # n=4 Laplace bound: keeps logit finite at p=0 / p=1


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


GATE_LABEL = "uncertainty gate  " + r"$p^{\mathcal{H}}(1-p^{\mathcal{H}})$"
DIFF_LABEL = ("logit difference  " +
              r"$\operatorname{logit} p^{\mathcal{H}} - \operatorname{logit} p^{\varnothing}$")

rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
for row, series in enumerate(["acc_margin", "uncertainty"]):
    for col, (name, fn) in enumerate([
        (GATE_LABEL, lambda x, y: y * (1 - y)),
        (DIFF_LABEL, lambda x, y: logit(y) - logit(x)),
    ]):
        ax = axes[row][col]
        for rnd, color in zip([1, 2, 3], ["tab:blue", "tab:green", "tab:red"]):
            x, y = cell_xy(series, rnd)
            v = fn(x, y)
            jx = rnd + rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(jx, v, s=4, alpha=0.06, color=color, rasterized=True)
            ax.scatter([rnd], [v.mean()], marker="D", s=70, color=color,
                       edgecolors="k", zorder=5)
            ax.annotate(f"{v.mean():.3f}", (rnd, v.mean()), fontsize=9,
                        fontweight="bold", color=color, zorder=6,
                        xytext=(0, 10), textcoords="offset points",
                        ha="center")
        ax.axhline(0, lw=0.8, color="gray")
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"round {r}" for r in [1, 2, 3]])
        ax.set_title(f"{series} — {name}", fontsize=11)
        if col == 0:
            ax.set_ylabel("per-question value")

fig.suptitle(
    "Eq. (margin-logodds) components per kept question, by round\n"
    r"gate = $p^{\mathcal{H}}(1-p^{\mathcal{H}})$  ·  "
    r"logit-diff = $\operatorname{logit} p^{\mathcal{H}} - "
    r"\operatorname{logit} p^{\varnothing}$  (p clipped to [1/8, 7/8])",
    fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.92])
out = f"{PROBE}/uncertainty_gate_logit_diff.png"
fig.savefig(out, dpi=140)
print("saved", out)
