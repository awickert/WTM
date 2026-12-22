#!/usr/bin/env python3
"""Wall time against ranks for the Minneopa 30 m run to equilibrium on Agate (agate_scaling.txt).

Usage: agate_scaling.py <out stem>
Black line: one whole node. Open gray circles: runs on shared nodes, lake units given to ranks as before.
Black squares, dashed: the same shared node as its neighbors, lake units given by catchment. Dotted: the time
of the whole-node run on one rank divided by the ranks.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.expanduser("~/.claude/skills/wickert-figures/scripts"))
try:
    from figstyle import use_style
    from figcheck import check_figure
except ImportError:
    use_style = lambda: None
    check_figure = None

here = os.path.dirname(os.path.abspath(__file__))
rows = [l.split() for l in open(os.path.join(here, "agate_scaling.txt")) if l.strip() and not l.startswith("#")]
pick = lambda kind, owners: sorted((int(r[5]), float(r[6])) for r in rows if r[2] == kind and r[4] == owners)
whole, shared, catch = pick("whole", "cells"), pick("shared", "cells"), pick("shared", "catchment")

use_style()
fig, ax = plt.subplots(figsize=(5.2, 4.0))
ax.set_xscale("log", base=2); ax.set_yscale("log")
n = np.array([1.0, 64.0])
ideal = whole[0][1] / n
ax.plot(n, ideal, color="0.45", lw=1.2, ls=":")
ax.plot(*zip(*shared), ls="none", marker="o", ms=6, mfc="white", mec="0.45", mew=1.4)
ax.plot(*zip(*whole), color="k", lw=2.6, marker="o", ms=5)
ax.plot(*zip(*catch), color="k", lw=1.6, ls="--", marker="s", ms=5.5)
ax.set_xlim(0.8, 80); ax.set_ylim(15, 2000)
ax.set_xticks([1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
ax.set_yticks([20, 50, 100, 200, 500, 1000, 2000]); ax.set_yticklabels(["20", "50", "100", "200", "500", "1000", "2000"])
ax.minorticks_off()
ax.set_xlabel("Ranks", fontweight="bold"); ax.set_ylabel("Wall time [s]", fontweight="bold")
def label(xa, ya, xb, yb, at, text, side, gap=7, **kw):
    """Text parallel to the segment (xa, ya)-(xb, yb) on the page, at the fraction `at` along it, `gap` points off it."""
    pa, pb = ax.transData.transform((xa, ya)), ax.transData.transform((xb, yb))
    ang = np.arctan2(pb[1] - pa[1], pb[0] - pa[0])
    mid = pa + at * (pb - pa) + side * gap * fig.dpi / 72.0 * np.array([-np.sin(ang), np.cos(ang)])
    x, y = ax.transData.inverted().transform(mid)
    ax.text(x, y, text, rotation=np.degrees(ang), rotation_mode="anchor", ha="center", va="center", **kw)
fig.canvas.draw()
label(1, whole[0][1], 2, whole[1][1], 0.9, "one whole node", +1, gap=9, fontweight="bold")
label(n[0], ideal[0], n[1], ideal[1], 0.62, "one rank's time / ranks", -1, gap=8, color="0.35")
label(catch[0][0], catch[0][1], catch[2][0], catch[2][1], 0.5, "lake units by catchment", -1, gap=9)
ax.text(18.5, 640, "shared nodes", color="0.35", ha="left", va="center")
if check_figure:
    for line in check_figure(fig) or []: print(line)
for ext in ("png", "pdf"): fig.savefig(f"{sys.argv[1]}.{ext}", dpi=200, bbox_inches="tight")
