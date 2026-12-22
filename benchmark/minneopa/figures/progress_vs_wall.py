#!/usr/bin/env python3
"""How far each model is from its own final state, against wall time: the current model and v2.0.1 on one rank.

Usage: progress_vs_wall.py <directory with agate_n1.out, long.txt, long_line_times.txt> <out stem>
The Minneopa 30 m run from a saturated start, on Agate (2026-12-22). THE TWO MEASURES ARE NOT THE SAME QUANTITY,
because the two logs do not hold a common one at every step:
  current model: stored water volume, from the BUDGETTRACE lines (d_stor_state summed), against its value at the
                 end of the run; wall time from the STEPTIME lines.
  v2.0.1:        the sum of water table depth over the land cells, from its log (Total_wtd_change summed; checked
                 against its snapshot at cycle 522), against its mean over cycles 300 and later; wall time from
                 the time each log line appeared.
Each is shown as a share of that model's own whole change from start to end. Writes <out stem>.txt with both series.
"""
import os, re, sys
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

src, stem = sys.argv[1], sys.argv[2]
get = lambda line, key: float(re.search(key + r"=(\S+)", line).group(1))
out = open(os.path.join(src, "agate_n1.out"), errors="replace").read().splitlines()
wall_c = np.array([get(l, "since_first_step") for l in out if l.startswith("STEPTIME")])
V = np.cumsum([get(l, "d_stor_state") for l in out if l.startswith("BUDGETTRACE")])
left_c = 100.0 * np.abs(V - V[-1]) / abs(V[-1])

times = [l.split() for l in open(os.path.join(src, "long_line_times.txt"))]
t_first = float(times[0][0])
at = {l[1]: float(l[0]) - t_first for l in times if len(l) > 2 and l[1].isdigit()}
rows = [l.split() for l in open(os.path.join(src, "long.txt")) if l[:1].isdigit()]
rows = [r for r in rows if r[0] in at]        # the two files were copied a moment apart while the run went on
cyc = np.array([int(r[0]) for r in rows])
S = np.cumsum([float(r[1]) for r in rows])
end = S[cyc >= 300].mean()
wall_v = np.array([at[str(c)] for c in cyc])
left_v = 100.0 * np.abs(S - end) / abs(end)

with open(stem + ".txt", "w") as f:
    f.write("# model  step_or_cycle  wall_s  share_of_own_whole_change_still_to_go_percent\n")
    for i in range(len(wall_c)): f.write("current %d %.3f %.6e\n" % (i + 1, wall_c[i], left_c[i]))
    for i in range(len(cyc)): f.write("v2.0.1 %d %.3f %.6e\n" % (cyc[i], wall_v[i], left_v[i]))

XMAX, FLOOR = 1400.0, 1e-7
keep_c = left_c > FLOOR                       # the last steps are at the end state itself
keep_v = wall_v <= XMAX
use_style()
fig, ax = plt.subplots(figsize=(5.4, 4.0))
ax.set_yscale("log")
ax.plot(wall_v[keep_v], left_v[keep_v], color="0.5", lw=2.2)
ax.plot(wall_c[keep_c], left_c[keep_c], color="k", lw=2.6, marker="o", ms=3.5)
ax.set_xlim(0, XMAX); ax.set_ylim(FLOOR, 300)
ax.set_xlabel("Wall time on one rank [s]", fontweight="bold")
ax.set_ylabel("Still to go to its own final state [%]", fontweight="bold")
ax.set_yticks([100, 1, 1e-2, 1e-4, 1e-6]); ax.set_yticklabels(["100", "1", "0.01", "0.0001", "0.000001"])
ax.minorticks_off()
ax.text(900, 3e-2, "v2.0.1", color="0.35", ha="left", va="center")
ax.text(560, 1.2e-5, "current model", color="k", fontweight="bold", ha="left", va="center")
if check_figure:
    for line in check_figure(fig) or []: print(line)
for ext in ("png", "pdf"): fig.savefig(f"{stem}.{ext}", dpi=200, bbox_inches="tight")
