#!/usr/bin/env python3
"""How many cells still move water at each solver iteration: reads the ITERTRACE lines of a run made with
output.trace.water_step (and STEPTIME, from output.trace.timing, to tell the steps apart).

    python3 benchmark/minneopa/itertrace_cells.py <run.out> <land cells>

moving_X of an iteration: the cells whose water moved by more than X meters between two iterates.
Printed, for groups of ten steps: the iterations, then for each X the median count of moving cells per iteration
and the sum of the counts as a share of (iterations x land cells), which is the share of cell visits an
evaluation confined to the moving cells would make (their surroundings not counted).
"""
import re
import sys

import numpy as np

OUT, LAND = sys.argv[1], int(sys.argv[2])
KEYS = ["1e-2", "1e-3", "1e-4", "1e-5", "1e-6", "1e-7", "1e-8"]
rows, step = [], 1
for line in open(OUT, errors="replace"):
    if line.startswith("ITERTRACE"):
        rows.append([step] + [int(re.search(rf"moving_{k}=(\d+)", line).group(1)) for k in KEYS])
    elif line.startswith("STEPTIME"):
        step += 1
a = np.array(rows)
print(f"file: {OUT}\nland cells: {LAND}; iterations: {len(a)}; steps: {a[:, 0].max()}")
print("steps   iterations | " + " | ".join(f"> {k} m: median, share" for k in KEYS[1:]))
groups = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 99), (1, 99)]
for lo, hi in groups:
    g = a[(a[:, 0] >= lo) & (a[:, 0] <= hi)]
    cols = [f"{int(np.median(g[:, i])):>8d}, {100.0 * g[:, i].sum() / (len(g) * LAND):5.2f} %" for i in range(2, 8)]
    print(f"{lo:>2}-{min(hi, a[:, 0].max()):<3} {len(g):>10} | " + " | ".join(cols))
