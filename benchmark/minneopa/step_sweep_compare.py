#!/usr/bin/env python3
"""The step length's error beside the stopping rule's error: the water tables of agate_step_sweep.sbatch.

    python3 benchmark/minneopa/step_sweep_compare.py <runs dir, rule off and on> [<runs dir of a second build>] [mask.tif]

Reads band 1 (water_table, m) of <dir>/step_dt<DT>_D<D>_<n>_<t>yr.tif on land cells (mask == 1).
  step:  D=0 at this step against D=0 at the shortest step present (the reference), same simulated time
  rule:  D=1e-5 against D=0 at the same step and time, for each runs dir given
Each entry: max |difference| / median |difference| in meters.
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

args = sys.argv[1:]
MASK = args.pop() if args[-1].endswith(".tif") else os.path.join(os.path.dirname(__file__), "inputs_3600", "minneopa_t0_mask.tif")
DIRS = args
land = rasterio.open(MASK).read(1) == 1


def table(d, dt, D, t):
    p = glob.glob(os.path.join(d, f"step_dt{dt}_D{D}_*_{t}yr.tif"))
    return rasterio.open(p[0]).read(1)[land].astype(np.float64) if p else None


def cell(a, b):
    if a is None or b is None:
        return f"{'absent':>21}"
    d = np.abs(a - b)
    return f"{d.max():9.2e} / {np.median(d):9.2e}"


dts = sorted({int(re.search(r"step_dt(\d+)_D0_", p).group(1)) for p in glob.glob(os.path.join(DIRS[0], "step_dt*_D0_*.tif"))})
print(f"mask: {MASK} ({land.sum()} land cells)\nreference for the step's error: D=0 at dt = {dts[0]} s ({dts[0] / 31536000:g} yr), in {DIRS[0]}")
for i, d in enumerate(DIRS):
    print(f"rule[{i}]: D=1e-5 in {d} against D=0 in {DIRS[0]}")
print("entries: max |d| / median |d| [m]")
print(" step [yr]  time [yr]   step (against the reference)   " + "   ".join(f"rule[{i}]               " for i in range(len(DIRS))))
for dt in dts:
    for t in (2, 4, 6, 8, 10, 12):
        off = table(DIRS[0], dt, "0", t)
        row = [cell(off, table(DIRS[0], dts[0], "0", t)) if dt != dts[0] else f"{'(the reference)':>21}"]
        row += [cell(table(d, dt, "1e-5", t), off) for d in DIRS]
        print(f"{dt / 31536000:>10g} {t:>10}   {row[0]:>28}   " + "   ".join(row[1:]))
