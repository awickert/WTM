#!/usr/bin/env python3
"""v2.0.1 beside the current model on Minneopa at 30 m, from a saturated start, at the same simulated times.

    python3 benchmark/minneopa/v201_decades_compare.py <v2.0.1 results dir> <current runs_decades dir>

v2.0.1 (agate_v201.sbatch): weekly steps, a table every 522 cycles (10 yr), <dir>/long_<cycle>.tif, one band.
current (agate_decades.sbatch): adaptive steps, a table every 10 yr, <dir>/decades_<n>_<t>yr.tif, band 1.
Both are the water table in m from the land surface (positive: standing water). Land cells only (mask == 1).
Printed for each time both have: each model's mean and deepest table and its cells with standing water; the
difference (v2.0.1 minus current) as mean, median |d|, 90th percentile |d| and largest |d|; and the median |d| by
where the CURRENT model puts the cell: under standing water, within 1 m of the surface, 1 to 5 m down, deeper.
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

V201, CUR = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
land = rasterio.open(os.path.join(HERE, "inputs_3600", "minneopa_t0_mask.tif")).read(1) == 1
print(f"v2.0.1: {V201}\ncurrent: {CUR}\nland cells: {land.sum()}")
old = {int(re.search(r"long_(\d+)\.tif$", p).group(1)) // 522 * 10: p for p in glob.glob(os.path.join(V201, "long_0*.tif"))}
new = {int(re.search(r"_(\d+)yr\.tif$", p).group(1)): p for p in glob.glob(os.path.join(CUR, "decades_0*yr.tif"))}
classes = (("standing water", lambda w: w > 0), ("0 to 1 m down", lambda w: (w <= 0) & (w > -1)),
           ("1 to 5 m down", lambda w: (w <= -1) & (w > -5)), ("deeper than 5 m", lambda w: w <= -5))
for t in sorted(set(old) & set(new)):
    if t == 0:
        continue
    a = rasterio.open(old[t]).read(1)[land].astype(np.float64)
    b = rasterio.open(new[t]).read(1)[land].astype(np.float64)
    d = a - b
    print(f"\nt = {t} yr")
    print(f"  v2.0.1 : mean {a.mean():8.4f} m, deepest {a.min():8.2f} m, cells with standing water {int((a > 0).sum())}")
    print(f"  current: mean {b.mean():8.4f} m, deepest {b.min():8.2f} m, cells with standing water {int((b > 0).sum())}")
    print(f"  v2.0.1 minus current: mean {d.mean():+.4f} m; |d| median {np.median(np.abs(d)):.4f}, 90th pct {np.percentile(np.abs(d), 90):.4f}, largest {np.abs(d).max():.2f} m")
    for name, sel in classes:
        k = sel(b)
        if k.any():
            print(f"    where the current model has {name:<16} ({int(k.sum()):>6} cells): mean d {d[k].mean():+.4f} m, median |d| {np.median(np.abs(d[k])):.4f} m")
