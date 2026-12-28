#!/usr/bin/env python3
"""tests/lake_in_solve arm k3 under step refinement, two trees (k3_refine.sbatch's output).

    k3_compare.py <OUT> <name of the base tree's dir> <name of the new tree's dir> <mask.tif> [steps ...]

Prints its own definitions above its numbers. Nothing is filtered: every land cell (mask == 1) is in every statistic.
"""
import glob
import sys

import numpy as np
import rasterio

out, base, new, maskp = sys.argv[1:5]
steps = [int(s) for s in sys.argv[5:]] or [2, 4, 8, 20, 40, 80, 160, 320]
CELLS = [(11, 14), (7, 14), (8, 15), (10, 15), (8, 16)]   # the five cells of the report's largest moves (raster row, column)
land = rasterio.open(maskp).read(1) == 1


def table(name, n, yr):
    f = sorted(glob.glob(f"{out}/{name}/k3_{n}_0*_{yr}yr.tif"))
    if len(f) != 1:
        return None
    return rasterio.open(f[0]).read(1).astype(float)


def stat(a, b):
    d = np.abs(a - b)[land]
    return f"median {np.median(d):.3e}  max {d.max():.3e}  over 1 mm {int((d > 1e-3).sum()):3d}"


print("INPUTS: the water table rasters (m above ground; negative below) of", out)
print(f"  trees: {base} (base), {new} (new); land = mask == 1 of {maskp}: {int(land.sum())} cells, none left out")
print("  arm k3_<n>: 40 yr in n equal steps from 3 m below ground, conductivity 1e-3 m/s, tight tolerances")
print("  every number: |difference of water table| over the land cells, m; median, largest, count over 1 mm")
have = {(t, n, yr): table(t, n, yr) for t in (base, new) for n in steps for yr in (20, 40)}
missing = [k for k, v in have.items() if v is None]
if missing:
    print("MISSING rasters:", missing)
steps = [n for n in steps if all(have[(t, n, yr)] is not None for t in (base, new) for yr in (20, 40))]
fine = steps[-1]
for yr in (20, 40):
    print(f"\nAT {yr} yr")
    print(f"  (a) new against base at the same step count")
    for n in steps:
        print(f"      n={n:4d} (step {40.0 / n:7.4f} yr)  {stat(have[(new, n, yr)], have[(base, n, yr)])}")
    for t in (base, new):
        print(f"  (b) {t}: each step count against the SAME tree's finest (n={fine})")
        for n in steps[:-1]:
            print(f"      n={n:4d}  {stat(have[(t, n, yr)], have[(t, fine, yr)])}")
        print(f"  (c) {t}: each step count against the next finer one")
        for n, m in zip(steps[:-1], steps[1:]):
            print(f"      n={n:4d} against n={m:4d}  {stat(have[(t, n, yr)], have[(t, m, yr)])}")
    print(f"  (d) each tree's n=2 (the suite's arm) against the OTHER tree's finest (n={fine})")
    print(f"      {base} n=2 against {new} n={fine}  {stat(have[(base, 2, yr)], have[(new, fine, yr)])}")
    print(f"      {new} n=2 against {base} n={fine}  {stat(have[(new, 2, yr)], have[(base, fine, yr)])}")
    print(f"  (e) the five cells, water table (m): step count, then base / new")
    for (r, c) in CELLS:
        print(f"      ({r},{c}) " + "  ".join(f"n={n}: {have[(base, n, yr)][r, c]:.4f} / {have[(new, n, yr)][r, c]:.4f}" for n in steps))
for t in (base, new):
    f = sorted(glob.glob(f"{out}/{t}/k3_long_0*.tif"))
    if len(f) >= 2:
        a, b = (rasterio.open(x).read(1).astype(float) for x in f[-2:])
        print(f"\nLONG {t}: last two tables {f[-2].split('/')[-1]}, {f[-1].split('/')[-1]}: change {stat(a, b)}")
fb, fn = (sorted(glob.glob(f"{out}/{t}/k3_long_0*.tif")) for t in (base, new))
if fb and fn:
    a, b = rasterio.open(fb[-1]).read(1).astype(float), rasterio.open(fn[-1]).read(1).astype(float)
    print(f"LONG new against base at the last table: {stat(a, b)}")
    d = np.where(land, np.abs(a - b), 0)
    for i in np.argsort(d.ravel())[::-1][:8]:
        r, c = divmod(int(i), d.shape[1])
        print(f"      ({r},{c}) base {a[r, c]:.6f} new {b[r, c]:.6f}")
    for (r, c) in CELLS:
        print(f"      the five: ({r},{c}) base {a[r, c]:.6f} new {b[r, c]:.6f}")
