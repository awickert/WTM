#!/usr/bin/env python3
"""minneopa_diff.py <dir> <stem a> <stem b> <inputs dir>: two runs' SETTLED water tables, and where they differ.

The last table each run wrote (band 1, m above ground; negative below). Over the land (mask == 1), every cell:
median and largest |a - b|, the count over 1 mm, and the 20 largest with, for each, its ground, both tables, and how
far its ground is from the level of the nearest-in-level neighbor (of 8) that holds standing water in run a
(level = ground + depth, where the table is above the ground). No cell is left out and no threshold picks cells:
the last column is a number to read, 0 meaning the cell's ground is exactly at a neighboring lake's level.
Also: how many land cells have a neighbor with standing water whose level is within 1e-6 m, 1e-3 m of their ground and
do not themselves hold water (a count of the level ground at lakes' edges, at two stated widths, for scale).
"""
import glob
import sys

import numpy as np
import rasterio

d, a, b, inputs = sys.argv[1:5]


def last(stem):
    f = sorted(glob.glob(f"{d}/{stem}_0*.tif"))
    return f[-1]


fa, fb = last(a), last(b)
wa, wb = (rasterio.open(f).read(1).astype(np.float64) for f in (fa, fb))
z = rasterio.open(f"{inputs}/minneopa_t0_topography.tif").read(1).astype(np.float64)
land = rasterio.open(f"{inputs}/minneopa_t0_mask.tif").read(1) == 1
print(f"DIFF inputs: a = {fa}\n            b = {fb}\n            ground and mask from {inputs}; land = mask == 1: {int(land.sum())} cells, none left out")
dd = np.where(land, np.abs(wa - wb), 0.0)
v = dd[land]
print(f"DIFF |a - b| of the settled water table over the land, m: median {np.median(v):.3e}, 99th percentile "
      f"{np.percentile(v, 99):.3e}, max {v.max():.3e}; cells over 1 mm {int((v > 1e-3).sum())}, over 1 cm {int((v > 1e-2).sum())}, "
      f"over 1e-6 m {int((v > 1e-6).sum())}")
ny, nx = z.shape
wet = land & (wa > 0.0)
level = np.where(wet, z + wa, np.nan)
gap = np.full(z.shape, np.inf)
for dj in (-1, 0, 1):
    for di in (-1, 0, 1):
        if dj == 0 and di == 0:
            continue
        sh = np.full(z.shape, np.nan)
        js, je = max(0, dj), ny + min(0, dj)
        is_, ie = max(0, di), nx + min(0, di)
        sh[js - dj:je - dj, is_ - di:ie - di] = level[js:je, is_:ie]
        g = np.abs(z - sh)
        gap = np.where(np.isfinite(g) & (g < gap), g, gap)
dryland = land & ~wet
for width in (1e-6, 1e-3):
    n = int((dryland & (gap <= width)).sum())
    print(f"DIFF land cells without standing water in a whose ground is within {width:g} m of a neighboring lake's level: {n}")
print("DIFF the 20 largest: (row, col) ground  table a  table b  |a - b|  |ground - nearest neighboring lake level in a| (inf: no wet neighbor)")
for i in np.argsort(dd.ravel())[::-1][:20]:
    r, c = divmod(int(i), nx)
    print(f"     ({r},{c}) {z[r, c]:.4f}  {wa[r, c]: .6f}  {wb[r, c]: .6f}  {dd[r, c]:.3e}  {gap[r, c]:.3e}  {'wet in a' if wet[r, c] else ''}")
big = land & (dd > 1e-3)
if big.any():
    at = big & dryland & (gap <= 1e-3)
    print(f"DIFF of the {int(big.sum())} cells over 1 mm: {int(at.sum())} are dry in a with their ground within 1e-3 m of a neighboring "
          f"lake's level; {int((big & wet).sum())} hold standing water in a; {int((big & dryland & ~(gap <= 1e-3)).sum())} are neither")
