#!/usr/bin/env python3
"""The settled water tables of the runs with one setting changed, beside the default and v2.0.1.

    routing_taper_compare.py <runs_decades dir> <v2.0.1 results dir> <mask.tif> <year: 10 or 20>

Water table in m from the land surface, band 1, land cells only (mask == 1). For each run: mean, deepest, cells
with standing water (table > 0); the run minus the DEFAULT (decades_*) and v2.0.1 minus the run, as the mean, the
median |d| and the largest |d|, and the mean d by where the DEFAULT puts the cell (0 to 1 m down, 1 to 5 m, deeper
than 5 m).
"""
import os
import sys

import numpy as np
from osgeo import gdal

D, V, MASK, YR = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
n = YR // 10
_m = gdal.Open(MASK)
land = _m.GetRasterBand(1).ReadAsArray() == 1
print(f"runs: {D}\nv2.0.1: {V}\nmask: {MASK}; land cells {int(land.sum())}; at {YR} yr; band 1 (water table, m from the surface)")


def read(p):
    ds = gdal.Open(p)
    return ds.GetRasterBand(1).ReadAsArray().astype(float)[land]


v = read(os.path.join(V, f"long_{522 * n:09d}.tif"))
ref = read(os.path.join(D, f"decades_{n:09d}_{YR}yr.tif"))
cls = (("0-1 m", (ref <= 0) & (ref > -1)), ("1-5 m", (ref <= -1) & (ref > -5)), (">5 m", ref <= -5))
print("classes by the DEFAULT's table: " + ", ".join(f"{k} {int(m.sum())} cells" for k, m in cls))
rows = (("default (in_solve, line ramp, 8 m)", ""), ("in_solve, 1000 m", "dext1000_"),
        ("continuous, no et_iterated, 8 m", "continuous_"), ("continuous, no et_iterated, 1000 m", "continuous_dext1000_"),
        ("continuous, et_iterated, 8 m", "continuous_eti_"), ("continuous, et_iterated, 1000 m", "continuous_eti_dext1000_"))
print(f"{'run':36s} {'mean':>8s} {'deepest':>8s} {'standing':>8s} | run - default: mean, median|d|, max|d|; by class | v2.0.1 - run: mean, median|d|, max|d|; by class")
for name, tag in rows:
    p = os.path.join(D, f"decades_{tag}{n:09d}_{YR}yr.tif")
    if not os.path.exists(p):
        print(f"{name:36s} (no snapshot at {YR} yr)")
        continue
    w = read(p)
    a, b = w - ref, v - w
    print(f"{name:36s} {w.mean():8.4f} {w.min():8.2f} {int((w > 0).sum()):8d} | {a.mean():+.4f}, {np.median(np.abs(a)):.4f}, {np.abs(a).max():.2f}; "
          + ", ".join(f"{a[m].mean():+.4f}" for _, m in cls)
          + f" | {b.mean():+.4f}, {np.median(np.abs(b)):.4f}, {np.abs(b).max():.2f}; " + ", ".join(f"{b[m].mean():+.4f}" for _, m in cls))
print(f"{'v2.0.1':36s} {v.mean():8.4f} {v.min():8.2f} {int((v > 0).sum()):8d}")
