#!/usr/bin/env python3
"""table_diff.py <dir> <stem a> <stem b>: TWO RUNS' OUTPUT RASTERS, BAND BY BAND (2026-12-26, branch even-sheet).
For each pair <dir>/<a>_<rest>.tif and <dir>/<b>_<rest>.tif: for every band (with its description), over the cells
where both hold a number: the median and the largest |a - b|, and how many cells differ by more than 1 mm (1e-3 in
the band's units), and whether the bands are the same to the last bit. Written for the settled water table of two
builds (benchmark/minneopa/agate_even_sheet.sbatch), where the two are meant to differ (a change of rule)."""
import glob
import os
import sys

import numpy as np
import rasterio

d, a, b = sys.argv[1:4]
fa = {os.path.basename(p)[len(a):]: p for p in glob.glob(os.path.join(d, a + "_*.tif"))}
fb = {os.path.basename(p)[len(b):]: p for p in glob.glob(os.path.join(d, b + "_*.tif"))}
if set(fa) != set(fb):
    print(f"TABLE files only in {a}: {sorted(set(fa) - set(fb))}; only in {b}: {sorted(set(fb) - set(fa))}")
for k in sorted(set(fa) & set(fb)):
    with rasterio.open(fa[k]) as x, rasterio.open(fb[k]) as y:
        if x.count != y.count or x.shape != y.shape:
            print(f"TABLE {k}: shapes differ")
            continue
        for band in range(1, x.count + 1):
            u, v = x.read(band).astype(np.float64), y.read(band).astype(np.float64)
            same = x.read(band).tobytes() == y.read(band).tobytes()
            ok = np.isfinite(u) & np.isfinite(v)
            if x.nodata is not None:
                ok &= (u != x.nodata) & (v != x.nodata)
            dd = np.abs(u[ok] - v[ok])
            desc = x.descriptions[band - 1] if x.descriptions and x.descriptions[band - 1] else f"band{band}"
            if dd.size == 0:
                print(f"TABLE {a} vs {b} {k} {desc}: no cells to compare")
                continue
            print(f"TABLE {a} vs {b} {k} {desc}: cells {dd.size}, median |d| {np.median(dd):.3e}, max |d| {dd.max():.3e}, "
                  f"over 1e-3 {int((dd > 1e-3).sum())}, identical {same}")
