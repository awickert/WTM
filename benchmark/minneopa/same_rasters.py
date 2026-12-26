#!/usr/bin/env python3
"""EVERY BAND OF EVERY OUTPUT RASTER, TO THE LAST BIT (2026-12-26, branch shed-rewrites). For two run stems in one folder
(<dir>/<a>_*.tif and <dir>/<b>_*.tif, paired by what follows the stem), says for each pair whether every band holds the
same bits (NaN payloads included: the arrays are compared as raw bytes), and the largest difference where not.
    python3 same_rasters.py <dir> <stem a> <stem b>
Exit 0 only when there is at least one pair, every file has its pair, and every pair is identical.
"""
import glob
import os
import sys

import numpy as np
import rasterio

d, a, b = sys.argv[1:4]
fa = {os.path.basename(p)[len(a):]: p for p in glob.glob(os.path.join(d, a + "_*.tif"))}
fb = {os.path.basename(p)[len(b):]: p for p in glob.glob(os.path.join(d, b + "_*.tif"))}
ok = bool(fa) and set(fa) == set(fb)
if set(fa) != set(fb):
    print(f"SAME files only in {a}: {sorted(set(fa) - set(fb))}; only in {b}: {sorted(set(fb) - set(fa))}")
for k in sorted(set(fa) & set(fb)):
    with rasterio.open(fa[k]) as x, rasterio.open(fb[k]) as y:
        if x.count != y.count or x.shape != y.shape:
            print(f"SAME {k}: shapes differ ({x.count} x {x.shape} against {y.count} x {y.shape})")
            ok = False
            continue
        same_bands = 0
        for band in range(1, x.count + 1):
            u, v = x.read(band), y.read(band)
            if u.tobytes() == v.tobytes():
                same_bands += 1
                continue
            ok = False
            diff = np.abs(u.astype(np.float64) - v.astype(np.float64))
            print(f"SAME {k} band {band}: DIFFERENT, {np.count_nonzero(u != v)} cells, largest difference {np.nanmax(diff):.3e}")
        print(f"SAME {k}: {same_bands} of {x.count} bands identical to the last bit")
print(f"SAME {a} against {b}: {'IDENTICAL' if ok else 'NOT IDENTICAL'} ({len(fa)} rasters)")
sys.exit(0 if ok else 1)
