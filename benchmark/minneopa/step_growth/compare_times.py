#!/usr/bin/env python3
"""compare_times.py <runs dir> <reference stem> <stem> [<times, e.g. 2 5 10 | last>]: two runs' water tables over LAND.

The rasters are <runs>/<stem>_<9-digit report>_<t>yr.tif (output.outfile_prefix <runs>/<stem>_). For each time
asked (in years; `last` = the last report both have), the water table of the run against the reference's, over
the land cells of benchmark/minneopa/inputs_3600/minneopa_t0_mask.tif (beside FINAL's tree, or $MASK): the median
and the largest |d| [m], the row and column of the largest with both values, and how many cells differ by more
than 1 cm and by more than 10 cm. The method of compare_land.py, by time instead of by file name (the stems differ).
"""
import sys, glob, os, re
import numpy as np
import rasterio
runs, ref, stem = sys.argv[1], sys.argv[2], sys.argv[3]
times = sys.argv[4:] or ["last"]
mask = os.environ.get("MASK", os.path.expanduser("~/models/WTM-final/benchmark/minneopa/inputs_3600/minneopa_t0_mask.tif"))
land = rasterio.open(mask).read(1) == 1

def by_time(s):
    out = {}
    for f in glob.glob(os.path.join(runs, s + "_[0-9]*_*yr.tif")):
        m = re.search(re.escape(s) + r"_(\d{9})_([0-9.]+)yr\.tif$", f)
        if m: out[float(m.group(2))] = f
    return out

A, B = by_time(ref), by_time(stem)
both = sorted(set(A) & set(B))
want = [max(both)] if times == ["last"] else [float(t) for t in times]
for t in want:
    if t not in A or t not in B:
        print(f"{stem} t={t:g} yr: MISSING (reference has {sorted(A)}, run has {sorted(B)})"); continue
    xa = rasterio.open(A[t]).read(1).astype(np.float64)
    xb = rasterio.open(B[t]).read(1).astype(np.float64)
    ok = land & np.isfinite(xa) & np.isfinite(xb)
    d = np.where(ok, np.abs(xb - xa), 0.0)
    r, c = np.unravel_index(int(np.argmax(d)), d.shape)
    dl = d[ok]
    print(f"{stem} against {ref} at {t:g} yr: land cells {dl.size}, median |d| {np.median(dl):.3e} m, max {dl.max():.3e} m "
          f"at row {r} col {c} (run {xb[r, c]:.4f}, ref {xa[r, c]:.4f}); cells > 1 cm {int((dl > 0.01).sum())}, > 10 cm {int((dl > 0.1).sum())}")
