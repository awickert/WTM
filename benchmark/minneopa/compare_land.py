#!/usr/bin/env python3
"""compare_land.py <dir A> <dir B> [<mask.tif>]: the water table of two runs, report by report, over LAND.

For every .tif of A that B has under the same name: band 1 (the water table, m) of both, over the cells where
the mask is 1 (default: inputs_3600/minneopa_t0_mask.tif beside this script) and both are numbers. Prints, per
report: the land cells compared, the median and the largest |A - B| in meters, how many cells differ at all and
how many by more than 1e-4 m, and the row and column of the largest with both values there. Then the same
over all reports. Nothing is thresholded: the 1e-4 m count is a count, for results.txt (section 45)."""
import sys, glob, os
import numpy as np
import rasterio
a_dir, b_dir = sys.argv[1], sys.argv[2]
mask = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs_3600", "minneopa_t0_mask.tif")
land = rasterio.open(mask).read(1) == 1
names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a_dir, "*.tif")))
print(f"A = {a_dir}\nB = {b_dir}\nmask = {mask} (land cells: {int(land.sum())})\n{len(names)} rasters in A; {len(glob.glob(os.path.join(b_dir, '*.tif')))} in B")
worst = 0.0; worst_median = 0.0; above = 0
for n in names:
    pb = os.path.join(b_dir, n)
    if not os.path.exists(pb):
        print(f"  {n}: MISSING in B"); worst = float("inf"); continue
    xa = rasterio.open(os.path.join(a_dir, n)).read(1).astype(np.float64)
    xb = rasterio.open(pb).read(1).astype(np.float64)
    ok = land & np.isfinite(xa) & np.isfinite(xb)
    one_only = int((land & (np.isfinite(xa) != np.isfinite(xb))).sum())
    d = np.where(ok, np.abs(xa - xb), 0.0)
    r, c = np.unravel_index(int(np.argmax(d)), d.shape)
    dl = d[ok]
    print(f"  {n}: land cells {dl.size}, median |A - B| = {np.median(dl):.3e} m, max = {dl.max():.3e} m at row {r} col {c} (A {xa[r, c]:.9f}, B {xb[r, c]:.9f}); "
          f"cells that differ {int((dl > 0).sum())}, by more than 1e-4 m {int((dl > 1e-4).sum())}, a number in one only {one_only}")
    worst = max(worst, float(dl.max())); worst_median = max(worst_median, float(np.median(dl))); above += int((dl > 1e-4).sum())
    if one_only: worst = float("inf")
print(f"OVER LAND, all reports: largest median |A - B| = {worst_median:.3e} m; largest |A - B| = {worst:.3e} m; cells above 1e-4 m (summed over the reports): {above}")
