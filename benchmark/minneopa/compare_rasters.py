#!/usr/bin/env python3
"""compare_rasters.py <dir A> <dir B>: every .tif of A against the file of the same name in B.
Prints, per file: bands, cells, the largest absolute difference over all bands (NaN/nodata in the same
places required), and how many cells differ at all. Then the largest over all files."""
import sys, glob, os
import numpy as np
from osgeo import gdal
gdal.UseExceptions()
a_dir, b_dir = sys.argv[1], sys.argv[2]
rel = sorted(os.path.relpath(f, a_dir) for f in glob.glob(os.path.join(a_dir, "**", "*.tif"), recursive=True))
print(f"A = {a_dir}\nB = {b_dir}\n{len(rel)} rasters in A; {len(glob.glob(os.path.join(b_dir, '**', '*.tif'), recursive=True))} in B")
worst = 0.0; worst_file = None; differing_files = 0
for f in rel:
    pa, pb = os.path.join(a_dir, f), os.path.join(b_dir, f)
    if not os.path.exists(pb):
        print(f"  {f}: MISSING in B"); worst = float("inf"); continue
    da, db = gdal.Open(pa), gdal.Open(pb)
    assert da.RasterCount == db.RasterCount, f
    m = 0.0; nd = 0; nanmis = 0; cells = 0
    for b in range(1, da.RasterCount + 1):
        xa = da.GetRasterBand(b).ReadAsArray().astype(np.float64)
        xb = db.GetRasterBand(b).ReadAsArray().astype(np.float64)
        assert xa.shape == xb.shape, f
        na, nb = np.isnan(xa), np.isnan(xb)
        nanmis += int((na != nb).sum())
        ok = ~(na | nb)
        d = np.abs(xa[ok] - xb[ok])
        cells += int(ok.sum())
        if d.size:
            m = max(m, float(d.max())); nd += int((d > 0).sum())
    print(f"  {f}: bands {da.RasterCount}, cells compared {cells}, max |A - B| = {m:.3e}, cells that differ {nd}, NaN in one only {nanmis}")
    if nanmis: m = float("inf")
    if m > 0: differing_files += 1
    if m >= worst: worst, worst_file = m, f
print(f"LARGEST |A - B| over all rasters and bands: {worst:.3e} ({worst_file}); rasters that differ at all: {differing_files} of {len(rel)}")
