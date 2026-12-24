#!/usr/bin/env python3
"""compare_final.py <A.tif> <B.tif> [<mask.tif>]: two water tables (band 1, m) over LAND, as compare_land.py
compares two runs report by report, for two rasters that need not share a name (the end states of two runs that
took different steps). Prints the land cells compared, the median and largest |A - B| in meters with the row and
column of the largest and both values there, how many cells differ by more than 1e-4 m and 1e-3 m, and the same
in WATER (|V(A) - V(B)|, V the stored water of src/update_effective_storativity.hpp, storedVolume, with the
default surface width 0.01 m; porosity from inputs_3600/minneopa_porosity.tif), which is what
run.equilibrium_stop.tol is a tolerance of. Nothing is thresholded: the counts are counts."""
import os
import sys

import numpy as np
import rasterio

here = os.path.dirname(os.path.abspath(__file__))
a_path, b_path = sys.argv[1], sys.argv[2]
mask = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "inputs_3600", "minneopa_t0_mask.tif")
# porosity: a 4th argument, a raster or one number (Corsica's inputs have none: 0.25 everywhere)
poro_arg = sys.argv[4] if len(sys.argv) > 4 else os.path.join(os.path.dirname(mask), "minneopa_porosity.tif")
land = rasterio.open(mask).read(1) == 1
xa = rasterio.open(a_path).read(1).astype(np.float64)
xb = rasterio.open(b_path).read(1).astype(np.float64)
ok = land & np.isfinite(xa) & np.isfinite(xb)
one_only = int((land & (np.isfinite(xa) != np.isfinite(xb))).sum())
d = np.where(ok, np.abs(xa - xb), 0.0)
r, c = np.unravel_index(int(np.argmax(d)), d.shape)
dl = d[ok]
print(f"A = {a_path}\nB = {b_path}")
print(f"  table: land cells {dl.size}, median |A - B| = {np.median(dl):.3e} m, max = {dl.max():.3e} m at row {r} col {c} "
      f"(A {xa[r, c]:.9f}, B {xb[r, c]:.9f}); cells by more than 1e-4 m {int((dl > 1e-4).sum())}, 1e-3 m "
      f"{int((dl > 1e-3).sum())}; a number in one only {one_only}")
p = None
try:
    p = np.full(xa.shape, float(poro_arg))
except ValueError:
    if os.path.exists(poro_arg):
        p = rasterio.open(poro_arg).read(1).astype(np.float64)
if p is not None:
    EPS = 0.01   # solver.smoothing.storativity_surface, the default the Minneopa runs use
    V = lambda w: 0.5 * (w * (1.0 + p) + np.sqrt(w * w + EPS * EPS) * (1.0 - p))   # storedVolume, as the model's
    dv = np.where(ok, np.abs(V(xa) - V(xb)), 0.0)
    r2, c2 = np.unravel_index(int(np.argmax(dv)), dv.shape)
    dvl = dv[ok]
    print(f"  water: median |V(A) - V(B)| = {np.median(dvl):.3e} m, max = {dvl.max():.3e} m at row {r2} col {c2}; "
          f"cells by more than 1e-4 m {int((dvl > 1e-4).sum())}, 1e-3 m {int((dvl > 1e-3).sum())} "
          f"(share {float((dvl > 1e-3).sum()) / dvl.size:.2e})")
