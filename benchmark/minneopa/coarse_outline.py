#!/usr/bin/env python3
"""How far a coarse grid's DEM watershed departs from the 30 m one (coarse spin-up, agate_coarse_inputs.sbatch).

Each land cell of the fine inputs (mask 1) is put in the coarse cell that holds its center. Prints the fine land cells
whose coarse cell is land too, those whose coarse cell is not (outside the coarse outline: a hand-down starts them
saturated), and the coarse land the fine grid does not have, each in cells and km^2, with the intersection over union
and the two outlets.
    python3 coarse_outline.py <fine inputs dir> <coarse inputs dir>
"""
import math, os, sys
import numpy as np, rasterio

FINE, COARSE = sys.argv[1:3]
read = lambda d: rasterio.open(os.path.join(d, "minneopa_t0_mask.tif"))
with read(FINE) as s:
    mf, tf = s.read(1), s.transform
with read(COARSE) as s:
    mc, tc = s.read(1), s.transform
LAT0 = 44.10   # make_inputs.py's cell area, one for every row (the HUC-10 box's middle)
area = lambda t: (math.radians(t.a) * 6371000.0) ** 2 * math.cos(math.radians(LAT0)) / 1e6
yf, xf = np.nonzero(mf == 1)
X, Y = tf.c + (xf + 0.5) * tf.a, tf.f + (yf + 0.5) * tf.e
cx, cy = np.floor((X - tc.c) / tc.a).astype(int), np.floor((Y - tc.f) / tc.e).astype(int)
ok = (cx >= 0) & (cy >= 0) & (cx < mc.shape[1]) & (cy < mc.shape[0])
inside = np.zeros(len(xf), bool)
inside[ok] = mc[cy[ok], cx[ok]] == 1
covered = np.zeros(mc.shape, bool)   # coarse cells holding at least one fine land center
covered[cy[ok], cx[ok]] = True
coarse_land = mc == 1
af, ac = area(tf), area(tc)
both, fonly, conly = inside.sum(), (~inside).sum(), (coarse_land & ~covered).sum()
union_km2 = both * af + fonly * af + conly * ac
oyf, oxf = np.argwhere(mf == 2)[0]
oyc, oxc = np.argwhere(mc == 2)[0]
print(f"OUTLINE {os.path.basename(COARSE)} against {os.path.basename(FINE)}: fine land {len(xf)} cells ({len(xf) * af:.2f} km^2), "
      f"coarse land {int(coarse_land.sum())} cells ({coarse_land.sum() * ac:.2f} km^2); fine land in coarse land {int(both)} "
      f"({both * af:.2f} km^2), fine land outside it {int(fonly)} ({fonly * af:.2f} km^2, {fonly / len(xf):.4f} of the fine), "
      f"coarse land with no fine land center {int(conly)} ({conly * ac:.2f} km^2); IoU {both * af / union_km2:.4f}; "
      f"outlets: fine {tf.c + (oxf + 0.5) * tf.a:.5f} E {tf.f + (oyf + 0.5) * tf.e:.5f} N, coarse "
      f"{tc.c + (oxc + 0.5) * tc.a:.5f} E {tc.f + (oyc + 0.5) * tc.e:.5f} N")
