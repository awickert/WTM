#!/usr/bin/env python3
"""Two sets of dem inputs (make_inputs.py ... dem) against each other: the watershed, the outlet, and the ground.

Both are on the same grid of cells (the HUC-10 box's, 1/cpd degree), each on its own box; they are lined up by the
western and northern edges of their rasters. Prints, for NEW against OLD:
  the watershed     land cells and km^2 of each (make_inputs.py's cell area, one for every row), cells in both and in
                    one only, intersection over union
  the outlet        the cell (mask 2) of each, by longitude and latitude of its center, and whether it moved
  the ground        NEW minus OLD on OLD's land: median, 99th percentile and largest of the absolute difference, the
                    median of the signed one, and the cells with the largest, by longitude and latitude
With --range <min raster> <max raster> (the least and greatest 1 m cell in each cell, gdalwarp -r min and -r max on
any box of the same grid), the 1 m range inside each of the cells with the largest difference, and the median range
on OLD's land.

Usage: compare_dem_inputs.py <OLD inputs dir> <NEW inputs dir> [--range <min.tif> <max.tif>]
"""
import math, os, sys
import numpy as np, rasterio

OLD, NEW = sys.argv[1], sys.argv[2]
RANGE = sys.argv[sys.argv.index("--range") + 1:sys.argv.index("--range") + 3] if "--range" in sys.argv else None
SOUTH, NORTH = 44.02, 44.18           # make_inputs.py: the cell size's latitude is the HUC-10 box's middle


def read(d, name):
    with rasterio.open(os.path.join(d, f"minneopa_t0_{name}.tif")) as s:
        return s.read(1), s.transform


zo, to = read(OLD, "topography")
mo, _ = read(OLD, "mask")
zn, tn = read(NEW, "topography")
mn, _ = read(NEW, "mask")
cpd = round(1.0 / to.a)
assert round(1.0 / tn.a) == cpd
# the union box, in cells of the common grid
co, ro = round(to.c * cpd), round(-to.f * cpd)          # column and row (negative north) of each box's corner
cn, rn = round(tn.c * cpd), round(-tn.f * cpd)
for t, c, r in ((to, co, ro), (tn, cn, rn)):
    assert abs(t.c * cpd - c) < 1e-6 and abs(-t.f * cpd - r) < 1e-6, "not on the same grid of cells"
c0, r0 = min(co, cn), min(ro, rn)
c1, r1 = max(co + zo.shape[1], cn + zn.shape[1]), max(ro + zo.shape[0], rn + zn.shape[0])
ny, nx = r1 - r0, c1 - c0
west, north = c0 / cpd, -r0 / cpd


def place(a, c, r, fill):
    out = np.full((ny, nx), fill, dtype=a.dtype)
    out[r - r0:r - r0 + a.shape[0], c - c0:c - c0 + a.shape[1]] = a
    return out


ZO, MO = place(zo, co, ro, np.float32(np.nan)), place(mo, co, ro, mo.dtype.type(-9999))
ZN, MN = place(zn, cn, rn, np.float32(np.nan)), place(mn, cn, rn, mn.dtype.type(-9999))
lo, ln = MO == 1, MN == 1
dy = math.radians(1.0 / cpd) * 6371000.0
dx = dy * math.cos(math.radians(0.5 * (SOUTH + NORTH)))
km2 = dx * dy / 1e6
both = (lo & ln).sum()
print(f"OLD {OLD}: {int(lo.sum())} land cells = {lo.sum() * km2:.2f} km^2; NEW {NEW}: {int(ln.sum())} = {ln.sum() * km2:.2f} km^2")
print(f"in both {int(both)} ({both * km2:.2f} km^2), OLD only {int((lo & ~ln).sum())} ({(lo & ~ln).sum() * km2:.2f}), NEW only "
      f"{int((ln & ~lo).sum())} ({(ln & ~lo).sum() * km2:.2f}); intersection over union {both / (lo | ln).sum():.4f}")
lonlat = lambda y, x: (west + (x + 0.5) / cpd, north - (y + 0.5) / cpd)
(oy,), (ox,) = np.nonzero(MO == 2)
(ny_,), (nx_,) = np.nonzero(MN == 2)
print(f"outlet OLD row {oy - (ro - r0)}, column {ox - (co - c0)} of OLD ({lonlat(oy, ox)[0]:.6f} E, {lonlat(oy, ox)[1]:.6f} N), ground "
      f"{ZO[oy, ox]:.3f} m; NEW row {ny_ - (rn - r0)}, column {nx_ - (cn - c0)} of NEW ({lonlat(ny_, nx_)[0]:.6f} E, "
      f"{lonlat(ny_, nx_)[1]:.6f} N), ground {ZN[ny_, nx_]:.3f} m; {'THE SAME CELL' if (oy, ox) == (ny_, nx_) else 'MOVED'}")
out = lo & np.isnan(ZN)
if out.any():
    print(f"{int(out.sum())} of OLD's land cells are beyond NEW's box: the ground is compared on the rest")
lo = lo & ~out
d = (ZN.astype(np.float64) - ZO)[lo]
a = np.abs(d)
print(f"ground NEW - OLD on OLD's {int(lo.sum())} land cells: |difference| median {np.median(a):.4f} m, 99th percentile "
      f"{np.percentile(a, 99):.4f} m, largest {a.max():.3f} m; signed median {np.median(d):+.4f} m, mean {d.mean():+.4f} m; "
      f"cells over 0.1 m {int((a > 0.1).sum())}, over 1 m {int((a > 1).sum())}")
if RANGE:
    rng = []
    for p in RANGE:   # onto the union box, NaN where the raster does not reach
        with rasterio.open(p) as s:
            v, t = s.read(1).astype(np.float64), s.transform
        c, r = round(t.c * cpd), round(-t.f * cpd)
        v[v == -9999] = np.nan
        out = np.full((ny, nx), np.nan)
        ya, yb = max(r, r0), min(r + v.shape[0], r1)
        xa, xb = max(c, c0), min(c + v.shape[1], c1)
        out[ya - r0:yb - r0, xa - c0:xb - c0] = v[ya - r:yb - r, xa - c:xb - c]
        rng.append(out)
    R = rng[1] - rng[0]
    print(f"the 1 m range (max - min of the 1 m cells) inside a cell, on OLD's land: median {np.nanmedian(R[lo]):.3f} m, "
          f"99th percentile {np.nanpercentile(R[lo], 99):.3f} m")
ys, xs = np.nonzero(lo)
order = np.argsort(-a)[:15]
print("largest differences (|NEW - OLD|, cell center, OLD, NEW" + (", 1 m range inside the cell" if RANGE else "") + "):")
for i in order:
    y, x = ys[i], xs[i]
    lon, lat = lonlat(y, x)
    print(f"  {a[i]:7.3f} m at {lon:.6f} E {lat:.6f} N (OLD row {y - (ro - r0)}, column {x - (co - c0)}): OLD {ZO[y, x]:.3f}, NEW {ZN[y, x]:.3f}"
          + (f", range {R[y, x]:.2f} m" if RANGE else ""))
