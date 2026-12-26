#!/usr/bin/env python3
"""A starting water table for the 30 m grid from a coarse grid's settled one (coarse spin-up; PROPOSAL, 2026-12-26).

The model reads run.initial_water_table: <path> as the water table DEPTH, wtd, relative to the ground and positive
upwards: wtd > 0 is water standing on the cell (src/irf.cpp, "surface water present"; src/update_effective_storativity.hpp),
so the water surface, or the table below ground, is at head = ground + wtd. Here, for each land cell of the fine grid:
  (1) its coarse cell (the one holding its center) is outside the coarse land (mask 1): saturated, wtd 0;
  (2) its coarse cell is a lake (coarse wtd > 0, the model's own test): the lake's surface, wtd = coarse head - fine ground
      (water stands where the fine ground is below that surface; the table is below the ground where it is above);
  (3) otherwise: the coarse head interpolated bilinearly between the centers of the four nearest coarse cells, the weights
      renormalized over those of them that are coarse land, and wtd = min(head - fine ground, 0): standing water comes
      from coarse lakes alone; a fine valley cell below the interpolated head starts saturated.
The rest of the raster (not fine land) is 0. Written as float64 on the fine topography's grid.
    python3 handdown.py <coarse settled table .tif> <coarse inputs dir> <fine inputs dir> <out .tif>
    python3 handdown.py --below=<m> <fine inputs dir> <out .tif>     # wtd = -m at every cell (a uniform start)
"""
import os, sys
import numpy as np, rasterio

rd = lambda d, n: rasterio.open(os.path.join(d, f"minneopa_t0_{n}.tif"))
if sys.argv[1].startswith("--below="):
    m = float(sys.argv[1].split("=", 1)[1])
    FINE, OUT = sys.argv[2:4]
    with rd(FINE, "topography") as s:
        prof, shape = s.profile, s.shape
    wtd = np.full(shape, -m)
    prof.update(dtype="float64", nodata=None, count=1, compress="deflate")
    with rasterio.open(OUT, "w", **prof) as d:
        d.write(wtd, 1)
    print(f"HANDDOWN {OUT}: wtd {-m} m at all {wtd.size} cells")
    sys.exit()
TABLE, COARSE, FINE, OUT = sys.argv[1:5]
with rasterio.open(TABLE) as s:
    wc = s.read(1).astype(np.float64)
    tt = s.transform
with rd(COARSE, "topography") as s:
    zc, tc = s.read(1).astype(np.float64), s.transform
with rd(COARSE, "mask") as s:
    landc = s.read(1) == 1
assert wc.shape == zc.shape and tt == tc, "the coarse table is not on the coarse inputs' grid"
with rd(FINE, "topography") as s:
    zf, tf, prof = s.read(1).astype(np.float64), s.transform, s.profile
with rd(FINE, "mask") as s:
    landf = s.read(1) == 1
assert abs(tf.a + tf.e) < 1e-15 and abs(tc.a + tc.e) < 1e-15
headc = np.where(landc, zc + wc, np.nan)
lakec = landc & (wc > 0)
yf, xf = np.nonzero(landf)
X, Y = tf.c + (xf + 0.5) * tf.a, tf.f + (yf + 0.5) * tf.e
u, v = (X - tc.c) / tc.a, (Y - tc.f) / tc.e       # in coarse cells from the coarse box's corner
cx, cy = np.floor(u).astype(int), np.floor(v).astype(int)
ny, nx = zc.shape
ok = (cx >= 0) & (cy >= 0) & (cx < nx) & (cy < ny)
own_land = np.zeros(len(xf), bool)
own_land[ok] = landc[cy[ok], cx[ok]]
own_lake = np.zeros(len(xf), bool)
own_lake[ok] = lakec[cy[ok], cx[ok]]
# bilinear between coarse centers
fu, fv = u - 0.5, v - 0.5
x0, y0 = np.floor(fu).astype(int), np.floor(fv).astype(int)
ax, ay = fu - x0, fv - y0
num = np.zeros(len(xf))
den = np.zeros(len(xf))
for dy, dx, w in ((0, 0, (1 - ay) * (1 - ax)), (0, 1, (1 - ay) * ax), (1, 0, ay * (1 - ax)), (1, 1, ay * ax)):
    yy, xx = y0 + dy, x0 + dx
    inb = (yy >= 0) & (xx >= 0) & (yy < ny) & (xx < nx)
    h = np.full(len(xf), np.nan)
    h[inb] = headc[yy[inb], xx[inb]]
    good = ~np.isnan(h) & (w > 0)
    num[good] += w[good] * h[good]
    den[good] += w[good]
head = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
out = np.zeros(zf.shape)
w = np.zeros(len(xf))
lake_head = np.full(len(xf), np.nan)
lake_head[own_lake] = headc[cy[own_lake], cx[own_lake]]
w[own_lake] = lake_head[own_lake] - zf[yf[own_lake], xf[own_lake]]
rest = own_land & ~own_lake
assert not np.isnan(head[rest]).any()   # a land coarse cell is always among its own fine cells' four
w[rest] = np.minimum(head[rest] - zf[yf[rest], xf[rest]], 0.0)
out[yf, xf] = w
prof.update(dtype="float64", nodata=None, count=1, compress="deflate")
with rasterio.open(OUT, "w", **prof) as d:
    d.write(out, 1)
n = len(xf)
q = lambda a: f"median {np.median(a):+.3f}, 1st/99th percentile {np.percentile(a, 1):+.3f}/{np.percentile(a, 99):+.3f} m" if len(a) else "none"
print(f"HANDDOWN {os.path.basename(TABLE)} -> {OUT}: {n} fine land cells; outside the coarse land (saturated) {int((~own_land).sum())}; "
      f"under a coarse lake {int(own_lake.sum())} (standing water at {int((w[own_lake] > 0).sum())}); interpolated {int(rest.sum())}, of them held at 0 by the cap "
      f"{int((head[rest] - zf[yf[rest], xf[rest]] > 0).sum())}; wtd on land {q(w)}; coarse lakes {int(lakec.sum())} cells, coarse land wtd {q(wc[landc])}")
