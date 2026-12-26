#!/usr/bin/env python3
"""Is a warped raster the average of the 1 m cells in each of its cells? A check that does not use gdalwarp.

Every 1 m cell of the tiles is given whole to the cell of the latitude-longitude grid that holds its center (its center
moved from NAD83 / UTM zone 15N to EPSG:4326 by rasterio's GDAL), and each grid cell takes the plain mean of the 1 m cells it
was given. Where tiles overlap (each has a 6 m collar), the 1 m cell is the last tile's in sorted order that has data
there, as gdalbuildvrt's mosaic has it. gdalwarp -r average instead weights each 1 m cell by its share of the box
spanned by the grid cell's upper-left and lower-right corners in the tiles' pixel grid; the two differ only by the
1 m cells along a cell's sides, so they should agree to within what half a meter of a cell's edge can change.

Prints the median, 99th percentile and largest of |warp - binned| over the raster's cells, the signed mean, how many
1 m cells went into a grid cell (fewest, median, most), and where the largest differences are.

Usage: check_true_average.py <warped raster> <tile dir> [...]
"""
import glob, os, sys
import numpy as np, rasterio
from rasterio.warp import transform as warp_transform

WARPED, DIRS = sys.argv[1], sys.argv[2:]
with rasterio.open(WARPED) as s:
    w = s.read(1).astype(np.float64)
    t = s.transform
    wnd = s.nodata
ny, nx = w.shape
west, north, cpd = t.c, t.f, round(1.0 / t.a)
tiles = sorted((t_ for d in DIRS for t_ in glob.glob(os.path.join(d, "*.tif"))), key=os.path.basename)
print(f"{WARPED}: {ny} x {nx} cells, 1/{cpd} degree, west {west:.10f} north {north:.10f}; {len(tiles)} tiles")
ext = []
for p in tiles:
    with rasterio.open(p) as s:
        assert s.crs.to_epsg() == 26915 and s.transform.a == 1.0 and s.transform.e == -1.0, p
        ext.append((round(s.transform.c), round(s.transform.f), s.width, s.height))
E0, N0 = min(e[0] for e in ext), max(e[1] for e in ext)
E1, N1 = max(e[0] + e[2] for e in ext), min(e[1] - e[3] for e in ext)
claimed = np.zeros((N0 - N1, E1 - E0), dtype=bool)       # the 1 m cells a later tile has given already
px, py = warp_transform("EPSG:26915", "EPSG:4326", [400000.5], [4875000.5])
print(f"rasterio {rasterio.__version__}, GDAL {rasterio.__gdal_version__}: 400000.5 E 4875000.5 N (UTM 15N) -> {px[0]:.9f} {py[0]:.9f}")
total = np.zeros(ny * nx)
count = np.zeros(ny * nx)
for p, (x0, y0, wd, ht) in reversed(list(zip(tiles, ext))):
    with rasterio.open(p) as s:
        z = s.read(1)
        nd = s.nodata
    r, c = N0 - y0, x0 - E0
    have = z != nd
    take = have & ~claimed[r:r + ht, c:c + wd]
    claimed[r:r + ht, c:c + wd] |= have
    for i0 in range(0, ht, 1000):
        ii, jj = np.nonzero(take[i0:i0 + 1000])
        if ii.size == 0:
            continue
        lon, lat = (np.asarray(v) for v in warp_transform("EPSG:26915", "EPSG:4326", x0 + jj + 0.5, y0 - (i0 + ii) - 0.5))
        col = np.floor((lon - west) * cpd).astype(np.int64)
        row = np.floor((north - lat) * cpd).astype(np.int64)
        ok = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
        k = row[ok] * nx + col[ok]
        total += np.bincount(k, weights=z[i0 + ii[ok], jj[ok]].astype(np.float64), minlength=ny * nx)
        count += np.bincount(k, minlength=ny * nx)
    print(f"  {os.path.basename(p)}: {int(take.sum())} of its 1 m cells given", flush=True)
n = count.reshape(ny, nx)
b = np.where(n > 0, total.reshape(ny, nx) / np.maximum(n, 1), np.nan)
good = (n > 0) & (w != wnd)
d = w - b
a = np.abs(d[good])
print(f"1 m cells per grid cell: fewest {int(n[good].min())}, median {int(np.median(n[good]))}, most {int(n[good].max())}; "
      f"grid cells with none {int((n == 0).sum())}")
print(f"|warp - binned| on {int(good.sum())} cells: median {np.median(a):.4e} m, 99th percentile {np.percentile(a, 99):.4e} m, "
      f"largest {a.max():.4f} m; signed mean {d[good].mean():+.3e} m")
ys, xs = np.nonzero(good)
for i in np.argsort(-a)[:8]:
    y, x = ys[i], xs[i]
    print(f"  {a[i]:.3f} m at row {y}, column {x} ({west + (x + 0.5) / cpd:.6f} E, {north - (y + 0.5) / cpd:.6f} N): warp {w[y, x]:.3f}, "
          f"binned {b[y, x]:.3f}, {int(n[y, x])} 1 m cells")
