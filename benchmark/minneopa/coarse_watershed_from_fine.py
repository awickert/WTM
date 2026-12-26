#!/usr/bin/env python3
"""The 30 m DEM watershed's outline on a coarser grid, for a coarse spin-up (PROPOSAL, 2026-12-26).

Why: on a coarse grid the outlet's own DEM watershed (dem_watershed_widen.py --cpd) is not the 30 m one. At 1800 cells
per degree (60 m), on the box where the 30 m watershed closes at 282.17 km^2, it reaches the box's border at 1459.26
km^2 (Agate job 11227322): the averaged floor of the valley beside the outlet stands above the outlet cell's own ground,
so the valley's water leaves by the outlet. A spin-up must settle the same land as the 30 m run, so the coarse land is
taken from the 30 m watershed instead:
  coarse land   the coarse cells of which at least SHARE (default 0.5; a proposal) of the 30 m cells are in the 30 m
                watershed (both grids hang from the widened box's corner, so a coarse cell is k x k fine cells exactly)
  the outlet    the coarse outlet of dem_watershed_widen.py (make_inputs.py <cpd> outlet: the HUC-10 rule, the same
                place as the 30 m one), never land
  the box       the coarse cells covering the 30 m inputs' cut box (dem_watershed_crop.py's rows and columns)
Writes, for make_inputs.py <cpd> dem, in <outdir>: topography_dem_<cpd>.tif (the coarse widened box's ground, cut) and
watershed_dem_<cpd>.tif (1 on the land; tags: the outlet's row and column on the cut box, as dem_watershed_crop.py).
    python3 coarse_watershed_from_fine.py <coarse widened dir> <30 m widened dir> <30 m cut watershed_dem_3600.tif> <outdir> [SHARE]
"""
import os, sys
import numpy as np, rasterio
from rasterio.windows import Window

WC, WF, CUTF, OUT = sys.argv[1:5]
SHARE = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
with rasterio.open(os.path.join(WC, "topography.tif")) as s:
    zc, prof, tc = s.read(1), s.profile, s.transform
with rasterio.open(os.path.join(WC, "watershed.tif")) as s:
    tags = s.tags()
with rasterio.open(os.path.join(WF, "watershed.tif")) as s:
    sf, tf = s.read(1) > 0, s.transform
with rasterio.open(CUTF) as s:
    cut = s.tags()
CPD = int(round(1.0 / tc.a))
k = int(round(tc.a / tf.a))
assert k * CPD == 3600 and abs(tc.c - tf.c) < 1e-9 and abs(tc.f - tf.f) < 1e-9, "the grids do not hang from one corner"
ny, nx = zc.shape
assert sf.shape == (ny * k, nx * k), (sf.shape, zc.shape, k)
frac = sf.reshape(ny, k, nx, k).mean(axis=(1, 3))
land = frac >= SHARE
oy, ox = int(tags["outlet_row"]), int(tags["outlet_column"])
was_land = bool(land[oy, ox])
land[oy, ox] = False
r0, r1 = map(int, cut["rows"].split("-"))
c0, c1 = map(int, cut["columns"].split("-"))
y0, y1, x0, x1 = r0 // k, r1 // k + 1, c0 // k, c1 // k + 1
win = Window(x0, y0, x1 - x0, y1 - y0)
sub = land[y0:y1, x0:x1]
assert sub.sum() == land.sum(), "coarse land outside the cut box"
if sub[:2].any() or sub[-2:].any() or sub[:, :2].any() or sub[:, -2:].any():
    raise SystemExit("the coarse land reaches the border of the cut box")
beside = [(oy + dy, ox + dx) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)) if land[oy + dy, ox + dx]]
if not beside:
    raise SystemExit("no coarse land beside the outlet")
fine_in = sf.sum()
km2_fine = fine_in / k ** 2
print(f"COARSE WATERSHED FROM 30 m at {CPD} (k {k}, share {SHARE}): {int(land.sum())} coarse land cells against {fine_in} 30 m cells "
      f"({km2_fine:.1f} in coarse cells); the outlet at row {oy}, column {ox} of the widened box (it was "
      f"{'land, now not' if was_land else 'not land'}), land beside it {beside}; cut box rows {y0}-{y1 - 1}, columns {x0}-{x1 - 1}")
os.makedirs(OUT, exist_ok=True)
p = dict(prof)
p.update(width=x1 - x0, height=y1 - y0, transform=rasterio.windows.transform(win, tc))
with rasterio.open(os.path.join(OUT, f"topography_dem_{CPD}.tif"), "w", **p) as d:
    d.write(zc[y0:y1, x0:x1], 1)
p.update(dtype="uint8", nodata=None)
with rasterio.open(os.path.join(OUT, f"watershed_dem_{CPD}.tif"), "w", **p) as d:
    d.write(sub.astype(np.uint8), 1)
    d.update_tags(outlet_row=oy - y0, outlet_column=ox - x0, made_by="benchmark/minneopa/coarse_watershed_from_fine.py",
                  from_box=WC, from_fine=WF, share=SHARE, rows=f"{y0}-{y1 - 1}", columns=f"{x0}-{x1 - 1}")
print(f"wrote {OUT}/topography_dem_{CPD}.tif and watershed_dem_{CPD}.tif")
