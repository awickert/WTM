#!/usr/bin/env python3
"""Check the Australia mask (make_inputs.py) against two things it was not made from.

(1) GEBCO_2026's type identifier grid (TID): code 0 is a land cell of the land compilation. At 240 cpd each
    mask cell is one TID cell; at a coarser grid a cell counts as TID land when most of its TID cells are.
(2) Natural Earth's 1:50m countries (Andy's copy, ne_50m_admin_0_countries_lakes): land cells inside another
    country's polygon (there should be none), and how much of Australia's polygon the mask has as ocean.

Usage: check_mask.py <cells per degree> [--data DIR] [--countries SHP]
Light: rasterizes two polygons and compares arrays.
"""
import argparse
import os

import fiona
import numpy as np
import rasterio
from rasterio import features
from shapely.geometry import box, shape

ap = argparse.ArgumentParser()
ap.add_argument("cpd", type=int)
ap.add_argument("--data", default=os.environ.get("AUSTRALIA_DATA", "/media/awickert/wakpa/WTM-australia-data"))
ap.add_argument("--countries", default="/home/awickert/Dropbox/GIS/countries_50M/ne_50m_admin_0_countries_lakes.shp")
a = ap.parse_args()
d = os.path.join(a.data, "derived")
with rasterio.open(os.path.join(d, f"inputs_{a.cpd}", "australia_t0_mask.tif")) as s:
    land = s.read(1) == 1
    tr, shp = s.transform, s.shape
with rasterio.open(os.path.join(d, "gebco_2026_tid_australia_240.tif")) as s:
    tid0 = s.read(1) == 0
f = 240 // a.cpd
tidland = tid0.reshape(shp[0], f, shp[1], f).mean(axis=(1, 3)) > 0.5
print(f"{a.cpd} cpd: {int(land.sum())} land cells in the mask; {int(tidland.sum())} TID-land cells in the box")
print(f"  mask land, TID not land: {int((land & ~tidland).sum())}; TID land, mask ocean: {int((tidland & ~land).sum())}")
frame = box(tr.c, tr.f + shp[0] * tr.e, tr.c + shp[1] * tr.a, tr.f)
aus, other = [], []
for feat in fiona.open(a.countries):
    g = shape(feat["geometry"])
    if not g.intersects(frame):
        continue
    (aus if feat["properties"]["adm0_a3"] == "AUS" else other).append((g, 1))
    print(f"  Natural Earth polygon in the box: {feat['properties']['admin']}")
ra = features.rasterize(aus, out_shape=shp, transform=tr, fill=0, dtype="uint8") > 0
ro = features.rasterize(other, out_shape=shp, transform=tr, fill=0, dtype="uint8") > 0 if other else np.zeros(shp, bool)
print(f"  mask land inside another country's polygon: {int((land & ro).sum())}")
print(f"  Australia's polygon: {int(ra.sum())} cells, of which mask land {int((ra & land).sum())}, mask ocean {int((ra & ~land).sum())}; "
      f"mask land outside every polygon: {int((land & ~ra & ~ro).sum())}")
