#!/usr/bin/env python3
"""The WRF/Noah hybrid STATSGO/FAO top-layer soil texture (WPS geographical data, soiltype_top_30s) over the
Australia box, as a GeoTIFF that make_inputs.py reads: <data>/derived/soiltype_top_30s_australia.tif.

The WPS tiles are raw bytes, 1200 x 1200 a tile, one byte a cell, the 16 texture categories of Noah's STAS
table; the first row of a tile is its SOUTHERN row (WPS's default row order), and the tile named
XXXXX-XXXXX.YYYYY-YYYYY holds columns XXXXX to XXXXX and rows YYYYY to YYYYY, counted from 1 at the cell
whose center is 179.99583 W, 89.99583 S (the index file). So the cells are 30 arc-seconds, edges on
whole multiples of 1/120 degree from 180 W and 90 S, and the box's cells are whole cells of them.

Usage: soil_texture.py <directory holding the extracted soiltype_top_30s/> [--data DIR]
Light: reads about 20 tiles.
"""
import argparse
import os

import numpy as np
import rasterio
from rasterio.transform import from_origin

WEST, EAST, SOUTH, NORTH = 112.0, 154.0, -44.0, -10.0
ap = argparse.ArgumentParser()
ap.add_argument("tiles")
ap.add_argument("--data", default=os.environ.get("AUSTRALIA_DATA", "/media/awickert/wakpa/WTM-australia-data"))
a = ap.parse_args()
index = dict(l.strip().split("=", 1) for l in open(os.path.join(a.tiles, "index")) if "=" in l)
assert index["known_lat"] == "-89.99583" and index["known_lon"] == "-179.99583" and index["wordsize"] == "1"
assert index.get("row_order", "bottom_top") == "bottom_top"
T = int(index["tile_x"])
c0, c1 = int(round((WEST + 180) * 120)), int(round((EAST + 180) * 120))    # 0-based, end exclusive
r0, r1 = int(round((SOUTH + 90) * 120)), int(round((NORTH + 90) * 120))    # from the south
out = np.zeros((r1 - r0, c1 - c0), np.uint8)
for tc in range(c0 // T, (c1 - 1) // T + 1):
    for tr in range(r0 // T, (r1 - 1) // T + 1):
        name = f"{tc * T + 1:05d}-{tc * T + T:05d}.{tr * T + 1:05d}-{tr * T + T:05d}"
        tile = np.fromfile(os.path.join(a.tiles, name), np.uint8).reshape(T, T)   # row 0 = south
        ys, ye = max(r0, tr * T), min(r1, tr * T + T)
        xs, xe = max(c0, tc * T), min(c1, tc * T + T)
        out[ys - r0:ye - r0, xs - c0:xe - c0] = tile[ys - tr * T:ye - tr * T, xs - tc * T:xe - tc * T]
out = out[::-1]   # north up
path = os.path.join(a.data, "derived", "soiltype_top_30s_australia.tif")
with rasterio.open(path, "w", driver="GTiff", height=out.shape[0], width=out.shape[1], count=1, dtype="uint8",
                   crs="EPSG:4326", transform=from_origin(WEST, NORTH, 1 / 120, 1 / 120), compress="deflate") as d:
    d.write(out, 1)
v, n = np.unique(out, return_counts=True)
print(f"wrote {path}: {out.shape[0]} x {out.shape[1]}; categories " + ", ".join(f"{a_}:{b}" for a_, b in zip(v, n)))
