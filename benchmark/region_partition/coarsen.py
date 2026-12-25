#!/usr/bin/env python3
"""A REAL LANDSCAPE ON COARSER CELLS, for tests of regions and lakes that need real depression shapes in seconds.

Each coarse cell is a block of --factor by --factor cells (what is left over at the south and east edges is dropped).
It is land where at least half the block is land, and its elevation is the mean over the block's land. The outer ring
is set to not-land, so that a basin cut by the edge can drain there (as make_gebco_tile.py does).

THE RESULT IS ANOTHER LANDSCAPE, NOT AN APPROXIMATION OF THE FIRST: a mean fills narrow outlets and wipes out small
depressions. That does not matter to a test that compares two ways of cutting up the same grid.

Usage: python3 coarsen.py --topography T.tif --mask M.tif --factor 8 --name minneopa8 --out DIR
"""
import argparse
import os

import numpy as np
import rasterio
from rasterio.transform import Affine

ap = argparse.ArgumentParser()
for k in ("topography", "mask", "name", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--factor", type=int, required=True)
a = ap.parse_args()
n = a.factor
with rasterio.open(a.topography) as f:
    topo, profile = f.read(1).astype("float64"), f.profile
with rasterio.open(a.mask) as f:
    land = f.read(1) == 1
rows, cols = topo.shape[0] // n, topo.shape[1] // n


def blocks(x):
    return x[:rows * n, :cols * n].reshape(rows, n, cols, n).sum(axis=(1, 3))


count = blocks(land.astype("int64"))
z = blocks(np.where(land, topo, 0.0))
mask = 2 * count >= n * n
mask[0] = mask[-1] = mask[:, 0] = mask[:, -1] = False
z = np.where(mask, z / np.maximum(count, 1), 0.0)
os.makedirs(a.out, exist_ok=True)
profile.update(height=rows, width=cols, dtype="float32", nodata=None,
               transform=profile["transform"] * Affine.scale(n), tiled=False)
for k in ("blockxsize", "blockysize"):
    profile.pop(k, None)
for what, x in (("topography", z), ("mask", mask)):
    with rasterio.open(f"{a.out}/{a.name}_{what}.tif", "w", **profile) as f:
        f.write(x.astype("float32"), 1)
print(f"COARSE {a.name}: {cols} by {rows} cells from {topo.shape[1]} by {topo.shape[0]}, factor {n}; land {int(mask.sum())}; "
      f"elevation {z[mask].min():.2f} to {z[mask].max():.2f} m")
