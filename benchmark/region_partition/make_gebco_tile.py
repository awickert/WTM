#!/usr/bin/env python3
"""A CONTINENTAL TILE FOR THE PARTITION TOOL, cut from GEBCO_08 (30 arc-seconds; the project's copy on the laptop,
/home/awickert/Dropbox/GIS/GEBCO_08/gebco_08.nc, the old one-dimensional format: z of 43200 x 21600 int16, row 0 at
the north edge, cells registered by their areas from -180 and 90).

Writes <out>/<name>_topography.tif and <out>/<name>_mask.tif. The mask is land where GEBCO is above 0, and the
grid's outer ring is set to 0 (not land), as examples/island_equilibrium/demo.py make_corsica does, so that a tile
cut out of a continent has somewhere to drain at its edges: the hierarchy needs OCEAN cells (src/dephier.hpp:389).
Topography on land is at least 0.5 m (also as make_corsica). Both choices are PROPOSALS for a count, not a model run.

Usage: python3 make_gebco_tile.py --west -125.5 --east -115.5 --south 42 --north 49 --name pnw --out DIR
Reads only the tile's rows (memory-mapped); seconds of one core.
"""
import argparse
import os

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.io import netcdf_file

ap = argparse.ArgumentParser()
ap.add_argument("--gebco", default="/home/awickert/Dropbox/GIS/GEBCO_08/gebco_08.nc")
for k in ("west", "east", "south", "north"):
    ap.add_argument("--" + k, type=float, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
f = netcdf_file(a.gebco, "r", mmap=True)
NX, NY = (int(v) for v in f.variables["dimension"].data)
d = float(f.variables["spacing"].data[0])
c0, c1 = int(round((a.west + 180) / d)), int(round((a.east + 180) / d))
r0, r1 = int(round((90 - a.north) / d)), int(round((90 - a.south) / d))
z = f.variables["z"].data
dem = np.empty((r1 - r0, c1 - c0), dtype="float32")
for r in range(r0, r1):
    dem[r - r0] = z[r * NX + c0: r * NX + c1]
del z
mask = (dem > 0).astype("float32")
mask[0] = mask[-1] = mask[:, 0] = mask[:, -1] = 0
topo = np.where(mask > 0, np.maximum(dem, 0.5), 0.0).astype("float32")
os.makedirs(a.out, exist_ok=True)
prof = dict(driver="GTiff", width=dem.shape[1], height=dem.shape[0], count=1, dtype="float32", crs="EPSG:4326",
            transform=from_origin(-180 + c0 * d, 90 - r0 * d, d, d), compress="deflate")
for nm, arr in (("topography", topo), ("mask", mask)):
    with rasterio.open(os.path.join(a.out, f"{a.name}_{nm}.tif"), "w", **prof) as dst:
        dst.write(arr, 1)
print(f"{a.name}: {dem.shape[1]} by {dem.shape[0]} cells, land {int(mask.sum())}, west {-180 + c0 * d:.4f} north {90 - r0 * d:.4f}")
