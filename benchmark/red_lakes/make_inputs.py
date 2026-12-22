#!/usr/bin/env python3
"""Inputs for benchmark/red_lakes: flat, lake-rich country, to test the lake method on large depressions.

Andy, 2026-12-20: "going around Upper and Lower Red Lake in northern Minnesota and the region that is
largely boggy, lakey, around it. This should show up even at 30 arcsecond resolution."

A tile of the GEBCO_08 30 arc-second grid: 47 to 49 N, 96.5 to 93.5 W (240 rows by 360 columns, about 900 m
cells). Upper and Lower Red Lake are at its center; the Red River valley is on its western edge.

THE EDGE OF THE DOMAIN IS A SET OF DRAINAGE DIVIDES (the recipe of benchmark/esquibel/divides, for a tile with
no sea). Every cell on the tile's edge is taken as an outlet, and a priority flood (Barnes et al. 2014) walking
uphill from them gives each cell the outlet it drains to. A BASIN is the land that drains to one edge cell: it is
bounded by divides everywhere but at that cell. The land of the model is the union of the basins of at least
MIN_BASIN cells (five basins, the largest holding both Red Lakes). Everything else is masked and given zero
conductivity, so no groundwater crosses the divides; ground elevations are untouched, so surface water that tops
a divide or reaches an outlet still leaves over it.
  (The first version of this file ringed the whole tile with ocean at head 0 and lowered the land to 1 m above
  it at its lowest: ground up to 315 m above a sea one cell away. Andy, 2026-12-20: "This is asking for
  failure." It gave cells at the tile's edge 1.3 m/yr of groundwater loss.)

WHAT IS REAL AND WHAT IS NOT. The elevations are GEBCO's, in whole meters; on country this flat the 1 m steps are
themselves a source of broad, shallow depressions. Climate and ground are uniform and only of the right order:
precipitation 0.60 m/yr, land evapotranspiration 0.45, open-water evaporation 0.70, conductivity 1e-5 m/s,
porosity 0.25. This is a test of how the lakes are computed, not a model of the Red Lakes.

Usage: make_inputs.py [path/to/gebco_08.nc]   (default ~/Dropbox/GIS/GEBCO_08/gebco_08.nc)
"""
import heapq
import os
import sys

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Dropbox/GIS/GEBCO_08/gebco_08.nc")
SOUTH, NORTH, WEST, EAST = 47.0, 49.0, -96.5, -93.5
CPD = 120
REGION = "redlakes"
OUTDIR = os.path.join(HERE, "inputs")
os.makedirs(OUTDIR, exist_ok=True)

d = netCDF4.Dataset(SRC)
nx_all, ny_all = (int(v) for v in d.variables["dimension"][:])
assert (nx_all, ny_all) == (43200, 21600), "expected the GEBCO_08 30 arc-second grid"
r0, r1 = int(round((90.0 - NORTH) * CPD)), int(round((90.0 - SOUTH) * CPD))     # rows run north to south
c0, c1 = int(round((WEST + 180.0) * CPD)), int(round((EAST + 180.0) * CPD))
z = d.variables["z"]
raw = np.stack([np.asarray(z[r * nx_all + c0: r * nx_all + c1], dtype=np.float32) for r in range(r0, r1)])
ny, nx = raw.shape

MIN_BASIN = 6000   # cells; the five largest basins of the tile are 25022, 15812, 7250, 7194 and 6259 cells
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
basin = np.zeros((ny, nx), np.int32)
done = np.zeros((ny, nx), bool)
heap, nb, count = [], 0, 0
for j in range(ny):
    for i in range(nx):
        if j in (0, ny - 1) or i in (0, nx - 1):
            nb += 1
            basin[j, i] = nb
            done[j, i] = True
            heapq.heappush(heap, (float(raw[j, i]), count, j, i))
            count += 1
while heap:
    e, _, j, i = heapq.heappop(heap)
    for dj, di in N8:
        a, b = j + dj, i + di
        if 0 <= a < ny and 0 <= b < nx and not done[a, b]:
            done[a, b] = True
            basin[a, b] = basin[j, i]
            heapq.heappush(heap, (max(float(raw[a, b]), e), count, a, b))
            count += 1
size = np.bincount(basin.ravel(), minlength=nb + 1)
keep = size >= MIN_BASIN
edge = np.zeros((ny, nx), bool)
edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
mask = (keep[basin] & ~edge).astype(np.float32)   # the outlet cells themselves stay outside: water leaves into them
topo = raw.astype(np.float32)


def write(name, data):
    _write_tif(os.path.join(OUTDIR, f"{REGION}_{name}.tif"), data, CPD, SOUTH, western_edge=WEST, dtype="float32")


def full(v):
    return np.full((ny, nx), v, dtype=np.float32)


write("t0_topography", topo)
write("t0_mask", mask)
write("t0_slope", full(0.0))
write("t0_precipitation", full(0.60))
write("t0_evaporation", full(0.45))
write("t0_open_water_evaporation", full(0.70))
write("t0_winter_temperature", full(0.0))
write("t0_runoff_ratio", full(0.0))
write("horizontal_ksat", np.where(mask > 0, 1e-5, 0.0).astype(np.float32))
write("porosity", full(0.25))
land = mask > 0
vals, counts = np.unique(raw[land], return_counts=True)
print(f"wrote {REGION} inputs to {OUTDIR}: {ny} x {nx} cells, {int(land.sum())} land in {int(keep.sum())} whole basins "
      f"(of {nb} edge outlets); masked, no conductivity: {int((~land).sum())}")
print(f"elevation on land {raw[land].min():.0f} to {raw[land].max():.0f} m; most common {vals[counts.argmax()]:.0f} m, "
      f"{counts.max()} cells; at 48.0 N 95.0 W (Lower Red Lake): {raw[int((NORTH - 48.0) * CPD), int((-95.0 - WEST) * CPD)]:.0f} m, "
      f"in the model: {bool(land[int((NORTH - 48.0) * CPD), int((-95.0 - WEST) * CPD)])}")
