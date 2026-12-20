#!/usr/bin/env python3
"""Inputs for benchmark/red_lakes: flat, lake-rich country, to test the lake method on large depressions.

Andy, 2026-12-20: "going around Upper and Lower Red Lake in northern Minnesota and the region that is
largely boggy, lakey, around it. This should show up even at 30 arcsecond resolution."

A tile of the GEBCO_08 30 arc-second grid: 47 to 49 N, 96.5 to 93.5 W (240 rows by 360 columns, about 900 m
cells). Upper and Lower Red Lake are at its center; the Red River valley is on its western edge.

WHAT IS REAL AND WHAT IS NOT. The elevations are GEBCO's, in whole meters; on country this flat the 1 m steps
are themselves a source of broad, shallow depressions. They are lowered by a constant so that the lowest land is
1 m above the model's ocean, and the outermost ring of cells is made ocean (the model needs somewhere for water
to leave), so the tile's edges drain more freely than the real country does. Climate and ground are uniform
and only of the right order: precipitation 0.60 m/yr, land evapotranspiration 0.45, open-water evaporation
0.70, conductivity 1e-5 m/s, porosity 0.25. This is a test of how the lakes are computed, not a model of the
Red Lakes.

Usage: make_inputs.py [path/to/gebco_08.nc]   (default ~/Dropbox/GIS/GEBCO_08/gebco_08.nc)
"""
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
mask = np.ones((ny, nx), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0
datum = float(raw[mask > 0].min()) - 1.0
topo = (raw - datum).astype(np.float32)
topo[mask == 0] = 0.0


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
write("horizontal_ksat", full(1e-5))
write("porosity", full(0.25))
land = mask > 0
vals, counts = np.unique(raw[land], return_counts=True)
print(f"wrote {REGION} inputs to {OUTDIR}: {ny} x {nx} cells, {int(land.sum())} land")
print(f"GEBCO elevation on land {raw[land].min():.0f} to {raw[land].max():.0f} m (lowered by {datum:.0f} m); "
      f"most common elevation {vals[counts.argmax()]:.0f} m, {counts.max()} cells; "
      f"at 48.0 N 95.0 W (Lower Red Lake): {raw[int((NORTH - 48.0) * CPD), int((-95.0 - WEST) * CPD)]:.0f} m")
