#!/usr/bin/env python3
"""The north-row booking fixture (benchmark/GRID_ROW_ORIENTATION.md).

A north-up raster, 10 rows of 6 degrees from 60 N down to the equator and 6 columns of 6 degrees, with
precipitation on its NORTHERNMOST LAND ROW only (raster row 1, the band 48-54 N; row 0 is the ocean
ring). Every other cell, and all evaporation, is zero. So the volume the model books in its first step
is P * dt * (area of the 48-54 N band) * (land cells in that row), and nothing else.

THE SPAN IS THE POINT. The band raster row 1 should get (48-54 N) and the band a geometry counted up
from the south would give it (6-12 N) differ in area by a factor 1.57, so a mirrored row assignment
cannot pass at any tolerance. A narrow fixture near the equator, where most of this repository's
fixtures sit, cannot tell the two apart.
"""
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

NX, NY = 6, 10
REGION, TIME = "rowgeom", "t0"
OUTDIR = os.path.join(os.path.dirname(__file__), "inputs")
os.makedirs(OUTDIR, exist_ok=True)

CELLS_PER_DEGREE = 1.0 / 6.0   # 6-degree cells
SOUTHERN_EDGE    = 0.0         # north edge 60 N


def write_tif(path, data, dtype="float32"):
    _write_tif(path, data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)


mask = np.ones((NY, NX), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0       # ocean ring
topo = np.where(mask > 0, 10.0, -10.0).astype(np.float32)     # flat land 10 m above sea level

NORTH_LAND_ROW = 1
precip = np.zeros((NY, NX), dtype=np.float32)
precip[NORTH_LAND_ROW, :] = np.where(mask[NORTH_LAND_ROW] > 0, 1.0, 0.0)   # 1 m/yr, land cells only
zeros       = np.zeros((NY, NX), dtype=np.float32)
ksat        = np.full((NY, NX), 1e-5, dtype=np.float32)
porosity    = np.full((NY, NX), 0.25, dtype=np.float32)
starting_wt = np.where(mask > 0, -5.0, 0.0).astype(np.float64)   # 5 m below ground on land

files = {
    f"{REGION}_{TIME}_topography.tif":             (topo, "float32"),
    f"{REGION}_{TIME}_slope.tif":                  (zeros, "float32"),
    f"{REGION}_{TIME}_mask.tif":                   (mask, "float32"),
    f"{REGION}_{TIME}_precipitation.tif":          (precip, "float32"),
    f"{REGION}_{TIME}_evaporation.tif":            (zeros, "float32"),
    f"{REGION}_{TIME}_open_water_evaporation.tif": (zeros, "float32"),
    f"{REGION}_{TIME}_winter_temperature.tif":     (zeros, "float32"),
    f"{REGION}_horizontal_ksat.tif":               (ksat, "float32"),
    f"{REGION}_porosity.tif":                      (porosity, "float32"),
    f"{REGION}_vertical_ksat.tif":                 (zeros, "float32"),
    f"{REGION}_{TIME}_starting_wt.tif":            (starting_wt, "float64"),
}
for fname, (arr, dt) in files.items():
    write_tif(os.path.join(OUTDIR, fname), arr, dt)
print("Done: north-row booking fixture (60 N to the equator, precipitation on the northernmost land row).")
