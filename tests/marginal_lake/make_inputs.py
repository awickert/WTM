#!/usr/bin/env python3
"""Synthetic inputs for tests/marginal_lake: the bowl of GitHub issue 6.

A 16 x 16 grid with an ocean ring. The interior is a bowl, topo = 100 - 8 exp(-r^2), about 100 m at
the rim and 92.4 m at the center, so the lake that forms has rings of cells at five elevations.
Open-water evaporation (2.0 m/yr) far exceeds the supply (precipitation 0.5, land ET 0.1), so the
lake is MARGINAL: it is held by the water routed to it and its size is set by evaporation, not by a
sill. Its shallowest ring holds centimeters of water, which is what the suite is about.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

N = 16
REGION = "bowl"
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
os.makedirs(OUTDIR, exist_ok=True)

# Intended grid: WTM derives geometry from the geotransform (#124), which the shared writer encodes.
CELLS_PER_DEGREE = 10.0
SOUTHERN_EDGE = -45.0


def write(name, data, dtype="float32"):
    _write_tif(os.path.join(OUTDIR, f"{REGION}_{name}.tif"), data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)


y, x = np.mgrid[0:N, 0:N]
r2 = ((x - 7.5) ** 2 + (y - 7.5) ** 2) / (7.5 / 2.5) ** 2
topo = (100.0 - 8.0 * np.exp(-r2)).astype(np.float32)
mask = np.ones((N, N), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0


def full(v):
    return np.full((N, N), v, dtype=np.float32)


write("t0_topography", topo)
write("t0_mask", mask)
write("t0_slope", full(0.0))
write("t0_precipitation", full(0.5))
write("t0_evaporation", full(0.1))
write("t0_open_water_evaporation", full(2.0))
write("t0_winter_temperature", full(0.0))
write("t0_runoff_ratio", full(0.0))
write("horizontal_ksat", full(1e-5))
write("porosity", full(0.25))
print(f"wrote {REGION} inputs to {OUTDIR}; interior elevation {topo[1:-1, 1:-1].min():.2f} to {topo[1:-1, 1:-1].max():.2f} m")
