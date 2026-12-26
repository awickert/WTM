#!/usr/bin/env python3
"""Inputs for tests/steady_start: tests/lake_in_solve's landscape (two bowls, a saddle, a channel at the sill through
a rim, an ocean ring) on cells of about 110 m instead of 11 km.

WHY NOT lake_in_solve's own inputs. Its cells are 0.1 degree wide, so a cell's groundwater flow to its neighbors is
tiny against what falls on it: every land cell's own recharge (0.35 m/yr) beats its own evaporation (0.1 m/yr), the
table stands at the ground everywhere, and the steady answer IS the saturated start (measured, Agate job 11252630:
the steady solve converged at its first evaluation, and the equilibrium runs from it and from saturation settled
to the same table). On cells of 1/1000 degree the flow down the slopes to the bowls is many times the recharge, the
table falls below the ground on the slopes, and the steady solve has work to do.

Regenerate with:  python3 make_inputs.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

N = 20
REGION = "twobasin1k"
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
os.makedirs(OUTDIR, exist_ok=True)
CELLS_PER_DEGREE = 1000.0
SOUTHERN_EDGE = 45.0


def write(name, data, dtype="float32"):
    _write_tif(os.path.join(OUTDIR, f"{REGION}_{name}.tif"), data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)


# The ground, exactly tests/lake_in_solve/make_inputs.py's.
y, x = np.mgrid[0:N, 0:N].astype(float)
dA = np.hypot(x - 6.0, y - 9.0)
dB = np.hypot(x - 13.0, y - 9.0)
topo = np.minimum(60.0 + 0.05 * np.minimum(dA, dB), np.minimum(50.0 + 1.2 * dA**1.5, 52.0 + 1.2 * dB**1.5))
topo[9, 15:N - 1] = 59.2
mask = np.ones((N, N), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0
rim = np.zeros((N, N), dtype=bool)
rim[1, 1:-1] = rim[-2, 1:-1] = rim[1:-1, 1] = rim[1:-1, -2] = True
rim[9, N - 2] = False
topo[rim] = 70.0
topo[mask == 0] = 0.0
topo = topo.astype(np.float32)


def full(v):
    return np.full((N, N), v, dtype=np.float32)


write("t0_topography", topo)
write("t0_mask", mask)
write("t0_slope", full(0.0))
write("t0_precipitation", full(0.35))
write("t0_evaporation", full(0.1))
write("t0_open_water_evaporation", full(0.6))
write("t0_winter_temperature", full(0.0))
write("t0_runoff_ratio", full(0.0))
write("horizontal_ksat", full(1e-5))
write("porosity", full(0.25))
print(f"wrote {REGION} inputs to {OUTDIR}")
