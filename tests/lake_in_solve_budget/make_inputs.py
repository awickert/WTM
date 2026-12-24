#!/usr/bin/env python3
"""Synthetic inputs for tests/lake_in_solve_budget: the two bowls of tests/lake_in_solve_evaporation, with an outlet.

The same 20 x 20 grid, bowls and rim as tests/lake_in_solve_evaporation (and the channel of tests/lake_in_solve):
a row of cells at 59.2 m runs from bowl B east through the rim to the ocean, so the depression that holds both
bowls has its sill there, with ground at it. The ground holds its own water (conductivity 1e-10 m/s), so
the water that leaves for the ocean leaves over the surface, and how much of it leaves can be worked out from
the inputs (run.sh, OCEAN):
  - the lake, once full at its sill, sends on what its catchment gains beyond what it evaporates;
  - the rim and the outer end of the channel lie in no depression, and shed what rain they do not evaporate.
Precipitation 1.0 m/yr everywhere on land, land evaporation 0.3, open water 1.2: the lake fills, merges and
reaches the sill within about 10 yr and then spills for good.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

N = 20
REGION = "spill"
OUTDIR = os.path.join(HERE, "inputs")
CELLS_PER_DEGREE = 10.0
SOUTHERN_EDGE = -45.0
PIT_A, PIT_B = (9, 6), (9, 13)
SILL = 59.2
P, E, OWE = 1.0, 0.3, 1.2


def write(name, data, dtype="float32"):
    # Written under another name and then renamed, as tests/lake_in_solve_evaporation/make_inputs.py does.
    path = os.path.join(OUTDIR, f"{REGION}_{name}.tif")
    _write_tif(f"{path}.{os.getpid()}.part", data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)
    os.replace(f"{path}.{os.getpid()}.part", path)


y, x = np.mgrid[0:N, 0:N].astype(float)
dA = np.hypot(x - PIT_A[1], y - PIT_A[0])
dB = np.hypot(x - PIT_B[1], y - PIT_B[0])
topo = np.minimum(60.0 + 0.05 * np.minimum(dA, dB), np.minimum(50.0 + 1.2 * dA**1.5, 52.0 + 1.2 * dB**1.5))
topo[9, 15:N - 1] = SILL                        # the channel: ground at the sill, out through the rim
mask = np.ones((N, N), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0
rim = np.zeros((N, N), dtype=bool)
rim[1, 1:-1] = rim[-2, 1:-1] = rim[1:-1, 1] = rim[1:-1, -2] = True
rim[9, N - 2] = False                           # the channel passes the rim here
topo[rim] = 70.0
topo[mask == 0] = 0.0
topo = topo.astype(np.float32)


def full(v):
    return np.full((N, N), v, dtype=np.float32)


# WRITTEN ONLY WHEN RUN, never on import (run.sh imports the constants above).
if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    write("t0_topography", topo)
    write("t0_mask", mask)
    write("t0_slope", full(0.0))
    write("t0_precipitation", full(P))
    write("t0_evaporation", full(E))
    write("t0_open_water_evaporation", full(OWE))
    write("t0_winter_temperature", full(0.0))
    write("t0_runoff_ratio", full(0.0))
    write("horizontal_ksat", full(1e-10))
    write("porosity", full(0.25))
    print(f"wrote {REGION} inputs to {OUTDIR}; sill {SILL} m")
