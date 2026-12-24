#!/usr/bin/env python3
"""Synthetic inputs for tests/lake_in_solve_ranks: many lakes in chains, cut by every rank count.

A 34 x 34 grid with an ocean ring. The land is a sum of sine modes (tests/spectral_terrain.py:
deterministic, band-limited) on a plane that falls to the south: a three-by-three field of hills and
pits, so the depression hierarchy has many leaves, and the plane makes the pits spill one into the
next and then over the south coast. Precipitation far above evaporation fills the pits within the run,
so that their overflow runs from lake to lake. The run prints how the lake units fall on the ranks
(transient_groundwater.cpp: units, units on more than one rank, overflow links that cross ranks);
run.sh asserts from those lines that the cut is crossed at every rank count it compares.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from spectral_terrain import spectral_terrain  # noqa: E402
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

N = 34
REGION = "chains"
OUTDIR = os.path.join(HERE, "inputs")
os.makedirs(OUTDIR, exist_ok=True)
CELLS_PER_DEGREE = 10.0
SOUTHERN_EDGE = -45.0
MODES = [(3, 3, 6.0), (1, 2, 2.0, 0.4)]   # (kx, ky, amplitude m[, phase]): the pits, and a longer wave that tilts them
SLOPE = 0.25                               # m per cell, falling to the south (towards the last row)


def write(name, data, dtype="float32"):
    # Written under another name and then renamed, as tests/lake_in_solve_evaporation/make_inputs.py does
    # (tests/lake_in_solve_restart reads this fixture too).
    path = os.path.join(OUTDIR, f"{REGION}_{name}.tif")
    _write_tif(f"{path}.{os.getpid()}.part", data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)
    os.replace(f"{path}.{os.getpid()}.part", path)


topo, mask = spectral_terrain((N, N), MODES, base=40.0)
y, x = np.mgrid[0:N, 0:N].astype(float)
topo = (topo + SLOPE * (N - 1 - y)).astype(np.float32)
# A BAY of ocean in the south-east corner, so that the land is not spread evenly over the grid and the
# cuts by land and by work (parallel.rank_cut) differ from the equal one.
mask[N - 12:, N - 11:] = 0
topo[mask == 0] = 0.0


def full(v):
    return np.full((N, N), v, dtype=np.float32)


write("t0_topography", topo)
write("t0_mask", mask)
write("t0_slope", full(0.0))
write("t0_precipitation", full(0.4))
write("t0_evaporation", full(0.1))
write("t0_open_water_evaporation", full(0.3))
write("t0_winter_temperature", full(0.0))
write("t0_runoff_ratio", full(0.0))
write("horizontal_ksat", full(1e-5))
write("porosity", full(0.25))
write("start_3m_below", np.where(mask > 0, -3.0, 0.0).astype(np.float32))
if __name__ == "__main__":
    land = mask > 0
    print(f"wrote {REGION} inputs to {OUTDIR}: land {topo[land].min():.2f} to {topo[land].max():.2f} m")
