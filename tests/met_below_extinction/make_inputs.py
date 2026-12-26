#!/usr/bin/env python3
"""Synthetic inputs for tests/met_below_extinction: a flat plateau whose water table starts below the extinction depth.

A 10 x 10 grid with an ocean ring and flat land at 100 m inside it. The ground holds its own water (horizontal
conductivity 1e-10 m/s), and the water table starts 12 m down everywhere on land, 4 m under the extinction depth (8 m),
so every land cell is below it for the whole run and no water reaches the surface.

Forcing: precipitation 0.5 m/yr, land evaporation 0.4 m/yr, runoff ratio 0.5. The rain that reaches the ground is
(1 - 0.5) x 0.5 = 0.25 m/yr, less than L: so below the extinction depth a cell evaporates exactly that, and its table
does not move (wtm::precip_reaching_ground, src/evaporation_path.hpp; Andy, 2026-12-26). With the raw precipitation in
its place a cell would evaporate min(L, P) = 0.4 m/yr against 0.25 m/yr received, and fall 0.15 m of water a year.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

N = 10
OUTDIR = os.path.join(HERE, "inputs")
CELLS_PER_DEGREE = 10.0
SOUTHERN_EDGE = -45.0
P, L, OWE, R = 0.5, 0.4, 1.0, 0.5   # m/yr, m/yr, m/yr, runoff ratio
START_WTD = -12.0                   # m: 4 m below the extinction depth of config.yaml

mask = np.ones((N, N), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0
topo = np.where(mask > 0, 100.0, 0.0).astype(np.float32)


def write(name, data, dtype="float32"):
    path = os.path.join(OUTDIR, f"{name}.tif")
    _write_tif(f"{path}.{os.getpid()}.part", data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)
    os.replace(f"{path}.{os.getpid()}.part", path)


def full(v):
    return np.full((N, N), v, dtype=np.float32)


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    write("flat_t0_topography", topo)
    write("flat_t0_mask", mask)
    write("flat_t0_slope", full(0.0))
    write("flat_t0_precipitation", full(P))
    write("flat_t0_evaporation", full(L))
    write("flat_t0_open_water_evaporation", full(OWE))
    write("flat_t0_winter_temperature", full(0.0))
    write("flat_t0_runoff_ratio", full(R))
    write("flat_horizontal_ksat", full(1e-10))
    write("flat_porosity", full(0.25))
    write("flat_start", np.where(mask > 0, START_WTD, 0.0), dtype="float64")
