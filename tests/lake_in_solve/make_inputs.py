#!/usr/bin/env python3
"""Synthetic inputs for tests/lake_in_solve: two basins, a saddle, and an outlet over a sill.

A 20 x 20 grid with an ocean ring and a high rim (70 m) inside it. Inside the rim the ground falls
towards two bowls: A (floor 50 m) and B (floor 52 m), about seven cells apart. Where the bowls meet
the ground forms a saddle; a channel of cells at 59.2 m leads from B's side through the rim, so the
depression that holds both basins has its sill there, and has ground AT its sill.

Precipitation (1.5 m/yr) far exceeds evaporation (land 0.1, open water 0.6), so from a dry start A
and B fill, the lower one spills into the other, the two become one lake, and that lake goes over
the sill to the ocean: every event the lake network follows.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

N = 20
REGION = "twobasin"
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
os.makedirs(OUTDIR, exist_ok=True)

CELLS_PER_DEGREE = 10.0
SOUTHERN_EDGE = -45.0


def write(name, data, dtype="float32"):
    _write_tif(os.path.join(OUTDIR, f"{REGION}_{name}.tif"), data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)


y, x = np.mgrid[0:N, 0:N].astype(float)
dA = np.hypot(x - 6.0, y - 9.0)
dB = np.hypot(x - 13.0, y - 9.0)
topo = np.minimum(60.0 + 0.05 * np.minimum(dA, dB), np.minimum(50.0 + 1.2 * dA**1.5, 52.0 + 1.2 * dB**1.5))
topo[9, 15:N - 1] = 59.2                       # the channel: ground at the sill, out through the rim
mask = np.ones((N, N), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0
rim = np.zeros((N, N), dtype=bool)
rim[1, 1:-1] = rim[-2, 1:-1] = rim[1:-1, 1] = rim[1:-1, -2] = True
rim[9, N - 2] = False                          # the channel passes the rim here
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
write("vertical_ksat", full(0.0))    # read under infiltration_during_flow alone (tests/restart_continues, HAND-OFF)
write("porosity", full(0.25))
# A second start for the runoff-split arms: the water table 3 m below ground everywhere on land.
# From a saturated start all rain is shed whatever the split; from here the share that enters the
# ground first has pores to fill, and the share that runs off reaches the lakes at once.
write("start_3m_below", np.where(mask > 0, -3.0, 0.0).astype(np.float32))
inner = (mask > 0) & ~rim
print(f"wrote {REGION} inputs to {OUTDIR}; inside the rim {topo[inner].min():.2f} to {topo[inner].max():.2f} m, "
      f"saddle near {topo[9, 9]:.2f} to {topo[9, 10]:.2f} m, sill 59.20 m")
