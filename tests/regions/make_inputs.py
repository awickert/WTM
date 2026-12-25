#!/usr/bin/env python3
"""Inputs for tests/regions: the small landscapes of tests/landscapes, and `necks` (owner_maps.py), one weather for all.

Cells of 1/30 degree (3 to 4 km), so that in the run's 12 years groundwater moves between neighbors by enough to see and
not by so much that it drains the lakes. Rain far above evaporation, from a table 3 m down: the ground fills first,
and then the pits. The ground is lowered by whole meters where it stands high, so that its lowest cell is 1 to 2 m above the
sea and not 40 or 240: the shape is the landscape's to the last bit (asserted), and the coast does not drain it.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import owner_maps  # noqa: E402
from wtm_testgrid import write_tif  # noqa: E402

OUTDIR = os.path.join(HERE, "inputs")
CELLS_PER_DEGREE, SOUTHERN_EDGE = 30.0, -45.0
START = {"no_lake": -30.0}   # m. From 3 m down its table ends at the surface everywhere, and two runs then agree on zeros.
NAMES = [n for n in owner_maps.L.EXPECT] + ["necks"]


def ground(name):
    z, land = owner_maps.read(name)
    lower = np.float32(max(np.floor(z[land].min()) - 1, 0))
    low = np.where(land, z - lower, np.float32(0))
    assert np.array_equal(low[land].astype(float) + float(lower), z[land].astype(float)), name
    return low, land


def make(name):
    z, land = ground(name)

    def write(what, data, dtype="float32"):
        # Under another name first and then renamed, so that a reader never finds half a file.
        path = os.path.join(OUTDIR, f"{name}_{what}.tif")
        write_tif(f"{path}.{os.getpid()}.part", data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)
        os.replace(f"{path}.{os.getpid()}.part", path)

    write("t0_topography", z)
    write("t0_mask", land.astype("float32"))
    for what, value in (("t0_slope", 0.0), ("t0_precipitation", 0.5), ("t0_evaporation", 0.1),
                        ("t0_open_water_evaporation", 0.3), ("t0_winter_temperature", 0.0), ("t0_runoff_ratio", 0.0),
                        ("horizontal_ksat", 1e-5), ("porosity", 0.25)):
        write(what, np.full(z.shape, value, dtype="float32"))
    write("start", np.where(land, START.get(name, -3.0), 0.0).astype("float32"))


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    for name in sys.argv[1:] or NAMES:
        make(name)
