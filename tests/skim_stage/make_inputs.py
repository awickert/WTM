#!/usr/bin/env python3
"""A draining hill with seeps at its foot and nowhere for surface water to stay.

For tests/skim_stage. The suite needs cells that shed water at the land surface at a rate that
CHANGES within a time step, and it needs everything else about a coupling pass to stay put, so that
one pass can be compared with the next:

  ocean ring on the edges; land rises 1.5 m per cell inland from 2 m at the coast
  hill   centered at row 12, column 12, 40 m high, width 4 cells
  P = 0.6 m/yr everywhere; no evaporation of either kind
  the water table starts at the surface everywhere

The hill starts full and drains for decades, so the seeps around its foot weaken step by step and
within each step. There is no closed depression (the land falls monotonically from the hill to the
coast), so the routing carries every skim to the ocean and places nothing; and with no evaporation
the evaporation term cannot move between passes. The only thing a second pass sees that the first
did not is the first pass's skim, taken off the recharge.
"""
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

NX, NY = 24, 24
REGION, TIME = "skim_stage", "t0"
OUTDIR = os.path.join(os.path.dirname(__file__), "inputs")
os.makedirs(OUTDIR, exist_ok=True)

CELLS_PER_DEGREE = 100.0   # as tests/et_eff: about 1.1 km x 0.79 km cells at 45 S
SOUTHERN_EDGE    = -45.0


def write_tif(path, data, dtype="float32"):
    _write_tif(path, data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)


jj, ii = np.mgrid[0:NY, 0:NX]
topo = 2.0 + 1.5 * np.minimum.reduce([jj, ii, NY - 1 - jj, NX - 1 - ii]).astype(float)
topo = topo + 40.0 * np.exp(-(((jj - 12) / 4.0) ** 2 + ((ii - 12) / 4.0) ** 2))
topo = topo.astype(np.float32)

mask = np.ones((NY, NX), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0

# NO CLOSED DEPRESSION, checked here rather than assumed: every land cell has a strictly lower
# 4-neighbor, so the routing has nowhere to leave water.
for j in range(1, NY - 1):
    for i in range(1, NX - 1):
        lower = min(topo[j - 1, i], topo[j + 1, i], topo[j, i - 1], topo[j, i + 1])
        if not lower < topo[j, i]:
            sys.exit(f"make_inputs: cell ({j},{i}) has no lower neighbor; the fixture must have no pit")

zeros = np.zeros((NY, NX), dtype=np.float32)
files = {
    f"{REGION}_{TIME}_topography.tif":             (topo, "float32"),
    f"{REGION}_{TIME}_slope.tif":                  (zeros, "float32"),
    f"{REGION}_{TIME}_mask.tif":                   (mask, "float32"),
    f"{REGION}_{TIME}_precipitation.tif":          (np.full((NY, NX), 0.6, dtype=np.float32), "float32"),
    f"{REGION}_{TIME}_evaporation.tif":            (zeros, "float32"),
    f"{REGION}_{TIME}_open_water_evaporation.tif": (zeros, "float32"),
    f"{REGION}_{TIME}_winter_temperature.tif":     (zeros, "float32"),
    f"{REGION}_horizontal_ksat.tif":               (np.full((NY, NX), 1e-5, dtype=np.float32), "float32"),
    f"{REGION}_porosity.tif":                      (np.full((NY, NX), 0.25, dtype=np.float32), "float32"),
    f"{REGION}_vertical_ksat.tif":                 (zeros, "float32"),
    f"{REGION}_{TIME}_starting_wt.tif":            (np.zeros((NY, NX), dtype=np.float64), "float64"),
}
for fname, (arr, dt) in files.items():
    write_tif(os.path.join(OUTDIR, fname), arr, dt)
print("Done: draining-hill fixture for tests/skim_stage (seeps, no pit, no evaporation).")
