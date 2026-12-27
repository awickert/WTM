#!/usr/bin/env python3
"""The arid fixture for ET_eff (#137): land evaporation ABOVE precipitation over part of the domain.

WHY IT EXISTS. Until 2026-12-10 no fixture in the tree had land evaporation above precipitation
anywhere -- measured 2026-10-03 across all 39 suites and 50 evaporation rasters: zero such cells. So
ET_eff = ET_input * A(wtd) was identically equal to ET_input wherever it ran, nothing exercised the
extinction ramp A, and nothing could exercise a NEGATIVE net source. This fixture is built so that one
run holds all three regions of the ramp at once:

  A = 1            the humid WEST half (P > ET) stays saturated, and a closed pit there holds a lake;
  0 < A < 1        the arid EAST half (ET = 4 x P) draws down into the ramp and stops where
                   ET * A(w) has fallen to what P and lateral inflow can supply;
  A = 0            a hill in the arid half drains its table below the 8 m extinction depth.

  ocean ring on the edges; land rises 1.5 m per cell inland from 2 m at the coast
  humid  west  (columns 1-11)   P = 1.0 + 0.02 * (row - 12) m/yr, ET = 0.3 m/yr
  arid   east  (columns 12-22)  P = 0.1 m/yr,                     ET = 0.4 m/yr
  pit    rows 8-13, columns 4-8, floor 3 m, inside a rim no lower than 6.5 m
  hill   centered at row 12, column 17, 30 m high, width 3 cells

THE ROW-VARYING HUMID PRECIPITATION IS FOR THE TEST, not the physics. tests/et_eff/run.sh recomputes
per-cell volumes in Python, which needs the model's cell areas, and areas vary by row. A precipitation
field that varies by row makes the KNOWN-ANSWER check on those areas sensitive to row ORIENTATION:
with it, the true orientation matches the model to 1.313e-12 and the mirrored one misses by 2.733e-04.
That sensitivity is what found the mirrored row geometry (benchmark/GRID_ROW_ORIENTATION.md).
With a uniform field the two would be indistinguishable.

Evaporation and precipitation also cover the OCEAN ring, as gridded climate inputs do. That is what
lets the suite catch ET being booked on cells the solve never reads.
"""
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

NX, NY = 24, 24
REGION, TIME = "et_eff", "t0"
OUTDIR = os.path.join(os.path.dirname(__file__), "inputs")
os.makedirs(OUTDIR, exist_ok=True)

# ~1.1 km x 0.79 km cells at 45 S: fine enough that lateral flow can drain the hill below the
# extinction depth, coarse enough that the vertical forcing still sets the arid table.
CELLS_PER_DEGREE = 100.0
SOUTHERN_EDGE    = -45.0


def write_tif(path, data, dtype="float32"):
    _write_tif(path, data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)


jj, ii = np.mgrid[0:NY, 0:NX]
topo = 2.0 + 1.5 * np.minimum.reduce([jj, ii, NY - 1 - jj, NX - 1 - ii]).astype(float)
topo = topo + 30.0 * np.exp(-(((jj - 12) / 3.0) ** 2 + ((ii - 17) / 3.0) ** 2))   # the arid hill
topo[8:14, 4:9] = 3.0                                                            # the humid pit
topo = topo.astype(np.float32)

mask = np.ones((NY, NX), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0

arid            = ii >= 12
precip          = np.where(arid, 0.1, 1.0 + 0.02 * (jj - 12)).astype(np.float32)
evap            = np.where(arid, 0.4, 0.3).astype(np.float32)
open_water_evap = np.full((NY, NX), 0.5, dtype=np.float32)   # the ponds' rate under method: iterated (OPEN_WATER)
winter_temp     = np.zeros((NY, NX), dtype=np.float32)
ksat            = np.full((NY, NX), 1e-5, dtype=np.float32)
porosity        = np.full((NY, NX), 0.25, dtype=np.float32)
starting_wt     = np.zeros((NY, NX), dtype=np.float64)       # table at the surface everywhere
# ZERO vertical conductivity: read only when infiltration_during_flow is on, which selects the SERIAL
# recharge path (tests/et_eff arm `sr`). At zero, FillSpillMerge's infiltration-during-flow takes
# nothing (CalculateInfiltration returns 0 for vert_ksat == 0), so the serial arm and its distributed
# comparator are the same model and differ only in which loop built the recharge -- at ONE step per
# report, as tests/et_eff runs. At more, they part: the serial path rescatters FillSpillMerge's table to
# the solve only at the start of a report (measured 2.409e+00 m of water at four steps per report).
vertical_ksat   = np.zeros((NY, NX), dtype=np.float32)

files = {
    f"{REGION}_{TIME}_topography.tif":             (topo, "float32"),
    f"{REGION}_{TIME}_slope.tif":                  (np.zeros((NY, NX), dtype=np.float32), "float32"),
    f"{REGION}_{TIME}_mask.tif":                   (mask, "float32"),
    f"{REGION}_{TIME}_precipitation.tif":          (precip, "float32"),
    f"{REGION}_{TIME}_evaporation.tif":            (evap, "float32"),
    f"{REGION}_{TIME}_open_water_evaporation.tif": (open_water_evap, "float32"),
    f"{REGION}_{TIME}_winter_temperature.tif":     (winter_temp, "float32"),
    f"{REGION}_horizontal_ksat.tif":               (ksat, "float32"),
    f"{REGION}_porosity.tif":                      (porosity, "float32"),
    f"{REGION}_vertical_ksat.tif":                 (vertical_ksat, "float32"),
    f"{REGION}_{TIME}_starting_wt.tif":            (starting_wt, "float64"),
}
for fname, (arr, dt) in files.items():
    write_tif(os.path.join(OUTDIR, fname), arr, dt)
print("Done: arid ET_eff fixture (humid west with a pit lake, arid east with a hill).")
