#!/usr/bin/env python3
"""Single-pit fixture for the FSM<->recharge coupling iteration (#112).

ONE depression that fills and then spills off-map, chosen deliberately over a chain:

  rim 100 m (tilted towards the pit by 1e-4 m a cell since 2026-12-29: see TILT below), ocean ring on the edges
  pit    : floor 92 m, outlet sill 96 m -> spills OFF-MAP to the ocean

WHY ONE PIT. The subject here is the COUPLING, not the routing topology -- tests/fsm_cascade
already covers a spill chain. A single basin gives a clean two-regime run on one fixture: the
lake FILLS (transient, where the lagged coupling is the only place it can be wrong) and then
SITS at its sill (equilibrium, where the lag is identically zero by construction and iterating
must therefore change nothing). Both assertions this suite makes need one of those regimes.

Slow ksat, so water ponds and routes through FillSpillMerge rather than draining away -- with
fast drainage there would be no surface water and nothing to couple.
"""
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

NX, NY = 24, 24
REGION, TIME = "coupling_iteration", "t0"
OUTDIR = os.path.join(os.path.dirname(__file__), "inputs")
os.makedirs(OUTDIR, exist_ok=True)

# Intended grid; WTM derives geometry from the geotransform the shared writer encodes (#124).
CELLS_PER_DEGREE = 10.0
SOUTHERN_EDGE    = -45.0


def write_tif(path, data, dtype="float32"):
    _write_tif(path, data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)


topo = np.full((NY, NX), 100.0, dtype=np.float32)     # rim
topo[6:18, 5:19] = 92.0                               # the pit floor
topo[18:24, 10:14] = 96.0                             # outlet notch to the bottom ocean edge (sill 96)

# THE PLAIN IS TILTED TOWARDS THE LAKE, by TILT a cell (2026-12-29). Every cell of the 100 m plain is raised by TILT
# times its distance, in cells, from the middle of the map (the larger of its row and column distances), so that no two
# neighboring cells of the plain are level and each drains inward, to the lake. Only the outermost ring of land, which
# touches the sea, drains to the sea.
#   WHY. The plain was exactly level, 296 land cells at 100.000 m between the lake (floor 92 m) and the sea (0 m), so
# where its water went was a tie, decided by the depression hierarchy's rule for ties and not by the ground. Under the
# hierarchy's present rule (a flat goes whole to the lowest ground beside it; common/dephier/RULES.md) the level plain
# drains to the sea: the lake's depression went from 400 cells to 224, and the lake no longer filled.
TILT = 1.0e-4   # m a cell: float32 holds it at 100 m (its spacing there is 7.6e-06 m), and it is 1e-06 of the pit's depth
_j, _i = np.mgrid[0:NY, 0:NX]
_from_middle = np.maximum(np.abs(_j - (NY - 1) / 2.0), np.abs(_i - (NX - 1) / 2.0))
_plain = topo == 100.0
topo[_plain] = (100.0 + TILT * _from_middle[_plain]).astype(np.float32)
assert len(np.unique(topo[_plain])) == 6 and topo[_plain].min() > 100.0   # six rings of plain, none left level with another
# Measured on this suite (Agate, 2026-12-29): with the plain level and the present rule the lake stood 3.407585561 m
# deep at the end of the fixed-step arms, not at its sill (4 m), and CAP CONVERGENCE read 1.215e-04 m against 1e-06
# (jobs 11567003, 11575957); with the tilt it stands at 4.000000000 m on all 168 cells of its floor and CAP
# CONVERGENCE reads 2.842e-14 m, on the build before the rule changed as well (3.541e-14 m; job 11568625).

slope = np.zeros((NY, NX), dtype=np.float32)

mask = np.ones((NY, NX), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0

precip          = np.full((NY, NX), 3.0, dtype=np.float32)
evap            = np.full((NY, NX), 0.2, dtype=np.float32)
open_water_evap = np.full((NY, NX), 0.5, dtype=np.float32)
winter_temp     = np.zeros((NY, NX), dtype=np.float32)
ksat            = np.full((NY, NX), 1e-6, dtype=np.float32)   # slow: water ponds and routes via FSM
porosity        = np.full((NY, NX), 0.25, dtype=np.float32)
starting_wt     = np.zeros((NY, NX), dtype=np.float64)

files = {
    f"{REGION}_{TIME}_topography.tif":             (topo, "float32"),
    f"{REGION}_{TIME}_slope.tif":                  (slope, "float32"),
    f"{REGION}_{TIME}_mask.tif":                   (mask, "float32"),
    f"{REGION}_{TIME}_precipitation.tif":          (precip, "float32"),
    f"{REGION}_{TIME}_evaporation.tif":            (evap, "float32"),
    f"{REGION}_{TIME}_open_water_evaporation.tif": (open_water_evap, "float32"),
    f"{REGION}_{TIME}_winter_temperature.tif":     (winter_temp, "float32"),
    f"{REGION}_horizontal_ksat.tif":               (ksat, "float32"),
    f"{REGION}_porosity.tif":                      (porosity, "float32"),
    f"{REGION}_{TIME}_starting_wt.tif":            (starting_wt, "float64"),
}
for fname, (arr, dt) in files.items():
    write_tif(os.path.join(OUTDIR, fname), arr, dt)
print("Done: single-pit coupling fixture (floor 92, sill 96 -> ocean).")
