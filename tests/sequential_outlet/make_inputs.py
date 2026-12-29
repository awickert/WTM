#!/usr/bin/env python3
"""Fixtures for tests/sequential_outlet: a study area inside an outline of cells without data, with ONE outlet in the
outline, run by both models.

Every fixture is a small lat-lon grid (EPSG:4326, tests/wtm_testgrid.py): cells of 1/1000 degree from 45 N (about 79 m
east-west, 111 m north-south), 11 rows by 24 columns. The outer ring of cells (rows 0 and 10, columns 0 and 23) has no
data in the mask (-9999, the file's declared no-data value): the study area's outline. The land is the 9 x 22 cells
inside it. There is no sea. One cell of the ring, row 5, column 0, is an OUTLET (mask 2): its own ground is a fixed
water level for the groundwater and the surface water of the land beside it, and the rest of the ring is closed to
both. Precipitation 0.3 m/yr, no evaporation, ksat 1e-5 m/s, porosity 0.25, the slope raster the ground's own
gradient. With that conductivity the water table reaches the ground over most of the land, so surface water runs.

THE GROUND, a valley falling west towards the outlet's row:
    z = 10 + 0.2 (i - 1) + 0.05 |j - 5| + 0.013 j       (i the column, j the row; land 1 <= i <= 22, 1 <= j <= 9)
The small tilt to the south (0.013 m a row, as tests/landscapes and svspilltilt do it) keeps any two cells off one
elevation, so that no sill is tied and no lake's rim lies at its level along a row of cells
(tests/bvp_equals_equilibrium, bowl_spilling_flat_sill: a lake whose rim sits at its level feeds that rim).

  soslope   the valley alone, and the outlet's ground 1 m below the land cell beside it (row 5, column 1). Every land
            cell has a lower neighbor or the outlet below it: NO CLOSED DEPRESSION. The two models must give the same
            water table (run.sh, SAME).
  sopond    the valley, and three depressions, each of which the outlet's closed outline makes:
              THE OUTLET POND  the outlet's ground is 10.6037 m, ABOVE the land beside it (10.065 m at row 5, column
                               1): the 24 cells below that level, in columns 1 to 3, are a depression
                               whose sill is the outlet itself. Its water stands at the outlet's level when it is full.
                               The sill cell of that depression is a land cell beside the outlet whose ground lies below
                               the sill: the case FillDepressions skipped until 2026-12-27 (src/fill_spill_merge.hpp).
              THE BOWL         a round bowl 3 m deep, radius 3 cells, centered at row 5, column 12, spilling west.
              THE TRENCH       row 1, columns 15 to 19, lowered 1.5 m against the north outline. Its lowest sill is on
                               its land side, so with the outline closed water stands in it against the outline; with
                               the outline open (no outlet: the sequentially coupled model's network before 2026-12-27) it would
                               drain north over the outline at once.
  sopond_t1 sopond's END STATE for the transient arm: the same in every field but the outlet's ground, raised 2 m (to
            12.6037 m). A transient run interpolates its inputs from start to end, but an outlet keeps the level of the
            starting topography (src/irf.cpp, UpdateTransientArrays): the pond must stand at 10.6037 m at the end.

Regenerate with:  python3 make_inputs.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
CPD, SOUTH = 1000.0, 45.0
EARTH = 6371000.0
NO_DATA = -9999.0
NY, NX = 11, 24
OUTLET = (5, 0)            # row, column of the outlet in the ring
POND_LEVEL = 10.6037       # sopond's outlet ground (m)

j, i = np.mgrid[0:NY, 0:NX].astype(float)
valley = 10.0 + 0.2 * (i - 1) + 0.05 * np.abs(j - 5) + 0.013 * j

mask = np.ones((NY, NX), np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = NO_DATA
mask[OUTLET] = 2.0
land = mask == 1.0


def slope_of(topo):
    lat = np.radians(SOUTH + (NY - 1 - np.arange(NY) + 0.5) / CPD)
    dx = EARTH * np.radians(1.0 / CPD) * np.cos(lat)[:, None]
    dy = EARTH * np.radians(1.0 / CPD)
    gy, gx = np.gradient(topo.astype(float))
    return np.hypot(gx / dx, gy / dy)


def write(region, time, topo):
    """The time-dependent inputs at `time` (t0 or t1) and the static ones. Outside the study area the ground is 0,
    except at the outlet, whose ground is its level."""
    topo = np.where(land | (mask == 2.0), topo, 0.0)
    full = lambda v: np.full((NY, NX), v, np.float32)
    fields = {"topography": topo, "slope": slope_of(np.where(land, topo, topo[land].min())), "precipitation": full(0.3),
              "evaporation": full(0.0), "open_water_evaporation": full(0.0), "winter_temperature": full(0.0)}
    for name, a in fields.items():
        write_tif(os.path.join(OUT, f"{region}_{time}_{name}.tif"), np.asarray(a, np.float32), CPD, SOUTH, dtype="float32")
    write_tif(os.path.join(OUT, f"{region}_{time}_mask.tif"), mask, CPD, SOUTH, dtype="float32", nodata=NO_DATA)
    write_tif(os.path.join(OUT, f"{region}_horizontal_ksat.tif"), full(1e-5), CPD, SOUTH, dtype="float32")
    write_tif(os.path.join(OUT, f"{region}_porosity.tif"), full(0.25), CPD, SOUTH, dtype="float32")


def soslope():
    """The valley, the outlet 1 m below the land cell beside it."""
    z = valley.copy()
    z[OUTLET] = valley[5, 1] - 1.0
    return z


def sopond(time="t0"):
    """The valley with the bowl and the trench, the outlet above the land beside it; at t1 the outlet 2 m higher."""
    r2 = ((j - 5) ** 2 + (i - 12) ** 2) / 3.0 ** 2
    z = valley - 3.0 * np.clip(1.0 - r2, 0.0, None)
    z[1, 15:20] -= 1.5
    z[OUTLET] = POND_LEVEL + (2.0 if time == "t1" else 0.0)
    return z


def outlet_pond(topo):
    """The land cells below the outlet's level that are joined to the land beside the outlet through such cells, by
    the eight neighbors: the cells of the outlet pond (run.sh reads them from here)."""
    below = land & (topo < POND_LEVEL)
    pond = np.zeros_like(below)
    todo = [(5, 1)]
    while todo:
        a, b = todo.pop()
        if not (0 <= a < NY and 0 <= b < NX) or pond[a, b] or not below[a, b]:
            continue
        pond[a, b] = True
        todo += [(a + da, b + db) for da in (-1, 0, 1) for db in (-1, 0, 1) if da or db]
    return pond


TRENCH = [(1, c) for c in range(15, 20)]   # row, column of the trench's cells, against the north outline


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    write("soslope", "t0", soslope())
    write("sopond", "t0", sopond("t0"))
    write("sopond", "t1", sopond("t1"))
    p = outlet_pond(sopond())
    print("wrote", OUT, "-- soslope sopond (t0, t1)")
    print(f"sopond: the outlet pond is {int(p.sum())} land cells below the outlet's level {POND_LEVEL} m, in columns "
          f"{int(i[p].min())} to {int(i[p].max())}; the land beside the outlet at {valley[5, 1]:.4f} m")
