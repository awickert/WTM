#!/usr/bin/env python3
"""Synthetic inputs for tests/pass_rows: one mask with every kind of row the residual's pass can meet.

The pattern, 20 columns by 24 rows ('#' land, '.' outside the mask), is written twice:

  passrows_edge  the pattern as it is (20 x 24): land at three edges of the grid (the first row is all land; rows
                 reach the first and the last column), so those cells take the off-map face.
  passrows_ring  the pattern with one more cell outside the mask all around (22 x 26), for the arms with the
                 lakes in the solve.

It has: a row that is all land; rows whose land starts and ends at different columns; cells outside the mask
BETWEEN land cells of a row (a hole of 14 cells inside the land, and gaps in two lower rows); a row with no
land between rows that have some; and six (seven with the ring) rows with no land at the end, so that a cut
into four rows of rectangles leaves the last rank with no land at all.

The ground is two bowls in the widest part of the land (floors 52 m and 54 m, seven cells apart, as in
tests/lake_in_solve) in ground that rises gently away from them from 60 m; outside the mask it is 0. Rain
(0.35 m/yr) exceeds evaporation on land (0.1), so from a saturated start the bowls hold lakes.

passrows_edge has a second time, t1, for the arms whose ground changes in the run: the same fields, and the ground
tilted, up by 0.3 m a column to the east and 0.2 m a row to the south. The rise of the ground from the opposite
neighbor, which a land cell at the edge of the grid takes for its off-map face, is then another at t1.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

PATTERN = [
    "####################",   # all land
    "..##############....",
    ".################...",
    "#######....#########",   # a hole inside the land: cells outside the mask between land cells
    "######......########",
    "#######....#########",
    "..################..",
    ".##################.",
    ".##################.",
    ".##################.",   # the bowls: floors at columns 6 and 13 of this row
    ".##################.",
    ".##################.",
    "..################..",
    "....................",   # no land, between rows that have some
    "........########....",
    "######....##########",   # a gap between land cells
    "#########....######.",   # and another
    "..#####.............",
    "....................",   # no land from here on: a rank that holds these rows holds none
    "....................",
    "....................",
    "....................",
    "....................",
    "....................",
]
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
os.makedirs(OUTDIR, exist_ok=True)

CELLS_PER_DEGREE = 10.0
SOUTHERN_EDGE = -45.0

pattern = np.array([[c == "#" for c in row] for row in PATTERN])
assert pattern.shape == (24, 20)
y, x = np.mgrid[0:24, 0:20].astype(float)
dA = np.hypot(x - 6.0, y - 9.0)
dB = np.hypot(x - 13.0, y - 9.0)
ground = np.minimum(60.0 + 0.05 * np.minimum(dA, dB), np.minimum(52.0 + 1.2 * dA**1.5, 54.0 + 1.2 * dB**1.5))


def write_region(region, land, topo):   # topo: the ground at each time
    def write(name, data):
        _write_tif(os.path.join(OUTDIR, f"{region}_{name}.tif"), data.astype(np.float32), CELLS_PER_DEGREE, SOUTHERN_EDGE,
                   dtype="float32")

    def full(v):
        return np.full(land.shape, v, dtype=np.float32)

    for time, ground_then in topo.items():
        write(f"{time}_topography", np.where(land, ground_then, 0.0))
        write(f"{time}_mask", land.astype(np.float32))
        write(f"{time}_slope", full(0.0))
        write(f"{time}_precipitation", full(0.35))
        write(f"{time}_evaporation", full(0.1))
        write(f"{time}_open_water_evaporation", full(0.6))
        write(f"{time}_winter_temperature", full(0.0))
        write(f"{time}_runoff_ratio", full(0.0))
    write("horizontal_ksat", full(1e-5))
    write("porosity", full(0.25))
    rows = [np.flatnonzero(r) for r in land]
    between = sum(int(r[-1] - r[0] + 1 - r.size) for r in rows if r.size)
    print(f"wrote {region} to {OUTDIR}: {land.shape[1]} by {land.shape[0]} cells, {int(land.sum())} land, "
          f"{between} cells outside the mask between land cells of a row, {sum(1 for r in rows if not r.size)} rows with no land")


write_region("passrows_edge", pattern, {"t0": ground, "t1": ground + 0.3 * x + 0.2 * y})
write_region("passrows_ring", np.pad(pattern, 1, constant_values=False), {"t0": np.pad(ground, 1, constant_values=0.0)})
