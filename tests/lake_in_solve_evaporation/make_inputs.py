#!/usr/bin/env python3
"""Synthetic inputs for tests/lake_in_solve_evaporation: two bowls in a closed rim, lakes set by evaporation.

A 20 x 20 grid with an ocean ring and a closed rim (70 m) inside it: no channel, so no lake can
leave. Inside the rim two bowls, A (floor 50 m, at row 9, column 6) and B (floor 52 m, at row 9,
column 13), the topography of tests/lake_in_solve without its outlet. Between them a saddle;
expect.py finds its elevation from the grid.

The ground holds its own water: horizontal conductivity 1e-10 m/s, so what a lake does is set by
precipitation, land evaporation and open-water evaporation alone, and expect.py can say from the
inputs where each lake comes to rest. On the rim, precipitation equals land evaporation, so the
rim cells, which shed to the ocean, shed nothing.

Two forcings, as two regions with the same ground:
  rise   precipitation 0.58 m/yr, land 0.3, open water 1.2. From a saturated start both bowls fill,
         one reaches the saddle and runs into the other, they become one lake, and that lake comes
         to rest ABOVE the saddle, at a level set by evaporation.
  fall   precipitation 0.40 m/yr, land 0.3, open water 1.5. From one lake standing at 59.5 m, above
         the saddle, the lake falls, reaches the saddle and becomes two, and each comes to rest
         BELOW the saddle, at its own level. A second start for the same forcing: a lake in each bowl
         at 58.0 m, below the saddle, so that the two fall to the same rest without a split.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from wtm_testgrid import write_tif as _write_tif  # noqa: E402

N = 20
OUTDIR = os.path.join(HERE, "inputs")
CELLS_PER_DEGREE = 10.0
SOUTHERN_EDGE = -45.0
PIT_A, PIT_B = (9, 6), (9, 13)
FALL_START_LEVEL = 59.5       # one lake over both bowls, above the saddle: it falls and splits
FALL_LOW_START_LEVEL = 58.0   # a lake in each bowl, below the saddle: they fall without a split
FORCING = {   # region: (precipitation inside the rim, land evaporation, open-water evaporation), m/yr
    "rise": (0.58, 0.3, 1.2),
    "fall": (0.40, 0.3, 1.5),
}


def write(name, data, dtype="float32"):
    # Written under another name and then renamed, so that a suite reading the file while another makes it
    # sees the whole file or none (tests/check.sh -j runs suites that share this fixture at once).
    path = os.path.join(OUTDIR, f"{name}.tif")
    _write_tif(f"{path}.{os.getpid()}.part", data, CELLS_PER_DEGREE, SOUTHERN_EDGE, dtype=dtype)
    os.replace(f"{path}.{os.getpid()}.part", path)


y, x = np.mgrid[0:N, 0:N].astype(float)
dA = np.hypot(x - PIT_A[1], y - PIT_A[0])
dB = np.hypot(x - PIT_B[1], y - PIT_B[0])
topo = np.minimum(60.0 + 0.05 * np.minimum(dA, dB), np.minimum(50.0 + 1.2 * dA**1.5, 52.0 + 1.2 * dB**1.5))
mask = np.ones((N, N), dtype=np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0
rim = np.zeros((N, N), dtype=bool)
rim[1, 1:-1] = rim[-2, 1:-1] = rim[1:-1, 1] = rim[1:-1, -2] = True
topo[rim] = 70.0
topo[mask == 0] = 0.0
topo = topo.astype(np.float32)
inner = (mask > 0) & ~rim


def full(v):
    return np.full((N, N), v, dtype=np.float32)


def write_all():
    os.makedirs(OUTDIR, exist_ok=True)
    for region, (P, E, OWE) in FORCING.items():
        write(f"{region}_t0_topography", topo)
        write(f"{region}_t0_mask", mask)
        write(f"{region}_t0_slope", full(0.0))
        write(f"{region}_t0_precipitation", np.where(inner, P, E).astype(np.float32))
        write(f"{region}_t0_evaporation", full(E))
        write(f"{region}_t0_open_water_evaporation", full(OWE))
        write(f"{region}_t0_winter_temperature", full(0.0))
        write(f"{region}_t0_runoff_ratio", full(0.0))
        write(f"{region}_horizontal_ksat", full(1e-10))
        write(f"{region}_porosity", full(0.25))
    # The fall arms' starts: one lake at FALL_START_LEVEL over every cell of the two bowls below it, or a lake
    # in each bowl at FALL_LOW_START_LEVEL; the rest of the land saturated (water table at the surface).
    write("fall_start_lake", np.where(inner, np.maximum(FALL_START_LEVEL - topo.astype(np.float64), 0.0), 0.0), dtype="float64")
    write("fall_start_two_lakes", np.where(inner, np.maximum(FALL_LOW_START_LEVEL - topo.astype(np.float64), 0.0), 0.0),
          dtype="float64")


# WRITTEN ONLY WHEN RUN, never on import: run.sh and the suites that read this fixture import the constants
# above, and an import that rewrote the rasters raced with another suite reading them (check.sh -j).
if __name__ == "__main__":
    write_all()
    import expect
    z, tr = expect.read(os.path.join(OUTDIR, "rise_t0_topography.tif"))
    land = mask > 0
    a = expect.cell_areas(tr, z.shape)
    s4 = expect.saddle(z, land, PIT_A, PIT_B, expect.NB4)
    s8 = expect.saddle(z, land, PIT_A, PIT_B, expect.NB8)
    lab = expect.catchments(z, land, [PIT_A, PIT_B])
    print(f"saddle {s4:.4f} m (4 neighbors), {s8:.4f} m (8 neighbors); catchment cells A {int((lab == 0).sum())}, "
          f"B {int((lab == 1).sum())}, ocean {int((lab == -1).sum())}")
    for region, (P, E, OWE) in FORCING.items():
        Pr = np.where(inner, P, E)
        both = lab >= 0
        L, m = expect.rest_level(z[both], a[both], Pr[both], np.full(both.sum(), E), np.full(both.sum(), OWE))
        print(f"{region}: one lake over both catchments rests at {L:.4f} m (margin {m:.2f})")
        for k, name in enumerate("AB"):
            c = lab == k
            L, m = expect.rest_level(z[c], a[c], Pr[c], np.full(c.sum(), E), np.full(c.sum(), OWE))
            print(f"{region}: lake {name} alone rests at {L:.4f} m (margin {m:.2f})")
