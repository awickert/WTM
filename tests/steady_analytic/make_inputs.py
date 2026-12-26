#!/usr/bin/env python3
"""Fixtures for tests/steady_analytic: run.type: steady against answers written down in closed form.

A strip NX cells long and 3 rows wide (the rows are the same; their land edges are terrain-following no-flow on flat
ground, so no water crosses them), with the ocean at both ends (head 0). The transmissivity is made CONSTANT: a
negligible ksat (1e-15 m/s) under a background transmissivity of 1e-3 m2/s (transmissivity.
additive_background_transmissivity), so T varies by less than 1e-9 of itself over every table here. Evaporation is
zero and the runoff ratio is 0, so the recharge is the precipitation, R, uniform. Then the steady head obeys
T h'' = -R, and on the model's own grid the second difference of a quadratic is exact, so each answer below is the
model's discrete answer too, to the solve's tolerance:

  stpar  land at 1000 m, far above any table: h = R/(2T) x (L - x), x from the left ocean cell's center, L the distance
         between the two ocean cells' centers. Nothing is pinned.
  stsee  land at 1 m: the parabola would rise above it (by up to about 1.2 m), so a SEEPAGE FACE forms. The table is
         at the ground over the middle, where the recharge seeps out, and between each ocean and the face's edge it is
         h = G - R/(2T) (a - x)^2 with a = sqrt(2 T G / R) (continuity of head and of flux, zero flux in the face).
         The discrete answer is the same obstacle problem on the cells; run.sh solves that one independently too.
  stlak  land at 1000 m except the middle column, a cell at 0.5 m, with a LAKE held at 3 m there (steady.lakes:
         raster:<the stlak_lake_level raster>): on each half h = R/(2T) x (L1 - x) + 3 x / L1, L1 from the ocean cell's
         center to the lake cell's.

Regenerate with:  python3 make_inputs.py
"""
import os
import sys

import numpy as np
import rasterio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import make_transform  # noqa: E402

CELLS_PER_DEGREE, SOUTHERN_EDGE = 1000, 0
NX, NY = 23, 3
PRECIP = 0.1          # m/yr
KSAT = 1e-15          # m/s: negligible against the background transmissivity in config.yaml
LAKE_LEVEL = 3.0      # m, stlak
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
os.makedirs(OUT, exist_ok=True)


def write(region, topo, extra=None):
    tr = make_transform(CELLS_PER_DEGREE, SOUTHERN_EDGE, NY)

    def wr(name, a, dt="float32"):
        with rasterio.open(os.path.join(OUT, name), "w", driver="GTiff", height=NY, width=NX, count=1, dtype=dt,
                           crs="EPSG:4326", transform=tr) as d:
            d.write(a.astype(dt), 1)

    zero = np.zeros((NY, NX), np.float32)
    mask = np.ones((NY, NX), np.float32)
    mask[:, 0] = 0
    mask[:, -1] = 0
    topo = np.where(mask > 0, topo, 0.0).astype(np.float32)
    for lay, a in {"topography": topo, "slope": zero, "mask": mask, "precipitation": np.full((NY, NX), PRECIP, np.float32),
                   "evaporation": zero, "open_water_evaporation": zero, "winter_temperature": zero}.items():
        wr(f"{region}_ta_{lay}.tif", a)
    wr(f"{region}_horizontal_ksat.tif", np.full((NY, NX), KSAT, np.float32))
    wr(f"{region}_porosity.tif", np.full((NY, NX), 0.25, np.float32))
    for name, a in (extra or {}).items():
        wr(name, a, "float64")


land = np.full((NY, NX), 1000.0)
write("stpar", land)
write("stsee", np.full((NY, NX), 1.0))
mid = NX // 2
lake_topo = land.copy()
lake_topo[:, mid] = 0.5
lake_level = np.full((NY, NX), -9999.0)
lake_level[:, mid] = LAKE_LEVEL
write("stlak", lake_topo, {"stlak_lake_level.tif": lake_level})
print("wrote", OUT, "-- stpar (parabola), stsee (seepage face), stlak (a lake held at 3 m in the middle)")
