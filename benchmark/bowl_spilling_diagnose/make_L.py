#!/usr/bin/env python3
"""bowl_spilling_flat_sill with land evaporation L (m/yr): region bowl_spilling_flat_sill_et<tag>.
    make_L.py <inputs dir> <L> <tag>
Every raster of bowl_spilling_flat_sill copied, the evaporation raster written with L everywhere (open water stays 0).
The rasters are named as make_inputs.py's write() names them (<region>_t0_*, _horizontal_ksat, _porosity), so that a
region made here before (bowl_spilling_flat_sill_et<tag>_*) is not copied again."""
import glob
import os
import shutil
import sys

import numpy as np
import rasterio

SRC = "bowl_spilling_flat_sill"
inputs, L, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
dst = f"{SRC}_et{tag}"
srcs = glob.glob(f"{inputs}/{SRC}_t0_*.tif") + [f"{inputs}/{SRC}_horizontal_ksat.tif", f"{inputs}/{SRC}_porosity.tif"]
for p in srcs:
    shutil.copyfile(p, os.path.join(inputs, dst + os.path.basename(p)[len(SRC):]))
p = f"{inputs}/{dst}_t0_evaporation.tif"
with rasterio.open(p) as s:
    prof, e = s.profile, s.read(1)
with rasterio.open(p, "w", **prof) as d:
    d.write(np.full_like(e, L), 1)
print("wrote", dst, "land evaporation", L, "m/yr")
