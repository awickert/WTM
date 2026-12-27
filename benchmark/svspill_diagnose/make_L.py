#!/usr/bin/env python3
"""svspill_noet with land evaporation L (m/yr): region svspill_e<tag>.   make_L.py <inputs dir> <L> <tag>
Every raster of svspill_noet copied, the evaporation raster written with L everywhere (open water stays 0)."""
import glob
import os
import shutil
import sys

import numpy as np
import rasterio

inputs, L, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
for p in glob.glob(f"{inputs}/svspill_noet_*.tif"):
    q = p.replace("svspill_noet_", f"svspill_e{tag}_")
    shutil.copyfile(p, q)
p = f"{inputs}/svspill_e{tag}_t0_evaporation.tif"
with rasterio.open(p) as s:
    prof, e = s.profile, s.read(1)
with rasterio.open(p, "w", **prof) as d:
    d.write(np.full_like(e, L), 1)
print("wrote", f"svspill_e{tag}", "land evaporation", L, "m/yr")
