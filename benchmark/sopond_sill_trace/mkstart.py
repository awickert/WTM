#!/usr/bin/env python3
"""A second start for a two-starts check: <table .tif> with every land cell's table at min(w, 0) - DROP (m), so that no
lake stands and the ground is drained DROP below where the settled run left it.

    mkstart.py <mask .tif> <table .tif> <out .tif> [DROP, default 1.0]
"""
import sys

import numpy as np
import rasterio

maskp, tablep, outp = sys.argv[1:4]
drop = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
with rasterio.open(maskp) as m:
    land = m.read(1) == 1
with rasterio.open(tablep) as t:
    w, prof = t.read(1).astype(np.float64), t.profile
out = np.where(land, np.minimum(w, 0.0) - drop, w)
prof.update(dtype="float64")
with rasterio.open(outp, "w", **prof) as d:
    d.write(out, 1)
print(f"wrote {outp}: {int(land.sum())} land cells at min(w, 0) - {drop} m; table min {out[land].min():.6f} max {out[land].max():.6f} m")
