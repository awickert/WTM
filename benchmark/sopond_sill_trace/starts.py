#!/usr/bin/env python3
"""Is each model's settled table on sopond one table, whatever the start? (branch sopond-sill-trace, 2026-12-29)

    starts.py <inputs dir> <reference table .tif> <table .tif> [<table .tif> ...]

For each table against the reference: the largest |difference in stored water| over the land cells (m; the taper law
V_t of tests/wtm_volume.py with taper=True and width 0.01 m, the measure tests/sequential_outlet uses), where it is,
the median over the land, and the table at row 5, column 9 (m against the ground) in each.
"""
import sys

import numpy as np
import rasterio

inputs, ref = sys.argv[1:3]
s = 0.01


def rd(p):
    with rasterio.open(p) as d:
        return d.read(1).astype(np.float64)


land = rd(f"{inputs}/sopond_t0_mask.tif") == 1
phi = rd(f"{inputs}/sopond_porosity.tif")
Vt = lambda w: phi * np.minimum(w, 0) + (1 - phi) * np.clip(w + s, 0, s) ** 2 / (2 * s) + np.maximum(w, 0)
a = rd(ref)
print(f"REFERENCE {ref}: w(5,9) = {a[5, 9]: .9e} m; {int(land.sum())} land cells")
for p in sys.argv[3:]:
    b = rd(p)
    d = np.abs(Vt(a) - Vt(b)); d[~land] = 0
    r, c = divmod(int(np.argmax(d)), d.shape[1])
    print(f"  {p.split('/')[-1]:32s} largest |dV_t| {d.max():.6e} m at ({r},{c}); median {np.median(d[land]):.3e} m; w(5,9) = {b[5, 9]: .9e} m")
