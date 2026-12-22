#!/usr/bin/env python3
"""Inputs for a transient test on Corsica: precipitation falls by a fifth, then comes back.

Usage:  make_inputs.py <equilibrium inputs dir> <settled water table .tif>

Reads the equilibrium Corsica inputs that examples/island_equilibrium/demo.py writes (region
`corsica`, time slice `t0`) and a settled water table for them, and writes into ./inputs two time
slices for run.type: transient:
    wet   the equilibrium forcing, unchanged
    dry   the same, with precipitation times DRY_FACTOR
plus the two time-independent rasters, and corsica_wet_wtd.tif, the table the first leg starts from.
Topography, mask, evaporation and the rest are identical in the two slices: only precipitation moves.
Prints what it wrote, with the range of every raster.
"""
import sys, os, shutil, glob
import numpy as np, rasterio

DRY_FACTOR = 0.8   # precipitation in the dry slice, as a fraction of the wet one (Andy agreed to "a fifth" on 2026-12-19)

src, settled = sys.argv[1], sys.argv[2]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
os.makedirs(out, exist_ok=True)

def copy(a, b):
    shutil.copyfile(os.path.join(src, a), os.path.join(out, b))

for name in ("horizontal_ksat", "porosity"):
    copy(f"corsica_{name}.tif", f"corsica_{name}.tif")
layers = ("topography", "slope", "mask", "evaporation", "open_water_evaporation", "winter_temperature",
          "runoff_ratio", "precipitation")
for s in ("wet", "dry"):
    for name in layers:
        copy(f"corsica_t0_{name}.tif", f"corsica_{s}_{name}.tif")
with rasterio.open(os.path.join(out, "corsica_dry_precipitation.tif"), "r+") as d:
    d.write((d.read(1) * DRY_FACTOR).astype(d.dtypes[0]), 1)
shutil.copyfile(settled, os.path.join(out, "corsica_wet_wtd.tif"))

print(f"source inputs: {src}\nsettled table: {settled}\nDRY_FACTOR = {DRY_FACTOR}\nwritten to {out}:")
for f in sorted(glob.glob(os.path.join(out, "*.tif"))):
    a = rasterio.open(f).read(1)
    print(f"  {os.path.basename(f):42s} {str(a.dtype):8s} min {float(a.min()):.6g}  max {float(a.max()):.6g}")
