#!/usr/bin/env python3
"""make_start.py <out.tif>: the second start of the Corsica runs, a water table 20 m below the ground everywhere.

It is the start examples/island_equilibrium/demo.py gives Corsica (its `starting_wt` layer, np.full(-20.0),
float64), written here on the grid of the inputs this directory runs (../corsica_transient/inputs, slice `wet`):
the mask's size and geotransform, one band, the table alone. A table alone starts a run from that table, and
its first steps form the lakes (config.yaml, run.initial_water_table). Ocean cells get the same -20 m, as in
demo.py; the model holds them at sea level whatever the file says.
"""
import os
import sys

import numpy as np
import rasterio

DEPTH = -20.0   # m, the depth of demo.py's starting_wt

here = os.path.dirname(os.path.abspath(__file__))
mask = os.path.join(here, "..", "corsica_transient", "inputs", "corsica_wet_mask.tif")
with rasterio.open(mask) as m:
    profile = m.profile
profile.update(dtype="float64", count=1, nodata=None)
with rasterio.open(sys.argv[1], "w", **profile) as d:
    d.write(np.full((profile["height"], profile["width"]), DEPTH, dtype="float64"), 1)
print(f"make_start.py: {sys.argv[1]}: {profile['height']} rows by {profile['width']} columns, {DEPTH} m everywhere; grid of {mask}")
