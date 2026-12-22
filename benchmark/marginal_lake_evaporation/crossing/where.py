#!/usr/bin/env python3
"""Where do the coupling passes keep working? From PASSMOVE probe lines (a cell whose exchange with
the surface changed by more than 1 cm from one pass to the next), classify each such cell by its
place relative to standing water in the run's last saved table:
  lake    the cell holds standing water
  margin  it holds none, and one of its 8 neighbors does
  away    neither
Only changes at the THIRD pass of a step or later are counted: those are what keep a step iterating."""
import sys, collections, numpy as np
from osgeo import gdal
gdal.UseExceptions()
ds = gdal.Open(sys.argv[2]); w = ds.GetRasterBand(1).ReadAsArray().astype(float)
wet = w > 0
pad = np.pad(wet, 1)
near = np.zeros_like(wet)
for dj in (-1, 0, 1):
    for di in (-1, 0, 1):
        near |= pad[1 + dj:1 + dj + wet.shape[0], 1 + di:1 + di + wet.shape[1]]
cls = np.where(wet, 0, np.where(near, 1, 2)); names = ["lake", "margin", "away"]
land = w > -9000
tot = collections.Counter(); vol = collections.Counter(); cells = [set(), set(), set()]
for l in open(sys.argv[1], errors="replace"):
    if not l.startswith("PASSMOVE"): continue
    try: kv = dict(x.split("=") for x in l.split()[1:])
    except ValueError: continue
    if int(kv["call"]) < 3: continue
    c = int(cls[int(kv["j"]), int(kv["i"])]); tot[c] += 1; vol[c] += abs(float(kv["change"])); cells[c].add((int(kv["j"]), int(kv["i"])))
n = sum(tot.values()); v = sum(vol.values())
print(f"{sys.argv[1]}: changes over 1 cm at a third or later pass: {n}; table used for the map: {sys.argv[2]}")
print(f"  {'place':7} {'cells in the grid':>18} {'distinct cells moving':>22} {'changes':>8} {'share':>7} {'sum of |change| (m)':>20} {'share':>7}")
for c in range(3):
    ncell = int(((cls == c) & land).sum())
    print(f"  {names[c]:7} {ncell:18d} {len(cells[c]):22d} {tot[c]:8d} {tot[c]/n if n else 0:7.3f} {vol[c]:20.3f} {vol[c]/v if v else 0:7.3f}")
