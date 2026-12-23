#!/usr/bin/env python3
"""What dev.water_moved_stop costs in the answer: the water tables of agate_stop_sweep.sbatch at each depth D,
against the run with the rule off (D=0), at the same simulated times.

    python3 benchmark/minneopa/stop_sweep_compare.py <runs_stop dir> [mask.tif]

Reads band 1 (water_table, m, relative to the land surface) of <dir>/stop_<kind>_D<D>_<n>_<t>yr.tif.
Cells: land only (mask == 1). Columns: max |difference|, median |difference|, 99th percentile, and the count of
land cells that differ by more than 1 mm and by more than 1 cm.
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

RUNS = sys.argv[1]
MASK = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "inputs_3600", "minneopa_t0_mask.tif")
land = rasterio.open(MASK).read(1) == 1
print(f"runs: {RUNS}\nmask: {MASK} ({land.sum()} land cells)\nreference: D=0 (the rule off)")


def reports(kind, D):
    out = {}
    for p in glob.glob(os.path.join(RUNS, f"stop_{kind}_D{D}_*yr.tif")):
        out[int(re.search(r"_(\d+)yr\.tif$", p).group(1))] = p
    return out


def table(p):
    return rasterio.open(p).read(1)[land].astype(np.float64)


for kind in ("eq", "tr"):
    ref = reports(kind, "0")
    print(f"\nkind={kind}: reports of D=0 at {sorted(ref)} yr")
    print("      D   time [yr]   max |d| [m]  median |d| [m]   99th pct [m]   cells > 1 mm   cells > 1 cm")
    for D in ("1e-3", "1e-4", "1e-5", "1e-6"):
        got = reports(kind, D)
        for t in sorted(got):
            if t == 0:
                continue
            if t not in ref:
                print(f"{D:>7} {t:>11}   no report of D=0 at this time (D=0 ended at {max(ref)} yr)")
                continue
            d = np.abs(table(got[t]) - table(ref[t]))
            print(f"{D:>7} {t:>11}   {d.max():11.3e}  {np.median(d):14.3e}  {np.percentile(d, 99):13.3e}"
                  f"  {(d > 1e-3).sum():13d}  {(d > 1e-2).sum():13d}")
        if kind == "eq" and max(got) != max(ref):
            d = np.abs(table(got[max(got)]) - table(ref[max(ref)]))
            print(f"{D:>7}  end vs end   {d.max():11.3e}  {np.median(d):14.3e}  {np.percentile(d, 99):13.3e}"
                  f"  {(d > 1e-3).sum():13d}  {(d > 1e-2).sum():13d}   ({max(got)} yr against {max(ref)} yr)")
