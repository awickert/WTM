#!/usr/bin/env python3
"""The runs of agate_grow_sweep.sbatch: what each value of solver.time_step.grow cost and where it settled.

    python3 benchmark/minneopa/grow_sweep_compare.py <runs_grow dir> [reference grow, default 1.5]

For each run grow<g>_r<round>: accepted steps, rejected attempts, residual evaluations, the wall of the steps
(sum of STEPTIME wall), the largest error estimate of any accepted attempt over its tolerance (DTTRACE est/tol),
the simulated time at the end, and the water table (band 1, m) of its LAST report against the last report of the
reference grow in the same round, on land cells (mask == 1): largest and median |difference|.
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

RUNS = sys.argv[1]
REF = sys.argv[2] if len(sys.argv) > 2 else "1.5"
HERE = os.path.dirname(os.path.abspath(__file__))
land = rasterio.open(os.path.join(HERE, "inputs_3600", "minneopa_t0_mask.tif")).read(1) == 1


def last(stem):
    f = sorted(glob.glob(os.path.join(RUNS, stem + "_0*yr.tif")))
    return f[-1] if f else None


print(f"runs: {RUNS}; land cells {land.sum()}; differences are against grow {REF} of the same round")
print("grow  round  steps  rejected  evaluations  steps' wall [s]  most est/tol  ended  last report  max |d| [m]  median |d| [m]")
for out in sorted(glob.glob(os.path.join(RUNS, "grow*_r*.out")), key=lambda p: (p.split("_r")[-1], float(re.search(r"grow([0-9.]+)_r", p).group(1)))):
    stem = os.path.basename(out)[:-4]
    g, r = re.match(r"grow([0-9.]+)_r(\d+)", stem).groups()
    s = open(out, errors="replace").read()
    walls = [float(x) for x in re.findall(r"^STEPTIME .* wall=(\S+)", s, re.M)]
    ev = re.search(r"^residual evaluations: (\d+) made", s, re.M)
    tr = [(float(e), float(t)) for e, t in re.findall(r"^DTTRACE .* est=(\S+) .* tol=(\S+) .* accepted=1", s, re.M)]
    rej = len(re.findall(r"^DTTRACE .* accepted=0", s, re.M))
    end = "equilibrium" if "equilibrium reached" in s else "NOT SETTLED"
    a, b = last(stem), last(f"grow{REF}_r{r}")
    if a and b:
        d = np.abs(rasterio.open(a).read(1)[land].astype(np.float64) - rasterio.open(b).read(1)[land].astype(np.float64))
        dd = f"{d.max():11.3e}  {np.median(d):14.3e}"
        rep = re.search(r"_(\d+yr)\.tif$", a).group(1)
    else:
        dd, rep = "absent", "-"
    print(f"{g:>4}  {r:>5}  {len(walls):>5}  {rej:>8}  {int(ev.group(1)) if ev else -1:>11}  {sum(walls):>15.1f}  {max(e / t for e, t in tr) if tr else float('nan'):>12.3f}  {end:<11}  {rep:>11}  {dd}")
