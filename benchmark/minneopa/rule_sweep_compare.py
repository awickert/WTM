#!/usr/bin/env python3
"""What each trial stopping rule (dev.solve_stop) saves and costs: the runs of agate_rule_sweep.sbatch.

    python3 benchmark/minneopa/rule_sweep_compare.py <runs_rule dir>

For each run kind (eq, tr, red), rule and tolerance T: the residual evaluations (and their share of the rule-off
run's), the solves the rule ended, and the water table (band 1, m) against the rule-off run at the same report
times, on land cells (the run's own mask): the largest |difference| over all reports and cells, the largest
median over the reports, and the most cells of any report that differ by more than 1 mm.
  eq   Minneopa 30 m, saturated, adaptive, to equilibrium     tr   Minneopa, 12 yr at fixed 0.1-yr steps
  red  benchmark/red_lakes, saturated, 20 yr at fixed 0.25-yr steps
A report time the rule-off run does not have (the run ended at another time) is named, not compared.
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

RUNS = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
MASKS = {"eq": os.path.join(HERE, "inputs_3600", "minneopa_t0_mask.tif"),
         "tr": os.path.join(HERE, "inputs_3600", "minneopa_t0_mask.tif"),
         "red": os.path.join(HERE, "..", "red_lakes", "inputs", "redlakes_t0_mask.tif")}
RULES = ["step_max", "step_rate", "resid_rms", "resid_max", "both"]
TOLS = ["1e-4", "1e-5", "1e-6", "1e-7"]


def reports(stem):
    return {int(re.search(r"_(\d+)yr\.tif$", p).group(1)): p for p in glob.glob(os.path.join(RUNS, stem + "_0*yr.tif"))}


def log(stem):
    p = os.path.join(RUNS, stem + ".out")
    s = open(p, errors="replace").read() if os.path.exists(p) else ""
    e = re.search(r"^residual evaluations: (\d+) made", s, re.M)
    n = re.search(r"it ended (\d+) solve", s)
    return (int(e.group(1)) if e else None), (n.group(1) if n else "-")


print(f"runs: {RUNS}")
for kind in ("eq", "tr", "red"):
    land = rasterio.open(MASKS[kind]).read(1) == 1
    ref = reports(f"{kind}_off_0")
    e0, _ = log(f"{kind}_off_0")
    print(f"\nkind={kind}: rule off made {e0} evaluations; reports at {sorted(ref)} yr; {land.sum()} land cells")
    print("      rule       T   evaluations   of off   solves ended   max |d| [m]   max median [m]   most cells > 1 mm   note")
    for rule in RULES:
        for T in TOLS:
            stem = f"{kind}_{rule}_{T}"
            e, n = log(stem)
            got = reports(stem)
            if e is None or not got:
                print(f"{rule:>10} {T:>7}   absent or unfinished")
                continue
            mx, med, cnt, note = 0.0, 0.0, 0, ""
            for t in sorted(got):
                if t == 0:
                    continue
                if t not in ref:
                    note = f"ran to {max(got)} yr, off to {max(ref)} yr"
                    continue
                d = np.abs(rasterio.open(got[t]).read(1)[land].astype(np.float64) - rasterio.open(ref[t]).read(1)[land].astype(np.float64))
                mx, med, cnt = max(mx, d.max()), max(med, np.median(d)), max(cnt, int((d > 1e-3).sum()))
            if max(got) < max(ref):
                note = f"ran to {max(got)} yr, off to {max(ref)} yr"
            print(f"{rule:>10} {T:>7}   {e:>11}   {100.0 * e / e0:5.1f} %   {n:>12}   {mx:11.3e}   {med:14.3e}   {cnt:>17}   {note}")
