#!/usr/bin/env python3
"""solver.convergence.residual_water_share on Corsica and the island, under both routings: the runs of
agate_other_cases.sbatch with the share at 0.001 against the same runs with it at 0 (off).

    python3 benchmark/residual_water_share/compare_cases.py <share_cases dir>

For each routing and run: the residual evaluations with the test off and on, the depth the share resolved to, and
the water table (band 1, m) on land cells at every report both runs wrote: the largest |difference| of any
report, the largest median of any report, and the most cells of any report that differ by more than 1 mm.
Land: the run's own mask (benchmark/corsica_transient/inputs, benchmark/island/domain), cells equal to 1.
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

OUT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
MASK = {"corsica": glob.glob(os.path.join(HERE, "..", "corsica_transient", "inputs", "*mask*.tif"))[0],
        "island": glob.glob(os.path.join(HERE, "..", "island", "domain", "*mask*.tif"))[0]}
RUNS = [("corsica", s, f"corsica/{s}", f"corsica/{s}.stdout") for s in
        ("settle", "fix1_leg1", "fix1_leg2", "fix5_leg1", "fix5_leg2", "adapt_leg1", "adapt_leg2")]
RUNS.append(("island", "island", "island/n_ad", "island/n_ad.stdout"))


def log(path):
    s = open(path, errors="replace").read() if os.path.exists(path) else ""
    e = re.search(r"^residual evaluations: (\d+) made", s, re.M)
    t = re.search(r"^solver.convergence.residual_water_share: .* = (\S+) m; it ended (\d+) solve", s, re.M)
    return (int(e.group(1)) if e else None), (t.group(1) if t else "-"), (t.group(2) if t else "-"), s.count("ERROR")


print(f"runs: {OUT}; share 0.001 against share 0")
for routing in ("continuous", "in_solve"):
    print(f"\nrouting: {routing}")
    print("  run          evaluations off -> on (share)   resolves to [m]   solves ended   reports   max |d| [m]   max median [m]   most cells > 1 mm   errors off/on")
    for site, name, rasters, stdout in RUNS:
        a, b = os.path.join(OUT, f"{routing}_0"), os.path.join(OUT, f"{routing}_0.001")
        e0, _, _, err0 = log(os.path.join(a, stdout))
        e1, T, n, err1 = log(os.path.join(b, stdout))
        fa = {os.path.basename(p): p for p in glob.glob(os.path.join(a, rasters, "e_0*.tif"))}
        fb = {os.path.basename(p): p for p in glob.glob(os.path.join(b, rasters, "e_0*.tif"))}
        both = sorted(set(fa) & set(fb))
        if e0 is None or e1 is None or not both:
            print(f"  {name:<11}  absent or unfinished (evaluations {e0}, {e1}; reports in both {len(both)}; errors {err0}/{err1})")
            continue
        land = rasterio.open(MASK[site]).read(1) == 1
        mx = med = 0.0
        cnt = 0
        for k in both:
            d = np.abs(rasterio.open(fa[k]).read(1)[land].astype(np.float64) - rasterio.open(fb[k]).read(1)[land].astype(np.float64))
            mx, med, cnt = max(mx, d.max()), max(med, np.median(d)), max(cnt, int((d > 1e-3).sum()))
        only = "" if len(both) == len(fa) == len(fb) else f" (of {len(fa)} and {len(fb)})"
        print(f"  {name:<11}  {e0:>7} -> {e1:>7} ({100.0 * e1 / e0:5.1f} %)   {T:>15}   {n:>12}   {len(both):>7}{only}   {mx:11.3e}   {med:14.3e}   {cnt:>17}   {err0}/{err1}")
