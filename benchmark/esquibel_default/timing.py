#!/usr/bin/env python3
"""timing.py <runs dir> <inputs dir>: WHERE THE TIME GOES AND HOW THE STEP GROWS, from the lines the runs print
under output.trace.timing and output.trace.dt (RANKTIME, SOLVETIME, WALKTIME, UNITWORK, STEPTIME, DTTRACE, DTCOST).
Every line begins "TIMING esquibel". Nothing is computed beyond means, largest values, sums, ratios named here,
and one least-squares fit:

  pass fit  seconds of a rank's pass over its cells (RANKTIME cells=) =
                a * land cells + b * the other cells of its rows' stretches + c * the cells outside the stretches
            (no constant; stretch_cells is what the pass computes), and the two-term form of
            benchmark/minneopa/pass_by_cells.py, a * land + b * (grid - land), for the comparison with Minneopa.
            Per arm, and over all arms of the same rank count PER EVALUATION (the arms made different numbers
            of evaluations); a run of fewer than 1000 evaluations is left out of the pooled fit.
  ranks     per RANKTIME part: the mean rank, the largest, and largest / mean (pass, lake_in, walk, exchange, ...)
  solve     per SOLVETIME part: the mean rank and the largest; the counts of rank 0
  walk      per WALKTIME part: the mean rank and the largest
  units     UNITWORK: units, the highest level (the longest chain of units across rank crossings), seconds by level
  steps     per accepted step: dt (days), passes, and from the DTTRACE line that accepted it est / tol; growth factors
A wall on a shared node is not a measure; per-rank parts and counts are (benchmark/minneopa/results.txt, 46g).
"""
import glob
import os
import re
import sys

import numpy as np

RUNS = sys.argv[1]
P = "TIMING esquibel"


def kv(line):
    return {k: float(v) for k, v in (p.split("=", 1) for p in line.split()[1:] if "=" in p) if re.match(r"^-?[0-9.e+-]+$", v)}


def mean_max(rows, keys):
    out = []
    for k in keys:
        v = np.array([r[k] for r in rows if k in r])
        if v.size:
            out.append(f"{k} {v.mean():.3f} ({v.max():.3f}{', ' + format(v.max() / v.mean(), '.3f') + 'x' if v.mean() > 0 else ''})")
    return "; ".join(out)


fits = {}
arms = sorted(os.path.basename(p) for p in glob.glob(os.path.join(RUNS, "*")) if os.path.isdir(p))
for arm in arms:
    out = os.path.join(RUNS, arm, f"{arm}.out")
    if not os.path.exists(out):
        continue
    L = open(out, errors="replace").read().splitlines()
    rt = [kv(x) for x in L if x.startswith("RANKTIME")]
    if rt:
        n = len(rt)
        print(f"{P} {arm} ranks ({n}): mean (largest, largest/mean), seconds over the run: "
              + mean_max(rt, ["residual", "cells", "lake_in", "walk", "exchange", "lake_out", "lake_resid", "damping_wait", "rest", "evaluations"]))
        print(f"{P} {arm} ranks ({n}) cells: land_cells " + " ".join(f"{r['land_cells']:.0f}" for r in rt)
              + " | stretch_cells " + " ".join(f"{r['stretch_cells']:.0f}" for r in rt)
              + " | grid_cells " + " ".join(f"{r['grid_cells']:.0f}" for r in rt)
              + " | pass s " + " ".join(f"{r['cells']:.2f}" for r in rt)
              + " | walk s " + " ".join(f"{r['walk']:.2f}" for r in rt)
              + " | lake_units " + " ".join(f"{r['lake_units']:.0f}" for r in rt))
        if rt[0]["evaluations"] >= 1000:   # a short continuation (trB: 443) is left out of the pooled fit; said here
            fits.setdefault(n, []).extend((arm, r) for r in rt)
        for form, rows in ((arm, rt),):
            if n >= 3:
                A3 = np.array([[r["land_cells"], r["stretch_cells"] - r["land_cells"], r["grid_cells"] - r["stretch_cells"]] for r in rows])
                A2 = np.array([[r["land_cells"], r["grid_cells"] - r["land_cells"]] for r in rows])
                y = np.array([r["cells"] for r in rows])
                c3, *_ = np.linalg.lstsq(A3, y, rcond=None)
                c2, *_ = np.linalg.lstsq(A2, y, rcond=None)
                print(f"{P} {form} pass fit ({n} ranks): a {1e6 * c3[0]:.2f} s per million land cells, b {1e6 * c3[1]:.2f} per million other "
                      f"cells in the stretches, c {1e6 * c3[2]:.2f} per million cells outside them; b/a {c3[1] / c3[0]:.4f} (1/{c3[0] / c3[1]:.1f}), "
                      f"c/a {c3[2] / c3[0]:.4f}; largest misfit {np.abs(A3 @ c3 - y).max():.3f} s | two-term (Minneopa's form): "
                      f"b/a {c2[1] / c2[0]:.4f} (1/{c2[0] / c2[1]:.1f}), largest misfit {np.abs(A2 @ c2 - y).max():.3f} s")
    st = [kv(x) for x in L if x.startswith("SOLVETIME")]
    if st:
        keys = [k for k in st[0] if k not in ("rank", "of")]
        print(f"{P} {arm} solve ({len(st)} ranks): mean (largest): " + "; ".join(
            f"{k} {np.mean([s[k] for s in st]):.3f} ({np.max([s[k] for s in st]):.3f})" for k in keys))
    wt = [kv(x) for x in L if x.startswith("WALKTIME")]
    if wt:
        keys = [k for k in wt[0] if k != "rank"]
        print(f"{P} {arm} walk ({len(wt)} ranks): mean (largest): " + "; ".join(
            f"{k} {np.mean([w[k] for w in wt]):.3f} ({np.max([w[k] for w in wt]):.3f})" for k in keys))
    uw = [kv(x) for x in L if x.startswith("UNITWORK")]
    if uw:
        lv = np.array([u["level"] for u in uw]); sec = np.array([u["seconds"] for u in uw])
        by = " ".join(f"L{int(l)}:{int((lv == l).sum())}u/{sec[lv == l].sum():.1f}s" for l in sorted(set(lv)))
        top = max(uw, key=lambda u: u["seconds"])
        print(f"{P} {arm} units: {len(uw)} units, highest level {int(lv.max())}; seconds summed {sec.sum():.2f}; by level (units/seconds) {by}; "
              f"the slowest unit {top['unit']:.0f} on rank {top['rank']:.0f}: {top['seconds']:.2f} s, {top['cells']:.0f} cells, level {top['level']:.0f}, "
              f"events {top['events']:.0f}")
    # steps: the DTTRACE line that accepted each step (the last accepted=1 before each STEPTIME)
    steps, last_dt = [], None
    for x in L:
        if x.startswith("DTTRACE"):
            last_dt = kv(x)
        elif x.startswith("STEPTIME"):
            s = kv(x)
            steps.append((s["dt"] / 86400.0, int(s["passes"]), (last_dt["est"] / last_dt["tol"]) if last_dt else float("nan"),
                          last_dt.get("eint", float("nan")) / last_dt["tol"] if last_dt else float("nan"), s.get("wall", float("nan"))))
    if steps:
        dts = np.array([t[0] for t in steps])
        g = dts[1:] / dts[:-1]
        nd = sum(1 for x in L if x.startswith("DTTRACE"))
        rejected = sum(1 for x in L if x.startswith("DTTRACE") and " accepted=0 " in x)
        print(f"{P} {arm} steps: {len(steps)} accepted; DTTRACE lines {nd}, of them accepted=0 {rejected}; dt days first {dts[0]:.4g}, median {np.median(dts):.4g}, "
              f"largest {dts.max():.4g}, last {dts[-1]:.4g}; growth between steps: x1.5 {int(np.sum(np.isclose(g, 1.5, rtol=1e-3)))}, "
              f"held {int(np.sum(np.isclose(g, 1.0, rtol=1e-6)))}, other up {int(np.sum((g > 1.0 + 1e-6) & ~np.isclose(g, 1.5, rtol=1e-3)))}, "
              f"down {int(np.sum(g < 1.0 - 1e-6))}; passes per step median {np.median([t[1] for t in steps]):.0f}, largest {max(t[1] for t in steps)}, "
              f"summed {sum(t[1] for t in steps)}; est/tol at acceptance: median {np.nanmedian([t[2] for t in steps]):.3g}, "
              f"largest {np.nanmax([t[2] for t in steps]):.3g}; eint/tol median {np.nanmedian([t[3] for t in steps]):.3g}")
        print(f"{P} {arm} step sequence (dt days / passes / est:tol): " + " ".join(f"{t[0]:.3g}/{t[1]}/{t[2]:.2g}" for t in steps[:60])
              + (" ..." if len(steps) > 60 else ""))
    dc = [x for x in L if x.startswith("DTCOST")]
    if dc:
        print(f"{P} {arm} dtcost: {len(dc)} lines; holds {sum(1 for x in dc if ' hold=1' in x)}, failed {sum(1 for x in dc if ' failed=1' in x)}; first {dc[0][:120]}; last {dc[-1][:120]}")
    for x in L:
        if x.startswith("lakes in the solve:") and ("units of lakes" in x or "lake walks" in x or "standing lakes" in x or "leaf depressions" in x):
            print(f"{P} {arm} lakes: {x[20:300]}")
        if x.startswith("rank cut:") and "rectangles" in x:
            print(f"{P} {arm} cut: {x[:300]}")

for n, rows in sorted(fits.items()):
    if n < 3:
        continue
    r = [x[1] for x in rows]
    A3 = np.array([[q["land_cells"], q["stretch_cells"] - q["land_cells"], q["grid_cells"] - q["stretch_cells"]] for q in r])
    A2 = np.array([[q["land_cells"], q["grid_cells"] - q["land_cells"]] for q in r])
    # the arms made different numbers of evaluations, so pooled the pass is taken PER EVALUATION (microseconds)
    y = np.array([1e6 * q["cells"] / q["evaluations"] for q in r])
    c3, *_ = np.linalg.lstsq(A3, y, rcond=None)
    c2, *_ = np.linalg.lstsq(A2, y, rcond=None)
    print(f"{P} all arms at {n} ranks pass fit, per evaluation ({len(r)} rank-runs, arms {sorted(set(x[0] for x in rows))}): a {1e3 * c3[0]:.3f}, b {1e3 * c3[1]:.3f}, c {1e3 * c3[2]:.3f} ns per cell; "
          f"b/a {c3[1] / c3[0]:.4f} (1/{c3[0] / c3[1]:.1f}), c/a {c3[2] / c3[0]:.4f}; misfit {np.abs(A3 @ c3 - y).max():.1f} us | two-term b/a {c2[1] / c2[0]:.4f} (1/{c2[0] / c2[1]:.1f}), misfit {np.abs(A2 @ c2 - y).max():.1f} us")
