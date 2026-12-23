#!/usr/bin/env python3
"""What dev.solve_stop: resid_max saves and costs when its tolerance is a share of the accuracy the run asks for:
the runs of agate_share_sweep.sbatch.

    python3 benchmark/minneopa/share_sweep_compare.py <runs_share dir> [<fine reference dir>]

For each kind, step tolerance and share: steps, residual evaluations (and their share of the rule-off run's), and
the water table (band 1, m; land cells) against
  off:   the same run with the rule off, at the same report times (largest |d| over reports and cells, and the
         largest median of any report). Under adaptive steps (kind=ad) the two runs take different steps, so this
         holds the steps' difference as well as the rule's.
  fine:  kind=ad only, with a reference dir given: the 12-yr run at fixed 0.025-yr steps with the rule off
         (<dir>/step_dt788400_D0_*), the same quantities. This is the run's whole error; the row share=off gives
         what the steps alone cost, to set the others beside.
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

RUNS = sys.argv[1]
FINE = sys.argv[2] if len(sys.argv) > 2 else None
HERE = os.path.dirname(os.path.abspath(__file__))
MINN = os.path.join(HERE, "inputs_3600", "minneopa_t0_mask.tif")
MASKS = {"ad": MINN, "eq": MINN, "red": os.path.join(HERE, "..", "red_lakes", "inputs", "redlakes_t0_mask.tif")}
SHARES = ["off", "1e-1", "1e-2", "1e-3", "1e-4"]


def reports(d, stem):
    out = {}
    for p in glob.glob(os.path.join(d, stem + "_0*yr.tif")):
        m = re.search(r"_(\d+)yr\.tif$", p)
        if m:
            out[int(m.group(1))] = p
    return out


def log(stem):
    p = os.path.join(RUNS, stem + ".out")
    s = open(p, errors="replace").read() if os.path.exists(p) else ""
    e = re.search(r"^residual evaluations: (\d+) made", s, re.M)
    r = re.search(r"dev.solve_stop_share: \S+ of (\S+) m of water .* = (\S+) m", s)
    return (int(e.group(1)) if e else None), len(re.findall(r"^STEPTIME", s, re.M)), (r.group(2) if r else "-")


def against(got, ref, land):
    mx, med, note = 0.0, 0.0, ""
    for t in sorted(got):
        if t == 0:
            continue
        if t not in ref:
            note = "*"
            continue
        d = np.abs(rasterio.open(got[t]).read(1)[land].astype(np.float64) - rasterio.open(ref[t]).read(1)[land].astype(np.float64))
        mx, med = max(mx, d.max()), max(med, np.median(d))
    return f"{mx:9.2e} / {med:9.2e}{note}"


print(f"runs: {RUNS}\nfine reference: {FINE}\nentries under 'against': largest |d| / largest median [m]; * = a report time the other run does not have was left out")
for kind, tols in (("ad", ["0.1", "0.01", "0.001"]), ("eq", ["0"]), ("red", ["0"])):
    land = rasterio.open(MASKS[kind]).read(1) == 1
    fine = reports(FINE, "step_dt788400_D0") if (FINE and kind == "ad") else None
    print(f"\nkind={kind}")
    print("  step tol   share   resolves to [m]   steps   evaluations   of off   against off            against fine")
    for tol in tols:
        ref = reports(RUNS, f"{kind}_tol{tol}_shareoff")
        e0, _, _ = log(f"{kind}_tol{tol}_shareoff")
        for sh in SHARES:
            stem = f"{kind}_tol{tol}_share{sh}"
            e, steps, T = log(stem)
            got = reports(RUNS, stem)
            if e is None or not got or e0 is None:
                print(f"{tol:>10} {sh:>7}   absent or unfinished")
                continue
            a_off = against(got, ref, land) if sh != "off" else f"{'(the reference)':>21}"
            a_fine = against(got, fine, land) if fine else ""
            print(f"{tol:>10} {sh:>7}   {T:>15}   {steps:>5}   {e:>11}   {100.0 * e / e0:5.1f} %   {a_off:>22}   {a_fine}")
