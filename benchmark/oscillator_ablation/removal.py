#!/usr/bin/env python3
"""STEP C1: is the surface REMOVAL a feedback, or a passive sink?  (#111, 2026-09-24)

The reductions model removal as a fixed-head cap and they settle.  The untested distinction is
whether, in the model, the removal RATE oscillates in phase with the driver -- a loop running THROUGH
the remover -- or sits at a constant value while the head swings around it, which would make the cap
treatment fair and send the search elsewhere.

MEASUREMENT, with no code change.  `output.extra_rasters.post_groundwater: true` writes the table
after the groundwater solve and BEFORE FillSpillMerge, matched step-for-step with the ordinary
snapshot.  So for each cell and each step:

    removal(step) = wtd_post_FSM - wtd_pre_FSM      (negative = FSM took water away)

verified against the source rather than assumed: wtd_mid is assigned at src/WTM.cpp:437, inside
couple_surface_and_recharge, which the coupling pass loop calls -- so under `iterations: 4` it holds
the LAST EXECUTED PASS's pre-FSM table, the same pass whose result is committed as wtd.

THE INSTRUMENT MUST NOT PERTURB THE RUN.  #112's in-loop probe changed the very quantity it measured
(fsm_cascade 0 -> 2).  This script therefore checks the run BIT-IDENTICAL against the step-B baseline
before reporting anything, and refuses to interpret if it is not.
"""
import glob, os, re, sys
import numpy as np, rasterio

def stack(d, stem):
    fs = sorted(glob.glob(os.path.join(d, stem + "*.tif")),
                key=lambda f: int(re.search(r'_(\d{9})_', f).group(1)))
    yrs = np.array([int(re.search(r'_(\d{9})_', f).group(1)) for f in fs])
    S = np.stack([rasterio.open(f).read(1) for f in fs]).astype(float)
    _, k = np.unique(yrs, return_index=True)
    return yrs[k], S[k]

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, "..", "..", "examples", "island_equilibrium", "_work_111")
    C = os.path.join(root, "stepC"); B = os.path.join(root, "stepB")
    yp, POST = stack(C, "c1_0")          # the answer, post-FSM
    ym, PRE  = stack(C, "c1_postgw_")    # pre-FSM, same step
    n = min(len(POST), len(PRE)); POST, PRE, yrs = POST[:n], PRE[:n], yp[:n]

    yb, BASE = stack(B, "base_")
    m = min(len(BASE), len(POST))
    dmax = np.abs(BASE[:m] - POST[:m]).max()
    print("INSTRUMENT CHECK vs the step-B baseline: %d common reports, max|diff| %.3e m -> %s\n"
          % (m, dmax, "IDENTICAL, the probe does not perturb" if dmax == 0.0 else "PERTURBS -- do not interpret"))
    if dmax != 0.0: sys.exit(1)

    rem = POST - PRE          # + = FSM added water here, - = FSM took it away
    SITES = {"site1 driver (120,63)": (120, 63), "site2 lead (98,75)": (98, 75)}
    print("REMOVAL, per step, at the two lead cells (m of water table per year):")
    print("%-24s %10s %10s %10s %10s %9s" % ("cell", "mean", "min", "max", "std", "std/|mean|"))
    for nm, rc in SITES.items():
        s = rem[:, rc[0], rc[1]]
        print("%-24s %10.4f %10.4f %10.4f %10.4f %9.2f"
              % (nm, s.mean(), s.min(), s.max(), s.std(), s.std()/abs(s.mean()) if s.mean() else float('nan')))

    print("\nIS THE REMOVAL IN PHASE WITH THE DRIVER?  (correlation of removal against head, and against dh/dt)")
    drv = POST[:, 120, 63]
    for nm, rc in SITES.items():
        s = rem[:, rc[0], rc[1]]
        if s.std() == 0:
            print("  %-24s removal is CONSTANT (std 0) -- a passive sink at this cell" % nm); continue
        r_h = np.corrcoef(s, drv)[0, 1]
        r_d = np.corrcoef(s[1:], np.diff(drv))[0, 1]
        print("  %-24s corr(removal, driver head) %+.3f   corr(removal, driver dh/dt) %+.3f" % (nm, r_h, r_d))

    print("\nWHERE DOES THE REMOVED WATER GO?  cells with the largest mean |removal|, whole domain:")
    mean_rem = rem.mean(0)
    flat = np.dstack(np.unravel_index(np.argsort(-np.abs(mean_rem), axis=None)[:12], mean_rem.shape))[0]
    print("  %-10s %12s %12s %10s" % ("cell", "mean removal", "std", "sign"))
    for r, c in flat:
        s = rem[:, r, c]
        print("  (%3d,%3d)  %12.4f %12.4f %10s" % (r, c, s.mean(), s.std(), "GAINS" if s.mean() > 0 else "loses"))

    print("\nTOTAL water moved by FSM per step (domain sum of |removal|), against the driver's head:")
    tot = np.abs(rem).sum(axis=(1, 2))
    print("  mean %.3f   min %.3f   max %.3f   std %.3f   corr with driver head %+.3f"
          % (tot.mean(), tot.min(), tot.max(), tot.std(), np.corrcoef(tot, drv)[0, 1]))
