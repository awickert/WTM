#!/usr/bin/env python3
"""WHAT WOULD STOP THE #111 OSCILLATION?  Two options, measured.  (2026-09-24)

et_sigmoid.py established the mechanism: the ET sigmoid makes the net source change sign across the
top ~10 cm, and the reduction reproduces both real oscillators from it.  This asks the DESIGN
question with the same instrument, so the options carry numbers rather than opinion.

  A  WIDEN THE SIGMOID (evaporation.et_sigmoid.logistic_width).  Config only, no code change.
  B  REMOVE THE BLEND: phreatic ET only, depth-tapered, with the surface handled by the constraint.
     The reduction's `min(h, 0)` cap stands in for the active_set obstacle.  In the model this is
     NOT a config change -- see the note below.

WHY B IS NOT "JUST TURN THE TAPER OFF".  tests/lake_evap_equals_et states the design: "WTM has no
switch between soil ET and lake evaporation.  It BLENDS them as a logistic in water-table depth."
The sigmoid IS the model's open-water evaporation.  Setting
evaporation.tapers.surface_transition: false does not sharpen the switch -- it deletes phreatic ET
(measured: total_evap_removed exactly 0.00e+00), removes all surface water every step, and makes
FSM lake formation rank-dependent.  So B as tested here is a PROPOSAL for where open-water
evaporation should be charged, not a switch that exists.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain, sweep_free_min as sw, et_sigmoid as es

def rates(h, a, n, mode, width):
    Ts = chain.T(h, a["f0"]); hn = np.where(a["interior"], h[a["ds"]], a["hb"])
    Tn = np.where(a["interior"], Ts[a["ds"]], chain.T(a["hb"], a["fb"]))
    q  = 2*Ts[a["src"]]*Tn/(Ts[a["src"]]+Tn) * ((a["z0"][a["src"]]+h[a["src"]]) - (a["zb"]+hn)) / a["L"]**2
    lat = np.bincount(a["src"], weights=q, minlength=n)
    P, E, O, RR = a["P"], a["E"], a["O"], a["RR"]
    if mode == "blend":
        sig  = 1.0/(1.0 + np.exp(-(h - es.WTD_C)/width))
        eeff = E + (O - E)*sig
        rem  = np.minimum(eeff, P) + np.maximum(eeff - P, 0.0)*es.access_taper(h)
    else:                                   # phreatic ET only; open-water demand is NOT charged here
        rem = E*es.access_taper(h)
    return (P*(1.0 - RR) - rem)/es.YR - lat

def go(ser, a, free, mode, width, years=1600, dt=0.25):
    n = len(free); h = np.array([float(ser[-1][rc]) for rc in free]); keep = []
    for _ in range(int(years/dt)):
        x = h.copy(); S = chain.S(h); DT = dt*es.YR
        for _ in range(80):
            res = x - h - DT*rates(x, a, n, mode, width)/S
            if np.abs(res).max() < 1e-11: break
            J = np.empty((n, n)); e = 1e-6
            for c in range(n):
                p = x.copy(); p[c] += e
                J[:, c] = ((p - h - DT*rates(p, a, n, mode, width)/S) - res)/e
            try: x = x + np.linalg.solve(J, -res)
            except np.linalg.LinAlgError: break
        h = np.minimum(x, 0.0)
        if not np.all(np.isfinite(h)): return None
        keep.append(h.copy())
    return np.array(keep)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ser = sw.load_series(os.path.join(here, "..", "..", "examples", "island_equilibrium",
                                      "_work_111", "annual_restart_630yr"))
    a, free, bnd = es.build(ser, os.path.join(here, "..", "..", "examples", "island_equilibrium", "_work_corsica"))
    i1, i2 = free.index((120, 63)), free.index((98, 75))
    print("MODEL: site1 24.520 m / 221 yr;  site2 9.901 m / 186 yr\n")
    print("OPTION A -- widen the sigmoid")
    print("%14s | %9s %8s | %9s %8s | %s" % ("logistic_width", "s1 span", "s1 per", "s2 span", "s2 per", "driver ends"))
    for w in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0):
        H = go(ser, a, free, "blend", w)
        if H is None: print("%14.2f DIVERGED" % w); continue
        s1, p1, _, e1 = es.describe(H, i1, 0.25); s2, p2, _, _ = es.describe(H, i2, 0.25)
        print("%14.2f | %9.3f %8.0f | %9.3f %8.0f | %8.3f m" % (w, s1, p1, s2, p2, e1))
    print("\nOPTION B -- no blend: phreatic ET only, surface handled by the constraint")
    H = go(ser, a, free, "phreatic", 0.0)
    s1, p1, _, e1 = es.describe(H, i1, 0.25); s2, p2, _, e2 = es.describe(H, i2, 0.25)
    print("  site1 span %.4f m, rests at %8.3f m" % (s1, e1))
    print("  site2 span %.4f m, rests at %8.3f m" % (s2, e2))
    print("  cells resting AT the cap: %d of %d" % (int((H[-1] > -1e-9).sum()), len(free)))

# ============================== RESULTS, 2026-09-24 ==============================
#
# OPTION A -- WIDENING DOES NOT WORK, and the number says why.
#
#   logistic_width | s1 span  s1 per | s2 span  s2 per | driver ends
#             0.10 |  24.416     217 |   9.446     184 |   -1.570 m     <- shipped
#             0.20 |  24.201     217 |   8.921     181 |   -1.819 m
#             0.50 |  23.543     217 |   7.111     173 |   -2.685 m
#             1.00 |  22.335     218 |   2.043     163 |   -4.520 m
#             2.00 |  19.345     221 |   0.000       - |   -9.872 m
#             5.00 |   2.434     305 |   0.000       - |  -12.097 m
#
# Site 2 dies by width 2 m; SITE 1 SURVIVES TO WIDTH 5 m -- an ET transition smeared over five
# metres of water-table depth, which is not a defensible evaporation model.  The period is also
# nearly INVARIANT to the width (217 -> 221 over a 20x change) while the amplitude falls slowly:
# widening detunes the oscillator rather than removing the mechanism.
#
# CROSS-CHECK ON THE INSTRUMENT: at width 2.0 this predicts site 1 at 19.345 m and site 2 dead.  The
# MODEL's own etwide arm (benchmark/oscillator_ablation, step B) measured 19.464 m and site 2 dead.
# Independent agreement to 0.6% on a case the reduction was not tuned to.
#
# OPTION B -- REMOVING THE BLEND KILLS BOTH CYCLES.
#
#   site1 span 0.0000 m, rests at -6.082 m
#   site2 span 0.0000 m, rests at  0.000 m (pinned at the cap)
#   2 of 22 cells rest at the cap
#
# WHY: with E capped at the phreatic rate (0.10 m/yr) the net source is P(1-rr) - ET = +0.010 m/yr
# and CANNOT CHANGE SIGN.  No sign change, no relaxation oscillator.  Cells fill until the
# constraint holds them, and the excess is routed rather than charged to aquifer storage.
#
# WHAT THIS DOES NOT TEST.  The reduction has no lake reservoir, so it cannot say whether the LAKE
# would then oscillate (fill / evaporate / dry).  It might -- but a lake's swing is bounded by its
# own depth, not by 24 m of aquifer head, so the amplitude would be a different order.  That is a
# PREDICTION, not a measurement, and it needs the lake-side model to test.
# ================================================================================
