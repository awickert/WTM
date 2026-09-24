#!/usr/bin/env python3
"""DOES A DIGITAL SURFACE SWITCH + THE ACTIVE-SET COLLECTOR REMOVE THE CYCLE?  (#111, Andy 2026-09-24)

THE SCHEME UNDER TEST, as specified:  below the surface -> recharge;  above the surface -> P - owe.
No sigmoid, no blend.  The switch is the active set's own pinned/free partition.

WHY THE EARLIER "binary switch" RUN DID NOT ANSWER THIS.  design_options.py caps the head with
np.minimum(h, 0), which DISCARDS the excess.  The real collector does not discard it: active_set
hands it to FSM, which puts it in `lake_stage` (src/DMDA_array_pack.hpp:13, "depth above topo; the
active-set obstacle"), a RESERVOIR that holds water and can give it back.  A reservoir with memory is
exactly where a digital switch might damp what a discard cannot, so it has to be in the model.

WHAT THIS ADDS: a per-cell lake L >= 0 in complementarity with the head, which is the active set's
own structure --

    L > 0  =>  h = 0   (pinned, the cell is under a lake)      L = 0  =>  h <= 0  (free)

    column water   W = phi*h  (h < 0, aquifer)  or  L  (h = 0, lake)
    source         L > 0 -> P - owe        (open water evaporates)
                   L = 0 -> recharge       (see the two readings below)
    update         W += (source - lateral)*dt, then re-split: W > 0 -> L = W, h = 0
                                                              W <= 0 -> L = 0, h = W/phi

TWO READINGS OF "below surface: recharge", and they give OPPOSITE answers, so both are run:
    (a) recharge = P(1-rr) - ET = 0.110 - 0.100 = +0.010 m/yr   the classical meaning
    (b) recharge = P(1-rr)      = 0.110 m/yr                    WTM's own vocabulary, where taper-on
                                                                sets arp.rech = precip and ET is a
                                                                separate sink (src/irf.cpp:335)

CONTROL: the same physics with the DISCARD cap instead of the lake, so the reservoir is the only
difference between the arms.  Storativity is held at a constant phi in every arm for the same reason
-- same-method comparison, one variable at a time.  (chain.S blends phi -> 1 across the surface,
which would make the W split inconsistent between arms.)
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain, sweep_free_min as sw, et_sigmoid as es

PHI = chain.phi

def lateral(h, a, n):
    Ts = chain.T(h, a["f0"]); hn = np.where(a["interior"], h[a["ds"]], a["hb"])
    Tn = np.where(a["interior"], Ts[a["ds"]], chain.T(a["hb"], a["fb"]))
    q  = 2*Ts[a["src"]]*Tn/(Ts[a["src"]]+Tn) * ((a["z0"][a["src"]]+h[a["src"]]) - (a["zb"]+hn)) / a["L"]**2
    return np.bincount(a["src"], weights=q, minlength=n)

def source(L, a, rech_below):
    """digital switch: ponded cells evaporate at open water, dry cells take recharge.  m/yr."""
    return np.where(L > 0.0, a["P"] - a["O"], rech_below)

def step(h, L, dt, a, n, rech_below, lake):
    """One step, OPERATOR-SPLIT: an implicit head solve with the source held at the step's start (the
    switch state cannot change within a step), then the lake/head split applied to the result.  The
    split is the active set's complementarity, applied once per step rather than inside the Newton
    loop -- adequate at dt = 0.25 yr for a qualitative verdict, and it keeps the arms comparable
    because BOTH arms use it."""
    src = source(L, a, rech_below)/es.YR          # frozen over the step
    x = h.copy()
    for _ in range(60):
        res = PHI*(x - h) - dt*(src - lateral(x, a, n))
        if np.abs(res).max() < 1e-12: break
        J = np.empty((n, n)); e = 1e-6
        for c in range(n):
            p = x.copy(); p[c] += e
            J[:, c] = ((PHI*(p - h) - dt*(src - lateral(p, a, n))) - res)/e
        try: x = x + np.linalg.solve(J, -res)
        except np.linalg.LinAlgError: break
    W = PHI*x + L                                  # column water after the step
    if lake:
        Ln = np.maximum(W, 0.0)                    # excess STORED as lake, not discarded
        hn = np.where(W > 0.0, 0.0, W/PHI)
    else:
        Ln = np.zeros(n)                           # control: excess DISCARDED at the cap
        hn = np.minimum(W/PHI, 0.0)
    return hn, Ln

def run(ser, a, free, rech_below, lake, years=1600, dt_yr=0.25):
    n = len(free)
    h = np.array([float(ser[-1][rc]) for rc in free]); L = np.zeros(n)
    H = []; LL = []
    for _ in range(int(years/dt_yr)):
        h, L = step(h, L, dt_yr*es.YR, a, n, rech_below, lake)
        if not np.all(np.isfinite(h)): return None, None
        H.append(h.copy()); LL.append(L.copy())
    return np.array(H), np.array(LL)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ser = sw.load_series(os.path.join(here, "..", "..", "examples", "island_equilibrium",
                                      "_work_111", "annual_restart_630yr"))
    a, free, bnd = es.build(ser, os.path.join(here, "..", "..", "examples", "island_equilibrium", "_work_corsica"))
    i1, i2 = free.index((120, 63)), free.index((98, 75))
    print("MODEL: site1 24.520 m / 221 yr;  site2 9.901 m / 186 yr")
    print("digital switch: L>0 -> P-owe = %.3f m/yr ;  L=0 -> recharge (two readings)\n"
          % (a["P"][i1] - a["O"][i1]))
    print("%-38s %-8s | %9s %7s | %9s %7s | %s" %
          ("arm", "surface", "s1 span", "s1 per", "s2 span", "s2 per", "max lake"))
    for label, rb in (("(a) recharge = P(1-rr)-ET = 0.010", 0.010),
                      ("(b) recharge = P(1-rr)    = 0.110", 0.110)):
        for lake, tag in ((False, "discard"), (True, "LAKE")):
            H, LL = run(ser, a, free, rb, lake)
            if H is None: print("%-38s %-8s   DIVERGED" % (label, tag)); continue
            s1, p1, _, _ = es.describe(H, i1, 0.25); s2, p2, _, _ = es.describe(H, i2, 0.25)
            print("%-38s %-8s | %9.3f %7s | %9.3f %7s | %.3f m"
                  % (label, tag, s1, "%.0f" % p1 if p1 == p1 else "-", s2,
                     "%.0f" % p2 if p2 == p2 else "-", LL.max() if LL is not None else 0.0))

# ============================== RESULTS, 2026-09-24 ==============================
#
# THE DIGITAL SWITCH DOES NOT REMOVE THE OSCILLATION, AND THE LAKE RESERVOIR DOES NOT EITHER.
#
#   arm                                   surface  |  s1 span  s1 per |  s2 span  s2 per | max lake
#   (a) recharge = P(1-rr)-ET = 0.010     discard  |   24.577     217 |    9.885     188 |  0.000 m
#   (a) recharge = P(1-rr)-ET = 0.010     LAKE     |   24.568     217 |    9.874     187 |  0.258 m
#   (b) recharge = P(1-rr)    = 0.110     discard  |    0.000       - |    0.000       - |  0.000 m
#   (b) recharge = P(1-rr)    = 0.110     LAKE     |    0.000       - |    0.000       - |  500.2 m
#
# (a) IS THE ANSWER TO THE QUESTION AS ASKED.  Under the classical meaning of recharge the cycle
# survives the digital switch intact: 24.568 m against the discard arm's 24.577 m and the model's
# 24.520 m.  GIVING THE EXCESS A RESERVOIR INSTEAD OF DISCARDING IT MOVES THE ANSWER BY 0.009 m IN
# 24.5.  Lakes do form -- 0.258 m at the deepest -- and they are simply too small to matter against a
# 24 m head swing.
#
# (b) STOPS THE CYCLE, BUT NOT BECAUSE OF THE SWITCH.  Dropping phreatic ET raises the net source
# from 0.010 to 0.110 m/yr, far above the 0.030-0.040 onset measured in constant_source.py.  It is
# the SAME lever as before, reached a different way -- and it costs evapotranspiration from the water
# table entirely.  Note the LAKE arm then accumulates 500 m of standing water: this reduction has no
# FSM spill, so water that the real model would route downhill and to the ocean simply piles up.
# That number is an artefact of the reduction and is reported so it is not mistaken for physics.
#
# INTERNAL CHECK: the (a) discard arm gives 24.577 m against constant_source.py's fully-implicit
# 24.581 m at the same source.  So the operator splitting used here (source frozen over the step)
# introduces nothing -- the arms differ by the reservoir, which is what they are meant to differ by.
#
# WHAT THIS REDUCTION STILL LACKS: FSM's SPILL.  Its lakes cannot overflow to a neighbour or the
# ocean, only sit and evaporate.  For (a) that is a small effect -- the lake never exceeds 0.258 m --
# but a spilling lake is not tested here, and a scheme that relied on spill to damp the cycle would
# not be refuted by this file.
# ================================================================================
