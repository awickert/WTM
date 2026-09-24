#!/usr/bin/env python3
"""IS IT THE ET SINK AT ALL, OR THE SOURCE MAGNITUDE?  (#111 CORRECTION, 2026-09-24)

et_sigmoid.py claimed the cycle is driven by the near-surface ET sigmoid.  THAT CLAIM WAS WRONG, and
the error was a two-variable change reported as one: et_sigmoid.py replaced chain.py's constant
source (net +0.060 m/yr) with the model's forcing, which BOTH corrected the magnitude (the true deep
net is P(1-rr) - ET = 0.110 - 0.100 = +0.010 m/yr) AND added head-dependence.  It then A/B'd against
the old constant, so the two effects were never separated.

This separates them: a CONSTANT net source, no head dependence anywhere, swept in magnitude.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain, sweep_free_min as sw, et_sigmoid as es

def rates(h, a, n, net):
    Ts = chain.T(h, a["f0"]); hn = np.where(a["interior"], h[a["ds"]], a["hb"])
    Tn = np.where(a["interior"], Ts[a["ds"]], chain.T(a["hb"], a["fb"]))
    q  = 2*Ts[a["src"]]*Tn/(Ts[a["src"]]+Tn) * ((a["z0"][a["src"]]+h[a["src"]]) - (a["zb"]+hn)) / a["L"]**2
    return net/es.YR - np.bincount(a["src"], weights=q, minlength=n)

def go(ser, a, free, net, years=1600, dt=0.25):
    n = len(free); h = np.array([float(ser[-1][rc]) for rc in free]); keep = []
    for _ in range(int(years/dt)):
        x = h.copy(); S = chain.S(h); DT = dt*es.YR
        for _ in range(80):
            res = x - h - DT*rates(x, a, n, net)/S
            if np.abs(res).max() < 1e-11: break
            J = np.empty((n, n)); e = 1e-6
            for c in range(n):
                p = x.copy(); p[c] += e
                J[:, c] = ((p - h - DT*rates(p, a, n, net)/S) - res)/e
            try: x = x + np.linalg.solve(J, -res)
            except np.linalg.LinAlgError: break
        h = np.minimum(x, 0.0); keep.append(h.copy())
    return np.array(keep)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ser = sw.load_series(os.path.join(here, "..", "..", "examples", "island_equilibrium",
                                      "_work_111", "annual_restart_630yr"))
    a, free, bnd = es.build(ser, os.path.join(here, "..", "..", "examples", "island_equilibrium", "_work_corsica"))
    i1, i2 = free.index((120, 63)), free.index((98, 75))
    print("MODEL: site1 24.520 m / 221 yr;  site2 9.901 m / 186 yr\n")
    print("%12s | %9s %7s %8s | %9s %7s | %s" %
          ("net m/yr", "s1 span", "s1 per", "s1 max", "s2 span", "s2 per", "verdict"))
    for net in (0.060, 0.040, 0.030, 0.020, 0.015, 0.011, 0.010, 0.008, 0.005):
        H = go(ser, a, free, net)
        s1, p1, _, _ = es.describe(H, i1, 0.25); s2, p2, _, _ = es.describe(H, i2, 0.25)
        print("%12.3f | %9.3f %7s %8.3f | %9.3f %7s | %s"
              % (net, s1, "%.0f" % p1 if p1 == p1 else "-", H[:, i1].max(),
                 s2, "%.0f" % p2 if p2 == p2 else "-", "settles" if s1 < 0.1 else "OSCILLATES"))

# ============================== RESULTS, 2026-09-24 ==============================
#
# THE ET SINK IS NOT THE MECHANISM.  A FLAT SOURCE OF THE RIGHT MAGNITUDE REPRODUCES THE CYCLE.
#
#     net m/yr |  s1 span  s1 per   s1 max |  s2 span  s2 per | verdict
#        0.060 |    0.000       -   -2.991 |    0.000       - | settles     <- chain.py's value
#        0.040 |    0.021      93   -2.489 |    0.000       - | settles
#        0.030 |    0.841     115   -1.630 |    2.903      99 | OSCILLATES
#        0.020 |   13.787     145    0.000 |    6.111     131 | OSCILLATES
#        0.015 |   22.616     170    0.000 |    7.904     155 | OSCILLATES
#        0.011 |   24.168     205    0.000 |    9.473     181 | OSCILLATES
#        0.010 |   24.581     217    0.000 |    9.908     188 | OSCILLATES  <- the TRUE value
#        0.008 |   25.452     245    0.000 |   10.840     205 | OSCILLATES
#        0.005 |   26.930     306    0.000 |   12.377     239 | OSCILLATES
#
# At the true net source the constant-forcing reduction gives 24.581 m / 217 yr and 9.908 m / 188 yr,
# against the MODEL's 24.520 / 221 and 9.901 / 186 -- as close as the full head-dependent ET sink got
# (24.416 / 217 and 9.446 / 184).  So head-dependence adds nothing the magnitude did not already give.
#
# THE CONTROL PARAMETER IS THE NET SOURCE relative to the drainage.  Onset lies between 0.040 and
# 0.030 m/yr and the amplitude grows CONTINUOUSLY as the source falls -- 0.021 m at 0.040, 13.8 m at
# 0.020, 24.6 m at 0.010, 26.9 m at 0.005 -- while the period LENGTHENS (93 -> 306 yr).  Corsica sits
# at 0.010, well inside the oscillating regime.
#
# CONSEQUENCE FOR THE DESIGN QUESTION.  Every ET-shape option is measured ineffective, because none of
# them changes the deep net source:
#     widen the sigmoid to 1 m       s1 22.335 m   (design_options.py)
#     binary switch at wtd = 0       s1 24.576 m
#     remove the blend entirely      s1 24.581 m   (rem = min(ET,P) = 0.10 CONSTANT)
# and the apparent success of logistic_width = 5 m was NOT smoothing: at that width sigma(-8 m) = 0.166
# lifts E_eff to 0.133 m/yr, which drives the DEEP NET SOURCE NEGATIVE.  It worked by moving the
# control parameter, not by softening the switch.
#
# WHAT IS STILL UNKNOWN: why weak forcing destabilises this system.  Candidates not yet separated --
# the exponential transmissivity (drainage efficiency collapses as the table falls below -1.5 m), the
# storativity jump at the surface, and the surface cap.  chain.py's T and S nonlinearities are both
# present in EVERY run above, so neither has been isolated.
# ================================================================================
