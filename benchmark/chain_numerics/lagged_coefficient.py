#!/usr/bin/env python3
"""DOES A LAGGED TRANSMISSIVITY MANUFACTURE THE CORSICA CYCLE?  (#111, 2026-09-24)

twocell.py showed that evaluating the transmissivity at the PREVIOUS step's head, instead of solving
the nonlinearity, can manufacture a sustained oscillation -- but it showed this at forcing far from
the shipped values, on a reduction with three known defects.  This asks the same question on the
REBUILT 22-cell reduction: real DEM, real geometry, shipped parameters, the free set chosen by
measurement.  The only change between arms is WHERE the conductance is evaluated:

    implicit   T = T(h^{n+1})   solved to 1e-11 every step      <- what chain.py does
    lagged     T = T(h^n)       frozen at the step's start      <- the candidate mechanism

Everything else -- geometry, boundary treatment, surface cap, storativity, recharge -- is identical,
so a difference between the arms is the coefficient treatment and nothing else.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain, sweep_free_min as sw

def build(series, thresh=0.1):
    chain.FREE_MIN = thresh
    topo, fd, dx, dy, free, bnd = chain.build(series)
    idx = {rc: k for k, rc in enumerate(free)}
    cols = dict(src=[], dst=[], L=[], hb=[], zb=[], fb=[], z0=[], f0=[])
    for k, (r, c) in enumerate(free):
        cols["z0"].append(topo[r, c]); cols["f0"].append(fd[r, c])
        for nb, ln in (((r-1,c), dy), ((r+1,c), dy), ((r,c-1), dx), ((r,c+1), dx)):
            cols["src"].append(k); cols["L"].append(ln); cols["dst"].append(idx.get(nb, -1))
            cols["hb"].append(0.0 if nb in idx else bnd[nb])
            cols["zb"].append(topo[nb]); cols["fb"].append(fd[nb])
    a = {k: np.array(v, float) for k, v in cols.items()}
    a["src"] = a["src"].astype(int); a["dst"] = a["dst"].astype(int)
    a["interior"] = a["dst"] >= 0; a["ds"] = np.where(a["interior"], a["dst"], 0)
    return a, free

def rates(h, hT, a, n):
    """gradient from h, CONDUCTANCE from hT.  hT is h for implicit, h^n for lagged."""
    Ts = chain.T(hT, a["f0"]); hn = np.where(a["interior"], h[a["ds"]], a["hb"])
    Tn = np.where(a["interior"], Ts[a["ds"]], chain.T(a["hb"], a["fb"]))
    q = 2*Ts[a["src"]]*Tn/(Ts[a["src"]]+Tn) * ((a["z0"][a["src"]]+h[a["src"]]) - (a["zb"]+hn)) / a["L"]**2
    return chain.R - np.bincount(a["src"], weights=q, minlength=n)

def step(h, dt, a, n, lag):
    hT = h.copy(); x = h.copy(); S = chain.S(h)
    for _ in range(80):
        res = x - h - dt*rates(x, hT if lag else x, a, n)/S
        if np.abs(res).max() < 1e-11: break
        J = np.empty((n, n)); e = 1e-6
        for c in range(n):
            p = x.copy(); p[c] += e
            J[:, c] = ((p - h - dt*rates(p, hT if lag else p, a, n)/S) - res)/e
        try: x = x + np.linalg.solve(J, -res)
        except np.linalg.LinAlgError: break
    return np.minimum(x, 0.0)

def trajectory(series, a, free, dt_yr, lag, years):
    n = len(free); h = np.array([float(series[-1][rc]) for rc in free]); keep = []
    for _ in range(int(years/dt_yr)):
        h = step(h, dt_yr*chain.YR, a, n, lag)
        if not np.all(np.isfinite(h)): return None
        keep.append(h.copy())
    return np.array(keep)

def troughs(s, yrs):
    th = s.min() + 0.5*(s.max()-s.min()); t = []
    for k in range(1, len(s)-1):
        if s[k] <= s[k-1] and s[k] < s[k+1] and s[k] < th:
            if not t or yrs[k]-t[-1] > 20: t.append(yrs[k])
    return t

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "..", "..", "examples", "island_equilibrium", "_work_111", "annual_restart_630yr")
    ser = sw.load_series(d)
    a, free = build(ser); i = free.index((120, 63))
    print("MODEL, for comparison: driver span 24.52 m, period 221 yr, at dt = 1 yr\n")
    print("%-9s %6s %13s %13s %7s %-11s %s" %
          ("T coeff", "dt yr", "span 1st half", "span 2nd half", "ratio", "verdict", "period"))
    for lag in (False, True):
        for dt in (0.5, 1.0, 2.0, 4.0, 8.0):
            H = trajectory(ser, a, free, dt, lag, 2000)
            if H is None: print("%-9s %6.1f  DIVERGED" % ("lagged" if lag else "implicit", dt)); continue
            s = H[:, i]; h1 = s[:len(s)//2]; h2 = s[len(s)//2:]
            a1 = h1.max()-h1.min(); a2 = h2.max()-h2.min()
            r = a2/a1 if a1 > 0 else float("nan")
            v = "SUSTAINED" if r > 0.9 else ("slowly decaying" if r > 0.7 else "decaying")
            yrs = np.arange(1, len(s)+1)*dt
            t = troughs(h2, yrs[len(s)//2:])
            per = ("%d yr" % np.mean(np.diff(t))) if len(t) > 1 else "-"
            print("%-9s %6.1f %13.4f %13.4f %7.3f %-11s %s" %
                  ("lagged" if lag else "implicit", dt, a1, a2, r, v, per))

# ============================== RESULTS, 2026-09-24 ==============================
#
# THE LAGGED COEFFICIENT IS REFUTED AS THE MODEL'S MECHANISM -- on three signatures, not one.
#
#   T coeff     dt yr   span 1st half   span 2nd half   ratio   verdict     period
#   implicit    any           small          ~0          ~0     decaying    -          settles at -8.212 m
#   lagged        0.5       17.8917       0.0000       0.000    decaying    -
#   lagged        1.0       17.7500       0.0000       0.000    decaying    -
#   lagged        2.0       17.4784       0.0027       0.000    decaying    -
#   lagged        4.0       18.7814      17.0373       0.907    SUSTAINED   ~69 yr
#   lagged        8.0       28.1822      29.1528       1.034    SUSTAINED   ~112 yr
#
# So a lagged transmissivity DOES manufacture a sustained, model-scale cycle on the real geometry at
# shipped parameters -- twocell.py's finding survives the rebuild.  It is still not what the model is
# doing, and the three reasons are independent:
#
#   1. IT NEEDS A BIGGER STEP.  Sustained only for dt >= 4 yr.  The model cycles at dt = 1 yr, where
#      this mechanism decays to 0.0000 m.
#   2. ITS PERIOD TRACKS dt.  ~69 yr at dt = 4, ~112 yr at dt = 8 -- roughly 17 steps per cycle,
#      which is the signature of a step-size instability rather than of a physical time scale.  The
#      model's 221 yr does NOT move with dt: a 4x time refinement leaves it unchanged, and weekly
#      against annual sampling agrees to 0.3% (OSCILLATION.md, excluded-by-measurement rows 3 and 7).
#   3. THE PERIODS DO NOT MATCH ANYWAY.  ~69 yr against 221 yr, a factor of 3.2.
#
# Point 2 is the strongest: the two cycles respond to dt in OPPOSITE ways.  The model's is
# dt-invariant, this one is dt-proportional, so they cannot be the same thing.  This also retires the
# more general worry that the model's incomplete nonlinear solve is to blame -- which the excluded
# table had already ruled out by tightening the solve 10 000x with no effect on the cycle.
# ================================================================================
