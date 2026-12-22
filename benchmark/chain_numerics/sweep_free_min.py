#!/usr/bin/env python3
"""STEP A of the #111 plan: does the REDUCTION'S FIXED BOUNDARY suppress the cycle?  (2026-09-24)

ANSWERED, AND THE ANSWER STANDS: no, the boundary is not what suppressed it (results below).  But
the REDUCTION IT SWEEPS IS MIS-FORCED -- see chain.py's superseded banner -- so the millimetre spans
reported here measure a system with no drain phase.  The cycle was found in et_sigmoid.py, which
keeps this geometry and adds the model's head-dependent ET sink.  Read this file for what the
BOUNDARY does, not for whether the physics oscillates.

chain.py freezes every cell that moves less than FREE_MIN at its measured time-mean, and settles.
SMALL AMPLITUDE IS NOT SMALL INFLUENCE: a boundary moving 0.1 m in phase with the driver can pump
the system, and only amplitude was ever verified.  This sweeps FREE_MIN downward, growing the free
set and pushing the fixed boundary away, and watches the driver's span.

  KILLS the "the reduction was clamped" story: the span stays small at every size.
  CONFIRMS it: the span climbs toward the model's 24.52 m as the boundary recedes.

TWO DIFFERENCES FROM chain.py, both deliberate and both stated because they change the free set:

  1. FULL DOMAIN, not Window(55, 112, 20, 20).  chain.py's window clipped its own selection rule;
     over the whole grid FREE_MIN = 0.1 gives 22 cells, not 13, and the extra nine are a SECOND
     oscillator (OSCILLATION.md).  A sweep that grows the free set cannot keep a window.
  2. A VECTORISED rate function, because the dense Jacobian costs n+1 rate evaluations per Newton
     iteration and n reaches 139 here.  The physics is chain.py's, unchanged.  This script REFUSES
     TO RUN unless the vectorised rates reproduce chain.rates to 1e-12 on the recorded 13-cell case
     -- same-way or don't compare.
"""
import os, sys, glob, re, time
import numpy as np, rasterio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain

def make_rates(topo, fd, dx, dy, free, bnd):
    """chain.rates, precompiled: same formula, index arithmetic hoisted out of the step loop."""
    idx = {rc: i for i, rc in enumerate(free)}
    n = len(free)
    src, dst, L, hb, zb, fb, z0, f0 = [], [], [], [], [], [], [], []
    for i, (r, c) in enumerate(free):
        z0.append(topo[r, c]); f0.append(fd[r, c])
        for nb, ln in (((r-1,c), dy), ((r+1,c), dy), ((r,c-1), dx), ((r,c+1), dx)):
            src.append(i); L.append(ln)
            dst.append(idx[nb] if nb in idx else -1)
            hb.append(0.0 if nb in idx else bnd[nb])
            zb.append(topo[nb]); fb.append(fd[nb])
    src = np.array(src); dst = np.array(dst); L = np.array(L, float)
    hb = np.array(hb); zb = np.array(zb); fb = np.array(fb)
    z0 = np.array(z0); f0 = np.array(f0)
    interior = dst >= 0
    dsafe = np.where(interior, dst, 0)
    def rates(h):
        h = np.asarray(h, float)
        Ts = chain.T(h, f0)
        hn = np.where(interior, h[dsafe], hb)
        Tn = np.where(interior, Ts[dsafe], chain.T(hb, fb))
        q = 2*Ts[src]*Tn/(Ts[src]+Tn) * ((z0[src]+h[src]) - (zb+hn)) / L**2
        return chain.R - np.bincount(src, weights=q, minlength=n)
    return rates

def step(h, dt, rates, S):
    n = h.copy()
    for _ in range(80):
        res = n - h - dt*rates(n)/S
        if np.abs(res).max() < 1e-11: break
        J = np.empty((len(h), len(h))); d = 1e-6
        for c in range(len(h)):
            p = n.copy(); p[c] += d
            J[:, c] = ((p - h - dt*rates(p)/S) - res)/d
        try: n = n + np.linalg.solve(J, -res)
        except np.linalg.LinAlgError: break
    return np.minimum(n, 0.0)

def run(series, thresh, years=800, dt_yr=1.0):
    chain.FREE_MIN = thresh
    topo, fd, dx, dy, free, bnd = chain.build(series)
    rates = make_rates(topo, fd, dx, dy, free, bnd)
    h = np.array([float(series[-1][rc]) for rc in free])
    S = chain.S(h)
    keep = []
    for _ in range(int(years/dt_yr)):
        h = step(h, dt_yr*chain.YR, rates, S)
        if not np.all(np.isfinite(h)): return None, free, bnd
        keep.append(h.copy())
    return np.array(keep), free, bnd

def load_series(d, nper=220, window=None):
    fs = sorted(glob.glob(os.path.join(d, "*.tif")),
                key=lambda f: int(re.search(r'_(\d{9})_', f).group(1)))[-nper:]
    if not fs: sys.exit("no rasters in %s" % d)
    if window is None:
        return np.stack([rasterio.open(f).read(1) for f in fs]).astype(float)
    sub = np.stack([rasterio.open(f).read(1, window=window) for f in fs])
    s = np.full((len(fs), 240, 156), np.nan); s[:, 112:132, 55:75] = sub
    return s

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "..", "..", "examples", "island_equilibrium", "_work_111", "annual_restart_630yr")

    # ---- GATE: the vectorised rates must reproduce chain.rates on the RECORDED case ----
    win = rasterio.windows.Window(55, 112, 20, 20)
    ser_w = load_series(d, window=win)
    chain.FREE_MIN = 0.1
    topo, fd, dx, dy, free, bnd = chain.build(ser_w)
    assert len(free) == 13, "recorded case is 13 cells, got %d" % len(free)
    fast = make_rates(topo, fd, dx, dy, free, bnd)
    rng = np.random.default_rng(0); worst = 0.0
    for _ in range(20):
        h = -rng.random(13)*30
        a = chain.rates(h, topo, fd, dx, dy, free, bnd); b = fast(h)
        worst = max(worst, float(np.abs(a-b).max()/max(np.abs(a).max(), 1e-300)))
    print("GATE vectorised rates vs chain.rates, 20 random states: worst rel diff %.2e" % worst)
    assert worst < 1e-12, "vectorised physics does not match chain.py"

    t0 = time.time()
    h13, f13, _ = run(ser_w, 0.1)
    s13 = h13[len(h13)//2:]
    d13 = f13.index((120, 63))
    print("GATE recorded 13-cell case reproduced: driver span %.4f m (record: 0.0046 m), %.0f s\n"
          % (s13[:, d13].max()-s13[:, d13].min(), time.time()-t0))

    # ---- THE SWEEP, full domain ----
    ser = load_series(d)
    model = np.nan_to_num(ser.max(0) - ser.min(0))
    print("%-9s %6s %6s %8s %12s %12s" % ("FREE_MIN", "free", "bnd", "wall s", "site1 (120,63)", "site2 (98,75)"))
    print("%-9s %6s %6s %8s %12.2f %12.2f" % ("MODEL", "-", "-", "-", model[120, 63], model[98, 75]))
    for t in [float(x) for x in (sys.argv[2:] or "0.1 0.03 0.01 0.003 0.001 0.0003 0.0001".split())]:
        t0 = time.time()
        h, free, bnd = run(ser, t)
        if h is None:
            print("%-9g %6d %6d %8.0f   DIVERGED" % (t, len(free), len(bnd), time.time()-t0)); continue
        sec = h[len(h)//2:]
        sp = lambda rc: (sec[:, free.index(rc)].max()-sec[:, free.index(rc)].min()) if rc in free else float('nan')
        print("%-9g %6d %6d %8.0f %12.4f %12.4f"
              % (t, len(free), len(bnd), time.time()-t0, sp((120, 63)), sp((98, 75))))
        sys.stdout.flush()

# ============================== RESULTS, 2026-09-24 ==============================
#
# STEP A COMES BACK NULL, AND THE NULL IS TRUSTWORTHY THIS TIME.
#
#   GATE  vectorised rates vs chain.rates, 20 random states: worst rel diff 2.25e-16
#   GATE  recorded 13-cell case reproduced: driver span 0.0046 m against the recorded 0.0046 m
#
#   FREE_MIN    free    bnd   wall s   site1 (120,63)   site2 (98,75)
#   MODEL          -      -        -          24.52            9.90
#   0.1           22     32        1         0.0046          0.0000
#   0.03          28     37        2         0.0039          0.0000
#   0.01          37     39        2         0.0014          0.0000
#   0.003         55     46        4         0.0041          0.0000
#   0.001         68     48        5         0.0070          0.0000
#   0.0003        85     57        6         0.0046          0.0000
#   0.0001       139    125       12         0.0119          0.0000
#
# The free set grows 10x, the fixed boundary recedes from Chebyshev distance ~2 to the far field,
# and the driver's span never leaves the millimetre range -- 2000x short of the model, with no trend
# toward it.  "The reduction was clamped by its boundary" is REFUTED.
#
# WHY THIS NULL IS NOT THE VACUOUS KIND (the check that twocell.py never ran on itself):
#
#   the reduction MOVES -- the driver travels 12.741 m (n=22) / 15.241 m (n=139) through its
#   transient before settling, and the largest excursion anywhere is 17.7 m / 98.6 m.  It is
#   relaxing, not sitting in a fixed point from step one;
#
#   it settles in the RIGHT PLACE -- driver fixed point -8.212 m against the model's own time-mean
#   of -7.810 m over the cycle (model range -24.581 .. -0.062).  So the model is ORBITING A POINT
#   THE CONTINUOUS PHYSICS SAYS IS STABLE, by +/- 12 m, rather than settling anywhere else;
#
#   the fixed point is invariant to the reduction's OWN time step -- -8.212 m at dt = 4, 1 and
#   0.25 yr, a 16x range, with residual spans 0.0001 / 0.0046 / 0.0173 m.
#
# ONE ARM IS VACUOUS AND IS NOT EVIDENCE.  Site 2's column reads 0.0000 at every threshold because
# (98,75) PINS at wtd = 0 in the reduction and stays there -- exactly twocell.py's defect 1, a cell
# that cannot oscillate by construction.  Site 2 is therefore UNTESTED by this sweep, not exonerated.
# Only the site-1 column carries the null.
# ================================================================================
