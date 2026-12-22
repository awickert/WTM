#!/usr/bin/env python3
"""DOES THE MODEL'S ET SINK MAKE THE REDUCTION OSCILLATE?  (#111, 2026-09-24)

!!! CORRECTED 2026-09-24, SAME DAY.  The answer below -- "yes, the ET sigmoid drives the cycle" --
!!! IS WRONG, and the error is a TWO-VARIABLE CHANGE REPORTED AS ONE.  Switching from chain.py's
!!! forcing to the model's changed BOTH the source magnitude (chain.py's net +0.060 m/yr against the
!!! true P(1-rr) - ET = +0.010) AND added head-dependence.  The A/B below compares the full new
!!! forcing against the old constant, so it never separated them.
!!!
!!! benchmark/chain_numerics/constant_source.py separates them: a CONSTANT net source of 0.010 m/yr,
!!! with NO head dependence anywhere, gives 24.581 m / 217 yr and 9.908 m / 188 yr -- as close to the
!!! model as the full ET sink below.  THE MAGNITUDE WAS DOING THE WORK.
!!!
!!! WHAT STILL STANDS HERE: the transcription of evapRemoval, the geometry, and the two verifications
!!! (refinement convergence and phase-independence) -- the cycle IS a limit cycle of the continuous
!!! equations, reproduced at both sites.  WHAT DOES NOT: the attribution to the sigmoid.

chain.py, and twocell.py before it, forced the reduction with a CONSTANT

    R = (P - E)(1 - runoff_ratio) = (0.2200 - 0.1000) x 0.5 = 0.0600 m/yr

That is the right formula for a taper-OFF run and the WRONG one for the shipped model, which is
taper-on.  Read from the source rather than assumed:

  src/irf.cpp:335   with the taper on, `arp.rech = precip` -- EVAPORATION IS NOT SUBTRACTED FROM THE
                    SOURCE AT ALL.  Then rech -= runoff_ratio*rech, so the source is P(1-rr).
  transient_groundwater.cpp:3258   the residual instead carries `removal += evapRemoval(w_c, ...)`,
                    a sink evaluated at the CURRENT HEAD.

So the model's per-cell balance is   S dh/dt = P(1-rr) - evapRemoval(h) - divergence,
and the reduction folded a head-DEPENDENT sink into a constant six times too large.

evapRemoval, transcribed from transient_groundwater.cpp:333-378:

    sigma(h) = 1/(1 + exp(-(h - wtd_c)/s))            wtd_c = 0.05 m, s = 0.1 m
    E_eff(h) = ET + (owe - ET) * sigma(h)             ET = 0.10, owe = 0.30 m/yr
    A(h)     = 1 at h >= 0; 0 at h <= -d_ext; else quintic smootherstep, d_ext = 8 m
    R(h)     = min(E_eff, P) + (E_eff - P)_+ * A(h)

which makes the NET source change sign near the surface -- +0.0100 m/yr deep, -0.0655 m/yr at the
surface.  A slow fill and a fast drain switching over ~10 cm is a relaxation oscillator, and it is
exactly what no reduction in this investigation has ever contained.

NOTE the asymmetry, which is the model's and is reproduced rather than tidied: the SOURCE carries
(1 - runoff_ratio), while the p_rate inside evapRemoval is the FULL precipitation
(transient_groundwater.cpp:963 passes my_precip/SECONDS_IN_A_YEAR).
"""
import sys, os
import numpy as np, rasterio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain, sweep_free_min as sw

YR = chain.YR
WTD_C, S_SIG, D_EXT = 0.05, 0.1, 8.0

def forcing(region_dir, region="corsica", time="t0"):
    g = lambda n: rasterio.open(os.path.join(region_dir, "%s_%s_%s.tif" % (region, time, n))).read(1).astype(float)
    return g("precipitation"), g("evaporation"), g("open_water_evaporation"), g("runoff_ratio")

def access_taper(h):
    u = np.clip((h + D_EXT)/D_EXT, 0.0, 1.0)
    return np.where(h >= 0.0, 1.0, np.where(h <= -D_EXT, 0.0, u*u*u*(u*(6.0*u - 15.0) + 10.0)))

def evap_removal(h, et, owe, p, extinction=True):
    """m/yr, matching evapRemoval().  et/owe/p in m/yr."""
    sig  = 1.0/(1.0 + np.exp(-(h - WTD_C)/S_SIG))
    eeff = et + (owe - et)*sig
    if not extinction: return eeff
    return np.minimum(eeff, p) + np.maximum(eeff - p, 0.0)*access_taper(h)

def build(series, region_dir, thresh=0.1):
    chain.FREE_MIN = thresh
    topo, fd, dx, dy, free, bnd = chain.build(series)
    P, E, O, RR = forcing(region_dir)
    a, _ = _index(topo, fd, dx, dy, free, bnd)
    idx = {rc: k for k, rc in enumerate(free)}
    a["P"]  = np.array([P[rc]  for rc in free]); a["E"] = np.array([E[rc] for rc in free])
    a["O"]  = np.array([O[rc]  for rc in free]); a["RR"] = np.array([RR[rc] for rc in free])
    return a, free, bnd

def _index(topo, fd, dx, dy, free, bnd):
    idx = {rc: k for k, rc in enumerate(free)}
    c = dict(src=[], dst=[], L=[], hb=[], zb=[], fb=[], z0=[], f0=[])
    for k, (r, cc) in enumerate(free):
        c["z0"].append(topo[r, cc]); c["f0"].append(fd[r, cc])
        for nb, ln in (((r-1,cc), dy), ((r+1,cc), dy), ((r,cc-1), dx), ((r,cc+1), dx)):
            c["src"].append(k); c["L"].append(ln); c["dst"].append(idx.get(nb, -1))
            c["hb"].append(0.0 if nb in idx else bnd[nb]); c["zb"].append(topo[nb]); c["fb"].append(fd[nb])
    a = {k: np.array(v, float) for k, v in c.items()}
    a["src"] = a["src"].astype(int); a["dst"] = a["dst"].astype(int)
    a["interior"] = a["dst"] >= 0; a["ds"] = np.where(a["interior"], a["dst"], 0)
    return a, idx

def rates(h, a, n, et_on, extinction=True):
    Ts = chain.T(h, a["f0"]); hn = np.where(a["interior"], h[a["ds"]], a["hb"])
    Tn = np.where(a["interior"], Ts[a["ds"]], chain.T(a["hb"], a["fb"]))
    q  = 2*Ts[a["src"]]*Tn/(Ts[a["src"]]+Tn) * ((a["z0"][a["src"]]+h[a["src"]]) - (a["zb"]+hn)) / a["L"]**2
    lateral = np.bincount(a["src"], weights=q, minlength=n)
    if et_on:
        src_rate = (a["P"]*(1.0 - a["RR"]) - evap_removal(h, a["E"], a["O"], a["P"], extinction))/YR
    else:
        src_rate = np.full(n, chain.R)          # chain.py's constant, for the A/B
    return src_rate - lateral

def step(h, dt, a, n, et_on, extinction=True):
    x = h.copy(); S = chain.S(h)
    for _ in range(80):
        res = x - h - dt*rates(x, a, n, et_on, extinction)/S
        if np.abs(res).max() < 1e-11: break
        J = np.empty((n, n)); e = 1e-6
        for c in range(n):
            p = x.copy(); p[c] += e
            J[:, c] = ((p - h - dt*rates(p, a, n, et_on, extinction)/S) - res)/e
        try: x = x + np.linalg.solve(J, -res)
        except np.linalg.LinAlgError: break
    return np.minimum(x, 0.0)

def run(series, a, free, et_on, years=2000, dt_yr=1.0, extinction=True, start=-1):
    n = len(free); h = np.array([float(series[start][rc]) for rc in free]); keep = []
    for _ in range(int(years/dt_yr)):
        h = step(h, dt_yr*YR, a, n, et_on, extinction)
        if not np.all(np.isfinite(h)): return None
        keep.append(h.copy())
    return np.array(keep)

def describe(H, i, dt_yr):
    s = H[:, i]; half = len(s)//2; s2 = s[half:]
    yrs = np.arange(1, len(s)+1)*dt_yr
    th = s2.min() + 0.5*(s2.max()-s2.min()); t = []
    y2 = yrs[half:]
    for k in range(1, len(s2)-1):
        if s2[k] <= s2[k-1] and s2[k] < s2[k+1] and s2[k] < th:
            if not t or y2[k]-t[-1] > 20: t.append(y2[k])
    per = float(np.mean(np.diff(t))) if len(t) > 1 else float("nan")
    a1 = s[:half].ptp()
    return s2.ptp(), per, (s2.ptp()/a1 if a1 > 0 else float("nan")), s[-1]

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    d  = os.path.join(here, "..", "..", "examples", "island_equilibrium", "_work_111", "annual_restart_630yr")
    rd = os.path.join(here, "..", "..", "examples", "island_equilibrium", "_work_corsica")
    ser = sw.load_series(d)
    a, free, bnd = build(ser, rd)
    i1, i2 = free.index((120, 63)), free.index((98, 75))
    print("MODEL: site1 span 24.52 m period 221 yr;  site2 span 9.90 m period 186 yr\n")
    print("%-34s %8s | %9s %8s %7s | %9s %8s" %
          ("reduction forcing", "dt yr", "s1 span", "s1 per", "ratio", "s2 span", "s2 per"))
    for label, et_on, ext in (("chain.py constant R = 0.060 m/yr", False, True),
                              ("model ET sink, tapers 2+3", True, True),
                              ("model ET sink, taper 2 only", True, False)):
        for dt in (1.0, 0.25):
            H = run(ser, a, free, et_on, years=2000, dt_yr=dt, extinction=ext)
            if H is None: print("%-34s %8.2f   DIVERGED" % (label, dt)); continue
            s1, p1, r1, _ = describe(H, i1, dt)
            s2, p2, _, _  = describe(H, i2, dt)
            print("%-34s %8.2f | %9.3f %8.0f %7.2f | %9.3f %8.0f" % (label, dt, s1, p1, r1, s2, p2))

# ============================== RESULTS, 2026-09-24 ==============================
#
# THE REDUCTION OSCILLATES, AT BOTH SITES, WITH THE MODEL'S AMPLITUDES AND PERIODS.
# The earlier nulls came from forcing the reduction with a constant that no taper-on run ever uses.
# THE ATTRIBUTION TO THE SIGMOID IS WITHDRAWN -- see the banner at the top and constant_source.py:
# a flat source of the same MAGNITUDE does this equally well, so head-dependence adds nothing.
#
#   forcing                            dt yr | s1 span  s1 per | s2 span  s2 per
#   MODEL                                  1 |  24.520     221 |   9.901     186
#   chain.py constant R = 0.060 m/yr    0.25 |   0.000       - |   0.000       -
#   model ET sink                       1.00 |  23.924     211 |   9.096     176
#   model ET sink                       0.25 |  24.416     217 |   9.446     184
#
# 1. REFINEMENT CONVERGES ON THE MODEL rather than drifting -- so this is a limit cycle of the
#    continuous equations, not a step-size instability (contrast lagged_coefficient.py, whose period
#    is PROPORTIONAL to dt):
#
#      dt yr    s1 span   s1 per      s2 span   s2 per
#      2.000     23.285      205        8.634      166
#      1.000     23.924      211        9.096      176
#      0.500     24.251      215        9.329      181
#      0.250     24.416      217        9.446      184
#      0.125     24.500      218        9.504      186     <- model 24.520 / 221 and 9.901 / 186
#
# 2. PHASE INDEPENDENCE -- started from five different phases of the model's cycle, the reduction
#    returns span 24.416 m and period 217 yr TO EVERY DIGIT, ending at different heads (-0.157 to
#    -23.798 m). Same orbit, different phase: a limit cycle, not a transient.
#
# 3. TAPER 3 IS IRRELEVANT HERE -- "tapers 2+3" and "taper 2 only" give identical numbers, which
#    independently reproduces step B's measurement that evaporation.tapers.depth_extinction changes
#    the model run by exactly 0.000000e+00. Two instruments, same answer.
#
# THE SIGN CHANGE IS REAL BUT IS NOT WHAT DRIVES THE CYCLE (cell (120,63), P = 0.22, ET = 0.10,
# owe = 0.30, runoff_ratio = 0.5).  Kept because the deep value, +0.0100 m/yr, IS the control
# parameter; the near-surface excursion below is not:
#
#      head        E_eff      removal     NET SOURCE
#     -24.00 m    0.1000      0.1000      +0.0100 m/yr      slow fill
#      -0.50 m    0.1008      0.1008      +0.0092 m/yr      still filling
#      -0.10 m    0.1365      0.1365      -0.0265 m/yr      already draining
#       0.00 m    0.1755      0.1755      -0.0655 m/yr      draining 6.5x faster than it filled
#
# A slow fill and a fast drain, switching sign across a ~10 cm band: a relaxation oscillator.  The
# table climbs for ~200 yr at +0.01 m/yr, crosses into the sigmoid, is pulled down 24 m, and climbs
# again.  Nothing "re-injects" the swing -- the sink itself switches off once the table has fallen.
#
# WHY EVERY EARLIER REDUCTION SETTLED.  Not the boundary, not the size, not the phase, not the
# coefficient treatment -- all of those were tested and none of them was it.  The FORCING FORMULA was
# wrong: R = (P-E)(1-rr) is the taper-OFF balance.  The shipped model puts P(1-rr) in the source and
# subtracts evapRemoval(h) inside the residual, so the reduction had (a) a deep net source six times
# too large and (b) no sign change anywhere, hence no drain phase to have.
# ================================================================================
