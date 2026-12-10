#!/usr/bin/env python3
"""DOES THE ET EXTINCTION RAMP SHRINK THE OSCILLATING BAND?  (#137 / #111, 2026-12-10)

constant_source.py showed that a FLAT net source reproduces the Corsica limit cycle once the source
falls below 0.030-0.040 m/yr.  ET_eff (benchmark/ET_EFF_DESIGN.md) makes the source head-dependent:

    S(w) = (P - ET * A(w)) * (1 - rr)    where P - ET*A > 0
    S(w) =  P - ET * A(w)                where P - ET*A <= 0   (no runoff split; src/WTM.cpp)

with A the extinction ramp of src/et_access_ramp.hpp.  The source is weak only near the surface and
grows towards +P(1-rr) as the table falls.  This script measures what that does, using
constant_source.py's integrator, sites, run length, and span/period measurement (et_sigmoid.describe).

METHOD CHOICE, stated because it is mine and not the model's: the ramp source is evaluated at the
UNKNOWN head inside the backward-Euler residual (implicit), i.e. the continuous equation.  The model's
current build evaluates ET_eff at starting_wtd, once per step (src/WTM.cpp, `if (et_iter)` block).

Usage:  python3 ramp_source.py            (runs every section; appends each to RAMP_SOURCE_REPORT.md)
"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain, sweep_free_min as sw, et_sigmoid as es, constant_source as cs

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES_DIR = os.path.join(HERE, "..", "..", "examples", "island_equilibrium", "_work_111", "annual_restart_630yr")
REGION_DIR = os.path.join(HERE, "..", "..", "examples", "island_equilibrium", "_work_corsica")
REPORT = os.path.join(HERE, "RAMP_SOURCE_REPORT.md")

YEARS, DT = 1600, 0.25          # constant_source.go's defaults, used unchanged
P_NOM, RR_NOM = 0.22, 0.5       # Corsica fixture values (verified against the rasters below)
D_EXT_DEFAULT = 8.0             # src/et_access_ramp.hpp header text / ET_EFF_DESIGN.md: default 8 m
SITES = (("site1", (120, 63)), ("site2", (98, 75)))   # constant_source.py's lead cells


def emit(block):
    """Print a block and append it verbatim to the report, fenced."""
    print(block, flush=True)
    with open(REPORT, "a") as f:
        f.write("```\n" + block.rstrip("\n") + "\n```\n\n")


# ---------------------------------------------------------------- the ramp, transcribed
def ramp_A(w, d):
    """src/et_access_ramp.hpp etAccessRamp: 1 at w>=0, 0 at w<=-d, else u^3(u(6u-15)+10), u=(w+d)/d."""
    w = np.asarray(w, float)
    u = (w + d) / d
    q = u * u * u * (u * (6.0 * u - 15.0) + 10.0)
    return np.where(w >= 0.0, 1.0, np.where(w <= -d, 0.0, q))

def ramp_dA(w, d):
    """src/et_access_ramp.hpp etAccessRampTangent: 30 u^2 (1-u)^2 / d inside, 0 outside."""
    w = np.asarray(w, float)
    u = (w + d) / d
    return np.where((w >= 0.0) | (w <= -d), 0.0, 30.0 * u * u * (1.0 - u) * (1.0 - u) / d)

def source_ramp(h, P, ET, rr, d, ramp_on=True):
    """m/yr.  src/WTM.cpp: rech = P; rech -= ET*A(w); if rech > 0: rech -= rr*rech."""
    b = P - ET * (ramp_A(h, d) if ramp_on else 1.0)
    return np.where(b > 0.0, b - rr * b, b)


# ---------------------------------------------------------------- the integrator, generalized
def go_general(ser, a, free, src, years=YEARS, dt=DT):
    """constant_source.go with the constant `net` replaced by src(h) (m/yr; scalar or per-cell).
    Arithmetic is otherwise identical.  Also counts steps whose Newton did not reach the 1e-11
    residual in 80 iterations (cs.go breaks silently) and LinAlgErrors."""
    n = len(free); h = np.array([float(ser[-1][rc]) for rc in free]); keep = []
    def rates(h):
        Ts = chain.T(h, a["f0"]); hn = np.where(a["interior"], h[a["ds"]], a["hb"])
        Tn = np.where(a["interior"], Ts[a["ds"]], chain.T(a["hb"], a["fb"]))
        q  = 2*Ts[a["src"]]*Tn/(Ts[a["src"]]+Tn) * ((a["z0"][a["src"]]+h[a["src"]]) - (a["zb"]+hn)) / a["L"]**2
        return src(h)/es.YR - np.bincount(a["src"], weights=q, minlength=n)
    nc = 0; le = 0
    for _ in range(int(years/dt)):
        x = h.copy(); S = chain.S(h); DT_ = dt*es.YR; ok = False
        for _ in range(80):
            res = x - h - DT_*rates(x)/S
            if np.abs(res).max() < 1e-11: ok = True; break
            J = np.empty((n, n)); e = 1e-6
            for c in range(n):
                p = x.copy(); p[c] += e
                J[:, c] = ((p - h - DT_*rates(p)/S) - res)/e
            try: x = x + np.linalg.solve(J, -res)
            except np.linalg.LinAlgError: le += 1; break
        if not ok: nc += 1
        h = np.minimum(x, 0.0); keep.append(h.copy())
    return np.array(keep), nc, le


def measure(H, i, d=None):
    """Per-site numbers.  span/period from et_sigmoid.describe (constant_source.py's measurement)."""
    span, per, _, _ = es.describe(H, i, DT)
    s = H[:, i]; nt = len(s); half = nt // 2; q = nt // 4
    win = s[half:]
    drift = s[3*q:].mean() - s[2*q:3*q].mean()
    sp3 = np.ptp(s[2*q:3*q]); sp4 = np.ptp(s[3*q:])
    qr = sp4/sp3 if sp3 > 0 else float("nan")
    mA = float(ramp_A(win, d).mean()) if d is not None else float("nan")
    return span, per, win.min(), win.max(), mA, drift, qr, bool(np.all(np.isfinite(s)))


HDR = ("%-8s %-5s %-5s %5s | %9s %7s %9s %9s %6s %9s %7s | %s"
       % ("source", "arm", "site", "d_ext", "span m", "per yr", "w min m", "w max m",
          "mean A", "drift m", "q4/q3", "status"))

def row(src_lbl, arm, H, nc, le, idx, d):
    out = []
    for name, rc in SITES:
        if H is None:
            out.append("%-8s %-5s %-5s %5s | FAILED: no output" % (src_lbl, arm, name, d)); continue
        span, per, wmin, wmax, mA, drift, qr, fin = measure(H, idx[rc], d)
        st = "finite" if fin else "NONFINITE"
        st += "; newton-unconverged steps %d; linalg errors %d" % (nc, le)
        out.append("%-8s %-5s %-5s %5s | %9.3f %7s %9.3f %9.3f %6s %9.4f %7s | %s"
                   % (src_lbl, arm, name, "-" if d is None else "%g" % d, span,
                      "%.0f" % per if per == per else "-", wmin, wmax,
                      "-" if mA != mA else "%.4f" % mA, drift,
                      "-" if qr != qr else "%.3f" % qr, st))
    return out


def preamble(a, free, idx):
    L = []
    L.append("INPUT FILES AND ROLES")
    L.append("  %s  -- last 220 annual wtd rasters of the MODEL run: initial state (last raster) and the" % os.path.normpath(SERIES_DIR))
    L.append("        amplitude map that selects the free set (chain.build, FREE_MIN = %.2f m) and the boundary heads" % chain.FREE_MIN)
    L.append("  %s  -- corsica_t0_{precipitation,evaporation,runoff_ratio}.tif: forcing values read to VERIFY P, ET, rr" % os.path.normpath(REGION_DIR))
    L.append("  examples/island_equilibrium/corsica_gebco.tif  -- DEM: topography and fdepth (chain.load)")
    L.append("  src/et_access_ramp.hpp  -- A(w), transcribed into ramp_A / ramp_dA (checked in section 2)")
    L.append("  src/WTM.cpp ET_eff block  -- sign rule: rech = P - ET*A; runoff split rr*rech only where rech > 0")
    L.append("")
    L.append("PARAMETERS AND SOURCES")
    L.append("  free cells %d, boundary cells as chain.build/et_sigmoid.build (unchanged)" % len(free))
    for k, lbl in (("P", "precipitation"), ("E", "evaporation"), ("RR", "runoff_ratio")):
        L.append("  fixture %-13s over the free set: min %.9g  max %.9g" % (lbl, a[k].min(), a[k].max()))
    L.append("  P = %.2f m/yr, rr = %.1f  -- nominal values of the fixture rasters above (float32 0.2199999988)" % (P_NOM, RR_NOM))
    L.append("  ET -- set per row so the NEAR-SURFACE source (A = 1) takes the listed value:")
    L.append("        v > 0:  ET = P - v/(1-rr);   v <= 0:  ET = P - v   (no runoff split where P - ET*A <= 0)")
    L.append("  d_ext = %g m default (src/et_access_ramp.hpp header text, ET_EFF_DESIGN.md)" % D_EXT_DEFAULT)
    L.append("  integrator: constant_source.go (backward Euler, FD-Jacobian Newton, tol 1e-11 m, 80 its,")
    L.append("        surface cap h = min(h, 0)), run %d yr at dt %.2f yr, started from the model's last raster" % (YEARS, DT))
    L.append("  ramp source evaluated IMPLICITLY (at the unknown head in the residual) -- my choice; the")
    L.append("        model build evaluates it at starting_wtd once per step")
    L.append("  lead cells: site1 (120,63) index %d, site2 (98,75) index %d (constant_source.py)" % (idx[(120, 63)], idx[(98, 75)]))
    L.append("")
    L.append("COLUMN DEFINITIONS (all for the lead cell of the site; 'window' = second half of the run,")
    L.append("  years 800-1600, the window et_sigmoid.describe measures over)")
    L.append("  source  near-surface source (A = 1) in m/yr, i.e. the FLAT arm's constant")
    L.append("  arm     FLAT = constant source (constant_source.py instrument); RAMP = S(w) above")
    L.append("  d_ext   extinction depth, m ('-' for FLAT)")
    L.append("  span    max - min of w over the window (et_sigmoid.describe), m")
    L.append("  per     mean spacing of minima below the window's mid-level, separated by > 20 yr")
    L.append("          (et_sigmoid.describe), yr; '-' if fewer than two such minima")
    L.append("  w min, w max   min and max of w over the window, m (w = wtd, negative below ground)")
    L.append("  mean A  time-mean of A(w) over the window (RAMP only)")
    L.append("  drift   mean w over years 1200-1600 minus mean w over years 800-1200, m")
    L.append("  q4/q3   span over years 1200-1600 divided by span over years 800-1200 ('-' if the latter is 0)")
    L.append("  status  'finite' if every stored w is finite; Newton steps that did not reach 1e-11 in 80")
    L.append("          iterations; LinAlgErrors (cs.go breaks out of Newton silently on these)")
    return "\n".join(L)


def et_for(v, P=P_NOM, rr=RR_NOM):
    return P - v/(1.0 - rr) if v > 0 else P - v


if __name__ == "__main__":
    t_all = time.time()
    ser = sw.load_series(SERIES_DIR)
    a, free, bnd = es.build(ser, REGION_DIR)
    idx = {rc: k for k, rc in enumerate(free)}
    emit("## 0. Provenance\n\n" + preamble(a, free, idx))

    # ---------------- 1. KNOWN-ANSWER CHECK ----------------
    RECORDED = {0.060: (0.000, "-", 0.000, "-"), 0.040: (0.021, "93", 0.000, "-"),
                0.030: (0.841, "115", 2.903, "99"), 0.020: (13.787, "145", 6.111, "131"),
                0.010: (24.581, "217", 9.908, "188"), 0.005: (26.930, "306", 12.377, "239")}
    L = ["## 1. Known-answer check: ramp DISABLED vs constant_source.py",
         "  recorded = constant_source.py RESULTS block; cs.go = constant_source.go rerun now;",
         "  gen-flat = go_general with the same constant; byte-id = np.array_equal(cs.go, gen-flat) over all",
         "  6400 steps x all cells; ramp-off = go_general with source_ramp(ramp_on=False), ET = et_for(v)",
         "  (should equal the constant up to float rounding of (P-ET)(1-rr)); max|dH| = max abs difference",
         "  of ramp-off vs cs.go over the full trajectory, m",
         "%7s | %-9s | %8s %5s %8s %5s | %s" % ("net", "source", "s1 span", "s1 per", "s2 span", "s2 per", "note")]
    fmt = lambda H, i: (lambda s, p: ("%8.3f %5s" % (s, "%.0f" % p if p == p else "-")))(*es.describe(H, i, DT)[:2])
    i1, i2 = idx[(120, 63)], idx[(98, 75)]
    ka_ok = True
    for v in (0.060, 0.040, 0.030, 0.020, 0.010, 0.005):
        r = RECORDED[v]
        L.append("%7.3f | %-9s | %8.3f %5s %8.3f %5s |" % (v, "recorded", r[0], r[1], r[2], r[3]))
        Hc = cs.go(ser, a, free, v)
        Hg, nc, le = go_general(ser, a, free, lambda h, v=v: v)
        et = et_for(v)
        Hr, nc2, le2 = go_general(ser, a, free, lambda h, et=et: source_ramp(h, P_NOM, et, RR_NOM, D_EXT_DEFAULT, ramp_on=False))
        same = np.array_equal(Hc, Hg)
        ka_ok &= same
        L.append("%7s | %-9s | %s %s |" % ("", "cs.go", fmt(Hc, i1), fmt(Hc, i2)))
        L.append("%7s | %-9s | %s %s | byte-id %s; nc %d le %d" % ("", "gen-flat", fmt(Hg, i1), fmt(Hg, i2), same, nc, le))
        L.append("%7s | %-9s | %s %s | ET %.4f; max|dH| %.3e; nc %d le %d"
                 % ("", "ramp-off", fmt(Hr, i1), fmt(Hr, i2), et, np.abs(Hr - Hc).max(), nc2, le2))
        print("\n".join(L[-4:]), flush=True)
    L.append("all gen-flat byte-identical to cs.go: %s" % ka_ok)
    emit("\n".join(L))
    if not ka_ok:
        emit("KNOWN-ANSWER CHECK FAILED -- stopping.  wall %.1f s" % (time.time() - t_all)); sys.exit(1)

    # ---------------- 2. RAMP TRANSCRIPTION CHECK ----------------
    d = D_EXT_DEFAULT
    L = ["## 2. Ramp transcription check (d_ext = %g m)" % d,
         "  expected values are analytic from the header's formula: A(0)=1, A(-d/2)=p(1/2)=0.5,",
         "  A(-d)=0, A(-2d)=0, A(+1)=1;  es.access_taper = et_sigmoid.py's independent earlier transcription",
         "%10s %14s %14s %14s" % ("w m", "ramp_A", "expected", "es.access_taper")]
    for w, ex in ((0.0, 1.0), (-d/2, 0.5), (-d, 0.0), (-2*d, 0.0), (1.0, 1.0), (-1.0, None), (-6.0, None)):
        L.append("%10.3f %14.10f %14s %14.10f" % (w, float(ramp_A(w, d)), "-" if ex is None else "%.10f" % ex,
                                                   float(es.access_taper(np.array(w)))))
    wg = np.linspace(-d, 0, 160001)
    dA = ramp_dA(wg, d); k = int(np.argmax(dA))
    fd = (ramp_A(wg[1:], d) - ramp_A(wg[:-1], d))/np.diff(wg); mid = 0.5*(wg[1:] + wg[:-1])
    L.append("A' peak (grid of 160001 on [-d,0]): %.10f at w = %.4f;  30/(16 d) = %.10f" % (dA[k], wg[k], 30/(16*d)))
    L.append("max |ramp_dA - finite-difference dA/dw| on that grid: %.3e" % np.abs(ramp_dA(mid, d) - fd).max())
    L.append("max |ramp_A - es.access_taper| on [-2d, 1]: %.3e"
             % np.abs(ramp_A(np.linspace(-2*d, 1, 30001), d) - es.access_taper(np.linspace(-2*d, 1, 30001))).max())
    emit("\n".join(L))

    # ---------------- 3. THE SWEEP ----------------
    L = ["## 3. Sweep: P = %.2f, rr = %.1f, d_ext = %g m; ET raised so the near-surface source takes each value"
         % (P_NOM, RR_NOM, D_EXT_DEFAULT),
         "  deep source (A = 0) is P(1-rr) = %.3f m/yr in every RAMP row" % (P_NOM*(1-RR_NOM)), HDR]
    for v in (0.060, 0.040, 0.030, 0.020, 0.010, 0.005, 0.000, -0.010, -0.040):
        et = et_for(v)
        t0 = time.time()
        Hf, ncf, lef = go_general(ser, a, free, lambda h, v=v: v)
        rf = row("%.3f" % v, "FLAT", Hf, ncf, lef, idx, None)
        Hr, ncr, ler = go_general(ser, a, free, lambda h, et=et: source_ramp(h, P_NOM, et, RR_NOM, D_EXT_DEFAULT))
        rr_ = row("%.3f" % v, "RAMP", Hr, ncr, ler, idx, D_EXT_DEFAULT)
        L += rf + rr_ + ["%8s ET = %.4f m/yr; near-surface source check source_ramp(0) = %.4f; %.1f s"
                         % ("", et, float(source_ramp(0.0, P_NOM, et, RR_NOM, D_EXT_DEFAULT)), time.time() - t0)]
        print("\n".join(L[-5:]), flush=True)
    emit("\n".join(L))

    # ---------------- 4. d_ext SENSITIVITY ----------------
    L = ["## 4. d_ext sensitivity, RAMP arm only", HDR]
    for v in (0.010, 0.000):
        et = et_for(v)
        for dd in (2.0, 4.0, 8.0, 16.0):
            t0 = time.time()
            Hr, ncr, ler = go_general(ser, a, free, lambda h, et=et, dd=dd: source_ramp(h, P_NOM, et, RR_NOM, dd))
            L += row("%.3f" % v, "RAMP", Hr, ncr, ler, idx, dd) + ["%8s ET = %.4f; %.1f s" % ("", et, time.time() - t0)]
            print("\n".join(L[-3:]), flush=True)
    emit("\n".join(L))

    emit("Wall time, whole script: %.1f s" % (time.time() - t_all))
