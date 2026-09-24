#!/usr/bin/env python3
"""Read the step-B arms and say, per arm, whether each limit cycle survived.  (#111, 2026-09-24)

Reports RAW numbers -- span and period at both oscillating sites -- and one derived verdict whose
rule is printed with the table rather than left implicit.  Two sites are tracked because they have
DIFFERENT periods (221 vs 186 yr) and an ablation may well kill one and not the other.

The BASELINE arm is also compared cell-by-cell against the kept rasters in _work_111, which is the
reproducibility check the overwritten provenance record made necessary.
"""
import glob, os, re, sys
import numpy as np, rasterio

SITES = {"site1 (120,63)": (120, 63), "site2 (98,75)": (98, 75)}
KILL_FRACTION = 0.10   # MY CHOICE, not a measured quantity: an arm whose span falls below this
                       # fraction of the baseline's is called "dead".  Raw spans are printed so the
                       # verdict can be re-derived under any other rule.
SECOND_HALF = True     # LOAD-BEARING.  Span must be measured over the SECOND HALF of the record,
                       # never the whole of it: an arm that kills the cycle still shows a large
                       # whole-record span from the RESTART TRANSIENT alone.  Measuring the whole
                       # record made norunoff -- which flatlines at -3.10 m for its last 480 years
                       # -- score 10.291 m and read as "survives".

def series(d, stem):
    fs = sorted(glob.glob(os.path.join(d, stem + "*.tif")),
                key=lambda f: int(re.search(r'_(\d{9})_', f).group(1)))
    yrs = np.array([int(re.search(r'_(\d{9})_', f).group(1)) for f in fs])
    S = np.stack([rasterio.open(f).read(1) for f in fs]).astype(float)
    _, k = np.unique(yrs, return_index=True)
    return yrs[k], S[k]

def period(yrs, s):
    """mean spacing of troughs, using a threshold halfway down the range -- no tuned parameter."""
    th = s.min() + 0.5*(s.max() - s.min())
    t = []
    for i in range(1, len(s)-1):
        if s[i] <= s[i-1] and s[i] < s[i+1] and s[i] < th:
            if not t or yrs[i] - t[-1] > 20: t.append(yrs[i])
    return (float(np.mean(np.diff(t))) if len(t) > 1 else float('nan')), len(t)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    W = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "..", "..", "examples", "island_equilibrium", "_work_111", "stepB")
    arms = ["base", "smooth0", "etwide", "norunoff", "nosurftaper", "nodepthtaper", "secant"]
    res = {}
    for a in arms:
        try: res[a] = series(W, a + "_")
        except Exception as e: print("%-13s UNREADABLE: %s" % (a, e))

    # --- reproducibility of the baseline against the kept run ---
    kept = os.path.join(here, "..", "..", "examples", "island_equilibrium", "_work_111", "annual_restart_630yr")
    if "base" in res and os.path.isdir(kept):
        y0, K = series(kept, "e_"); y1, B = res["base"]
        n = min(len(K), len(B))
        d = np.abs(K[:n] - B[:n])
        print("BASELINE vs the kept run: %d common reports, max|diff| %.3e m, mean %.3e m\n"
              % (n, d.max(), d.mean()))

    print("span measured over the %s; dead = span < %.0f%% of the baseline's at that site\n"
          % ("SECOND HALF of the record" if SECOND_HALF else "WHOLE record", 100*KILL_FRACTION))
    hdr = "%-13s %8s" % ("arm", "reports")
    for s in SITES: hdr += " | %22s" % s
    print(hdr); print("-"*len(hdr))
    basespan = {}
    for a in arms:
        if a not in res: continue
        yrs, S = res[a]
        if len(yrs) < 10:
            print("%-13s %8d   NOT A RESULT: the run did not complete (refused or failed)" % (a, len(yrs)))
            continue
        k = len(yrs)//2 if SECOND_HALF else 0
        row = "%-13s %8d" % (a, len(yrs))
        for name, (r, c) in SITES.items():
            s = S[k:, r, c]; sp = s.max()-s.min(); p, n = period(yrs[k:], s)
            if a == "base": basespan[name] = sp
            v = "" if a == "base" else ("  DEAD" if sp < KILL_FRACTION*basespan[name]
                                        else ("  reduced" if sp < 0.7*basespan[name] else "  survives"))
            row += " | %7.3f m %5.0f yr(%d)%s" % (sp, p, n, v)
        print(row)
