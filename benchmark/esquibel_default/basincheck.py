#!/usr/bin/env python3
"""basincheck.py <runs dir> <inputs dir>: THE CHECKS ON THE ESQUIBEL RUNS, one line each, every line beginning
"BASINCHECK esquibel". Reads only what the runs wrote (agate_basin.sbatch: <runs>/<arm>/<arm>.out, .err, .txt,
the snapshots <arm>_<n>_<T>yr.tif, and run.status); a run that is not there is said to be missing, and its checks
are skipped, not passed.

Each check prints its measured value beside its tolerance. EVERY TOLERANCE HERE IS A PROPOSAL (2026-12-24, before
the first Esquibel run was read), named in TOL below; a line says PASS or FAIL against it, and nothing is loosened
to pass.

  budget     the run log (<arm>.txt): budget_residual / total_recharge_added at every report, the largest |.|;
             the per-step ledger (BUDGETTRACE): |d_resid / d_rech|, the largest over the run's lines
  links      the end-of-run line of the water handed across rank links: sent - received, relative to sent; and
             whether any "differed" or "DROPPED" line was printed
  holes      "cells below every neighbor": steps, cells, depth (absent = none)
  guard      walks that ran out of their event guard
  cap        steps accepted at the pass cap (coupling passes ... reached the cap), and at the dt floor (CLAMPED)
  rejected   adaptive steps rejected (a count; no tolerance: said)
  ranks      eq_n1, eq_n4, eq_n64 against eq_n16, the settled table over land: every report both wrote, by value
  cut        eq_n16_equal (and eq_n16_land) against eq_n16 (work)
  owners     eq_n16_catchment against eq_n16 (cells)
  restart    trB_n16 (10 yr continued from trA_n16's 10-yr snapshot) against tr_n16 (20 yr unbroken): every band
             of the final snapshot, all cells and land; and the budget of trB's first report against tr's 11th
  tight      eq_n16_tight (error_tol 3e-4) against eq_n16: the settled table over land
  settle     per report: the largest and rms change of water (|S dwtd|, mm) the run printed; per accepted step: the
             change of stored water (BUDGETTRACE d_stor_state) and how often it changes sign from one step to the
             next (a period-2 oscillation changes sign at every step)
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

RUNS, INPUTS = sys.argv[1], sys.argv[2]
P = "BASINCHECK esquibel"
TOL = {  # PROPOSALS
    "report_budget": 1e-8,   # |budget_residual / total_recharge_added| at any report (Minneopa: 1.6e-09)
    "step_budget": 1e-6,     # |d_resid / d_rech| of any step's ledger line
    "links": 1e-12,          # |sent - received| / sent over the run
    "ranks_m": 1e-6,         # largest |A - B| over land, m (rounding level; Minneopa 1e-7)
    "restart_m": 1e-6,       # largest |A - B| in any band of the final snapshot
    "tight_max_m": 1e-2,     # largest |A - B| over land, m, error_tol 1e-3 against 3e-4
    "tight_median_m": 1e-4,  # median |A - B| over land, m
    "sign_changes": 0.5,     # sign changes of the per-step stored-water change, as a share of the steps' pairs
}
mask_path = os.path.join(INPUTS, "Esquibel_010000_mask.tif")
LAND = rasterio.open(mask_path).read(1) == 1


def verdict(ok):
    return "PASS" if ok else "FAIL"


def arm_files(arm):
    d = os.path.join(RUNS, arm)
    return d, os.path.join(d, f"{arm}.out"), os.path.join(d, f"{arm}.err"), os.path.join(d, f"{arm}.txt")


def present(arm):
    d, out, _, _ = arm_files(arm)
    return os.path.exists(os.path.join(d, "run.status")) and os.path.exists(out)


def lines(path):
    try:
        return open(path, errors="replace").read().splitlines()
    except OSError:
        return []


def snapshots(arm):
    """{report key '<n>_<T>yr': path}, the water-table snapshots only."""
    d = os.path.join(RUNS, arm)
    out = {}
    for f in glob.glob(os.path.join(d, f"{arm}_*yr.tif")):
        m = re.match(re.escape(arm) + r"_(\d{9}_[0-9.]+yr)\.tif$", os.path.basename(f))
        if m:
            out[m.group(1)] = f
    return dict(sorted(out.items()))


def runlog(arm):
    """the run log's rows as dicts by its header's names (numeric rows only)."""
    _, _, _, txt = arm_files(arm)
    hdr, rows = None, []
    for ln in lines(txt):
        w = ln.split()
        if w and w[0] == "Cycles_done":
            hdr = w
        elif hdr and w and re.match(r"^-?\d", w[0]) and len(w) >= len(hdr):
            try:
                rows.append({k: float(v) for k, v in zip(hdr, w)})
            except ValueError:
                pass
    return rows


def kv(line):
    return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)


def per_run(arm):
    d, out, err, txt = arm_files(arm)
    if not present(arm):
        print(f"{P} {arm}: MISSING (no run in {d})")
        return
    st = open(os.path.join(d, "run.status")).read().split()
    L = lines(out)
    E = lines(err)
    steps = sum(int(m.group(1)) for m in (re.search(r"^adaptive dt: (\d+) steps", x) for x in L) if m)
    rej = sum(int(m.group(1)) for m in (re.search(r"^adaptive dt: \d+ steps \((\d+) rejected\)", x) for x in L) if m)
    passes = sum(int(kv(x).get("passes", 0)) for x in L if x.startswith("STEPTIME"))
    nstep = sum(1 for x in L if x.startswith("STEPTIME"))
    ev = next((x.split(":")[1].split("made")[0].strip() for x in L if x.startswith("residual evaluations")), "?")
    eq = next((x[:160] for x in L if "equilibrium reached" in x), "equilibrium NOT reached (or not asked)")
    errs = [x for x in E if re.search(r"ERROR|what\(\)|not converged|Abort|SIGSEGV|Killed", x)]
    print(f"{P} {arm} run: exit {st[0]}, wall {float(st[1]):.1f} s ({' '.join(st[2:])} before); accepted steps {nstep} "
          f"(adaptive dt lines: {steps} steps, {rej} rejected); coupling passes {passes}; residual evaluations {ev}; {eq}"
          + (f"; ERRORS in .err: {errs[:2]}" if errs else ""))
    # budget, report by report
    rows = runlog(arm)
    if rows and "budget_residual" in rows[0]:
        r = [(x["Cycles_done"], x["budget_residual"] / x["total_recharge_added"], x.get("exact_budget_residual", float("nan")) / x["total_recharge_added"])
             for x in rows if x.get("total_recharge_added", 0) != 0]
        worst = max(r, key=lambda t: abs(t[1]))
        worst_x = max(r, key=lambda t: abs(t[2]))
        print(f"{P} {arm} budget reports: {len(r)} reports; largest |budget_residual / recharge| {abs(worst[1]):.3e} (report {worst[0]:.0f}, "
              f"signed {worst[1]:+.3e}); tol {TOL['report_budget']:.0e} (PROPOSAL): {verdict(abs(worst[1]) <= TOL['report_budget'])}; "
              f"largest |exact_budget_residual / recharge| {abs(worst_x[2]):.3e} (report {worst_x[0]:.0f}); same tol: {verdict(abs(worst_x[2]) <= TOL['report_budget'])}")
        # budget_residual leaves out the inflow across the grid edge (src/irf.cpp: exact_budget_residual adds
        # global_boundary_inflow, budget_residual does not). Their sum, said beside it and NOT judged:
        if "boundary_inflow_gw" in rows[0]:
            rb = [(x["Cycles_done"], (x["budget_residual"] + x["boundary_inflow_gw"]) / x["total_recharge_added"], x["boundary_inflow_gw"] / x["total_recharge_added"])
                  for x in rows if x.get("total_recharge_added", 0) != 0]
            wb = max(rb, key=lambda t: abs(t[1]))
            print(f"{P} {arm} budget edge: boundary_inflow_gw / recharge at the last report {rb[-1][2]:+.3e}; (budget_residual + boundary_inflow_gw) / recharge, "
                  f"largest {abs(wb[1]):.3e} (report {wb[0]:.0f}) (said, not judged: budget_residual omits the inflow across the grid edge)")
    else:
        print(f"{P} {arm} budget reports: NO run-log rows read from {txt}")
    bt = [kv(x) for x in L if x.startswith("BUDGETTRACE")]
    rel = [(int(b["step"]), abs(float(b["d_resid"])) / abs(float(b["d_rech"]))) for b in bt if float(b["d_rech"]) != 0]
    if rel:
        w = max(rel, key=lambda t: t[1])
        print(f"{P} {arm} budget steps: {len(rel)} ledger lines; largest |d_resid / d_rech| {w[1]:.3e} at step {w[0]}; "
              f"tol {TOL['step_budget']:.0e} (PROPOSAL): {verdict(w[1] <= TOL['step_budget'])}")
    # the end-of-run lines
    link = next((x for x in L if "water handed across rank links over" in x), None)
    bad = [x[:200] for x in L if ("differed" in x and "rank links" in x) or "DROPPED" in x]
    if link:
        m = re.search(r"([0-9.e+-]+) m3 sent, ([0-9.e+-]+) m3 received, difference ([0-9.e+-]+) m3", link)
        s, rcv, dif = (float(m.group(i)) for i in (1, 2, 3))
        relv = abs(dif) / s if s else abs(dif)
        print(f"{P} {arm} links: sent {s:.12e} m3, received {rcv:.12e} m3, difference {dif:.3e} m3 ({relv:.1e} of sent); "
              f"'differed'/'DROPPED' lines {len(bad)}; tol {TOL['links']:.0e} and no such line (PROPOSAL): {verdict(relv <= TOL['links'] and not bad)}"
              + (f"; {bad[:2]}" if bad else ""))
    else:
        print(f"{P} {arm} links: no line (one rank has no links){'; ' + str(bad[:2]) if bad else ''}")
    hole = next((x for x in L if x.startswith("cells below every neighbor")), None)
    if hole:
        m = re.search(r"after (\d+) of (\d+) step\(s\).*at most (\d+) cells, by up to ([0-9.]+) m", hole)
        print(f"{P} {arm} holes: after {m.group(1)} of {m.group(2)} steps, at most {m.group(3)} cells, by up to {m.group(4)} m; tol 0 (PROPOSAL): FAIL")
    else:
        print(f"{P} {arm} holes: none (no 'cells below every neighbor' line); tol 0 (PROPOSAL): PASS")
    g = next((x for x in L if "walks that ran out of their event guard" in x), None)
    if g:
        n = int(re.search(r"event guard: (\d+)", g).group(1))
        ev_ = re.search(r"(\d+) lake walks; events (\d+), lakes filling to a sill (\d+), merges (\d+), splits (\d+)", g)
        print(f"{P} {arm} guard: walks that ran out {n}; tol 0: {verdict(n == 0)}; lake walks {ev_.group(1)}, events {ev_.group(2)}, "
              f"fills to a sill {ev_.group(3)}, merges {ev_.group(4)}, splits {ev_.group(5)}")
    cap = next((x[:160] for x in L if x.startswith("coupling passes:") and "reached the cap" in x), None)
    clamp = next((x[:120] for x in L if "CLAMPED at solver.time_step.dt_min" in x), None)
    floor = sum(1 for x in L + E if "REJECTED at the floor" in x)
    print(f"{P} {arm} cap: {'none at the pass cap' if not cap else cap}; {'none at the dt floor' if not clamp else clamp}; "
          f"rejected at the floor {floor}; tol 0 each (PROPOSAL): {verdict(not cap and not clamp and floor == 0)}")
    print(f"{P} {arm} rejected: {rej} adaptive step(s) rejected over {nstep} accepted (a count, no tolerance)")


def compare(a, b, what, tol_key, land_only=True):
    if not (present(a) and present(b)):
        print(f"{P} {what}: {a} against {b}: MISSING ({'' if present(a) else a + ' '}{'' if present(b) else b})")
        return
    sa, sb = snapshots(a), snapshots(b)
    common = [k for k in sa if k in sb]
    worst, wmed, where, last = 0.0, 0.0, "", None
    for k in common:
        xa = rasterio.open(sa[k]).read(1).astype(np.float64)
        xb = rasterio.open(sb[k]).read(1).astype(np.float64)
        ok = LAND & np.isfinite(xa) & np.isfinite(xb)
        dd = np.where(ok, np.abs(xa - xb), 0.0)
        r, c = np.unravel_index(int(np.argmax(dd)), dd.shape)
        med = float(np.median(dd[ok]))
        if dd[r, c] >= worst:
            worst, where = float(dd[r, c]), f"report {k} row {r} col {c} ({xa[r, c]:.9f} against {xb[r, c]:.9f})"
        wmed = max(wmed, med)
        last = (k, float(dd[r, c]), med)
    ca = counts(a); cb = counts(b)
    reports = f"{len(common)} common reports of {len(sa)} and {len(sb)}"
    if not common:
        print(f"{P} {what}: {a} against {b}: NO COMMON REPORT ({reports})")
        return
    print(f"{P} {what}: {a} against {b}, over land, {reports}: largest |A - B| {worst:.3e} m at {where}; largest median {wmed:.3e} m; "
          f"last common report {last[0]}: largest {last[1]:.3e}, median {last[2]:.3e}; tol {TOL[tol_key]:.0e} m (PROPOSAL): "
          f"{verdict(worst <= TOL[tol_key])} | steps {ca[0]} and {cb[0]}, passes {ca[1]} and {cb[1]}, evaluations {ca[2]} and {cb[2]}")


def counts(arm):
    L = lines(arm_files(arm)[1])
    nstep = sum(1 for x in L if x.startswith("STEPTIME"))
    passes = sum(int(kv(x).get("passes", 0)) for x in L if x.startswith("STEPTIME"))
    ev = next((x.split(":")[1].split("made")[0].strip() for x in L if x.startswith("residual evaluations")), "?")
    return nstep, passes, ev


def restart():
    if not (present("tr_n16") and present("trB_n16")):
        print(f"{P} restart: MISSING (tr_n16 {present('tr_n16')}, trB_n16 {present('trB_n16')})")
        return
    fa, fb = list(snapshots("tr_n16").values()), list(snapshots("trB_n16").values())
    if not fa or not fb:
        print(f"{P} restart: no snapshot ({len(fa)}, {len(fb)})")
        return
    A, B = rasterio.open(fa[-1]), rasterio.open(fb[-1])
    worst_all = 0.0
    parts = []
    for i in range(1, min(A.count, B.count) + 1):
        xa = A.read(i).astype(np.float64); xb = B.read(i).astype(np.float64)
        ok = np.isfinite(xa) & np.isfinite(xb)
        d = np.where(ok, np.abs(xa - xb), 0.0)
        dl = np.where(ok & LAND, d, 0.0)
        name = (A.descriptions[i - 1] or f"band{i}")
        parts.append(f"{name} {d.max():.2e} (land {dl.max():.2e})")
        worst_all = max(worst_all, d.max())
    print(f"{P} restart: {os.path.basename(fb[-1])} (10 yr after trA's 10 yr) against {os.path.basename(fa[-1])} (20 yr unbroken), "
          f"bands {A.count} and {B.count}, largest |A - B| in any band {worst_all:.3e}; tol {TOL['restart_m']:.0e} (PROPOSAL): "
          f"{verdict(worst_all <= TOL['restart_m'] and A.count == B.count)} | by band: " + "; ".join(parts))
    ra, rb = runlog("tr_n16"), runlog("trB_n16")
    if len(ra) > 10 and rb:
        def q(x):
            return f"budget_residual {x['budget_residual']:.6e} of recharge {x['total_recharge_added']:.6e} ({x['budget_residual'] / x['total_recharge_added']:+.3e})"
        a10 = ra[10]
        print(f"{P} restart budget: trB's first report {q(rb[0])}; tr's 11th report, the same year, as a change from its 10th: "
              f"budget_residual {a10['budget_residual'] - ra[9]['budget_residual']:.6e} of recharge {a10['total_recharge_added'] - ra[9]['total_recharge_added']:.6e}; "
              f"the KNOWN fault (being repaired elsewhere): a continued run's budget starts short by the water in transit; reported, not judged"
              + (f"; water_in_transit at tr's 10th {ra[9].get('water_in_transit', float('nan')):.6e} m3" if "water_in_transit" in ra[9] else ""))


def settle(arm):
    if not present(arm):
        return
    L = lines(arm_files(arm)[1])
    cyc = [re.search(r"cycle (\d+): .*\|S·Δwtd\| max=([0-9.e+-]+) rms=([0-9.e+-]+)", x) for x in L if x.startswith("cycle ")]
    cyc = [(int(m.group(1)), float(m.group(2)), float(m.group(3))) for m in cyc if m]
    if cyc:
        mono = all(cyc[i + 1][1] <= cyc[i][1] for i in range(len(cyc) - 1))
        print(f"{P} {arm} settle reports: |S dwtd| max by report (mm of water): " + " ".join(f"{c[1]:.3g}" for c in cyc)
              + f"; falls at every report: {mono}")
    bt = [kv(x) for x in L if x.startswith("BUDGETTRACE")]
    # the accepted pass of each step is the last ledger line with that step number
    by = {}
    for b in bt:
        by[int(b["step"])] = float(b["d_stor_state"])
    s = [by[k] for k in sorted(by)]
    if len(s) > 2:
        sg = np.sign(s)
        ch = int(np.sum(sg[1:] * sg[:-1] < 0))
        share = ch / (len(s) - 1)
        half = sg[len(sg) // 2:]
        ch2 = int(np.sum(half[1:] * half[:-1] < 0))
        print(f"{P} {arm} settle steps: {len(s)} steps; the stored water's change per step changes sign {ch} times ({share:.2f} of the pairs; "
              f"{ch2} in the second half of the steps); tol {TOL['sign_changes']} of the pairs (PROPOSAL; a period-2 oscillation is 1.0): "
              f"{verdict(share <= TOL['sign_changes'])}; last ten (m3): " + " ".join(f"{v:+.3e}" for v in s[-10:]))


arms = sorted(os.path.basename(p) for p in glob.glob(os.path.join(RUNS, "*")) if os.path.isdir(p))
print(f"{P} checks over {RUNS}: arms present {[a for a in arms if present(a)]}; mask {mask_path}, land cells {int(LAND.sum())}")
for a in arms:
    if present(a):
        per_run(a)
for a in ("eq_n1", "eq_n4", "eq_n64"):
    compare(a, "eq_n16", "ranks", "ranks_m")
compare("eq_n16_equal", "eq_n16", "cut", "ranks_m")
for a in ("eq_n16_land", "eq_n16_strips"):
    if present(a):
        compare(a, "eq_n16", "cut", "ranks_m")
compare("eq_n16_catchment", "eq_n16", "owners", "ranks_m")
restart()
compare("eq_n16_tight", "eq_n16", "tight", "tight_max_m")
if present("eq_n16_tight") and present("eq_n16"):
    # the median against its own tolerance, from the last common report
    sa, sb = snapshots("eq_n16_tight"), snapshots("eq_n16")
    k = [x for x in sa if x in sb]
    if k:
        xa = rasterio.open(sa[k[-1]]).read(1).astype(np.float64); xb = rasterio.open(sb[k[-1]]).read(1).astype(np.float64)
        ok = LAND & np.isfinite(xa) & np.isfinite(xb)
        med = float(np.median(np.abs(xa - xb)[ok]))
        print(f"{P} tight median: report {k[-1]}: median |A - B| over land {med:.3e} m; tol {TOL['tight_median_m']:.0e} (PROPOSAL): {verdict(med <= TOL['tight_median_m'])}")
for a in ("eq_n16", "tr_n16"):
    settle(a)
