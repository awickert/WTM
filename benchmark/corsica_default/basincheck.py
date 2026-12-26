#!/usr/bin/env python3
"""basincheck.py <runs dir>: THE CHECKS OF CORSICA UNDER THE DEFAULT MODEL, one line each, and the timing.

Reads the arms agate_basincheck.sbatch made (<runs>/<arm>/run.out, run.txt, run_*.tif, basinrun.txt) and prints
  BASINCHECK corsica <check> <PASS|FAIL|INFO|MISSING>: <what was measured> (tol <proposal>)
  BASINTIME  corsica <what>: <numbers>
An arm that was not run gives MISSING, never PASS. Every tolerance below is a PROPOSAL (results.txt, section 3);
nothing is weakened to pass, and a failure is reported as measured.

Definitions, all read from what the runs themselves wrote:
  water table        band 1 of a snapshot (m, negative below ground), over the land cells of the inputs' mask
  settled table      band 1 of an arm's LAST snapshot (an equilibrium run stops at the report that settles)
  budget, report     the run log's budget_residual / total_recharge_added, at every report (cumulative books)
  budget, step       BUDGETTRACE d_resid / d_rech, every accepted step (the step's own ledger)
  steps              STEPTIME lines (accepted steps); passes: their passes= summed; rejected: the
                     "adaptive dt: N steps (R rejected)" lines summed; evaluations: "residual evaluations: N made"
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

RUNS = sys.argv[1]
# THE ONE CHANGE THE SATURATED EQUILIBRIUM ARMS CARRY (basincheck.py <runs> [<change>]): the model's defaults refuse
# Corsica from a saturated start (results.txt, section 4: the first step is rejected 15 times from 1 yr and the run
# stops), so the arms that start saturated are eq_n<ranks><S>[_...] with S = "_dt86400" (a first step of one day).
# Pass "" once the defaults take that start, and the arms will be the plain eq_n<ranks>.
S = sys.argv[2] if len(sys.argv) > 2 else "_dt86400"
HERE = os.path.dirname(os.path.abspath(__file__))
MASK = os.path.join(HERE, "..", "corsica_transient", "inputs", "corsica_wet_mask.tif")

# TOLERANCES: PROPOSALS (results.txt, section 3 says where each comes from)
BUDGET_TOL = 1e-6      # |budget residual / recharge| at every report and per step
LINK_TOL = 1e-12       # |sent - received| / sent over the run
RANKS_TOL = 1e-6       # m, largest |difference| of the settled table over land between rank counts, cuts, owners
RESTART_TOL = 1e-8     # m (or the band's unit), largest difference in any band, split against unbroken
SETTLED_TOL = 4e-3     # m of table: the equilibrium stop's 1 mm of water at porosity 0.25 (two starts; error_tol)

land = rasterio.open(MASK).read(1) == 1
P = "BASINCHECK corsica"
T = "BASINTIME corsica"


def arm_dir(a):
    d = os.path.join(RUNS, a)
    return d if os.path.exists(os.path.join(d, "run.out")) else None


def lines(a):
    return open(os.path.join(arm_dir(a), "run.out"), errors="replace").read().splitlines()


def kv(line):
    return {k: v for k, v in re.findall(r"(\w+)=(\S+)", line)}


def snaps(a):
    return sorted(glob.glob(os.path.join(arm_dir(a), "run_0*.tif")))


def band1(f):
    with rasterio.open(f) as r:
        return r.read(1).astype(np.float64)


def runlog(a):
    rows, head = [], None
    for ln in open(os.path.join(arm_dir(a), "run.txt"), errors="replace"):
        w = ln.split()
        if w and w[0] == "Cycles_done":
            head = w
        elif head and w and re.fullmatch(r"\d+", w[0]) and len(w) >= len(head) - 2:
            rows.append(dict(zip(head, w)))
    return rows


def counts(a):
    L = lines(a)
    out = {"steps": sum(1 for x in L if x.startswith("STEPTIME")),
           "passes": sum(int(kv(x)["passes"]) for x in L if x.startswith("STEPTIME"))}
    rej = [re.search(r"adaptive dt: (\d+) steps \((\d+) rejected\)", x) for x in L]
    out["rejected"] = sum(int(m.group(2)) for m in rej if m)
    ev = [re.search(r"^residual evaluations: (\d+) made", x) for x in L]
    out["evaluations"] = next((int(m.group(1)) for m in ev if m), -1)
    out["settled"] = any("equilibrium reached" in x for x in L)
    s = snaps(a)
    out["last"] = os.path.basename(s[-1]) if s else "none"
    return out


def compare(a, b, every_band=False):
    """Largest and median |A - B| of the settled table over land, and where; or the largest of any band."""
    fa, fb = snaps(a)[-1], snaps(b)[-1]
    if every_band:
        worst, name = 0.0, "none"
        with rasterio.open(fa) as ra, rasterio.open(fb) as rb:
            da, db = list(ra.descriptions), list(rb.descriptions)
            if da != db:
                return float("inf"), f"bands differ: {da} against {db}", fa, fb
            for i, n in enumerate(da, start=1):
                x, y = ra.read(i).astype(float), rb.read(i).astype(float)
                if (np.isnan(x) != np.isnan(y)).any():
                    return float("inf"), f"{n}: NaN in different cells", fa, fb
                d = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
                if d > worst:
                    worst, name = d, n or f"band {i}"
        return worst, f"{len(da)} bands, largest in {name}", fa, fb
    x, y = band1(fa), band1(fb)
    ok = land & np.isfinite(x) & np.isfinite(y)
    d = np.where(ok, np.abs(x - y), 0.0)
    r, c = np.unravel_index(int(np.argmax(d)), d.shape)
    # THE CELLS STILL MOVING. An equilibrium run under metric: frac ends while up to 0.1 % of the cells still move
    # (results.txt, section 7). Said beside the verdict, never in place of it: the largest |A - B| over the cells
    # whose table moved by no more than 1e-4 m (a PROPOSAL) over the last report in both runs.
    still = ""
    if len(snaps(a)) > 1 and len(snaps(b)) > 1:
        xa0, yb0 = band1(snaps(a)[-2]), band1(snaps(b)[-2])
        moving = ok & ((np.abs(x - xa0) > 1e-4) | (np.abs(y - yb0) > 1e-4))
        rest = ok & ~moving
        still = (f"; the cells that moved more than 1e-4 m over the last report in either run: {int(moving.sum())}; over the other "
                 f"{int(rest.sum())} the largest |A - B| is {d[rest].max() if rest.any() else 0.0:.3e} m")
    return float(d.max()), (f"median {np.median(d[ok]):.3e} m, at row {r} col {c} ({x[r, c]:.6f} against {y[r, c]:.6f}); "
                            f"cells above 1e-4 m {int((d[ok] > 1e-4).sum())} of {int(ok.sum())}{still}"), fa, fb


def verdict(ok):
    return "PASS" if ok else "FAIL"


def present(*arms):
    missing = [a for a in arms if not arm_dir(a) or not snaps(a) or a in FAILED]
    return missing


# ------------------------------------------------------------------ the inputs
m = rasterio.open(MASK)
print(f"{P} inputs: {MASK}: {m.height} rows by {m.width} columns = {m.height * m.width} cells, land {int(land.sum())}, "
      f"other (ocean) {int((~land).sum())}; {abs(m.transform.a) * 3600:.1f} by {abs(m.transform.e) * 3600:.1f} arc-seconds")

ARMS = sorted(os.path.basename(d) for d in glob.glob(os.path.join(RUNS, "*")) if os.path.isdir(d))
FAILED = set()
for a in ARMS:
    if not arm_dir(a):
        continue
    br = open(os.path.join(RUNS, a, "basinrun.txt")).read().replace("\n", " ").strip() if os.path.exists(os.path.join(RUNS, a, "basinrun.txt")) else "(no basinrun.txt)"
    c = counts(a)
    ended = c["evaluations"] >= 0   # the end-of-run lines are printed only by a run that reached its end
    errs = [x for x in lines(a) + open(os.path.join(arm_dir(a), "run.err"), errors="replace").read().splitlines()
            if x.startswith("ERROR") or "step REJECTED at the floor" in x]
    print(f"{P} run {a} {'RAN' if ended else 'FAILED'}: {br} | steps {c['steps']}, passes {c['passes']}, rejected {c['rejected']}, "
          f"evaluations {c['evaluations']}; equilibrium reached {c['settled']}; last snapshot {c['last']}")
    for x in errs[:3]:
        print(f"{P} run {a} FAULT: {x[:300]}")
    if not ended:
        FAILED.add(a)
    seen = set()
    for x in lines(a):
        if x.startswith("lakes in the solve: ") and ("leaf depressions" in x or "units of lakes" in x or "lake walks" in x or "extended FSM calls" in x):
            if x not in seen:
                print(f"{P} lakes {a}: {x[20:]}")
            seen.add(x)

# ------------------------------------------------------------------ the budget and the end-of-run lines, every arm
for a in ARMS:
    if not arm_dir(a) or a in FAILED:
        continue
    rows = runlog(a)
    rr = [float(r["budget_residual"]) / float(r["total_recharge_added"]) for r in rows if float(r.get("total_recharge_added", 0)) != 0]
    steps = [kv(x) for x in lines(a) if x.startswith("BUDGETTRACE")]
    sr = [abs(float(s["d_resid"]) / float(s["d_rech"])) for s in steps if float(s["d_rech"]) != 0]
    worst_r = max((abs(v) for v in rr), default=float("nan"))
    worst_s = max(sr, default=float("nan"))
    seq = " ".join(f"{v:.1e}" for v in rr[:12]) + (" ..." if len(rr) > 12 else "")
    print(f"{P} budget report {a} {verdict(bool(rr) and worst_r <= BUDGET_TOL)}: residual / recharge at {len(rr)} reports, "
          f"worst {worst_r:.2e} (by report: {seq}) (tol {BUDGET_TOL:g})")
    k = int(np.argmax(sr)) if sr else -1
    at = f" (step {k + 1} of {len(sr)}, d_rech {float(steps[k]['d_rech']):.3e} m3, d_resid {float(steps[k]['d_resid']):.3e} m3)" if sr else ""
    print(f"{P} budget step {a} {verdict(bool(sr) and worst_s <= BUDGET_TOL)}: per-step ledger |d_resid / d_rech| worst {worst_s:.2e}"
          f"{at}, median {np.median(sr) if sr else float('nan'):.2e} (tol {BUDGET_TOL:g})")
    L = lines(a)
    link = next((x for x in L if "water handed across rank links over" in x), None)
    faults = [x for x in L if "differed from the water sent" in x or "DROPPED" in x or "<-- A DEFECT" in x]
    if link:
        s, r = (float(v) for v in re.findall(r"([0-9.e+-]+) m3 (?:sent|received)", link))
        rel = abs(s - r) / s if s else 0.0
        print(f"{P} links {a} {verdict(rel <= LINK_TOL and not faults)}: sent {s:.12e} m3, received {r:.12e} m3, "
              f"|difference| / sent {rel:.1e}; fault lines {len(faults)} (tol {LINK_TOL:g}, and none)")
    for x in faults:
        print(f"{P} links {a} FAULT: {x[:300]}")
    calls = next((re.search(r"ran out of their event guard: (\d+)", x) for x in L if "ran out of their event guard" in x), None)
    below = next((x for x in L if x.startswith("cells below every neighbor")), None)
    clamp = next((x for x in L if "CLAMPED at solver.time_step.dt_min" in x), None)
    cap = next((x for x in L if x.startswith("coupling passes:") and "reached the cap" in x), None)
    c = counts(a)
    ok = calls is not None and int(calls.group(1)) == 0 and not below and not clamp and not cap
    print(f"{P} faults {a} {verdict(ok)}: calls out of their guard {calls.group(1) if calls else 'NO LINE'}; "
          f"cells below every neighbor: {below[30:200] if below else 'none said'}; steps clamped at the floor: {clamp[:80] if clamp else 'none said'}; "
          f"steps accepted at the pass cap: {cap[17:120] if cap else 'none said'}; steps rejected {c['rejected']} (information)")
    holes = [x for x in L if x.startswith("WARNING step") and "under the head of every neighbor" in x]
    if holes:   # the run prints the first five and then every hundredth: the first and the last printed, with the step's length
        for x in (holes[0], holes[-1]):
            m = re.search(r"WARNING step (\d+): (\d+) land cell.*by up to ([0-9.]+) m.*the step \(([0-9.e+-]+) yr\)", x)
            if m:
                print(f"{P} faults {a} below every neighbor at step {m.group(1)}: {m.group(2)} cells, by up to {m.group(3)} m, the step {m.group(4)} yr long")

# ------------------------------------------------------------------ agreement
def pair(name, a, b, tol, every_band=False):
    miss = present(a, b)
    if miss:
        print(f"{P} {name} MISSING: {', '.join(miss)} not run, or not run to its end")
        return
    d, where, fa, fb = compare(a, b, every_band)
    ca, cb = counts(a), counts(b)
    print(f"{P} {name} {verdict(d <= tol)}: {a} against {b}: largest |A - B| {d:.3e} m, {where}; "
          f"{os.path.basename(fa)} and {os.path.basename(fb)}; steps {ca['steps']} and {cb['steps']}, passes {ca['passes']} and "
          f"{cb['passes']}, evaluations {ca['evaluations']} and {cb['evaluations']} (tol {tol:g} m)")


pair("ranks 1-4", f"eq_n1{S}", f"eq_n4{S}", RANKS_TOL)
pair("ranks 1-16", f"eq_n1{S}", f"eq_n16{S}", RANKS_TOL)
pair("ranks 4-16", f"eq_n4{S}", f"eq_n16{S}", RANKS_TOL)
pair("ranks 1-4, from 20 m below", "eq20_n1", "eq20_n4", RANKS_TOL)
pair("ranks 4-16, from 20 m below", "eq20_n4", "eq20_n16", RANKS_TOL)
pair("cut equal-work", f"eq_n16{S}_equal", f"eq_n16{S}", RANKS_TOL)
pair("cut land-work", f"eq_n16{S}_land", f"eq_n16{S}", RANKS_TOL)
pair("owners catchment-cells", f"eq_n16{S}_catchment", f"eq_n16{S}", RANKS_TOL)
pair("two starts", "eq20_n4", f"eq_n4{S}", SETTLED_TOL)
pair("two starts, every cell settled (metric max)", "eq20_n4_stopmax", f"eq_n4{S}_stopmax", SETTLED_TOL)
pair("first step 1 hour against 1 day","eq_n4_dt3600", f"eq_n4{S}", SETTLED_TOL)
pair("step size (error_tol 1e-4 against 1e-3)", f"eq_n4{S}_tol1e-4", f"eq_n4{S}", SETTLED_TOL)
pair("step size (error_tol 0.01 from 1 yr against 1e-3)", "eq_n4_tol0.01", f"eq_n4{S}", SETTLED_TOL)
pair("step size (error_tol 1.0 from 20 days, Minneopa's standing setting, against 1e-3)", "eq_n4_tol1_dt1728000", f"eq_n4{S}", SETTLED_TOL)

# the restart: every band of the final snapshot, and the books of the second half beside the unbroken run's
miss = present("tr_n4", "trh2_n4")
if miss:
    print(f"{P} restart MISSING: {', '.join(miss)} not run, or not run to its end")
else:
    d, where, fa, fb = compare("trh2_n4", "tr_n4", every_band=True)
    print(f"{P} restart {verdict(d <= RESTART_TOL)}: 10 + 10 yr against 20 yr unbroken: largest difference {d:.3e}, {where}; "
          f"{os.path.basename(fa)} and {os.path.basename(fb)} (tol {RESTART_TOL:g})")
    whole, h1, h2 = runlog("tr_n4"), runlog("trh1_n4") if arm_dir("trh1_n4") else [], runlog("trh2_n4")
    for k, r in enumerate(h2[:3]):
        w = whole[len(h1) + k] if len(whole) > len(h1) + k else None
        wr = float(w["budget_residual"]) - float(whole[len(h1) - 1]["budget_residual"]) if w and h1 else float("nan")
        print(f"{P} restart books report {k + 1} of the second half: budget_residual {float(r['budget_residual']):.6e} m3 "
              f"(of recharge {float(r['budget_residual']) / float(r['total_recharge_added']):.2e}); the unbroken run's change over the "
              f"same report {wr:.6e} m3; stored_volume {float(r['stored_volume']):.9e} against {float(w['stored_volume']) if w else float('nan'):.9e}; "
              f"water_in_transit {r.get('water_in_transit', 'no column')} (INFO: the known fault is that a continued run starts short by the water in transit)")

# ------------------------------------------------------------------ timing (item 4)
def ranktime(a):
    R = [{k: float(v) for k, v in kv(x).items()} for x in lines(a) if x.startswith("RANKTIME")]
    for r in R:   # the extended FSM's part is `efsm` since 2026-12-26, `walk` before
        if "walk" in r:
            r.setdefault("efsm", r.pop("walk"))
    return R


def table_line(a):
    R = ranktime(a)
    if not R:
        return
    def ms(k):
        v = np.array([r.get(k, 0.0) for r in R])
        return v.mean(), v.max(), int(np.argmax(v))
    p, w, e, li, lo, dw, res = (ms(k) for k in ("cells", "efsm", "exchange", "lake_in", "lake_out", "damping_wait", "residual"))
    lc = ms("land_cells")
    print(f"{T} ranks {a}: {len(R)} ranks; pass over the cells: mean {p[0]:.3f} s, slowest {p[1]:.3f} (rank {p[2]}), slowest / mean {p[1] / p[0] if p[0] else 0:.3f}; "
          f"land cells most / mean {lc[1] / lc[0] if lc[0] else 0:.3f}; efsm mean {w[0]:.3f} busiest {w[1]:.3f} (rank {w[2]}); exchange mean {e[0]:.3f} largest {e[1]:.3f}; "
          f"lake_in mean {li[0]:.3f}, lake_out mean {lo[0]:.3f}; damping_wait mean {dw[0]:.3f}; residual mean {res[0]:.3f} longest {res[1]:.3f}")
    S = [{k: float(v) for k, v in kv(x).items() if k != "rank"} for x in lines(a) if x.startswith("SOLVETIME")]
    if S:
        s0 = S[0]
        print(f"{T} solvetime {a} rank 0: run {s0.get('run', 0):.3f} s, gw {s0.get('gw', 0):.3f}, snes {s0.get('snes', 0):.3f}, eval {s0.get('eval', 0):.3f}, "
              f"eval_wait {s0.get('eval_wait', 0):.3f} (mean rank {np.mean([s.get('eval_wait', 0) for s in S]):.3f}), conv {s0.get('conv', 0):.3f}, "
              f"solver {s0.get('solver', 0):.3f}, couple {s0.get('couple', 0):.3f}, snapshot {s0.get('snapshot', 0):.3f}, hierarchy {s0.get('hierarchy', 0):.3f}; "
              f"attempts {s0.get('attempts', 0):.0f}, rejected {s0.get('rejected', 0):.0f}, passes {s0.get('passes', 0):.0f}, solves {s0.get('solves', 0):.0f}, "
              f"iterations {s0.get('iterations', 0):.0f}, evals {s0.get('evals', 0):.0f}")
    W = [{k: float(v) for k, v in kv(x).items()} for x in lines(a) if x.startswith(("EFSMTIME", "WALKTIME"))]   # WALKTIME before 2026-12-26
    if W and len(W) == 1:
        w0 = W[0]
        parts = ("setup", "start", "standing", "shedding", "exchange", "unit_setup", "lumps", "rules_spills", "rules_lakes", "sends", "quiet", "next", "advance", "event", "end")
        print(f"{T} efsmtime {a} rank 0: " + ", ".join(f"{k} {w0.get(k, 0):.3f}" for k in parts) +
              f"; sum {sum(w0.get(k, 0) for k in parts):.3f} s; quiet_moments {w0.get('quiet_moments', 0):.0f}")


for a in ARMS:
    if arm_dir(a):
        table_line(a)

# the cost of a land cell and of another cell in a rank's pass (pass_by_cells.py's fit, no constant)
fit_rows = {}
for a in (f"eq_n16{S}", f"eq_n16{S}_equal", f"eq_n16{S}_land", f"eq_n4{S}"):
    if arm_dir(a):
        fit_rows[a] = [(r["land_cells"], r["grid_cells"] - r["land_cells"], r.get("stretch_cells", float("nan")) - r["land_cells"], r["cells"]) for r in ranktime(a)]
allrows = [x for a in (f"eq_n16{S}", f"eq_n16{S}_equal", f"eq_n16{S}_land") for x in fit_rows.get(a, [])]
for name, rows in list(fit_rows.items()) + [("16-rank arms", allrows)]:
    if len(rows) < 3:
        continue
    A = np.array(rows, dtype=float)
    (a1, b1), *_ = np.linalg.lstsq(A[:, [0, 1]], A[:, 3], rcond=None)
    mis = np.abs(A[:, [0, 1]] @ np.array([a1, b1]) - A[:, 3]).max()
    # RANKTIME had `stretch_cells` until 2026-12-25; since then the pass computes the land cells alone.
    within = ""
    if np.isfinite(A[:, 2]).all():
        (a2, b2), *_ = np.linalg.lstsq(A[:, [0, 2]], A[:, 3], rcond=None)
        within = f"; with the other cells inside the rows' stretches only: b / a {b2 / a2:.4f}"
    ev = counts(name)["evaluations"] if arm_dir(name) else counts(f"eq_n16{S}")["evaluations"]
    print(f"{T} pass fit {name} ({len(rows)} ranks, {ev} evaluations): a land cell {1e9 * a1 / ev:.1f} ns an evaluation, another cell "
          f"{1e9 * b1 / ev:.2f} ns; seconds = a * land + b * other cells: a {1e6 * a1:.2f} s per million land cells, "
          f"b {1e6 * b1:.2f} s per million other cells, b / a {b1 / a1:.4f} (1 / {a1 / b1 if b1 else float('inf'):.1f}), largest misfit {mis:.3f} s, largest pass {A[:, 3].max():.3f} s{within}")

# how the step grows
for a in (f"eq_n1{S}", f"eq_n4{S}", f"eq_n16{S}", "eq20_n4", "eq_n4_tol1_dt1728000", "tr_n4"):
    if not arm_dir(a) or a in FAILED:
        continue
    D = [kv(x) for x in lines(a) if x.startswith("DTTRACE")]
    acc = [d for d in D if d.get("accepted") == "1" and d.get("loose") == "0"]
    if not acc:
        acc = [d for d in D if d.get("accepted") == "1"]
    if not acc:
        continue
    ratio = np.array([float(d["est"]) / float(d["tol"]) for d in acc])
    fac = [float(d["factor"]) for d in acc]
    dts = [float(d["dt"]) / 31536000 for d in acc]
    C = [kv(x) for x in lines(a) if x.startswith("DTCOST")]
    its = [int(c["its_step"]) for c in C]
    ri = np.array([float(d["eint"]) / float(d["tol"]) for d in acc])
    rc = np.array([float(d["ecpl"]) / float(d["tol"]) for d in acc])
    f = np.array(fac)
    bins = (f"below 1: {int((f < 1).sum())}, 1: {int((f == 1).sum())}, between 1 and 1.5: {int(((f > 1) & (f < 1.5)).sum())}, "
            f"1.5: {int((f == 1.5).sum())}")
    print(f"{T} steps {a}: {len(acc)} accepted DTTRACE lines (the passes a step ends on); est / tol largest {ratio.max():.3e}, median {np.median(ratio):.3e}; "
          f"eint / tol (the part that may reject) largest {ri.max():.3e}, median {np.median(ri):.3e}; ecpl / tol (the extended FSM's part, which may only "
          f"withhold growth) largest {rc.max():.3e}, median {np.median(rc):.3e}, above 1 at {int((rc > 1).sum())}; the factor: {bins}; "
          f"dt first {dts[0]:.4f} yr, largest {max(dts):.2f} yr; DTCOST its_step (first 40) {its[:40]}")
    St = [kv(x) for x in lines(a) if x.startswith("STEPTIME")]
    print(f"{T} steps {a} dt (yr) and passes: " + " ".join(f"{float(s['dt']) / 31536000:.3g}/{s['passes']}" for s in St[:80]) + (" ..." if len(St) > 80 else ""))
