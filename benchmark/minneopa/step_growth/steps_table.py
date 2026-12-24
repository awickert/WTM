#!/usr/bin/env python3
"""Per-step table of an adaptive run, with what set each next step, and the run's path to its end state.
Usage: steps_table.py <run .out> [--quiet]
Reads the trace lines the model writes under output.trace: [dt, budget, timing]:
  DTTRACE   one per solve attempt (every coupling pass); the last one of an accepted step has loose=0
  DTCOST    the growth-by-cost rule's verdict after a full (not cut) step: next=, trial_left=, hold=
  DTCARRY   the step was cut to the end of a report and the size asked for before the cut was carried
  STEPTIME  one per accepted step: dt, passes, wall, since_first_step
  BUDGETTRACE  one per accepted step: d_stor_state, summed for the stored volume
  DTGROW    (branch step-growth) what set the next step: ctl= (the controller), rule= (the cost rule, carry)
Columns:
  dt          the step taken [d]
  passes      coupling passes of the accepted attempt (STEPTIME)
  its         solver iterations of the accepted attempt, every pass and both stages (DTCOST its_step; '-' on a
              step cut to a report end, where the cost rule does not count)
  wall        STEPTIME wall [s]
  eint, ecpl  the error estimate's two parts at the deciding (loose=0) solve; tol the step tolerance
  pi          the PI factor as the code computes it, UNCLAMPED: 0.9 (tol/eint)^0.3 (prev/eint)^0.2, prev = the
              previous step's eint (the first step: eint)
  est_only    the step the estimate ALONE would allow next [d]: dt * 0.9 * (tol/eint)^(1/2) (the elementary
              controller for an estimate of observed order 2, tests/estimator_order; safety 0.9 is the code's)
  next        the step the run took next [d]
  limit       what set `next`: report (cut to a report end / carried), cost-wait (the cost rule held the length: not
              yet two steps at it, or on trial), cost-fail (a trial failed), cap (the PI factor was clamped to
              grow), coupling (ecpl > tol withheld growth), full-or-nothing (factor in (1, grow) held to 1),
              error (the PI factor itself), end (last step)
"""
import re, sys

DAY = 86400.0
path = sys.argv[1]
quiet = "--quiet" in sys.argv
get = lambda line, key: float(re.search(r"\b" + key + r"=(\S+)", line).group(1))
lines = open(path, errors="replace").read().splitlines()

steps = []        # per accepted step
cur_tr = []       # DTTRACE lines since the last STEPTIME
rejects = 0
pending = {}
for l in lines:
    if l.startswith("DTTRACE"):
        cur_tr.append(l)
        if get(l, "accepted") == 0 and get(l, "loose") == 0:
            rejects += 1
    elif l.startswith("STEPTIME"):
        dec = [t for t in cur_tr if get(t, "loose") == 0 and get(t, "accepted") == 1]
        d = dec[-1] if dec else (cur_tr[-1] if cur_tr else None)
        steps.append(dict(dt=get(l, "dt"), passes=int(get(l, "passes")), wall=get(l, "wall"),
                          since=get(l, "since_first_step"), tr=d, rej_before=sum(
                              1 for t in cur_tr if get(t, "accepted") == 0 and get(t, "loose") == 0)))
        cur_tr = []
    elif l.startswith("DTCOST") and steps:
        steps[-1]["cost"] = l
    elif l.startswith("DTCARRY") and steps:
        steps[-1]["carry"] = l
    elif l.startswith("DTGROW") and steps:
        steps[-1]["grow"] = l
    elif l.startswith("BUDGETTRACE") and steps:
        steps[-1]["dstor"] = get(l, "d_stor_state")

grow_cap = 1.5
m = re.search(r"grow x([0-9.]+)", "\n".join(lines[:400]))
prev_eint = None
rows = []
for i, s in enumerate(steps):
    tr = s["tr"]
    eint = get(tr, "eint") if tr else float("nan")
    ecpl = get(tr, "ecpl") if tr else float("nan")
    tol = get(tr, "tol") if tr else float("nan")
    fac = get(tr, "factor") if tr else float("nan")
    prev = prev_eint if prev_eint and prev_eint > 0 else eint
    pi = 0.9 * (tol / eint) ** 0.3 * (prev / eint) ** 0.2 if eint > 0 else float("inf")
    est_only = s["dt"] * 0.9 * (tol / eint) ** 0.5 if eint > 0 else float("inf")
    prev_eint = eint
    nxt = steps[i + 1]["dt"] if i + 1 < len(steps) else None
    if "grow" in s:
        ctl = re.search(r"ctl=(\S+)", s["grow"]).group(1)
        rule = re.search(r"rule=(\S+)", s["grow"]).group(1)
        limit = rule if rule not in ("none", "off") else ctl
        if nxt is not None and nxt < get(s["grow"], "next") * (1 - 1e-9):
            limit = "report(" + limit + ")"   # the next step was cut to the end of its report
        elif nxt is None:
            limit = "end"
    elif nxt is None:
        limit = "end"
    elif "carry" in s or ("cost" not in s):
        limit = "report"
    else:
        c = s["cost"]
        cnext = get(c, "next")
        if get(c, "failed") == 1:
            limit = "cost-fail"
        elif nxt < cnext * (1 - 1e-9):
            limit = "report"          # the next step was cut to the end of its report
        elif ecpl > tol and fac <= 1.0:
            limit = "coupling"
        elif cnext <= s["dt"] * (1 + 1e-9) and fac >= 1.5 - 1e-9:
            limit = "cost-wait"       # the error proposed growth; the cost rule held the length
        elif cnext <= s["dt"] * (1 + 1e-9) and 1.0 < fac < 1.5:
            limit = "full-or-nothing"
        elif cnext > s["dt"] * (1 + 1e-9) and pi > fac * (1 + 1e-6):
            limit = "cap"
        else:
            limit = "error"
    rows.append((i + 1, s["dt"] / DAY, s["passes"],
                 (int(get(s["cost"], "its_step")) if "cost" in s else "-"), s["wall"], eint, ecpl, tol, pi,
                 est_only / DAY, (nxt / DAY if nxt else float("nan")), limit, s.get("dstor", 0.0), s["since"],
                 s["rej_before"]))

if not quiet:
    print("step  dt[d]      passes  its   wall[s]  eint       ecpl       tol   pi      est_only[d]  next[d]    "
          "rej  limit")
    for r in rows:
        print("%4d  %9.3f  %5d  %4s  %7.2f  %.3e  %.3e  %.3g  %6.2f  %11.1f  %9.3f  %3d  %s"
              % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[14], r[11]))

# summary
import collections
cnt = collections.Counter(r[11] for r in rows)
V, acc = [], 0.0
for r in rows:
    acc += r[12]
    V.append(acc)
total = V[-1] if V else 0.0
far = max(abs(v - total) for v in V) if V else 0.0
ev = [l for l in lines if l.startswith("residual evaluations")]
warn = [l for l in lines if l.startswith("WARNING step")]
print("SUMMARY %s: steps %d, rejected %d, passes %d, solver its %s, wall (steps) %.1f s, evaluations: %s; "
      "warned steps %d; limits %s"
      % (path.split("/")[-1], len(rows), rejects, sum(r[2] for r in rows),
         sum(r[3] for r in rows if r[3] != "-"), rows[-1][13] if rows else 0.0,
         (ev[0].strip() if ev else "?"), len(warn), dict(cnt)))
print("  stored volume changes by %.4e m3 in all; largest distance from the end on the way %.4e" % (total, far))
simt = 0.0
times = []
for r in rows:
    simt += r[1]
    times.append(simt / 365.0)
for p in (10.0, 1.0, 0.1, 0.01):
    # first step from which on every later step is within p % of the whole change
    idx = None
    for i in range(len(V)):
        if all(abs(v - total) <= p / 100.0 * abs(total) for v in V[i:]):
            idx = i
            break
    if idx is not None:
        print("  within %g %% of its final stored volume from step %d on: %.2f yr simulated, %.1f s wall"
              % (p, idx + 1, times[idx], rows[idx][13]))
