#!/usr/bin/env python3
"""The sequentially coupled model's one cell at its last FillSpillMerge call, from WTM_TRACE_PLACE_CELL (PLACECELL lines
of a run's standard output), and what the two laws of stored water make of it (branch sopond-sill-trace, 2026-12-29).

    place.py <run's .err> [--s WIDTH] [--phi POROSITY]

The laws (per unit area; w the table against the ground):
    V_q(w) = ( w (1 + phi) + sqrt(w^2 + s^2) (1 - phi) ) / 2     the solve's count (storedVolume)
    V_f(w) = w if w > 0 else phi w                               FillSpillMerge's count (src/WTM.cpp, fsm_volume)
Printed, from the LAST PLACECELL line, every number the trace's own unless marked "here":
    (i)   post: the table FillSpillMerge left at the cell
    (ii)  placed against V_f(post) - V_f(base), worked here: what src/WTM.cpp says the placement is
    (iii) V_solve against V_base + placed - owed: true by construction (base IS the solve's table less the placement
          the grid carries), printed as a check of the trace, not of the mechanism
    (iv)  THE REST THE TWO LAWS MAKE: with (i) post = 0 and (ii), V_q(solve) = V_q(base) - V_f(base) - owed: the cell
          stands where the solve's count equals the GAP between the two laws at the base. Worked here from base alone,
          and inverted to a table, against the trace's solve.
    (v)   ARITHMETIC, NOT A RUN: the same step with the placement counted in the solve's law, V_q(post) - V_q(base),
          ends at V_q(post), which is the ground when post = 0.
And over the last quarter of the calls: the spread of solve, base, record and record_leveled (is each settled?).
"""
import argparse
import math

ap = argparse.ArgumentParser()
ap.add_argument("err")
ap.add_argument("--s", type=float, default=0.01)
ap.add_argument("--phi", type=float, default=0.25)
a = ap.parse_args()
s, phi = a.s, a.phi
Vq = lambda w: 0.5 * (w * (1 + phi) + math.sqrt(w * w + s * s) * (1 - phi))
Vf = lambda w: w if w > 0 else phi * w


def inv(V):
    lo, hi = -100.0, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if Vq(mid) < V else (lo, mid)
    return lo


rows = []
for line in open(a.err, errors="replace"):
    if line.startswith("PLACECELL"):
        rows.append({k: float(v) for k, v in (x.split("=", 1) for x in line.split()[1:])})
if not rows:
    raise SystemExit(f"{a.err}: no PLACECELL line (was WTM_TRACE_PLACE_CELL set, on a build that has it?)")
r = rows[-1]
print(f"TRACE {a.err}: {len(rows)} FillSpillMerge calls; s = {s} m, phi = {phi}; the last call: solve {int(r['solve_no'])}, step {r['dt']:.0f} s "
      f"({31536000 / r['dt']:g} a year)")
print(f"  (i)   post = {r['post']:.17g} m; offer = {r['offer']:.17g} m; base = {r['base']:.17g} m; solve = {r['solve']:.17g} m")
fv = Vf(r["post"]) - Vf(r["base"])
print(f"  (ii)  placed = {r['placed']:.17g} m; V_f(post) - V_f(base), here = {fv:.17g} m; apart {r['placed'] - fv:.3e} m")
print(f"  (iii) V_solve = {r['V_solve']:.17g} m; V_base + placed - owed = {r['V_base'] + r['placed'] - r['owed']:.17g} m; apart "
      f"{r['V_solve'] - (r['V_base'] + r['placed'] - r['owed']):.3e} m (owed {r['owed']:.3e} m)")
gap = Vq(r["base"]) - Vf(r["base"])
print(f"  (iv)  the gap of the two laws at the base, V_q(base) - V_f(base), here = {gap:.17g} m; less owed = {gap - r['owed']:.17g} m; "
      f"V_solve = {r['V_solve']:.17g} m; apart {r['V_solve'] - (gap - r['owed']):.3e} m")
print(f"        as a table: V_q^-1(gap - owed), here = {inv(gap - r['owed']):.12e} m; the trace's solve = {r['solve']:.12e} m; "
      f"the table at which V_q is zero = {-s * (1 - phi) / (2 * math.sqrt(phi)):.12e} m")
print(f"  (v)   ARITHMETIC, NOT A RUN: placement counted in the solve's law, V_q(post) - V_q(base) = {Vq(r['post']) - Vq(r['base']):.17g} m "
      f"({Vq(r['post']) - Vq(r['base']) - r['placed']:.6e} m more than placed); the step would end at V_q(post) = {Vq(r['post']):.6e} m, the table {inv(Vq(r['post'])):.3e} m")
tail = rows[-max(1, len(rows) // 4):]
print(f"  over the last {len(tail)} calls, max - min: " + ", ".join(
    f"{k} {max(x[k] for x in tail) - min(x[k] for x in tail):.3e}" for k in ("solve", "base", "placed", "record", "record_leveled")) + " m")
print(f"        record - solve at the last call {r['record'] - r['solve']:.3e} m; record_leveled - record {r['record_leveled'] - r['record']:.3e} m")
