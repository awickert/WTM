#!/usr/bin/env python3
"""The crossing STATE is known exactly (the table is at the surface), so the inflow can be
evaluated there. Split the step at the crossing and give each part its own mean inflow:
  before: mean of the inflow at the start state and at the surface (both known)
  after : mean of the inflow at the surface and at the end state (implicit)
Compared with one constant inflow for the whole step (toy_coupled.py), on a drying pond."""
import sys, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from toy_coupled import *
def two_rates(S0, T, P, Eo, El, k, wref):
    q = lambda S: P - k * (w_of(S) - wref)
    q1 = 0.5 * (q(S0) + q(0.0))
    if q1 >= Eo or S0 + (q1 - Eo) * T > 0:                       # never reaches the surface: one trapezoid
        lo, hi = -50.0, 50.0
        g = lambda S1: S1 - S0 - T * (0.5 * (q(S0) + q(S1)) - Eo)
        for _ in range(200):
            m = 0.5 * (lo + hi); lo, hi = (lo, m) if g(m) > 0 else (m, hi)
        return 0.5 * (lo + hi), None
    tc = S0 / (Eo - q1); left = T - tc
    def g(S1):
        q2 = 0.5 * (q(0.0) + q(S1))
        return S1 - (q2 * left - crossing_evap(0.0, left, q2, Eo, El)[0])
    lo, hi = -50.0, 50.0
    for _ in range(200):
        m = 0.5 * (lo + hi); lo, hi = (lo, m) if g(m) > 0 else (m, hi)
    return 0.5 * (lo + hi), tc
print(f"{'case':58} {'step':>5} {'either-or (end)':>16} {'crossing, one inflow':>21} {'crossing, two inflows':>22} {'crossing time (yr)':>19}")
for name, c in cases[3:]:
    for T in (0.25, 1.0, 4.0):
        o = run(T=T, **c); Sr = o["reference"][0]
        S1, _, _ = coupled(T=T, **c); S2, tc = two_rates(T=T, **c)
        print(f"{name[:58]:58} {T:5.2f} {o['either-or (end), passes'][0]-Sr:16.2e} {S1-Sr:21.2e} {S2-Sr:22.2e} {('%.4f' % tc) if tc else 'none':>19}")
print("\nEvery entry is the error in the end storage, m, against the fine-step reference.")
