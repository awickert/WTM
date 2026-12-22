#!/usr/bin/env python3
"""As toy.py, plus the crossing rule INSIDE the cell's implicit solve: one equation,
    S1 = S0 + T*q(S1) - E_crossing(S0, T, q(S1)),   q(S1) = P - k*(w(S1) - wref),
solved for S1, in place of passes between a solve and a rule. Same first-order (backward Euler)
treatment of the lateral exchange in every scheme, so 'BE alone' shows what that treatment costs
where no crossing happens."""
from toy import *
def coupled(S0, T, P, Eo, El, k, wref):
    g = lambda S1: S1 - S0 - T * (P - k * (w_of(S1) - wref)) + crossing_evap(S0, T, P - k * (w_of(S1) - wref), Eo, El)[0]
    lo, hi = -50.0, 50.0
    assert g(lo) < 0 < g(hi)
    # is g monotone? sample it
    xs = [lo + (hi - lo) * i / 20000 for i in range(20001)]; gs = [g(x) for x in xs]
    mono = all(b >= a - 1e-12 for a, b in zip(gs, gs[1:]))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0: hi = mid
        else: lo = mid
    S1 = 0.5 * (lo + hi); q = P - k * (w_of(S1) - wref)
    return S1, crossing_evap(S0, T, q, Eo, El)[0], mono
for name, c in cases[3:]:
    print(f"\n{name}")
    print(f"  {'step':>5}  {'scheme':26} {'error in end storage (m)':>25} {'passes':>7}   one equation monotone?")
    for T in (0.25, 1.0, 4.0):
        o = run(T=T, **c); Sr = o["reference"][0]
        S1, E, mono = coupled(T=T, **c)
        print(f"  {T:5.2f}  {'either-or (end), passes':26} {o['either-or (end), passes'][0]-Sr:25.2e} {o['either-or (end), passes'][2]:7d}")
        print(f"  {T:5.2f}  {'crossing, passes':26} {o['crossing, passes'][0]-Sr:25.2e} {o['crossing, passes'][2]:7d}")
        print(f"  {T:5.2f}  {'crossing, in the solve':26} {S1-Sr:25.2e} {'none':>7}   {mono}")
