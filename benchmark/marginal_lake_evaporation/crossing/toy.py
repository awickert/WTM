#!/usr/bin/env python3
"""One cell that can hold standing water, with a hard switch in evaporation at the surface.
Compares, against a fine-step reference, three ways to charge evaporation over one long step:
  either-or (start)  : the rate of the state at the START of the step, for the whole step
  either-or (end)    : the rate of the state at the END of the step, iterated in passes
  crossing           : the crossing time found from constant rates; the step's evaporation is
                       the integral along that piecewise path, including the state in which the
                       cell sits AT the surface (inflow between the two rates); iterated in passes
State: S = stored water relative to "table at the surface", m. w = S above ground, S/phi below.
Rates (m/yr): Eo open water, El land (x ramp A(w) = max(0, 1 + w/dext) below ground), P precipitation,
k (1/yr) a lateral exchange -k*(w - wref) with a fixed neighbor: the feedback that makes the inflow
depend on the cell's own level, which is what a constant-rate crossing time cannot see."""
import math
PHI, DEXT = 0.25, 8.0
def w_of(S): return S if S >= 0 else S / PHI
def evap_rate(S, Eo, El): return Eo if S > 0 else El * max(0.0, 1.0 + w_of(S) / DEXT)

def reference(S0, T, P, Eo, El, k, wref, n=400000):
    """Fine explicit steps; at the surface with El < inflow < Eo the cell sits there and evaporates the inflow."""
    h = T / n; S = S0; E = 0.0
    for _ in range(n):
        q = P - k * (w_of(S) - wref)
        if abs(S) < 1e-12 and El <= q <= Eo: e = q
        else: e = evap_rate(S, Eo, El)
        Sn = S + h * (q - e)
        if (S > 0 > Sn) or (S < 0 < Sn): Sn = 0.0       # land exactly on the surface; next step decides
        E += (S + h * q - Sn); S = Sn
    return S, E

def implicit_end(S0, T, P, E, k, wref):
    """Backward Euler for the cell with the step's evaporation E given (the solve's side): S1 = S0 + T*(P - k*(w(S1)-wref)) - E."""
    lo, hi = -50.0, 50.0
    f = lambda S: S - S0 - T * (P - k * (w_of(S) - wref)) + E
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)

def crossing_evap(S0, T, q, Eo, El):
    """Evaporation over T for constant inflow q, exactly, along the piecewise path. Returns (E, crossing time or None, state at end)."""
    E, t, S = 0.0, 0.0, S0
    cross = None
    for _ in range(4):
        left = T - t
        if left <= 1e-15: break
        if S > 0:
            r = q - Eo
            if r >= 0 or S + r * left > 0: E += Eo * left; S += r * left; t = T; break
            tc = S / (-r); E += Eo * tc; t += tc; S = 0.0; cross = t
        elif S == 0.0:
            if El <= q <= Eo: E += q * left; t = T; break            # sits at the surface
            if q > Eo: S = 1e-300; continue
            S = -1e-300; continue
        else:
            # below ground: phi*dw/dt = q - El*(1 + w/dext), linear in w -> exponential toward w_inf
            lam = El / (PHI * DEXT); w = S / PHI
            winf = (q - El) * DEXT / El if El > 0 else float("inf")
            if q > El and El > 0:
                # rises toward winf > 0: reaches the surface when w = 0
                tc = -math.log((0 - winf) / (w - winf)) / lam
                if tc >= left:
                    w1 = winf + (w - winf) * math.exp(-lam * left); E += q * left - PHI * (w1 - w); S = PHI * w1; t = T; break
                E += q * tc - PHI * (0 - w); t += tc; S = 0.0; cross = t
            else:
                w1 = winf + (w - winf) * math.exp(-lam * left) if El > 0 else w + q * left / PHI
                w1 = max(w1, -DEXT - 1e9)
                E += q * left - PHI * (w1 - w); S = PHI * w1; t = T; break
    return E, cross, S

def run(S0, T, P, Eo, El, k, wref, passes=40):
    Sr, Er = reference(S0, T, P, Eo, El, k, wref)
    out = {"reference": (Sr, Er, 1, 0.0)}
    # either-or from the start state
    E = evap_rate(S0, Eo, El) * T
    out["either-or (start)"] = (implicit_end(S0, T, P, E, k, wref), E, 1, 0.0)
    # either-or from the end state, iterated
    E = evap_rate(S0, Eo, El) * T; last = None
    for p in range(1, passes + 1):
        S1 = implicit_end(S0, T, P, E, k, wref); En = evap_rate(S1, Eo, El) * T
        last = abs(En - E); E = En
        if last < 1e-10: break
    out["either-or (end), passes"] = (implicit_end(S0, T, P, E, k, wref), E, p, last)
    # crossing: the inflow the solve delivered, as a constant rate, then the exact piecewise evaporation
    E = evap_rate(S0, Eo, El) * T
    for p in range(1, passes + 1):
        S1 = implicit_end(S0, T, P, E, k, wref); q = (S1 - S0 + E) / T
        En, cross, _ = crossing_evap(S0, T, q, Eo, El)
        last = abs(En - E); E = En
        if last < 1e-10: break
    out["crossing, passes"] = (implicit_end(S0, T, P, E, k, wref), E, p, last)
    return out

cases = [
 ("pond dries within the step, then stays land (P < El)",       dict(S0=0.6, P=0.05, Eo=2.0, El=0.1, k=0.0, wref=0.0)),
 ("pond dries, then SITS AT THE SURFACE (El < P < Eo)",         dict(S0=0.6, P=0.5,  Eo=2.0, El=0.1, k=0.0, wref=0.0)),
 ("land cell fills and ponds (P > Eo)",                          dict(S0=-0.3, P=2.6, Eo=2.0, El=0.1, k=0.0, wref=0.0)),
 ("pond dries, lateral feedback k = 0.2 /yr toward w = 0",       dict(S0=0.6, P=0.05, Eo=2.0, El=0.1, k=0.2, wref=0.0)),
 ("pond dries, lateral feedback k = 1 /yr toward w = -2 m",      dict(S0=0.6, P=0.05, Eo=2.0, El=0.1, k=1.0, wref=-2.0)),
 ("pond fed laterally, k = 1 /yr toward w = +1 m (edge of a lake)", dict(S0=0.2, P=0.5, Eo=2.0, El=0.1, k=1.0, wref=1.0)),
]
for name, c in cases:
    print(f"\n{name}\n  S0 = {c['S0']} m, P = {c['P']}, open {c['Eo']}, land {c['El']} m/yr, k = {c['k']} /yr, wref = {c['wref']} m")
    print(f"  {'step':>5}  {'scheme':26} {'end storage S (m)':>18} {'error in S (m)':>15} {'evaporation (m)':>16} {'passes':>6} {'last change':>12}")
    for T in (0.25, 1.0, 4.0):
        o = run(T=T, **c); Sr = o["reference"][0]
        for s in ("reference", "either-or (start)", "either-or (end), passes", "crossing, passes"):
            S1, E, p, last = o[s]
            print(f"  {T:5.2f}  {s:26} {S1:18.6f} {S1 - Sr:15.2e} {E:16.6f} {p:6d} {last:12.2e}")
