#!/usr/bin/env python3
"""Ramp and crossing as ONE function inside the solve. crossing_evap (toy.py) already follows the
whole path: open water above the surface, sitting at the surface, and land evaporation falling
off with depth below it (solved exactly as an exponential). Here it is used on cells that never
cross (ramp only), cells that pass through the ramp and then cross, and both with lateral
feedback, as one equation per cell (toy_coupled.coupled). Compared with the end-state rule in passes."""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from toy_coupled import *
cases = [
 ("ramp only: table 2 m down, falling (land 0.4, P 0.1)",            dict(S0=-0.5, P=0.1, Eo=2.0, El=0.4, k=0.0, wref=0.0)),
 ("ramp only, lateral feedback k = 0.5 /yr toward w = -1 m",         dict(S0=-0.5, P=0.1, Eo=2.0, El=0.4, k=0.5, wref=-1.0)),
 ("through the ramp, then ponds (P 2.6)",                            dict(S0=-0.75, P=2.6, Eo=2.0, El=0.4, k=0.0, wref=0.0)),
 ("through the ramp, then sits at the surface (P 1.0)",              dict(S0=-0.75, P=1.0, Eo=2.0, El=0.4, k=0.0, wref=0.0)),
 ("pond dries into the ramp, feedback k = 0.5 /yr toward w = -1 m",  dict(S0=0.4, P=0.1, Eo=2.0, El=0.4, k=0.5, wref=-1.0)),
]
print(f"{'case':62} {'step':>5} {'end-state rule: error (m)':>26} {'passes':>7} {'one path function in the solve: error (m)':>42} {'monotone':>9}")
for name, c in cases:
    for T in (1.0, 4.0):
        o = run(T=T, **c); Sr = o["reference"][0]
        S1, E, mono = coupled(T=T, **c)
        e = o["either-or (end), passes"]
        print(f"{name[:62]:62} {T:5.2f} {e[0]-Sr:26.2e} {e[2]:7d} {S1-Sr:42.2e} {str(mono):>9}")
