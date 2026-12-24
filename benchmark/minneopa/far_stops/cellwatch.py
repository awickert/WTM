#!/usr/bin/env python3
"""cellwatch.py A.iter B.iter i j solve [solve ...]: x and F at cell (i,j) per iteration on both arms,
and at it=0 the cells whose residual differs by more than 1e-8 between the arms."""
import sys
import numpy as np
Mx = 34
A, B, ci, cj = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
solves = {int(s) for s in sys.argv[5:]}
k = cj * Mx + ci
def load(p):
    X, F, I = {}, {}, {}
    for line in open(p):
        t = line.split(maxsplit=3)
        if t[0] in "XF" and int(t[1]) in solves:
            v = np.array(line.split()[3:], dtype=float)
            (X if t[0] == "X" else F)[(int(t[1]), int(t[2]))] = v
        elif t[0] == "I" and int(t[1]) in solves:
            I[(int(t[1]), int(t[2]))] = line.split()
    return X, F, I
XA, FA, IA = load(A); XB, FB, IB = load(B)
for s in sorted(solves):
    its = sorted(it for (ss, it) in XA if ss == s)
    print(f"== solve {s} cell ({ci},{cj})")
    for it in its:
        xa, fa = XA[(s, it)][k], FA[(s, it)][k]
        xb = XB.get((s, it)); fb = FB.get((s, it))
        print(f"  it {it}: xA {xa:.12f} FA {fa:+.6e} | xB {xb[k] if xb is not None else float('nan'):.12f} FB {fb[k] if fb is not None else float('nan'):+.6e}")
    d = np.abs(FA[(s, 0)] - FB[(s, 0)])
    idx = np.where(d > 1e-8)[0]
    print(f"  it 0: cells with |FA-FB| > 1e-8: {len(idx)}: " + ", ".join(f"({q % Mx},{q // Mx}) {d[q]:.3e}" for q in idx[:12]))
