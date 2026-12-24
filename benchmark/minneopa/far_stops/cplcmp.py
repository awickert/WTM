#!/usr/bin/env python3
"""cplcmp.py A.iter B.iter call [call ...] [--cell i j]: per coupling array (CPL lines) the largest |A - B|, where,
and how many cells differ by more than 1e-10; with --cell the values there."""
import sys
import numpy as np
Mx = 34
args = sys.argv[1:]
cell = None
if "--cell" in args:
    k = args.index("--cell"); cell = (int(args[k + 1]), int(args[k + 2])); args = args[:k]
A, B = args[0], args[1]
calls = {int(s) for s in args[2:]}
def load(p):
    V, order = {}, []
    for line in open(p):
        if line.startswith("CPL "):
            t = line.split(maxsplit=3)
            if int(t[1]) in calls:
                V[(int(t[1]), t[2])] = np.array(line.split()[3:], dtype=float)
                order.append((int(t[1]), t[2]))
    return V, order
VA, oa = load(A); VB, _ = load(B)
for c in sorted(calls):
    print(f"== coupling call {c}")
    for key in [k for k in oa if k[0] == c]:
        a = VA[key]; b = VB.get(key)
        if b is None or len(a) != len(b): print(f"  {key[1]}: missing or size differs"); continue
        d = np.abs(a - b); q = int(d.argmax()) if len(d) else 0
        line = f"  {key[1]:12s} max|A-B| {d.max() if len(d) else 0:.3e} at ({q % Mx},{q // Mx}); cells > 1e-10: {int((d > 1e-10).sum())}"
        if cell and len(a):
            k = cell[1] * Mx + cell[0]
            line += f" | ({cell[0]},{cell[1]}): A {a[k]:.12g} B {b[k]:.12g}"
        print(line)
