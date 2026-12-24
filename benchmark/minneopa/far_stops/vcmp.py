#!/usr/bin/env python3
"""vcmp.py A.iter B.iter solve [solve ...] [--cell i j]: per input vector (V lines, at it = 0) the largest |A - B|
and where; with --cell, the values at that cell on both arms."""
import sys
import numpy as np
Mx = 34
args = sys.argv[1:]
cell = None
if "--cell" in args:
    k = args.index("--cell"); cell = (int(args[k + 1]), int(args[k + 2])); args = args[:k]
A, B = args[0], args[1]
solves = {int(s) for s in args[2:]}
def load(p):
    V = {}
    for line in open(p):
        if line.startswith("V "):
            t = line.split(maxsplit=3)
            if int(t[1]) in solves:
                V[(int(t[1]), t[2])] = np.array(line.split()[3:], dtype=float)
    return V
VA, VB = load(A), load(B)
for s in sorted(solves):
    print(f"== solve {s}")
    for (ss, name) in sorted(k for k in VA if k[0] == s):
        a = VA[(ss, name)]; b = VB.get((ss, name))
        if b is None: print(f"  {name}: only in A"); continue
        d = np.abs(a - b); q = int(d.argmax()); n = int((d > 1e-10).sum())
        line = f"  {name:22s} max|A-B| {d.max():.3e} at ({q % Mx},{q // Mx}); cells > 1e-10: {n}"
        if cell:
            c = cell[1] * Mx + cell[0]
            line += f" | at ({cell[0]},{cell[1]}): A {a[c]:.12g} B {b[c]:.12g}"
        print(line)
