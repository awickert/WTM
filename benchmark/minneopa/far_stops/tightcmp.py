#!/usr/bin/env python3
"""tightcmp.py A.iter B.iter solve: for the solve run tight (W line), on each arm the stop iterate (the W iteration)
against the last iterate, and the two arms' last iterates against each other; also each arm's last fnorm."""
import sys
import numpy as np
Mx = 34
A, B, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
def load(p):
    X, I, W = {}, {}, None
    for line in open(p):
        t = line.split(maxsplit=3)
        if t[0] == "W" and int(t[1]) == s: W = int(t[2])
        elif t[0] == "X" and int(t[1]) == s: X[int(t[2])] = np.array(line.split()[3:], dtype=float)
        elif t[0] == "I" and int(t[1]) == s: I[int(t[2])] = line.split()
    return X, I, W
def cell(k): return f"({k % Mx},{k // Mx})"
out = {}
for name, p in (("A", A), ("B", B)):
    X, I, W = load(p)
    last = max(X)
    d = np.abs(X[W] - X[last]); q = int(d.argmax())
    print(f"{name}: stop at it {W} (fnorm {float(I[W][7]):.6e}), ran to it {last} (fnorm {float(I[last][7]):.6e}, reason {I[last][13]}); "
          f"max|x_stop - x_tight| {d.max():.3e} at {cell(q)}")
    out[name] = (X[W], X[last])
d = np.abs(out["A"][1] - out["B"][1]); q = int(d.argmax())
print(f"tight A against tight B: max {d.max():.3e} at {cell(q)}")
d = np.abs(out["A"][0] - out["B"][0]); q = int(d.argmax())
print(f"stop A against stop B: max {d.max():.3e} at {cell(q)}")
