#!/usr/bin/env python3
"""Compare two WTM_ITERDUMP files (two rank counts of one run).
usage: itercmp.py A.iter B.iter [Mx] [--solve N ...]
Summary: one line per solve. With --solve N: one line per iteration of that solve."""
import sys
import numpy as np

def load(p):
    I, X, F, W = {}, {}, {}, {}
    for line in open(p):
        t = line.split()
        if not t:
            continue
        if t[0] == "I":
            s, it = int(t[1]), int(t[2])
            I[(s, it)] = dict(stage=int(t[3]), loose=int(t[4]), warm=int(t[5]), dt=float(t[6]), fnorm=float(t[7]),
                              fnorm0=float(t[8]), floor=float(t[9]), wrel=float(t[10]), wmax=float(t[11]),
                              gate=int(t[12]), reason=int(t[13]), fstart=float(t[14]) if len(t) > 14 else float("nan"))
        elif t[0] in ("X", "F"):
            s, it = int(t[1]), int(t[2])
            (X if t[0] == "X" else F)[(s, it)] = np.array(t[3:], dtype=float)
        elif t[0] == "W":
            W[int(t[1])] = (int(t[2]), int(t[3]))
    return I, X, F, W

args = [a for a in sys.argv[1:]]
solves = []
if "--solve" in args:
    k = args.index("--solve")
    solves = [int(a) for a in args[k + 1:]]
    args = args[:k]
A, B = args[0], args[1]
Mx = int(args[2]) if len(args) > 2 else 34
IA, XA, FA, WA = load(A)
IB, XB, FB, WB = load(B)
def cell(k): return f"({k % Mx},{k // Mx})"
def nits(I, s): return max(it for (ss, it) in I if ss == s)
def ids(I): return sorted({s for (s, _) in I})
if not solves:
    print("solve stage loose warm dt | itsA itsB reasonA reasonB | x0 diff (cell) | F0 diff | xend diff (cell) | fnormA fnormB | wrelA wrelB")
    for s in ids(IA):
        if s not in ids(IB):
            break
        na, nb = nits(IA, s), nits(IB, s)
        a0, b0 = IA[(s, 0)], IB[(s, 0)]
        dx0 = np.abs(XA[(s, 0)] - XB[(s, 0)]); dF0 = np.abs(FA[(s, 0)] - FB[(s, 0)])
        dxe = np.abs(XA[(s, na)] - XB[(s, nb)])
        ea, eb = IA[(s, na)], IB[(s, nb)]
        print(f"{s} {a0['stage']} {a0['loose']}|{b0['loose']} {a0['warm']} {a0['dt']:.6e} | {na} {nb} {ea['reason']} {eb['reason']} | "
              f"{dx0.max():.3e} {cell(int(dx0.argmax()))} | {dF0.max():.3e} | {dxe.max():.3e} {cell(int(dxe.argmax()))} | "
              f"{ea['fnorm']:.6e} {eb['fnorm']:.6e} | {ea['wrel']:.3e} {eb['wrel']:.3e}")
        if abs(a0['dt'] - b0['dt']) > 1e-6 * abs(b0['dt']) or a0['stage'] != b0['stage']:
            print("  (sequences part here)"); break
for s in solves:
    print(f"== solve {s}: W A {WA.get(s)} W B {WB.get(s)}")
    print("it | fnormA fnormB | wrelA wrelB | wmaxA wmaxB | gateA gateB | reasonA reasonB | max|xA-xB| (cell) | max|FA-FB| (cell) | fnorm0A fstartA floorA")
    n = max(nits(IA, s), nits(IB, s))
    for it in range(n + 1):
        a, b = IA.get((s, it)), IB.get((s, it))
        if a is None or b is None:
            r = a or b
            print(f"{it} only {'A' if a else 'B'}: fnorm {r['fnorm']:.6e} wrel {r['wrel']:.3e} reason {r['reason']}")
            continue
        dx = np.abs(XA[(s, it)] - XB[(s, it)]); dF = np.abs(FA[(s, it)] - FB[(s, it)])
        print(f"{it} | {a['fnorm']:.6e} {b['fnorm']:.6e} | {a['wrel']:.3e} {b['wrel']:.3e} | {a['wmax']:.3e} {b['wmax']:.3e} | "
              f"{a['gate']} {b['gate']} | {a['reason']} {b['reason']} | {dx.max():.3e} {cell(int(dx.argmax()))} | "
              f"{dF.max():.3e} {cell(int(dF.argmax()))} | {a['fnorm0']:.4e} {a['fstart']:.4e} {a['floor']:.4e}")
