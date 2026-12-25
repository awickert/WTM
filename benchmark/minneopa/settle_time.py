#!/usr/bin/env python3
"""TIME TO SETTLE (results section 89): for each run output, the wall seconds until its stored volume stays within 10, 1,
0.1, 0.01 and 1e-4 % of its whole change from start to end. The stored volume is the running sum of BUDGETTRACE
d_stor_state over the accepted steps; a step's time is the startup (SOLVETIME rank 0 run less stepping) plus STEPTIME
since_first_step at that step. Needs output.trace.timing and the budget trace.
    python3 settle_time.py RUN.out [RUN.out ...]
"""
import sys


def settle(path, shares=(0.1, 0.01, 1e-3, 1e-4, 1e-6)):
    st, bt, run, stepping = {}, {}, None, None
    for line in open(path, errors="replace"):
        if line.startswith("STEPTIME step="):
            kv = dict(q.split("=") for q in line.split()[1:])
            st[int(kv["step"])] = float(kv["since_first_step"])
        elif line.startswith("BUDGETTRACE step="):
            kv = dict(q.split("=") for q in line.split()[1:])
            bt[int(kv["step"])] = float(kv["d_stor_state"])
        elif line.startswith("SOLVETIME rank=0 "):
            kv = dict(q.split("=") for q in line.split()[1:] if "=" in q)
            run, stepping = float(kv["run"]), float(kv["stepping"])
    steps = sorted(set(st) & set(bt))
    V, cum = [], 0.0
    for s in steps:
        cum += bt[s]
        V.append(cum)
    total = V[-1]
    t = [run - stepping + st[s] for s in steps]
    out = []
    for share in shares:
        k = len(V) - 1
        while k > 0 and abs(total - V[k - 1]) <= share * abs(total):
            k -= 1
        out.append(t[k])
    return run, run - stepping, len(steps), out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        run, startup, n, out = settle(f)
        print(f"SETTLE {f.rsplit('/', 1)[-1][:-4]:<16} run {run:.1f} s, startup {startup:.2f} s, {n} steps | 10 % {out[0]:.1f}"
              f"  1 % {out[1]:.1f}  0.1 % {out[2]:.1f}  0.01 % {out[3]:.1f}  1e-4 % {out[4]:.1f}")
