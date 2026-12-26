#!/usr/bin/env python3
"""dual_read.py <dual.txt>...: the older extended FSM against the present one on the same inputs, over every call of a run."""
import sys, re
for p in sys.argv[1:]:
    rows = []
    for l in open(p):
        if l.startswith("#"): print(p.split("/")[-2], l.strip()); continue
        m = re.match(r"(\d+) tau (\S+) events (\d+) (\d+) merges (\d+) (\d+) splits (\d+) (\d+) spills (\d+) (\d+) stays (\d+) (\d+) \| stored_end d (\S+) \(cells (\d+), largest value (\S+)\) evaporated d (\S+) \(cells (\d+), largest (\S+)\) shed d (\S+) \(largest (\S+)\) nan_in_one (\d+)", l)
        rows.append([float(x) for x in m.groups()])
    n = len(rows)
    same_counts = sum(1 for r in rows if r[2] == r[3] and r[4] == r[5] and r[6] == r[7] and r[8] == r[9] and r[10] == r[11])
    bit = sum(1 for r in rows if r[12] == 0 and r[15] == 0 and r[18] == 0)
    w_end = max(rows, key=lambda r: r[12]); w_ev = max(rows, key=lambda r: r[15]); w_sh = max(rows, key=lambda r: r[18])
    print(f"{p.split('/')[-2]}: walks {n}; the same to the last bit in every cell: {bit}; the same counts of events, merges, splits, spills and stays: {same_counts}; cells with NaN in one only: {int(sum(r[20] for r in rows))}")
    print(f"   stored_end [m]: largest difference at any cell of any walk {w_end[12]:.3e} (walk {int(w_end[0])}; largest value in it {w_end[14]:.3e}); walks above 1e-12: {sum(1 for r in rows if r[12] > 1e-12)}, above 1e-9: {sum(1 for r in rows if r[12] > 1e-9)}, above 1e-6: {sum(1 for r in rows if r[12] > 1e-6)}")
    print(f"   evaporated [m]: largest {w_ev[15]:.3e} (walk {int(w_ev[0])}; largest value {w_ev[17]:.3e}); walks above 1e-12: {sum(1 for r in rows if r[15] > 1e-12)}, above 1e-9: {sum(1 for r in rows if r[15] > 1e-9)}, above 1e-6: {sum(1 for r in rows if r[15] > 1e-6)}")
    print(f"   shed [m]: largest {w_sh[18]:.3e} (walk {int(w_sh[0])}; largest value {w_sh[19]:.3e}); walks above 1e-12: {sum(1 for r in rows if r[18] > 1e-12)}, above 1e-9: {sum(1 for r in rows if r[18] > 1e-9)}")
    srt = sorted(r[12] for r in rows)
    print(f"   stored_end difference by walk: median {srt[n // 2]:.3e}, 90th pct {srt[int(0.9 * n)]:.3e}, 99th pct {srt[min(n - 1, int(0.99 * n))]:.3e}")
