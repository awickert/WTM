#!/usr/bin/env python3
"""minneopa_log.py <run log>: the last row's water budget, by column name (the columns are sums from the run's start)."""
import sys

names, last, rows = None, None, 0
for line in open(sys.argv[1], errors="ignore"):
    t = line.split()
    if line.startswith("Cycles_done"):
        names = t
    elif t and t[0][0].isdigit():
        last, rows = t, rows + 1
if names is None or last is None:
    sys.exit(f"no header or no row in {sys.argv[1]}")
v = {n: float(x) for n, x in zip(names, last)}
rech = v["total_recharge_added"]
print(f"RUNLOG rows {rows}; last row: total_recharge_added {rech:.9e} m3, budget_residual {v['budget_residual']:.6e} m3 "
      f"({v['budget_residual'] / rech:.3e} of total_recharge_added), exact_budget_residual {v['exact_budget_residual']:.6e} m3 "
      f"({v['exact_budget_residual'] / rech:.3e}), solves_done {v['solves_done']:.0f}, rejects_done {v['rejects_done']:.0f}, "
      f"abs_change_volume_max {v['abs_change_volume_max']:.3e} m")
