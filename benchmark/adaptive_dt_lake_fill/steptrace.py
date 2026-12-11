#!/usr/bin/env python3
"""Per step: dt, lake volume after the step's LAST pass (FSMTRACE), its gain and gain/dt, and the skim (BUDGETTRACE d_surf)."""
import re, sys
st = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 14
dts = []; lake = None; prev = 0.0; k = 0; cur_dt = None
print(f"{st}: step, dt (s), lake_volume (m^3, FSMTRACE, last pass), gain (m^3), gain/dt (m^3/s), d_surf = skim booked this step (m^3), d_stor_state (m^3)")
for l in open(f"out/{st}.log"):
    m = re.match(r"DTTRACE dt=(\S+)", l)
    if m: cur_dt = float(m[1])
    m = re.match(r"FSMTRACE wet_cells=\d+ lake_volume=(\S+)", l)
    if m: lake = float(m[1])
    m = re.match(r"BUDGETTRACE step=(\d+) .*d_stor_state=(\S+) .*d_surf=(\S+)", l)
    if m:
        k += 1
        dt = cur_dt if cur_dt else 985500.0
        if k <= n: print(f"{int(m[1]):4d} {dt:12.4e} {lake:14.6e} {lake-prev:12.4e} {(lake-prev)/dt:9.1f} {float(m[3]):12.4e} {float(m[2]):12.4e}")
        prev = lake
