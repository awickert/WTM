#!/usr/bin/env python3
"""Budget at 0.5 yr for the slug / fill / no-evaporation fixtures, fixed dt."""
import re, glob, numpy as np, rasterio
def rows(st):
    L=open(f"outs/{st}.txt").read().splitlines(); h=next(l for l in L if l.startswith("Cycles_done")).split()
    return [dict(zip(h,map(float,l.split()))) for l in L if re.match(r"^\s*\d+\s",l)]
def tif(st):
    f=[g for g in glob.glob(f"outs/{st}_0*_0yr.tif") if "_000000000_" not in g]; assert len(f)==1,(st,f)
    return rasterio.open(f[0]).read(1).astype(float)
print("INPUTS: outs/<stem>.txt last row at 0.5 yr (m^3); outs/<stem>_*_0yr.tif = final water table. Fixed dt, n steps per year.")
print("FIXTURES: fill = tests/coupling_iteration inputs; slug = fill + 2 m of water on 60 rim cells at the start; slugnoet = slug with both evaporation inputs zero")
print("ARMS: imp = routing impulse, one pass (HEAD behavior). All others routing continuous:")
print("  head = no switch, one pass; fonly = FSM-only handoff, one pass; fp = fonly + ceiling at post-FSM stage alone, one pass;")
print("  all4 = fp + ceiling kept across passes + ocean spill kept booked, four passes")
print("  fd = fonly + FSM delta in depth measure where the cell is at or above the surface before and after, one pass; fdk = fd + ceiling kept across passes + ocean spill kept booked, four passes")
print("COLUMNS: unacc = initial + recharge - ocean_fsm - ocean_gw - evap - stored (m^3); % = unacc / recharge;")
print("  initial = 1.926100e+08 (stored volume at the start, outs/filldry_imp_n32) + 1.086003e+10 of standing water on the slug fixtures (FSMLEDGER pond_pre, first call)")
print("  max|dw| = max |final water table - imp at 1024 steps/yr| over land cells (m)")
print(f"{'arm':22s} {'ocean_fsm':>13s} {'evap':>13s} {'stored':>13s} {'unacc':>12s} {'%':>8s} {'max|dw|':>10s}")
for fx in ("fill","slug","slugnoet"):
  mask = rasterio.open(f"../scale/inputs_{fx}/coupling_iteration_t0_mask.tif").read(1)==1
  ns=(8,32,128,1024) if fx!="slugnoet" else (32,128)
  ref=tif(f"{fx}_imp_n{ns[-1]}")
  for a in ("imp","head","fonly","fp","all4","fd","fdk"):
    for n in ns:
        st=f"{fx}_{a}_n{n}"
        try: r=rows(st)[-1]
        except FileNotFoundError: continue
        init=1.852541e+08+7.356125e+06+(1.086003330e+10 if fx.startswith("slug") else 0.0)
        un=lambda r: init+r["total_recharge_added"]-r["total_loss_to_ocean"]-r["total_ocean_outflow"]-r["total_evap_removed"]-r["stored_volume"]
        u=un(r); u0=un(rows(f"{fx}_imp_n{n}")[-1]); d=np.abs(tif(st)-ref)[mask].max()
        print(f"{st:22s} {r['total_loss_to_ocean']:13.6e} {r['total_evap_removed']:13.6e} {r['stored_volume']:13.6e} {u:12.4e} {100*u/r['total_recharge_added']:8.4f} {d:10.3e}")
