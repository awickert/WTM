#!/usr/bin/env python3
"""Budget and lake depth of each probe arm at 1 yr, and the stored volume at each report."""
import glob, os, re, numpy as np, rasterio
H = os.path.dirname(os.path.abspath(__file__))
def rows(stem):
    L = open(f"{H}/out/{stem}.txt").read().splitlines()
    hdr = next(l for l in L if l.startswith("Cycles_done")).split()
    return [dict(zip(hdr, map(float, l.split()))) for l in L if re.match(r"^\s*\d+\s", l)]
def maxwtd(stem):
    f = sorted(glob.glob(f"{H}/out/{stem}_0*_1yr.tif")); assert len(f) == 1, (stem, f)
    return rasterio.open(f[0]).read(1).astype(float).max()
print("INPUTS: out/<stem>.txt = run log (cumulative columns, one row per report, 8 reports in 1 yr); out/<stem>_*_1yr.tif = final water table")
print("FIXTURE: tests/coupling_iteration inputs, filling regime, fixed dt, total 1 yr (config derived from ../scale/out/fill_fx4_bt.yaml)")
print("BINARY: tree/build/wtm.x = HEAD 467ccd9 source + trial.patch. Switches by environment:")
print("  base  = no switch (verified equal to the HEAD binary on con_k4_base_n32)")
print("  keep  = WTM_TRIAL_KEEP_STAGE: lake_stage is not rolled back between coupling passes")
print("  fonly = WTM_TRIAL_HANDOFF_FSM_ONLY: the handoff to the next step is the FSM leg alone, no skim debit")
print("  both  = keep + fonly")
print("  ocean = WTM_TRIAL_KEEP_OCEAN: each pass's FSM spill to the ocean stays booked across the per-pass rollback")
print("  all   = keep + fonly + ocean;  fo = fonly + ocean")
print("  fd    = fonly + WTM_TRIAL_F_DEPTH: FSM delta in depth of water where the cell is at or above the surface before and after")
print("  four  = keep + fonly + ocean + depth-measure delta")
print("COLUMNS: steps = solves_done; passes = coupling_passes_total; recharge, ocean_fsm, ocean_gw, evap, stored = last-row")
print("  total_recharge_added, total_loss_to_ocean, total_ocean_outflow, total_evap_removed, stored_volume (m^3);")
print("  unacc = initial + recharge - ocean_fsm - ocean_gw - evap - stored (m^3), initial = 1.926100e+08 = stored volume at the start (outs/filldry_imp_n32: stored_volume + total_ocean_outflow at report 0, no forcing); % = unacc / recharge; maxwtd = max of final raster (m)")
arms = ["imp_k1", "con_k1_base", "con_k1_fonly", "con_k2_base", "con_k2_keep", "con_k2_both", "con_k4_base", "con_k4_keep", "con_k4_fonly", "con_k4_both", "con_k2_all", "con_k4_all", "con_k4_fo", "con_k1_fd", "con_k2_four", "con_k4_four"]
for n in (8, 32, 128):
    print(f"\n{n} steps per year")
    print(f"{'arm':14s} {'steps':>5s} {'passes':>6s} {'recharge':>13s} {'ocean_fsm':>13s} {'evap':>13s} {'stored':>13s} {'unacc':>12s} {'%':>8s} {'maxwtd':>7s}")
    for a in arms:
        st = f"{a}_n{n}"; r = rows(st)[-1]
        u = 1.852541e+08 + 7.356125e+06 + r["total_recharge_added"] - r["total_loss_to_ocean"] - r["total_ocean_outflow"] - r["total_evap_removed"] - r["stored_volume"]
        print(f"{a:14s} {int(r['solves_done']):5d} {int(r['coupling_passes_total']):6d} {r['total_recharge_added']:13.6e} {r['total_loss_to_ocean']:13.6e} {r['total_evap_removed']:13.6e} {r['stored_volume']:13.6e} {u:12.4e} {100*u/r['total_recharge_added']:8.4f} {maxwtd(st):7.4f}")
print("\nstored_volume (m^3) at each of the 8 reports (1/8 yr apart), 32 steps per year")
for a in arms:
    print(f"{a:14s} " + " ".join(f"{r['stored_volume']:.4e}" for r in rows(f"{a}_n32")))
print("\ntotal_loss_to_ocean (m^3) at each of the 8 reports, 32 steps per year")
for a in arms:
    print(f"{a:14s} " + " ".join(f"{r['total_loss_to_ocean']:.4e}" for r in rows(f"{a}_n32")))
