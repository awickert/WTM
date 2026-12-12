#!/usr/bin/env python3
"""Final water table at 0.5 yr (lake still filling) of each arm against the fine impulse reference."""
import glob, os, re, numpy as np, rasterio
H = os.path.dirname(os.path.abspath(__file__))
def tif(stem):
    f = glob.glob(f"{H}/outa/{stem}_000000004_0yr.tif"); assert len(f) == 1, (stem, f)
    return rasterio.open(f[0]).read(1).astype(float)
def log(stem):
    L = open(f"{H}/outa/{stem}.txt").read().splitlines()
    hdr = next(l for l in L if l.startswith("Cycles_done")).split()
    r = dict(zip(hdr, map(float, [l for l in L if re.match(r"^\s*\d+\s", l)][-1].split())))
    return r
print("INPUTS: outa/<stem>_000000004_0yr.tif = water table depth (m, + above surface) at 0.5 yr; outa/<stem>.txt = run log, last row")
print("REFERENCE: <fixture>_impref = routing impulse, fixed dt 1/1024 yr, one pass (the routing whose water budget closes)")
print("ARMS (routing continuous): ref = fixed 1/1024 yr one pass; ref4 = same, four passes; f1 = fixed 1/32 yr one pass; a1 / a4 = adaptive, one / four passes")
print("BUILD: _head = trial binary with no switch (= HEAD 467ccd9); _all = FSM-only handoff + lake ceiling kept across passes + ocean spill kept booked + FSM delta in depth measure")
print("COLUMNS: median, max = |water table - reference| over land cells (m); maxwtd = deepest water in the arm (m); steps = solves_done;")
print("  rej = rejects_done; stored = stored_volume (m^3); unacc = recharge + initial - ocean_fsm - ocean_gw - evap - stored (m^3), % of recharge;")
print("  initial = stored volume at the start: 1.926100e+08 (fill; outs/filldry_imp_n32, stored + ocean outflow at report 0), + 1.086003e+10 of standing water (slug; FSMLEDGER pond_pre, first call)")
INIT = {"fill": 1.852541e+08 + 7.356125e+06, "slug": 1.852541e+08 + 7.356125e+06 + 1.086003330e+10}
for fx in ("fill", "slug"):
    mask = rasterio.open(f"{H}/../scale/inputs_{fx}/coupling_iteration_t0_mask.tif").read(1) == 1
    ref = tif(f"{fx}_impref"); r0 = log(f"{fx}_impref")
    print(f"\nfixture {fx}: land cells kept by mask = {int(mask.sum())} of {mask.size}; reference maxwtd = {ref[mask].max():.4f} m, stored = {r0['stored_volume']:.6e}")
    print(f"{'arm':10s} {'median':>10s} {'max':>10s} {'maxwtd':>7s} {'steps':>5s} {'rej':>4s} {'stored':>13s} {'unacc':>11s} {'%':>7s}")
    for arm in ("ref_head", "ref4_head", "f1_head", "a1_head", "a4_head", "ref_all", "ref4_all", "f1_all", "a1_all", "a4_all"):
        st = f"{fx}_{arm}"; w = tif(st); d = np.abs(w - ref)[mask]; r = log(st)
        u = INIT[fx] + r["total_recharge_added"] - r["total_loss_to_ocean"] - r["total_ocean_outflow"] - r["total_evap_removed"] - r["stored_volume"]
        print(f"{arm:10s} {np.median(d):10.3e} {d.max():10.3e} {w[mask].max():7.4f} {int(r['solves_done']):5d} {int(r['rejects_done']):4d} {r['stored_volume']:13.6e} {u:11.3e} {100*u/r['total_recharge_added']:7.3f}")
