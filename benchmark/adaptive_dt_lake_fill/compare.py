#!/usr/bin/env python3
"""Final water table of each arm against the fine fixed-dt reference, land cells only."""
import glob, os, re, numpy as np, rasterio
H = os.path.dirname(os.path.abspath(__file__))
def tif(stem):
    f = sorted(glob.glob(f"{H}/out/{stem}_0*_1yr.tif")); assert len(f) == 1, (stem, f)
    return rasterio.open(f[0]).read(1).astype(float)
def log(stem):
    L = open(f"{H}/out/{stem}.txt").read().splitlines()
    hdr = next(l for l in L if l.startswith("Cycles_done")).split()
    rows = [l for l in L if re.match(r"^\s*\d+\s", l)]; last = dict(zip(hdr, map(float, rows[-1].split())))
    steps = rej = 0
    for l in open(f"{H}/out/{stem}.log"):
        m = re.match(r"adaptive dt: (\d+) steps \((\d+) rejected\)", l)
        if m: steps += int(m[1]); rej += int(m[2])
    return last, steps, rej
print("INPUTS: out/<stem>_*_1yr.tif = final water table depth (m, + above surface) at 1 yr; out/<stem>.txt = run log, last row")
print("REFERENCE: <fixture>_ref_s = fixed dt 1/1024 yr (30796.875 s), one coupling pass. ref4 = same dt, four passes.")
print("ARMS: f1 = fixed 1/32 yr one pass; a1 = adaptive one pass; a4 = adaptive four passes. _s = scaled build, _u = unscaled build (HEAD 672fdc1)")
print("COLUMNS: median, max = |final water table - reference| over land cells (m); n>1mm = land cells differing by more than 1e-3 m;")
print("         steps/rej = adaptive steps taken / rejected, summed over the 8 reports; ocean = total_loss_to_ocean (m^3); stored = stored_volume (m^3);")
print("         resid = |exact_budget_residual| / total_recharge_added, last row")
for fx in ("fill", "slug"):
    mask = rasterio.open(f"{H}/inputs_{fx}/coupling_iteration_t0_mask.tif").read(1) == 1
    ref = tif(f"{fx}_ref_s")
    print(f"\nfixture {fx}: land cells kept by mask = {int(mask.sum())} of {mask.size}; reference min/max wtd = {ref[mask].min():.4f} / {ref[mask].max():.4f} m")
    print(f"{'arm':12s} {'median':>10s} {'max':>10s} {'n>1mm':>6s} {'steps':>6s} {'rej':>4s} {'ocean':>14s} {'stored':>14s} {'resid':>10s}")
    for arm in ("ref_s", "ref4_s", "f1_s", "f1_u", "a1_s", "a1_u", "a4_s", "a4_u"):
        st = f"{fx}_{arm}"; d = np.abs(tif(st) - ref)[mask]; last, steps, rej = log(st)
        r = abs(last["exact_budget_residual"]) / last["total_recharge_added"]
        print(f"{arm:12s} {np.median(d):10.3e} {d.max():10.3e} {int((d>1e-3).sum()):6d} {steps:6d} {rej:4d} {last['total_loss_to_ocean']:14.6e} {last['stored_volume']:14.6e} {r:10.3e}")
