#!/usr/bin/env python3
"""Adaptive arms at four error tolerances against the fine fixed-dt one-pass reference, land cells only."""
import glob, os, re, numpy as np, rasterio
H = os.path.dirname(os.path.abspath(__file__))
def tif(stem):
    f = sorted(glob.glob(f"{H}/out/{stem}_0*_1yr.tif")); assert len(f) == 1, (stem, f)
    return rasterio.open(f[0]).read(1).astype(float)
walls = dict((l.split()[0], l.split()[2].split("=")[1]) for l in open(f"{H}/tolsweep_walls.txt"))
print("REFERENCE: <fixture>_ref_s, fixed dt 1/1024 yr, one coupling pass (its four-pass twin differs from it by 2.297e-03 m on fill, 2.170e-02 m on slug: compare.out)")
print("ARMS: a1 = adaptive, one pass; a4 = adaptive, four passes; s = scaled build, u = unscaled build (HEAD 672fdc1); tol = solver.time_step.error_tol")
print("COLUMNS: median, max = |final water table - reference| over the 484 land cells (m); steps/rej summed over the 8 reports; wall in s")
for fx in ("fill", "slug"):
    mask = rasterio.open(f"{H}/inputs_{fx}/coupling_iteration_t0_mask.tif").read(1) == 1
    ref = tif(f"{fx}_ref_s")
    print(f"\nfixture {fx}")
    print(f"{'arm':6s} {'tol':>6s} {'median':>10s} {'max':>10s} {'steps':>6s} {'rej':>4s} {'wall':>6s}")
    for arm in ("a1_u", "a1_s", "a4_u", "a4_s"):
        for tol in ("0.5", "0.1", "0.02", "0.004"):
            st = f"{fx}_{arm}_tol{tol}"; steps = rej = 0
            for l in open(f"{H}/out/{st}.log"):
                m = re.match(r"adaptive dt: (\d+) steps \((\d+) rejected\)", l)
                if m: steps += int(m[1]); rej += int(m[2])
            try:
                d = np.abs(tif(st) - ref)[mask]; e = f"{np.median(d):10.3e} {d.max():10.3e}"
            except AssertionError:
                e = f"{'no final raster':>21s}"
            print(f"{arm:6s} {tol:>6s} {e} {steps:6d} {rej:4d} {float(walls[st]):6.2f}")
