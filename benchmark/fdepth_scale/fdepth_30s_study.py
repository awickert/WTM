#!/usr/bin/env python3
"""fdepth_from_30s.py's rule against the direct calculation, on one DEM (Minneopa 1" lidar average; Australia GEBCO 15").

Constants: Callaghan et al. (2025) a 100, b 150, fmin 2.5, at 30"; fT 1 (the temperature factor multiplies every f
alike within a 30" cell and is left out). Cells: only 30" cells whose every native cell is land (and has data).

DOWNSCALING, for each finer grid of n cells per 30" (from the native DEM by block means):
  DIRECT       f from each fine cell's own slope with the 30" constants (what the model does when given that grid)
  DISTRIBUTED  the rule: f30 shared out by the fine slopes, the mean of T(1.5 m) over the 30" cell kept
  UNIFORM      every fine cell f30
  For each: the area mean over the 30" cell of T(d) (per unit K), divided by T(d; f30), at d = 0.5, 1.5, 5, 10, 20 m:
  the median over the cells and the ratio of the means over the area. 1 is the calibration kept.
UPSCALING, for each coarser grid of m x m 30" cells:
  SET     the f whose T(1.5 m) is the mean over the 30" cells (their f from their own slopes): the rule
  DIRECT  f from the coarse cell's own slope (flattened by the averaging)
  log10(DIRECT / SET): median, 10th and 90th percentiles; and the ratio of area means of T(d), DIRECT over SET.
Also: Horn's slope over the central-difference slope at 30" (GRASS's r.slope.aspect is Horn's; INFERENCE that
Callaghan used it).

Usage: fdepth_30s_study.py <DEM.tif> <native cells per 30"> <down n list, e.g. 30,15,10,5,3,2> <up m list, e.g. 2,4>
       [--land <mask.tif, 1 = land, same grid as the DEM>]
"""
import sys, os
import numpy as np
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdepth_from_30s import (A, B, FMIN, CAL, fprime, T_over_K, slope, block_mean, blocks, up, downscale,  # noqa: E402
                             upscale)

DEPTHS = (0.5, 1.5, 5.0, 10.0, 20.0)


def main():
    path, N = sys.argv[1], int(sys.argv[2])
    downs = [int(x) for x in sys.argv[3].split(",") if x]
    ups = [int(x) for x in sys.argv[4].split(",") if x]
    land_path = sys.argv[sys.argv.index("--land") + 1] if "--land" in sys.argv else None
    with rasterio.open(path) as s:
        z = s.read(1).astype(np.float64)
        if s.nodata is not None:
            z[z == s.nodata] = np.nan
        t = s.transform
    good = np.isfinite(z)
    if land_path:
        with rasterio.open(land_path) as s:
            good &= s.read(1) == 1
    top = t.f
    print(f"DEM {path}: {z.shape}, {t.a * 3600:.4f}\" cells ({N} per 30\"), top {top}, left {t.c}; land/data cells "
          f"{int(good.sum())}; a {A} b {B} fmin {FMIN}, fT 1", flush=True)
    land30 = blocks(good, N).all(axis=(1, 3))
    z30 = block_mean(np.where(good, z, 0.0), N)
    print(f"30\" cells: {land30.shape}, whole land {int(land30.sum())}", flush=True)
    s30c = slope(z30, top, CAL)
    s30h = slope(z30, top, CAL, horn=True)
    inner = land30.copy()
    inner[[0, -1], :] = False
    inner[:, [0, -1]] = False
    nb = np.ones_like(inner)   # all eight neighbors land too (both stencils read them)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nb &= np.roll(np.roll(land30, dy, 0), dx, 1)
    inner &= nb
    r = s30h[inner] / s30c[inner]
    print(f"30\" slope: central median {np.median(s30c[land30]):.5f}, Horn median {np.median(s30h[land30]):.5f}; Horn / central "
          f"on {int(inner.sum())} inner cells: median {np.median(r):.4f}, p10 {np.percentile(r, 10):.4f}, p90 "
          f"{np.percentile(r, 90):.4f}; f30 (central) median {np.median(fprime(s30c[land30])):.2f} m, (Horn) "
          f"{np.median(fprime(s30h[land30])):.2f} m", flush=True)

    for n in downs:
        k = N // n
        assert N % n == 0, (N, n)
        zn = block_mean(np.where(good, z, 0.0), k) if k > 1 else np.where(good, z, 0.0)
        res = CAL / n
        out = {}
        f_dist, f30, s30, s_n, clipped = downscale(zn, top, res, "distributed")
        f_dir = fprime(s_n)
        out["DIRECT"] = f_dir
        out["DISTRIBUTED"] = f_dist
        out["UNIFORM"] = up(f30, n)
        g = fprime(s_n)
        mask_n = up(land30, n)
        print(f"DOWN n {n} ({res * 3600:g}\"): fine slope median {np.median(s_n[mask_n]):.5f}; f30 median "
              f"{np.median(f30[land30]):.2f}; direct f median {np.median(f_dir[mask_n]):.2f}; distributed f median "
              f"{np.median(f_dist[mask_n]):.2f}, clipped (all cells) {clipped} of {f_dist.size}, at fmin "
              f"{int((f_dist[mask_n] <= FMIN + 1e-9).sum())}, at a {int((f_dist[mask_n] >= A - 1e-9).sum())} of "
              f"{int(mask_n.sum())} land", flush=True)
        for name, f in out.items():
            parts = []
            for d in DEPTHS:
                Tm = block_mean(T_over_K(f, d), n)[land30]
                T0 = T_over_K(f30, d)[land30]
                parts.append(f"d {d:g}: median {np.median(Tm / T0):.4f}, area {Tm.sum() / T0.sum():.4f}")
            print(f"  {name:11s} mean T over the 30\" cell / T(f30): " + "; ".join(parts), flush=True)

    for m in ups:
        f_set, f_dir, f30 = upscale(z30, top, m)
        landm = blocks(land30, m).all(axis=(1, 3))
        lr = np.log10(f_dir[landm] / f_set[landm])
        parts = [f"d {d:g}: {T_over_K(f_dir[landm], d).sum() / T_over_K(f_set[landm], d).sum():.4f}" for d in DEPTHS]
        print(f"UP m {m} ({m * 30}\"): {int(landm.sum())} land cells; f set median {np.median(f_set[landm]):.2f}, direct "
              f"{np.median(f_dir[landm]):.2f}; log10(direct / set) median {np.median(lr):+.4f}, p10 "
              f"{np.percentile(lr, 10):+.4f}, p90 {np.percentile(lr, 90):+.4f}; share direct at a "
              f"{(f_dir[landm] >= A - 1e-9).mean():.4f}, set at a {(f_set[landm] >= A - 1e-9).mean():.4f}; area-mean T "
              f"direct / set: " + "; ".join(parts), flush=True)


if __name__ == "__main__":
    main()
