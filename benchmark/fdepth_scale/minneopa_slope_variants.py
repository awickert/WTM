#!/usr/bin/env python3
"""Slope inputs for the Minneopa runs that test the ways of giving a coarse grid its f (fdepth_methods.py's M0-M3).

The model takes slope, not f, and computes f = fT max(a / (1 + b s), fmin) (src/irf.cpp:39). Any f in
[fT fmin, fT a] is therefore given to it as the slope s = (a / f' - 1) / b, f' = f / fT, which it turns back into f
exactly (fT is the same winter factor at every resolution here). Each variant is an input folder of links to the
make_inputs.py folder, with minneopa_t0_slope.tif replaced.

  fine  : inputs at 3600 cells per degree (about 31 x 22 m), the 1 m average (make_inputs.py 3600 outlet)
  coarse: inputs at 3600/K cells per degree (K 3: 1200, about 93 x 67 m; 6: 600; 12: 300; 24: 150; 36: 100).
          CAUTION: make_inputs.py is right only where the box (0.36 x 0.16 degrees) holds a whole number of
          cells (cells per degree a multiple of 25): it warps the box onto round(0.36 cpd) x round(0.16 cpd)
          cells and writes them as cells of 1/cpd degrees from the south edge, so at 360 or 120 the DEM is
          stretched against its grid (job 11229951: 360 against the 10 x 10 means, |d| median 0.33 m, up to 21 m).
          (make_inputs.py <cpd> outlet); the grids share the northwest corner and nest K x K. A coarse grid may
          reach a fraction of a cell past the fine one at the south and east (make_inputs.py rounds the cell count):
          those coarse cells take the mean of the fine cells they hold (they lie outside the watershed).
  M0 model grid  : the slope each folder already has (not written again)
  M1 calibration : the slope at 30" (Fan et al. 2013's grid), of the 30" block averages of the 3600 DEM, by
                   make_inputs.py's own gradient (dy from 1/cpd degrees, dx = dy cos(LAT0)); every cell takes the
                   slope of the 30" cell that holds its center. Written for 3600 and the coarse grid.
  M2 rescaled    : the coarse slope times (dx_cal / dx_coarse)^(-beta), beta given on the command line
  M3 aggregated  : the arithmetic mean over the K x K fine cells of f' (the T-preserving mean at the base of the
                   1.5 m soil), given to the coarse grid as its slope
  M4 flux-weighted: the mean of f' weighted by the fine gradients projected on the K x K mean gradient (equal mean
                   Darcy flux for a shallow water table parallel to the ground), given to the coarse grid as its slope

Usage: minneopa_slope_variants.py <inputs 3600> <inputs coarse> <outdir> <K> <beta> [<beta other terrain>]
"""
import math, os, sys
import numpy as np
import rasterio

A, B, FMIN = 200.0, 150.0, 2.0   # the Minneopa configuration (red_lakes template): transmissivity.fdepth
R = 6371000.0
LAT0 = 0.5 * (44.02 + 44.18)     # make_inputs.py's LAT0, the HUC-10 box's middle


def fprime(s):
    return np.maximum(A / (1.0 + B * s), FMIN)


def slope_for(fp):
    return ((A / fp) - 1.0) / B


def grad_slope(z, cpd):
    dy = math.radians(1.0 / cpd) * R
    dx = dy * math.cos(math.radians(LAT0))
    gy, gx = np.gradient(z, dy, dx)
    return np.hypot(gx, gy)


def block_nanmean(z, k):
    ny, nx = -(-z.shape[0] // k) * k, -(-z.shape[1] // k) * k
    p = np.full((ny, nx), np.nan)
    p[:z.shape[0], :z.shape[1]] = z
    return np.nanmean(p.reshape(ny // k, k, nx // k, k), axis=(1, 3))


def fit(a, shape):
    """a cropped, or padded with NaN, to shape (rows and columns from the northwest corner)."""
    out = np.full(shape, np.nan)
    ny, nx = min(shape[0], a.shape[0]), min(shape[1], a.shape[1])
    out[:ny, :nx] = a[:ny, :nx]
    return out


def align(a, off):
    """The fine field with off rows of NaN added at the north (off > 0), or -off rows taken away (off < 0)."""
    if off >= 0:
        return np.vstack([np.full((off, a.shape[1]), np.nan), a])
    return a[-off:]


def write_variant(src_dir, out_dir, slope, profile):
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(src_dir):
        if f.endswith(".tif") and f != "minneopa_t0_slope.tif":
            link = os.path.join(out_dir, f)
            if not os.path.lexists(link):
                os.symlink(os.path.join(src_dir, f), link)
    with rasterio.open(os.path.join(out_dir, "minneopa_t0_slope.tif"), "w", **profile) as d:
        d.write(slope.astype(np.float32), 1)


def main():
    in36, in12, out, K = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    betas = [float(b) for b in sys.argv[5:]]
    CPD = 3600 // K
    assert 3600 % K == 0, K
    with rasterio.open(os.path.join(in36, "minneopa_t0_topography.tif")) as s:
        z36 = s.read(1).astype(np.float64)
        prof36 = s.profile
    with rasterio.open(os.path.join(in36, "minneopa_t0_slope.tif")) as s:
        s36 = s.read(1).astype(np.float64)
    with rasterio.open(os.path.join(in12, "minneopa_t0_topography.tif")) as s:
        z12 = s.read(1).astype(np.float64)
        prof12 = s.profile
    with rasterio.open(os.path.join(in12, "minneopa_t0_slope.tif")) as s:
        s12 = s.read(1).astype(np.float64)
    assert abs(prof12["transform"].a * CPD - 1.0) < 1e-9, (prof12["transform"].a, CPD)
    # make_inputs.py anchors a grid at the box's southwest corner and rounds the count of rows, so a coarse grid's north
    # edge can lie a fraction of a coarse cell from the fine grid's: OFF fine rows (whole, as 3600 / CPD is an integer)
    assert abs(prof36["transform"].c - prof12["transform"].c) < 1e-9, "the west edges differ"
    off = (prof12["transform"].f - prof36["transform"].f) * 3600
    assert abs(off - round(off)) < 1e-6, off
    off = int(round(off))
    z36a, s36a = align(z36, off), align(s36, off)
    full = fit(block_nanmean(np.isfinite(z36a).astype(float), K) == 1.0, z12.shape) == 1.0   # coarse cells with all K x K
    full &= fit(np.ones((z36a.shape[0] // K, z36a.shape[1] // K)), z12.shape) == 1.0
    d = (fit(block_nanmean(z36a, K), z12.shape) - z12)[full]
    print(f"the coarse grid's north edge lies {off} fine rows north of the fine grid's")
    print(f"DEM {CPD} (gdalwarp average of the 1 m cells) minus the {K} x {K} mean of the 3600 DEM, on the {int(full.sum())} "
          f"coarse cells that the fine grid covers whole: |d| median "
          f"{np.median(abs(d)):.4f} m, 99th percentile {np.percentile(abs(d), 99):.4f} m, largest {abs(d).max():.3f} m")
    print(f"constants a {A} b {B} fmin {FMIN}; LAT0 {LAT0}; 3600 {z36.shape}, {CPD} {z12.shape}")

    # M1: 30" (120 cells per degree) = 30 x 30 of the 3600 grid (partial blocks at the south and east edges)
    z120 = block_nanmean(z36, 30)
    s120 = grad_slope(z120, 120)
    for name, k, shape, prof, src in (("3600", 30, z36.shape, prof36, in36), (str(CPD), None, z12.shape, prof12, in12)):
        t = prof["transform"]   # each cell: the 30" cell that holds its center
        iy = np.floor((prof36["transform"].f - (t.f - (np.arange(shape[0]) + 0.5) * -t.e)) * 120 + 1e-9).astype(int)
        ix = np.floor(((t.c + (np.arange(shape[1]) + 0.5) * t.a) - prof36["transform"].c) * 120 + 1e-9).astype(int)
        ok_y, ok_x = (iy >= 0) & (iy < s120.shape[0]), (ix >= 0) & (ix < s120.shape[1])
        sm1 = np.full(shape, np.nan)
        sm1[np.ix_(ok_y, ok_x)] = s120[np.ix_(iy[ok_y], ix[ok_x])]
        sm1 = np.where(np.isfinite(sm1), sm1, s12 if name != "3600" else s36)   # past the 30" grid: the cell's own
        write_variant(src, os.path.join(out, f"inputs_{name}_M1"), sm1, prof)
    print(f"M1 30\" slope: {s120.shape} cells, median {np.median(s120):.5f}, f' median {np.median(fprime(s120)):.2f} m")

    # M2: the coarse slope rescaled to the 30" grid by the median slope's power law in grid size
    dx12 = math.sqrt(math.radians(1 / CPD) * R * math.radians(1 / CPD) * R * math.cos(math.radians(LAT0)))
    dxc = math.sqrt(math.radians(1 / 120) * R * math.radians(1 / 120) * R * math.cos(math.radians(LAT0)))
    for i, beta in enumerate(betas):
        sm2 = s12 * (dxc / dx12) ** (-beta)
        write_variant(in12, os.path.join(out, f"inputs_{CPD}_M2{'abc'[i]}"), sm2, prof12)
        print(f"M2{'abc'[i]} beta {beta}: factor {(dxc / dx12) ** (-beta):.4f} (geometric-mean cell sizes {dx12:.1f} and "
              f"{dxc:.1f} m)")

    # M3: arithmetic mean of f' over the K x K fine cells
    fm = fit(block_nanmean(fprime(s36a), K), z12.shape)
    fm = np.where(np.isfinite(fm), fm, fprime(s12))   # coarse cells past the fine grid: their own slope
    sm3 = slope_for(fm)
    assert np.allclose(fprime(sm3), fm, rtol=1e-6), "the slope given does not return the mean f'"
    write_variant(in12, os.path.join(out, f"inputs_{CPD}_M3"), sm3, prof12)
    print(f"M3: f' median {np.median(fm):.3f} m (M0 at {CPD}: {np.median(fprime(s12)):.3f}, 3600: {np.median(fprime(s36)):.3f})")

    # M4: the flux-weighted mean. With the water table parallel to the ground and T ~ K f' (the shallow table of
    # Minneopa), the fine cells' Darcy flux is K f' grad z; the coarse cell's is K f_c G with G the mean of grad z over
    # the 3 x 3. Equal mean flux along G: f_c = <f' grad z> . G / |G|^2. A uniform f' returns itself. Where the
    # fine gradients cancel (|G| small) the ratio is unbounded: it is held to [fmin, a] and every cell held is counted.
    dy = math.radians(1.0 / 3600) * R
    dx = dy * math.cos(math.radians(LAT0))
    gy, gx = np.gradient(z36, dy, dx)
    gy, gx, f36 = align(gy, off), align(gx, off), fprime(s36a)
    Gx, Gy = block_nanmean(gx, K), block_nanmean(gy, K)
    num = block_nanmean(f36 * gx, K) * Gx + block_nanmean(f36 * gy, K) * Gy
    with np.errstate(invalid="ignore", divide="ignore"):
        f4 = fit(num / (Gx * Gx + Gy * Gy), z12.shape)
    bad = ~np.isfinite(f4)
    low, high = (f4 < FMIN) & ~bad, (f4 > A) & ~bad
    f4 = np.where(bad, fm, np.clip(f4, FMIN, A))
    land = read_mask(in12) == 1
    print(f"M4: held at fmin {int((low & land).sum())}, at a {int((high & land).sum())}, undefined (G = 0, given M3's) "
          f"{int((bad & land).sum())} of {int(land.sum())} land cells; f' median {np.median(f4[land]):.3f} m (M3 on land "
          f"{np.median(fm[land]):.3f})")
    write_variant(in12, os.path.join(out, f"inputs_{CPD}_M4"), slope_for(f4), prof12)


def read_mask(d):
    with rasterio.open(os.path.join(d, "minneopa_t0_mask.tif")) as s:
        return s.read(1)


if __name__ == "__main__":
    main()
