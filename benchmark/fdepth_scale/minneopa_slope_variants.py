#!/usr/bin/env python3
"""Slope inputs for the Minneopa runs that test the ways of giving a coarse grid its f (fdepth_methods.py's M0-M3).

The model takes slope, not f, and computes f = fT max(a / (1 + b s), fmin) (src/irf.cpp:39). Any f in
[fT fmin, fT a] is therefore given to it as the slope s = (a / f' - 1) / b, f' = f / fT, which it turns back into f
exactly (fT is the same winter factor at every resolution here). Each variant is an input folder of links to the
make_inputs.py folder, with minneopa_t0_slope.tif replaced.

  fine  : inputs at 3600 cells per degree (about 31 x 22 m), the 1 m average (make_inputs.py 3600 outlet)
  coarse: inputs at 1200 cells per degree (about 93 x 67 m) (make_inputs.py 1200 outlet); the grids nest 3 x 3
  M0 model grid  : the slope each folder already has (not written again)
  M1 calibration : the slope at 30" (Fan et al. 2013's grid), of the 30" block averages of the 3600 DEM, by
                   make_inputs.py's own gradient (dy from 1/cpd degrees, dx = dy cos(LAT0)); every cell takes the
                   slope of the 30" cell that holds it. Written for 3600 and 1200.
  M2 rescaled    : the 1200 slope times (dx_cal / dx_1200)^(-beta), beta given on the command line
  M3 aggregated  : the arithmetic mean over the 3 x 3 fine cells of f' (the T-preserving mean at the base of the
                   1.5 m soil), given to the 1200 grid as its slope
  M4 flux-weighted: the mean of f' weighted by the fine gradients projected on the 3 x 3 mean gradient (equal mean
                   Darcy flux for a shallow water table parallel to the ground), given to the 1200 grid as its slope

Usage: minneopa_slope_variants.py <inputs 3600> <inputs 1200> <outdir> <beta> [<beta other terrain>]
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
    in36, in12, out = sys.argv[1], sys.argv[2], sys.argv[3]
    betas = [float(b) for b in sys.argv[4:]]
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
    assert z36.shape == (z12.shape[0] * 3, z12.shape[1] * 3), (z36.shape, z12.shape)
    assert abs(prof36["transform"].c - prof12["transform"].c) < 1e-9 and abs(prof36["transform"].f - prof12["transform"].f) < 1e-9
    d = block_nanmean(z36, 3)[:z12.shape[0], :z12.shape[1]] - z12
    print(f"DEM 1200 (gdalwarp average of the 1 m cells) minus the 3 x 3 mean of the 3600 DEM: |d| median "
          f"{np.median(abs(d)):.4f} m, 99th percentile {np.percentile(abs(d), 99):.4f} m, largest {abs(d).max():.3f} m")
    print(f"constants a {A} b {B} fmin {FMIN}; LAT0 {LAT0}; 3600 {z36.shape}, 1200 {z12.shape}")

    # M1: 30" (120 cells per degree) = 30 x 30 of the 3600 grid (partial blocks at the south and east edges)
    z120 = block_nanmean(z36, 30)
    s120 = grad_slope(z120, 120)
    for name, k, shape, prof, src in (("3600", 30, z36.shape, prof36, in36), ("1200", 10, z12.shape, prof12, in12)):
        sm1 = np.repeat(np.repeat(s120, k, axis=0), k, axis=1)[:shape[0], :shape[1]]
        write_variant(src, os.path.join(out, f"inputs_{name}_M1"), sm1, prof)
    print(f"M1 30\" slope: {s120.shape} cells, median {np.median(s120):.5f}, f' median {np.median(fprime(s120)):.2f} m")

    # M2: the 1200 slope rescaled to the 30" grid by the median slope's power law in grid size
    dx12 = math.sqrt(math.radians(1 / 1200) * R * math.radians(1 / 1200) * R * math.cos(math.radians(LAT0)))
    dxc = math.sqrt(math.radians(1 / 120) * R * math.radians(1 / 120) * R * math.cos(math.radians(LAT0)))
    for i, beta in enumerate(betas):
        sm2 = s12 * (dxc / dx12) ** (-beta)
        write_variant(in12, os.path.join(out, f"inputs_1200_M2{'abc'[i]}"), sm2, prof12)
        print(f"M2{'abc'[i]} beta {beta}: factor {(dxc / dx12) ** (-beta):.4f} (geometric-mean cell sizes {dx12:.1f} and "
              f"{dxc:.1f} m)")

    # M3: arithmetic mean of f' over the 3 x 3 fine cells
    fm = block_nanmean(fprime(s36), 3)[:z12.shape[0], :z12.shape[1]]
    sm3 = slope_for(fm)
    assert np.allclose(fprime(sm3), fm, rtol=1e-6), "the slope given does not return the mean f'"
    write_variant(in12, os.path.join(out, "inputs_1200_M3"), sm3, prof12)
    print(f"M3: f' median {np.median(fm):.3f} m (M0 at 1200: {np.median(fprime(s12)):.3f}, 3600: {np.median(fprime(s36)):.3f})")

    # M4: the flux-weighted mean. With the water table parallel to the ground and T ~ K f' (the shallow table of
    # Minneopa), the fine cells' Darcy flux is K f' grad z; the coarse cell's is K f_c G with G the mean of grad z over
    # the 3 x 3. Equal mean flux along G: f_c = <f' grad z> . G / |G|^2. A uniform f' returns itself. Where the
    # fine gradients cancel (|G| small) the ratio is unbounded: it is held to [fmin, a] and every cell held is counted.
    dy = math.radians(1.0 / 3600) * R
    dx = dy * math.cos(math.radians(LAT0))
    gy, gx = np.gradient(z36, dy, dx)
    f36 = fprime(s36)
    Gx, Gy = block_nanmean(gx, 3), block_nanmean(gy, 3)
    num = block_nanmean(f36 * gx, 3) * Gx + block_nanmean(f36 * gy, 3) * Gy
    f4 = (num / (Gx * Gx + Gy * Gy))[:z12.shape[0], :z12.shape[1]]
    bad = ~np.isfinite(f4)
    low, high = (f4 < FMIN) & ~bad, (f4 > A) & ~bad
    f4 = np.where(bad, fm, np.clip(f4, FMIN, A))
    land = read_mask(in12) == 1
    print(f"M4: held at fmin {int((low & land).sum())}, at a {int((high & land).sum())}, undefined (G = 0, given M3's) "
          f"{int((bad & land).sum())} of {int(land.sum())} land cells; f' median {np.median(f4[land]):.3f} m (M3 on land "
          f"{np.median(fm[land]):.3f})")
    write_variant(in12, os.path.join(out, "inputs_1200_M4"), slope_for(f4), prof12)


def read_mask(d):
    with rasterio.open(os.path.join(d, "minneopa_t0_mask.tif")) as s:
        return s.read(1)


if __name__ == "__main__":
    main()
