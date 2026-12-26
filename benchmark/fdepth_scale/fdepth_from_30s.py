#!/usr/bin/env python3
"""The e-folding depth f on any grid from its calibration at 30 arc-seconds, by the slopes that occur together.

THE CALIBRATION. WTM computes f = fT max(a / (1 + b s), fmin) (src/irf.cpp:39-48), fT the winter-temperature factor.
Callaghan et al. (2025, GMD 18:1463) ran it at 30" (Sect. 6.1) with a 100, b 150, fmin 2.5 (App. E13, "following
Fan et al. (2013)"), the slope taken with GRASS GIS (E2) from GEBCO_2020 15" averaged to 30" over each set of four
cells (E1). Fan et al. (2013, supplement eq. S7'') fitted the same constants on a 30" grid. So the formula is a
statement about the slope of a 30" cell, and f is calibrated as a property of a 30" cell.

WHAT THE MODEL USES. f enters only the transmissivity (src/transient_groundwater.cpp:150-171): with d the depth of the
water table, T = K (1.5 - d + f) above the base of the 1.5 m soil and T = K f exp(-(d - 1.5) / f) below it. Storage
does not see f (src/update_effective_storativity.hpp:58: porosity only). So "the same f behavior" at another grid
means: the transmissivity of a 30" cell's ground, as the cells on the other grid that make it up carry it side by side,
is the calibrated one. Side by side, transmissivities add: the T of the 30" cell is the AREA MEAN of its parts' T.
Above d = 1.5 m, T is linear in f, so the area mean of T is T of the area-mean f, at every such depth at once. Below,
T is convex in f, and one f cannot match the mean at all depths; DSTAR names the depth matched (default 1.5 m).

THE RULE.
  DOWNSCALING (a grid finer than 30", n x n cells in each 30" cell). The 30" cell's slope (of the block mean of its
    cells' ground) gives f30. Its cells get f30 shared out by their own slopes (rule `distributed`): f_i = clip(c g_i,
    fmin, a), g_i = max(a / (1 + b s_i), fmin) the formula on the fine cell's slope, c the one number per 30" cell that
    makes the mean of T(DSTAR; f_i) over the cell T(DSTAR; f30). Or every cell gets f30 (rule `uniform`), which keeps
    T at every depth but drops the pattern within the cell. The clip keeps f where the model can be given it (fmin to
    a, slope >= 0); the cells clipped are counted and printed.
  UPSCALING (a grid coarser than 30", m x m 30" cells in each cell). Each 30" cell's f30 from its own slope; the coarse
    cell gets the f whose T(DSTAR) is the mean of its 30" cells' T(DSTAR) (at DSTAR <= 1.5 m: the mean of f30).
  The coarse cell's own slope, flattened by the averaging, is not used: f from it is printed beside, for comparison.

The model reads slope, so the f is written as the slope that the model turns back into it: s = (a / f - 1) / b.

Grids: latitude-longitude GeoTIFFs, nested with a 30" grid (an integer number of cells per 30", or of 30" cells per
cell); the 30" cells are counted from the grid's northwest corner (a note is printed when that is not on a 30" line). Slope: central differences (np.gradient), dy from the cell's degrees on a sphere
of 6,371,000 m, dx = dy cos(latitude of the row); --horn uses Horn's 3 x 3 weights instead (GRASS r.slope.aspect's).

Usage:
  fdepth_from_30s.py <model DEM.tif> <out slope.tif> [--dem <DEM at 30" or finer, for a coarse model grid>]
      [--rule distributed|uniform] [--a 100 --b 150 --fmin 2.5] [--dstar 1.5] [--land <mask.tif, land = 1>]
      [--horn] [--f-out <f.tif>]
"""
import argparse, math
import numpy as np
import rasterio

R = 6371000.0
A, B, FMIN = 100.0, 150.0, 2.5     # Callaghan et al. (2025) App. E13; Fan et al. (2013) S7''
CAL = 30.0 / 3600.0                # the calibration grid, degrees


def fprime(s, a=A, b=B, fmin=FMIN):
    return np.maximum(a / (1.0 + b * s), fmin)


def slope_for(f, a=A, b=B):
    return (a / f - 1.0) / b


def T_over_K(f, d):
    """WTM's transmissivity per unit K [m] at water-table depth d [m below ground]."""
    if d > 1.5:
        return f * np.exp(-(d - 1.5) / f)
    return 1.5 - d + f


def f_for_T(Tm, d, lo=1e-3, hi=1e5):
    """The f with T(d; f) = Tm (T rises with f at every d)."""
    if d <= 1.5:
        return Tm - (1.5 - d)
    lo, hi = np.full(np.shape(Tm), lo), np.full(np.shape(Tm), hi)
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        up = T_over_K(mid, d) < Tm
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.sqrt(lo * hi)


def slope(z, top, res, one_lat=None, horn=False):
    """Slope (tangent) of a lat-lon grid: rows from latitude top down, cells of res degrees."""
    dy = math.radians(res) * R
    lat = top - (np.arange(z.shape[0]) + 0.5) * res if one_lat is None else np.full(z.shape[0], one_lat)
    dx = (math.radians(res) * R * np.cos(np.radians(lat)))[:, None]
    if not horn:
        gy = np.gradient(z, axis=0) / dy
        gx = np.gradient(z, axis=1) / dx
        return np.hypot(gx, gy)
    p = np.pad(z, 1, mode="edge")
    c = lambda i, j: p[1 + i:1 + i + z.shape[0], 1 + j:1 + j + z.shape[1]]
    gx = ((c(-1, 1) + 2 * c(0, 1) + c(1, 1)) - (c(-1, -1) + 2 * c(0, -1) + c(1, -1))) / (8 * dx)
    gy = ((c(1, -1) + 2 * c(1, 0) + c(1, 1)) - (c(-1, -1) + 2 * c(-1, 0) + c(-1, 1))) / (8 * dy)
    return np.hypot(gx, gy)


def blocks(a, k):
    """(ny, k, nx, k) view of the whole k x k blocks from the northwest corner."""
    ny, nx = a.shape[0] // k, a.shape[1] // k
    return a[:ny * k, :nx * k].reshape(ny, k, nx, k)


def block_mean(a, k):
    return blocks(a, k).mean(axis=(1, 3))


def up(a, k):
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


def downscale(z, top, res, rule="distributed", dstar=1.5, a=A, b=B, fmin=FMIN, horn=False, one_lat=None):
    """f on a grid of res degrees (n cells per 30"), from 30". Returns f_fine, f30, s30, s_fine, clipped count."""
    n = int(round(CAL / res))
    assert abs(n * res - CAL) < 1e-9 * CAL, "the grid does not nest in 30\""
    z30 = block_mean(z, n)
    s30 = slope(z30, top, CAL, one_lat, horn)
    f30 = fprime(s30, a, b, fmin)
    zc = z[:z30.shape[0] * n, :z30.shape[1] * n]
    s = slope(zc, top, res, one_lat, horn)
    if rule == "uniform":
        return up(f30, n), f30, s30, s, 0
    g = fprime(s, a, b, fmin)
    target = T_over_K(f30, dstar)
    lo, hi = np.full(f30.shape, 1e-6), np.full(f30.shape, 1e6)
    gb = blocks(g, n)
    for _ in range(100):   # c per 30" cell: the mean of T(dstar; clip(c g)) is monotone in c
        c = np.sqrt(lo * hi)
        m = T_over_K(np.clip(c[:, None, :, None] * gb, fmin, a), dstar).mean(axis=(1, 3))
        lo, hi = np.where(m < target, c, lo), np.where(m < target, hi, c)
    c = np.sqrt(lo * hi)
    raw = up(c, n) * g
    clipped = int(((raw < fmin) | (raw > a)).sum())
    return np.clip(raw, fmin, a), f30, s30, s, clipped


def upscale(z30, top, m, dstar=1.5, a=A, b=B, fmin=FMIN, horn=False, one_lat=None):
    """f on a grid of m x m 30" cells from the 30" cells' own f. Returns f_set, f_direct, f30."""
    s30 = slope(z30, top, CAL, one_lat, horn)
    f30 = fprime(s30, a, b, fmin)
    f_set = f_for_T(block_mean(T_over_K(f30, dstar), m), dstar)
    zc = block_mean(z30, m)
    f_direct = fprime(slope(zc, top, CAL * m, one_lat, horn), a, b, fmin)
    return f_set, f_direct, f30


def read(path):
    with rasterio.open(path) as s:
        z = s.read(1).astype(np.float64)
        if s.nodata is not None:
            z[z == s.nodata] = np.nan
        return z, s.transform, s.profile


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dem")
    p.add_argument("out")
    p.add_argument("--dem", dest="fine")
    p.add_argument("--rule", default="distributed", choices=["distributed", "uniform"])
    p.add_argument("--a", type=float, default=A)
    p.add_argument("--b", type=float, default=B)
    p.add_argument("--fmin", type=float, default=FMIN)
    p.add_argument("--dstar", type=float, default=1.5)
    p.add_argument("--horn", action="store_true")
    p.add_argument("--one-latitude", type=float)
    p.add_argument("--f-out")
    o = p.parse_args()
    z, t, prof = read(o.dem)
    res = t.a
    kw = dict(a=o.a, b=o.b, fmin=o.fmin, horn=o.horn, one_lat=o.one_latitude)
    if abs(t.c / CAL - round(t.c / CAL)) > 1e-6 or abs(t.f / CAL - round(t.f / CAL)) > 1e-6:
        print(f"NOTE: the grid's corner ({t.c}, {t.f}) is not on a 30\" line of GEBCO's grid: the 30\" cells are "
              f"counted from this corner")
    print(f"model grid {o.dem}: {z.shape}, {res * 3600:.4f}\" cells; a {o.a} b {o.b} fmin {o.fmin}; dstar {o.dstar} m; "
          f"{'Horn' if o.horn else 'central-difference'} slope")
    if res < CAL * (1 - 1e-9):
        f, f30, s30, s, clipped = downscale(z, t.f, res, o.rule, o.dstar, **kw)
        n = int(round(CAL / res))
        print(f"downscaled from 30\" ({f30.shape} cells of {n} x {n}), rule {o.rule}: f30 median {np.nanmedian(f30):.2f} m; "
              f"clipped to [fmin, a] {clipped} of {f.size} cells")
        full = np.full(z.shape, np.nan)
        full[:f.shape[0], :f.shape[1]] = f
        f = full
    elif abs(res - CAL) < 1e-9 * CAL:
        f = fprime(slope(z, t.f, res, o.one_latitude, o.horn), o.a, o.b, o.fmin)
        print("the calibration grid itself: f from its own slope")
    else:
        if not o.fine:
            raise SystemExit("a grid coarser than 30\" needs --dem, a DEM at 30\" or finer")
        zf, tf, _ = read(o.fine)
        n = int(round(CAL / tf.a))
        if abs(n * tf.a - CAL) > 1e-9 * CAL or abs(tf.c - t.c) > 1e-6 * CAL or abs(tf.f - t.f) > 1e-6 * CAL:
            raise SystemExit("--dem must nest in 30\" and share the model grid's northwest corner")
        z30 = block_mean(zf, n) if n > 1 else zf
        m = int(round(res / CAL))
        if abs(m * CAL - res) > 1e-9 * CAL:
            raise SystemExit("the model grid is not a whole number of 30\" cells")
        f_set, f_direct, _ = upscale(z30, t.f, m, o.dstar, **kw)
        print(f"upscaled from 30\" ({m} x {m} per cell): f median {np.nanmedian(f_set):.2f} m; f from the cell's own slope "
              f"median {np.nanmedian(f_direct):.2f} m")
        f = np.full(z.shape, np.nan)
        ny, nx = min(z.shape[0], f_set.shape[0]), min(z.shape[1], f_set.shape[1])
        f[:ny, :nx] = f_set[:ny, :nx]
    s_out = np.where(np.isfinite(f), slope_for(f, o.a, o.b), 0.0)
    if np.isnan(f).any():
        print(f"cells without a whole 30\" cell (edge of the data): {int(np.isnan(f).sum())}, given slope 0")
    prof.update(dtype="float32", count=1, nodata=None)
    with rasterio.open(o.out, "w", **prof) as d:
        d.write(s_out.astype(np.float32), 1)
    if o.f_out:
        with rasterio.open(o.f_out, "w", **prof) as d:
            d.write(f.astype(np.float32), 1)
    print(f"wrote {o.out}")


if __name__ == "__main__":
    main()
