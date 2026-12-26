#!/usr/bin/env python3
"""The slope raster to give WTM so that its e-folding depth f is set by a stated rule, at any grid size.

WTM reads a slope raster and computes f = fT max(a / (1 + b s), fmin) from it (src/irf.cpp:39-48). The constants a,
b, fmin were fitted by Fan and coworkers to slope taken at the grid of their model (1.25 km: a 120, fmin 5;
30 arc-seconds: a 100, fmin 2.5, Fan et al. 2013, supplement eq. S7' and S7''). Slope falls as the grid coarsens
(benchmark/fdepth_scale/slope_scaling.py), so the same constants give a different f on a different grid. This script
writes the slope that makes the model's f follow one of these rules, so nothing in the model changes:

  model       f from the slope of the model grid itself (what make_inputs.py does now)
  calibration f from the slope at the calibration grid (default 30", Fan's), each model cell taking the f of the
              calibration cell that holds it. The DEM given (model or finer) is block-averaged to that grid; its
              cells must nest in it.
  aggregate   needs a finer DEM nested in the model grid: f from the fine slope, then the arithmetic mean of
              max(a/(1+b s), fmin) over the fine cells of each model cell (the mean that keeps the model cell's
              transmissivity at the base of the 1.5 m soil, T = K f, equal to that of its fine cells side by side)
  flux        needs a finer DEM: the mean of f weighted by the fine gradients projected on the cell's mean gradient
              (equal mean Darcy flux along it for a shallow water table parallel to the ground); where the fine
              gradients cancel it is undefined and the aggregate value is used, and it is held to [fmin, a]: both
              counted and printed

The rasters must be latitude-longitude GeoTIFFs (the model's grids). The finer DEM must cover the model grid with an
integer number of its cells per model cell, aligned at the model grid's northwest corner. Slope is make_inputs.py's:
np.gradient with dy from the cell's degrees on a sphere of 6,371,000 m and dx = dy cos(the latitude of each row).
(make_inputs.py takes one latitude for all rows; --one-latitude <deg> reproduces it.)

Usage:
  fdepth_for_grid.py <model DEM.tif> <out slope.tif> --method model|calibration|aggregate|flux
                     [--fine <finer DEM.tif>] [--a 200 --b 150 --fmin 2] [--cal-arcsec 30] [--one-latitude 44.1]
                     [--f-out <f before the temperature factor .tif>]
"""
import argparse, math
import numpy as np
import rasterio

R = 6371000.0


def fprime(s, a, b, fmin):
    return np.maximum(a / (1.0 + b * s), fmin)


def slope_for(fp, a, b):
    return (a / fp - 1.0) / b


def grad(z, transform, one_lat=None):
    """dz/dy and dz/dx [m/m] on a lat-lon grid, as make_inputs.py (np.gradient)."""
    res_y, res_x = -transform.e, transform.a
    dy = math.radians(res_y) * R
    if one_lat is not None:
        dx = math.radians(res_x) * R * math.cos(math.radians(one_lat))
        return np.gradient(z, dy, dx)
    lat = transform.f - (np.arange(z.shape[0]) + 0.5) * res_y
    gy = np.gradient(z, axis=0) / dy
    gx = np.gradient(z, axis=1) / (math.radians(res_x) * R * np.cos(np.radians(lat)))[:, None]
    return gy, gx


def block_nanmean(z, k):
    ny, nx = -(-z.shape[0] // k) * k, -(-z.shape[1] // k) * k
    p = np.full((ny, nx), np.nan)
    p[:z.shape[0], :z.shape[1]] = z
    with np.errstate(invalid="ignore"):
        return np.nanmean(p.reshape(ny // k, k, nx // k, k), axis=(1, 3))


def read(path):
    with rasterio.open(path) as s:
        z = s.read(1).astype(np.float64)
        if s.nodata is not None:
            z[z == s.nodata] = np.nan
        return z, s.transform, s.profile


def nest_factor(t_coarse, t_fine, what):
    k = t_coarse.a / t_fine.a
    if abs(k - round(k)) > 1e-6 or abs(-t_coarse.e / -t_fine.e - k) > 1e-6:
        raise SystemExit(f"{what}: {t_coarse.a} is not an integer multiple of {t_fine.a} degrees")
    if abs(t_coarse.c - t_fine.c) > 1e-3 * t_fine.a or abs(t_coarse.f - t_fine.f) > 1e-3 * t_fine.a:
        raise SystemExit(f"{what}: the grids do not share a northwest corner ({t_coarse.c}, {t_coarse.f} against "
                         f"{t_fine.c}, {t_fine.f})")
    return int(round(k))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dem")
    p.add_argument("out")
    p.add_argument("--method", required=True, choices=["model", "calibration", "aggregate", "flux"])
    p.add_argument("--fine")
    p.add_argument("--a", type=float, default=200.0)
    p.add_argument("--b", type=float, default=150.0)
    p.add_argument("--fmin", type=float, default=2.0)
    p.add_argument("--cal-arcsec", type=float, default=30.0)
    p.add_argument("--one-latitude", type=float)
    p.add_argument("--f-out")
    o = p.parse_args()
    z, tr, prof = read(o.dem)
    a, b, fmin = o.a, o.b, o.fmin
    print(f"model DEM {o.dem}: {z.shape}, {tr.a * 3600:.4f}\" cells; method {o.method}; a {a} b {b} fmin {fmin}")
    if o.method in ("aggregate", "flux") and not o.fine:
        raise SystemExit(f"--method {o.method} needs --fine")

    if o.method == "model":
        gy, gx = grad(z, tr, o.one_latitude)
        s = np.hypot(gx, gy)
    elif o.method == "calibration":
        src, tsrc = (read(o.fine)[:2] if o.fine else (z, tr))
        cal_deg = o.cal_arcsec / 3600.0
        k = cal_deg / tsrc.a
        if abs(k - round(k)) > 1e-6:
            raise SystemExit(f"the calibration grid {o.cal_arcsec}\" is not an integer multiple of {tsrc.a * 3600}\"")
        k = int(round(k))
        zc = block_nanmean(src, k)
        tc = rasterio.Affine(cal_deg, 0, tsrc.c, 0, -cal_deg, tsrc.f)
        gy, gx = grad(zc, tc, o.one_latitude)
        sc = np.hypot(gx, gy)
        # each model cell: the calibration cell that holds its center
        iy = np.floor((tr.f - tc.f) / tc.e + (np.arange(z.shape[0]) + 0.5) * tr.e / tc.e).astype(int)
        ix = np.floor((tr.c - tc.c) / tc.a + (np.arange(z.shape[1]) + 0.5) * tr.a / tc.a).astype(int)
        if iy.min() < 0 or ix.min() < 0 or iy.max() >= sc.shape[0] or ix.max() >= sc.shape[1]:
            raise SystemExit("the calibration grid does not cover the model grid")
        s = sc[np.ix_(iy, ix)]
        print(f"calibration grid {o.cal_arcsec}\": {sc.shape} cells of {k} x {k}; its slope median {np.nanmedian(sc):.5f}")
    else:
        zf, tf, _ = read(o.fine)
        k = nest_factor(tr, tf, "the model grid and the finer DEM")
        gy, gx = grad(zf, tf, o.one_latitude)
        ff = fprime(np.hypot(gx, gy), a, b, fmin)
        fm = block_nanmean(ff, k)[:z.shape[0], :z.shape[1]]
        if o.method == "aggregate":
            fc = fm
        else:
            Gx, Gy = block_nanmean(gx, k), block_nanmean(gy, k)
            num = block_nanmean(ff * gx, k) * Gx + block_nanmean(ff * gy, k) * Gy
            with np.errstate(invalid="ignore", divide="ignore"):
                fc = (num / (Gx * Gx + Gy * Gy))[:z.shape[0], :z.shape[1]]
            bad = ~np.isfinite(fc) & np.isfinite(fm)
            low, high = (fc < fmin) & ~bad, (fc > a) & ~bad
            print(f"flux: undefined (the fine gradients cancel; the aggregate used) {int(bad.sum())}, held at fmin "
                  f"{int(low.sum())}, held at a {int(high.sum())} of {int(np.isfinite(fm).sum())} cells")
            fc = np.where(bad, fm, np.clip(fc, fmin, a))
        s = slope_for(fc, a, b)
        print(f"finer DEM {o.fine}: {k} x {k} per model cell")
    f = fprime(s, a, b, fmin)
    print(f"slope written: median {np.nanmedian(s):.5f}; f before the temperature factor: median {np.nanmedian(f):.2f} m, "
          f"mean {np.nanmean(f):.2f} m")
    prof.update(dtype="float32", count=1, nodata=None)
    with rasterio.open(o.out, "w", **prof) as d:
        d.write(np.where(np.isfinite(s), s, 0.0).astype(np.float32), 1)
    if o.f_out:
        with rasterio.open(o.f_out, "w", **prof) as d:
            d.write(f.astype(np.float32), 1)


if __name__ == "__main__":
    main()
