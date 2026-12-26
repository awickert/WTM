#!/usr/bin/env python3
"""Ways to give a coarse grid its e-folding depth f, against each other, on one DEM (slope_scaling.py's dem_base.npy).

The fine grid is the base DEM (Minneopa: 10 m UTM from the 1 m lidar; Salta: TanDEM-X 0.4"). For each target factor k
(a coarse cell = k x k fine cells), the f of every coarse cell by:
  M0  model grid   f from the slope of the coarse grid itself (what WTM does now)
  M1  calibration  f from the slope at the calibration grid of the formula (factor CAL of the base: 1 km, or Fan's 30"),
                   each coarse cell taking the f of the calibration cell that holds its center
  M2  rescaled     the coarse slope multiplied by (dx_cal / dx_coarse)^(-beta), beta the exponent of the median slope's
                   power law in grid size (given: fitted here on this terrain, and on the other terrain), then f
  M3  aggregated   f of the fine grid, its transmissivity averaged over the coarse cell at the depth DSTAR, and the
                   single f that gives that mean (at DSTAR = 1.5 m this is the arithmetic mean of f)
and TRUTH at each depth d: the arithmetic mean over the coarse cell of the fine cells' T(d) (WTM's T per unit K), i.e.
the coarse T that carries the fine cells' transmissivity, side by side, at a water table at depth d everywhere.
Also: CONSISTENCY, each method at the middle factor averaged (T at each depth) to the largest factor, against the
method at the largest factor directly: a method whose result depends on the grid fails it.
Reports, per method, depth and factor: the median and 10th/90th percentiles of log10(T_method / T_truth), and the
ratio of the means over the area. Writes <outdir>/methods.csv.

Usage: fdepth_methods.py <dir with dem_base.npy> <outdir> <factors, e.g. 3,9> <cal factor> <beta here> <beta other>
"""
import csv, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slope_scaling import fdepth, T_over_K, block_mean, slope_of, R_EARTH, A, B, FMIN  # noqa: E402

DEPTHS = (1.5, 5.0, 10.0, 20.0)
DSTAR = 1.5


def cell_size(geom, k, nrows):
    """dy scalar and dx (scalar, or per row for lon-lat) in m of factor k of the base."""
    kk = k * geom["base_factor"]
    if geom["mode"] == "utm":
        return kk * geom["native_res_y"], kk * geom["native_res_x"]
    dy = math.radians(kk * geom["native_res_y"]) * R_EARTH
    lat = geom["top"] - (np.arange(nrows) + 0.5) * kk * geom["native_res_y"]
    return dy, math.radians(kk * geom["native_res_x"]) * R_EARTH * np.cos(np.radians(lat))


def slope_at(z, geom, k):
    c = z if k == 1 else block_mean(z, k)
    dy, dx = cell_size(geom, k, c.shape[0])
    return slope_of(c, dy, dx)


def mean_dx(geom, k):
    dy, dx = cell_size(geom, k, 1 if geom["mode"] == "utm" else int(geom["shape"][0] / k))
    return math.sqrt(dy * (dx if np.isscalar(dx) else float(np.mean(dx))))


def f_from_T(Tm, d):
    """The f whose T(d) per unit K is Tm (bisection on log f; T(d; f) rises with f for d > 1.5 and d <= 1.5)."""
    lo, hi = np.full(Tm.shape, 1e-3), np.full(Tm.shape, 1e4)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        up = T_over_K(mid, d) < Tm
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.sqrt(lo * hi)


def upsample_center(fc, k_from, k_to, shape):
    """Each cell of factor k_to takes the value of the factor-k_from cell that holds its center (both of the base)."""
    ny, nx = shape
    iy = ((np.arange(ny) + 0.5) * k_to // k_from).astype(int)
    ix = ((np.arange(nx) + 0.5) * k_to // k_from).astype(int)
    ok_y, ok_x = iy < fc.shape[0], ix < fc.shape[1]
    out = np.full(shape, np.nan)
    out[np.ix_(ok_y, ok_x)] = fc[np.ix_(iy[ok_y], ix[ok_x])]
    return out


def main():
    d, out = sys.argv[1], sys.argv[2]
    factors = [int(k) for k in sys.argv[3].split(",")]
    cal = int(sys.argv[4])
    betas = {"here": float(sys.argv[5]), "other": float(sys.argv[6])}
    os.makedirs(out, exist_ok=True)
    geom = json.load(open(os.path.join(d, "dem_base.json")))
    z = np.load(os.path.join(d, "dem_base.npy")).astype(np.float64)
    print(f"base DEM {z.shape}, {geom['mode']}, base factor {geom['base_factor']} of {geom['native_res_x']}; "
          f"a {A} b {B} fmin {FMIN} fT 1; factors {factors}; calibration factor {cal} ({mean_dx(geom, cal):.0f} m); "
          f"betas {betas}; DSTAR {DSTAR} m", flush=True)
    s_fine = slope_at(z, geom, 1)
    f_fine = fdepth(s_fine)
    s_cal = slope_at(z, geom, cal)
    f_cal = fdepth(s_cal)
    dx_cal = mean_dx(geom, cal)
    rows = []

    def fields(k):
        """f of every method at factor k (coarse shape)."""
        s_k = slope_at(z, geom, k)
        shape = s_k.shape
        out = {"M0 model grid": fdepth(s_k),
               "M1 calibration": upsample_center(f_cal, cal, k, shape)}
        for tag, beta in betas.items():
            out[f"M2 rescaled (beta {tag} {beta:.3f})"] = fdepth(s_k * (dx_cal / mean_dx(geom, k)) ** (-beta))
        Tm = block_mean(T_over_K(f_fine, DSTAR), k)[:shape[0], :shape[1]]
        out[f"M3 aggregated at {DSTAR:g} m"] = f_from_T(Tm, DSTAR)
        return out

    def report(label, k, fm, truthT):
        for name, f in fm.items():
            for dd in DEPTHS:
                T = T_over_K(f, dd)
                tr = truthT[dd]
                ok = np.isfinite(T) & np.isfinite(tr) & (tr > 0)
                r = np.log10(T[ok] / tr[ok])
                q = np.percentile(r, [10, 50, 90])
                rows.append(dict(test=label, factor=k, dx_m=round(mean_dx(geom, k), 2), method=name, depth_m=dd,
                                 cells=int(ok.sum()), log10_ratio_p10=q[0], log10_ratio_median=q[1],
                                 log10_ratio_p90=q[2], ratio_of_means=float(T[ok].mean() / tr[ok].mean()),
                                 f_median=float(np.median(f[np.isfinite(f)]))))
                print(f"{label} x{k} ({mean_dx(geom, k):.0f} m) {name:34s} d {dd:4.1f}: log10(T/T_truth) p10 {q[0]:+.3f} "
                      f"median {q[1]:+.3f} p90 {q[2]:+.3f}; ratio of means {T[ok].mean() / tr[ok].mean():.3f}; "
                      f"median f {np.median(f[np.isfinite(f)]):.2f} m", flush=True)

    for k in factors:
        fm = fields(k)
        shape = fm["M0 model grid"].shape
        truth = {dd: block_mean(T_over_K(f_fine, dd), k)[:shape[0], :shape[1]] for dd in DEPTHS}
        report("vs fine-aggregated truth", k, fm, truth)

    # consistency: the middle factor's T averaged to the largest factor, against the method at the largest factor
    if len(factors) >= 2:
        kf, kc = factors[-2], factors[-1]
        assert kc % kf == 0
        fm_f, fm_c = fields(kf), fields(kc)
        for name in fm_c:
            shape = fm_c[name].shape
            ref = {dd: block_mean(T_over_K(fm_f[name], dd), kc // kf)[:shape[0], :shape[1]] for dd in DEPTHS}
            report(f"consistency x{kf} averaged to x{kc}", kc, {name: fm_c[name]}, ref)

    with open(os.path.join(out, "methods.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}/methods.csv", flush=True)


if __name__ == "__main__":
    main()
