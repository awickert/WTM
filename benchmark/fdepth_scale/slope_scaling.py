#!/usr/bin/env python3
"""How terrain slope, and the e-folding depth WTM computes from it, change with grid size.

WTM's e-folding depth (src/irf.cpp:39-48, setup_fdepth) is Fan et al. (2013, Science, supplement eq. S7 and S8'):
    f = fT * max(a / (1 + b s), fmin),
with s the slope of the model's own grid as a tangent (benchmark/minneopa/make_inputs.py: np.hypot of np.gradient),
and fT the winter-temperature factor. Transmissivity below the 1.5 m soil (src/transient_groundwater.cpp:150-171) is
    T(d) = f K exp(-(d - 1.5) / f),  d > 1.5 m the depth of the water table,
and above it T = K (1.5 - d + f). Here T is reported per unit K (in m), at the depths DEPTHS.

The DEM is coarsened by TRUE BLOCK AVERAGES of its own cells (a coarse cell is the plain mean of the k x k fine cells
in it; a block with any missing cell is missing), in the DEM's own grid: no reprojection, so nothing but averaging
stands between two resolutions. Slope at every resolution is the model's: np.gradient (central differences, one-sided
at the edge of the data), hypot of the two components, in meters.

Usage:
  slope_scaling.py utm    <raster> <xmin> <ymin> <xmax> <ymax> <outdir> <stream factors> <base factor> <factors of base>
  slope_scaling.py lonlat <raster> <W>    <S>    <E>    <N>    <outdir> <stream factors> <base factor> <factors of base>
  e.g. Minneopa 1 m lidar: utm mosaic.vrt 380000 4870000 420000 4900000 out 1,2,5 10 1,3,9,27,100
  The stream factors are taken from the native raster in strips (statistics only); the base factor's DEM is kept
  (<outdir>/dem_base.npy, with its geometry in dem_base.json) and the factors of base are block averages of it.
Writes <outdir>/scaling.csv: one row per resolution. Numbers are printed as they are computed.
"""
import json, math, os, sys
import numpy as np
import rasterio
from rasterio.windows import from_bounds

A, B, FMIN = 200.0, 150.0, 2.0          # WTM's configured constants (config_fully_coupled.yaml; the Minneopa runs)
DEPTHS = (1.5, 5.0, 10.0, 20.0, 50.0)   # water-table depths [m] at which T/K is reported
R_EARTH = 6371000.0                     # the sphere of make_inputs.py
LOGBINS = np.linspace(-7.0, 1.0, 8001)  # log10(slope) histogram for streamed statistics (0.001 decade bins)


def fdepth(s, a=A, b=B, fmin=FMIN, fT=1.0):
    return fT * np.maximum(a / (1.0 + b * s), fmin)


def T_over_K(f, d):
    """WTM's depth-integrated transmissivity per unit K [m] at water-table depth d (> 0 below ground)."""
    if d > 1.5:
        return f * np.exp(-(d - 1.5) / f)
    return 1.5 - d + f


def block_mean(z, k):
    """Plain mean of k x k blocks; any NaN in a block makes it NaN. Trailing rows/columns that do not fill a block
    are dropped."""
    ny, nx = (z.shape[0] // k) * k, (z.shape[1] // k) * k
    return z[:ny, :nx].reshape(ny // k, k, nx // k, k).mean(axis=(1, 3))


def slope_of(z, dy, dx):
    """The model's slope: hypot of np.gradient, dy scalar [m], dx scalar or per-row column [m]."""
    gy = np.gradient(z, axis=0) / dy
    gx = np.gradient(z, axis=1) / (dx if np.isscalar(dx) else dx[:, None])
    return np.hypot(gx, gy)


class Acc:
    """Streamed statistics of slope, f and T over the valid cells."""

    def __init__(self):
        self.n = 0
        self.zero = 0
        self.hist = np.zeros(len(LOGBINS) - 1, dtype=np.int64)
        self.s_sum = 0.0
        self.f_sum = 0.0
        self.T_sum = np.zeros(len(DEPTHS))

    def add(self, s):
        s = s[np.isfinite(s)].astype(np.float64)
        self.n += s.size
        self.zero += int((s == 0).sum())
        self.s_sum += s.sum()
        h, _ = np.histogram(np.log10(np.maximum(s, 1e-7)), LOGBINS)
        self.hist += h
        f = fdepth(s)
        self.f_sum += f.sum()
        for i, d in enumerate(DEPTHS):
            self.T_sum[i] += T_over_K(f, d).sum()

    def percentile(self, p):
        c = np.cumsum(self.hist)
        i = np.searchsorted(c, p / 100.0 * c[-1])
        return 10 ** (0.5 * (LOGBINS[i] + LOGBINS[i + 1]))


def row(label, dx_m, dy_m, n, s_mean, pct, f_mean, f_of_median, T_means):
    return dict(resolution=label, dx_m=round(dx_m, 3), dy_m=round(dy_m, 3), cells=n, slope_mean=s_mean,
                slope_p10=pct[10], slope_p25=pct[25], slope_median=pct[50], slope_p75=pct[75], slope_p90=pct[90],
                slope_p99=pct[99], f_mean=f_mean, f_of_median_slope=f_of_median,
                **{f"TK_mean_d{d:g}": t for d, t in zip(DEPTHS, T_means)})


def main():
    mode, path = sys.argv[1], sys.argv[2]
    x0, y0, x1, y1 = map(float, sys.argv[3:7])
    out = sys.argv[7]
    stream = [int(k) for k in sys.argv[8].split(",") if k]
    base = int(sys.argv[9])
    of_base = [int(k) for k in sys.argv[10].split(",")]
    os.makedirs(out, exist_ok=True)
    print(f"constants a {A}, b {B}, fmin {FMIN}, fT 1 (temperature not applied); depths {DEPTHS} m; raster {path}; "
          f"box {x0} {y0} {x1} {y1}; mode {mode}", flush=True)
    rows = []
    with rasterio.open(path) as src:
        win = from_bounds(x0, y0, x1, y1, src.transform).round_offsets().round_lengths()
        H, W = int(win.height), int(win.width)
        res_x, res_y = src.transform.a, -src.transform.e
        top = src.transform.f + win.row_off * src.transform.e      # y (or latitude) of the window's top edge
        left = src.transform.c + win.col_off * src.transform.a
        nod = src.nodata
        print(f"window {H} x {W} cells of {res_x} x {res_y}, top-left {left} {top}", flush=True)

        def dxdy(k, nrows, row0):
            """Cell size [m] of factor k: dy scalar, dx scalar (utm) or per row (lonlat), rows from row0 (coarse)."""
            if mode == "utm":
                return k * res_y, k * res_x
            dy = math.radians(k * res_y) * R_EARTH
            lat = top - (row0 + np.arange(nrows) + 0.5) * k * res_y
            return dy, math.radians(k * res_x) * R_EARTH * np.cos(np.radians(lat))

        # ---- streamed pass: the native raster in strips; statistics for the stream factors; the base DEM kept
        L = 1
        for k in stream + [base]:
            L = L * k // math.gcd(L, k)
        strip = max(L, (int(os.environ.get('STRIP_ROWS', 2000)) // L) * L)
        accs = {k: Acc() for k in stream}
        prev_last = {k: None for k in stream}   # the last coarse row of the previous strip, for the gradient
        pending = {k: None for k in stream}     # the strip's coarse rows, held until the next strip's first row
        base_rows = []
        nW = (W // L) * L
        for r0 in range(0, (H // L) * L, strip):
            h = min(strip, (H // L) * L - r0)
            z = src.read(1, window=((win.row_off + r0, win.row_off + r0 + h), (win.col_off, win.col_off + nW)))
            z = z.astype(np.float64)
            if nod is not None:
                z[z == nod] = np.nan
            z[~np.isfinite(z)] = np.nan
            base_rows.append(block_mean(z, base).astype(np.float32))
            for k in stream:
                c = z if k == 1 else block_mean(z, k)
                # rows of this strip, with the neighbor rows on each side, so the gradient across strips is central
                held = pending[k]
                if held is not None:
                    stack = np.vstack(([prev_last[k]] if prev_last[k] is not None else []) + [held, c[:1]])
                    first = 1 if prev_last[k] is not None else 0
                    rr0 = (r0 // k) - held.shape[0] - first
                    dy, dx = dxdy(k, stack.shape[0], rr0)
                    s = slope_of(stack, dy, dx)[first:first + held.shape[0]]
                    accs[k].add(s)
                    prev_last[k] = held[-1]
                pending[k] = c
            del z
            print(f"  strip rows {r0}-{r0 + h} of {H}", flush=True)
        for k in stream:   # the last strip: one-sided at the bottom edge of the data
            held = pending[k]
            first = 1 if prev_last[k] is not None else 0
            stack = np.vstack(([prev_last[k]] if first else []) + [held])
            rr0 = (H // L) * L // k - held.shape[0] - first
            dy, dx = dxdy(k, stack.shape[0], rr0)
            accs[k].add(slope_of(stack, dy, dx)[first:])
            a = accs[k]
            pct = {p: a.percentile(p) for p in (10, 25, 50, 75, 90, 99)}
            dy, dx = dxdy(k, 1, (H // 2) // k)
            dxm = dx if np.isscalar(dx) else float(dx[0])
            rows.append(row(f"native x{k}", dxm, dy, a.n, a.s_sum / a.n, pct, a.f_sum / a.n,
                            float(fdepth(pct[50])), a.T_sum / a.n))
            print(f"STREAM x{k}: {dxm:.2f} x {dy:.2f} m, {a.n} cells, zero slope {a.zero}; slope mean {a.s_sum / a.n:.5f}, "
                  f"median {pct[50]:.5f} (histogram, 0.001-decade bins), p90 {pct[90]:.5f}; f mean {a.f_sum / a.n:.3f} m",
                  flush=True)

    zb = np.vstack(base_rows)
    np.save(os.path.join(out, "dem_base.npy"), zb)
    geom = dict(mode=mode, base_factor=base, native_res_x=res_x, native_res_y=res_y, left=left, top=top,
                shape=list(zb.shape), source=path)
    json.dump(geom, open(os.path.join(out, "dem_base.json"), "w"), indent=1)
    print(f"base DEM: factor {base}, {zb.shape}, valid {np.isfinite(zb).sum()} cells -> {out}/dem_base.npy", flush=True)

    for k in of_base:
        zc = zb.astype(np.float64) if k == 1 else block_mean(zb.astype(np.float64), k)
        dy, dx = dxdy(base * k, zc.shape[0], 0)
        s = slope_of(zc, dy, dx)
        v = s[np.isfinite(s)]
        f = fdepth(v)
        pct = {p: float(np.percentile(v, p)) for p in (10, 25, 50, 75, 90, 99)}
        dxm = dx if np.isscalar(dx) else float(np.median(dx))
        rows.append(row(f"native x{base * k}", dxm, dy, v.size, float(v.mean()), pct, float(f.mean()),
                        float(fdepth(pct[50])), [float(T_over_K(f, d).mean()) for d in DEPTHS]))
        print(f"BASE x{k} (native x{base * k}): {dxm:.2f} x {dy:.2f} m, {v.size} cells; slope mean {v.mean():.5f}, "
              f"median {pct[50]:.5f}, p90 {pct[90]:.5f}; f mean {f.mean():.3f} m", flush=True)

    import csv
    with open(os.path.join(out, "scaling.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["dy_m"]):
            w.writerow(r)
    print(f"wrote {out}/scaling.csv", flush=True)


if __name__ == "__main__":
    main()
