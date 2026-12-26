#!/usr/bin/env python3
"""Each coarse (3600/K cells per degree) Minneopa run against the K x K mean of the fine (3600) run it should reproduce.

The settled snapshot of each run (the last <stem>_<n>_<t>yr.tif) is the water table relative to the ground (wtd, m;
positive is water standing on the ground). Head h = ground + wtd. Compared on the coarse land cells (mask 1) whose
nine fine cells are all land: the coarse head against the mean of the nine fine heads (the coarse ground is the
gdalwarp average of the 1 m cells and the fine mean that of the same cells, to millimeters: minneopa_slope_variants.py
prints it). Also, over the same cells: the mean wtd, the share of land with the water table within 0.25 m of the
ground or above it (Fan et al.'s wetland), the share with standing water, and the same head comparison on the cells
where both the coarse and the fine mean water table are below ground (groundwater only, no lakes).

Usage: minneopa_compare_runs.py <coarse runs dir> <fine runs dir> <inputs 3600> <inputs coarse> [<K>, default 3]
"""
import glob, os, re, sys
import numpy as np
import rasterio


def last_snapshot(runs, stem):
    fs = [f for f in glob.glob(os.path.join(runs, f"{stem}_*yr.tif")) if re.search(rf"{stem}_\d+_[\d.]+yr\.tif$", f)]
    if not fs:
        return None, None
    f = max(fs, key=lambda p: int(re.search(r"_(\d+)_[\d.]+yr\.tif$", p).group(1)))
    with rasterio.open(f) as s:
        return s.read(1).astype(np.float64), os.path.basename(f)


def read(d, name):
    with rasterio.open(os.path.join(d, f"minneopa_{name}.tif")) as s:
        return s.read(1).astype(np.float64)


K = 3
SHAPE = None
OFF = 0   # fine rows by which the coarse grid's north edge lies north of the fine grid's (make_inputs.py anchors the SW)


def m3(a):
    """The K x K block means of a fine field on the coarse grid (NaN where the fine grid does not cover a block)."""
    a = np.vstack([np.full((OFF, a.shape[1]), np.nan), a]) if OFF >= 0 else a[-OFF:]
    ny, nx = a.shape[0] // K, a.shape[1] // K
    b = a[:ny * K, :nx * K].reshape(ny, K, nx, K).mean(axis=(1, 3))
    out = np.full(SHAPE, np.nan)
    my, mx = min(ny, SHAPE[0]), min(nx, SHAPE[1])
    out[:my, :mx] = b[:my, :mx]
    return out


def main():
    global K, SHAPE, OFF
    runs, fine_runs, in36, in12 = sys.argv[1:5]
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    z36, z12 = read(in36, "t0_topography"), read(in12, "t0_topography")
    SHAPE = z12.shape
    with rasterio.open(os.path.join(in36, "minneopa_t0_topography.tif")) as a, \
            rasterio.open(os.path.join(in12, "minneopa_t0_topography.tif")) as b:
        assert abs(a.transform.c - b.transform.c) < 1e-9, "the west edges differ"
        off = (b.transform.f - a.transform.f) * 3600
        assert abs(off - round(off)) < 1e-6, off
        OFF = int(round(off))
    print(f"the coarse grid's north edge lies {OFF} fine rows north of the fine grid's")
    mk36, mk12 = read(in36, "t0_mask"), read(in12, "t0_mask")
    both = (mk12 == 1) & (m3((mk36 == 1).astype(float)) == 1.0)
    print(f"cells compared: {int(both.sum())} coarse land cells whose {K * K} fine cells are land (K {K}) (coarse land {int((mk12 == 1).sum())})")
    fine = {}
    for stem in ("f_M0", "f_M1"):
        w, name = last_snapshot(fine_runs, stem)
        if w is not None:
            fine[stem] = (w, name)
    pairs = [("c_M0", "f_M0"), ("c_M1", "f_M1"), ("c_M2a", "f_M0"), ("c_M2b", "f_M0"), ("c_M3", "f_M0"), ("c_M4", "f_M0"),
             ("c_M1", "f_M0"), ("f_M1", "f_M0")]
    for f_stem, (w, name) in fine.items():
        mw = m3(w)[both]
        print(f"FINE {f_stem} ({name}) on the compared cells, KxK means: mean wtd {mw.mean():+.3f} m; share wtd > -0.25 m "
              f"{(m3((w > -0.25).astype(float))[both]).mean():.4f}; share standing water {(m3((w > 0).astype(float))[both]).mean():.4f}")
    for c, f in pairs:
        if f not in fine:
            continue
        wf = fine[f][0]
        if c.startswith("f_"):   # fine against fine, cell by cell
            if c not in fine:
                continue
            d = fine[c][0] - wf
            land = mk36 == 1
            print(f"{c} - {f} at 3600, cell by cell: median |d| {np.median(abs(d[land])):.4f} m, p90 {np.percentile(abs(d[land]), 90):.4f}, "
                  f"mean {d[land].mean():+.4f} m")
            continue
        wc, name = last_snapshot(runs, c)
        if wc is None:
            print(f"{c}: no snapshot")
            continue
        hc = (z12 + wc)[both]
        hf = m3(z36 + wf)[both]
        d = hc - hf
        gw = (wc[both] < 0) & (m3(wf)[both] < 0)
        dg = d[gw] if gw.any() else np.array([np.nan])   # no cell below ground in both: printed as nan
        print(f"{c} ({name}) vs {K}x{K} mean of {f}: head d = coarse - fine: median |d| {np.median(abs(d)):.4f} m, p90 "
              f"{np.percentile(abs(d), 90):.4f}, p99 {np.percentile(abs(d), 99):.4f}, mean {d.mean():+.4f} m | groundwater-only "
              f"{int(gw.sum())} cells: median |d| {np.median(abs(dg)):.4f}, p90 {np.percentile(abs(dg), 90):.4f}, mean {dg.mean():+.4f} m | "
              f"coarse mean wtd {wc[both].mean():+.3f} m (fine {m3(wf)[both].mean():+.3f}); share wtd > -0.25 m "
              f"{(wc[both] > -0.25).mean():.4f} (fine {(m3((wf > -0.25).astype(float))[both]).mean():.4f}); standing "
              f"{(wc[both] > 0).mean():.4f} (fine {(m3((wf > 0).astype(float))[both]).mean():.4f})")


if __name__ == "__main__":
    main()
