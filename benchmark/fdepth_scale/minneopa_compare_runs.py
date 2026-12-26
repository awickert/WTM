#!/usr/bin/env python3
"""Each coarse (1200 cells per degree) Minneopa run against the 3 x 3 mean of the fine (3600) run it should reproduce.

The settled snapshot of each run (the last <stem>_<n>_<t>yr.tif) is the water table relative to the ground (wtd, m;
positive is water standing on the ground). Head h = ground + wtd. Compared on the coarse land cells (mask 1) whose
nine fine cells are all land: the coarse head against the mean of the nine fine heads (the coarse ground is the
gdalwarp average of the 1 m cells and the fine mean that of the same cells, to millimeters: minneopa_slope_variants.py
prints it). Also, over the same cells: the mean wtd, the share of land with the water table within 0.25 m of the
ground or above it (Fan et al.'s wetland), the share with standing water, and the same head comparison on the cells
where both the coarse and the fine mean water table are below ground (groundwater only, no lakes).

Usage: minneopa_compare_runs.py <runs dir> <inputs 3600> <inputs 1200>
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


def m3(a):
    ny, nx = a.shape[0] // 3, a.shape[1] // 3
    return a[:ny * 3, :nx * 3].reshape(ny, 3, nx, 3).mean(axis=(1, 3))


def main():
    runs, in36, in12 = sys.argv[1:4]
    z36, z12 = read(in36, "t0_topography"), read(in12, "t0_topography")
    mk36, mk12 = read(in36, "t0_mask"), read(in12, "t0_mask")
    both = (mk12 == 1) & (m3((mk36 == 1).astype(float)) == 1.0)
    print(f"cells compared: {int(both.sum())} coarse land cells whose 9 fine cells are land (coarse land {int((mk12 == 1).sum())})")
    fine = {}
    for stem in ("f_M0", "f_M1"):
        w, name = last_snapshot(runs, stem)
        if w is not None:
            fine[stem] = (w, name)
    pairs = [("c_M0", "f_M0"), ("c_M1", "f_M1"), ("c_M2a", "f_M0"), ("c_M2b", "f_M0"), ("c_M3", "f_M0"), ("c_M4", "f_M0"),
             ("c_M1", "f_M0"), ("f_M1", "f_M0")]
    for f_stem, (w, name) in fine.items():
        mw = m3(w)[both]
        print(f"FINE {f_stem} ({name}) on the compared cells, 3x3 means: mean wtd {mw.mean():+.3f} m; share wtd > -0.25 m "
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
        dg = d[gw]
        print(f"{c} ({name}) vs 3x3 mean of {f}: head d = coarse - fine: median |d| {np.median(abs(d)):.4f} m, p90 "
              f"{np.percentile(abs(d), 90):.4f}, p99 {np.percentile(abs(d), 99):.4f}, mean {d.mean():+.4f} m | groundwater-only "
              f"{int(gw.sum())} cells: median |d| {np.median(abs(dg)):.4f}, p90 {np.percentile(abs(dg), 90):.4f}, mean {dg.mean():+.4f} m | "
              f"coarse mean wtd {wc[both].mean():+.3f} m (fine {m3(wf)[both].mean():+.3f}); share wtd > -0.25 m "
              f"{(wc[both] > -0.25).mean():.4f} (fine {(m3((wf > -0.25).astype(float))[both]).mean():.4f}); standing "
              f"{(wc[both] > 0).mean():.4f} (fine {(m3((wf > 0).astype(float))[both]).mean():.4f})")


if __name__ == "__main__":
    main()
