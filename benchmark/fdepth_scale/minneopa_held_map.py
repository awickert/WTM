#!/usr/bin/env python3
"""Map of where a coarse Minneopa run parts from the fine one: head difference and water-held difference per coarse
cell (coarse minus the K x K area mean of fine, as minneopa_water_held.py), with the fine run's standing water and the
coarse grid's closed depressions (fill from the outlet, minneopa_depressions.py) outlined.

Usage: minneopa_held_map.py <coarse snap> <coarse inputs> <fine snap> <fine inputs> <K> <out.png> <title>
"""
import os, sys
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minneopa_water_held import V, areas  # noqa: E402
from minneopa_depressions import fill_from_outlet  # noqa: E402


def main():
    cs, ci, fs, fi, K, out, title = sys.argv[1:8]
    K = int(K)
    rd = lambda d, n: rasterio.open(os.path.join(d, f"minneopa_{n}.tif")).read(1).astype(np.float64)
    wc, wf = rasterio.open(cs).read(1).astype(float), rasterio.open(fs).read(1).astype(float)
    zc, zf, mc, mf = rd(ci, "t0_topography"), rd(fi, "t0_topography"), rd(ci, "t0_mask"), rd(fi, "t0_mask")
    pc, pf = rd(ci, "porosity"), rd(fi, "porosity")
    Af = areas(rasterio.open(fs).transform, wf.shape)
    ny, nx = min(wc.shape[0], wf.shape[0] // K), min(wc.shape[1], wf.shape[1] // K)
    blk = lambda a: a[:ny * K, :nx * K].reshape(ny, K, nx, K)
    wm = lambda a: (blk(a) * blk(Af)).sum(axis=(1, 3)) / blk(Af).sum(axis=(1, 3))
    sel = (mc[:ny, :nx] == 1) & blk(mf == 1).all(axis=(1, 3))
    dh = np.where(sel, (zc + wc)[:ny, :nx] - wm(zf + wf), np.nan)
    dV = np.where(sel, V(wc, pc, 0.01)[:ny, :nx] - wm(V(wf, pf, 0.01)), np.nan)
    filled, _ = fill_from_outlet(zc, mc == 1, mc == 2)
    dep = np.where(mc == 1, filled - zc, 0.0)[:ny, :nx] > 1e-3
    standf = blk((wf > 0) & (mf == 1)).mean(axis=(1, 3))
    fig, ax = plt.subplots(2, 1, figsize=(11, 8.5))
    for a, f, lab, lim in ((ax[0], dh, "head, coarse - fine (m)", 1.5), (ax[1], dV, "water held, coarse - fine (m)", 0.75)):
        im = a.imshow(f, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        a.contour(dep.astype(float), levels=[0.5], colors="k", linewidths=0.8)
        a.contour(standf, levels=[0.5], colors="g", linewidths=0.8)
        cb = fig.colorbar(im, ax=a, shrink=0.8)
        cb.set_label(lab, fontweight="bold")
        a.set_xticks([]); a.set_yticks([])
    ax[0].set_title(f"{title}\nblack: closed depressions of the coarse ground; green: half or more of the fine cells under standing water",
                    fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
