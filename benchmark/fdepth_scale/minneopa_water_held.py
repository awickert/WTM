#!/usr/bin/env python3
"""Water-table elevation and water held, a coarse Minneopa run against the K x K means of a fine one, and WHERE they part.

WATER HELD is the model's own: per cell V(wtd) = storedVolume (src/update_effective_storativity.hpp:58), with the
surface taper of the fully coupled model (src/WTM.cpp:411 sets it from the model line; L = smoothing.storativity_surface
of the run's config): porosity * wtd below -L, a quadratic blend to the surface, 0.5 L (1 - porosity) + wtd above
(standing water counts in full). Cell areas as src/grid_geometry.cpp:120-128 (N-S size times the mean of the
cell's two E-W edges, sphere of 6,371,000 m). The sum over the run's cells is ComputeStoredVolume (src/irf.cpp:478);
with the water in transit (column 29) it is column 14 of the run's log, the stored water of the books. Each run's
sum is checked against its own column 14 before anything is compared (IDENTITY line).

COMPARED: on the coarse land cells whose K x K fine cells are all land, area-weighted: the mean head (ground + wtd)
and the mean water held V. Also each run's whole-land total held per unit land area (its own land, its own books).
WHERE: the coarse minus fine difference of head and of V, by band, with each band's share of the total V difference:
  elevation of the coarse cell (quintiles of the compared cells' ground)
  relief within the block (max - min of the fine ground; terciles)
  standing water in the fine block (share of fine cells with wtd > 0: none, some, half or more)
  the coarse cell itself standing water or not

Usage: minneopa_water_held.py <coarse snapshot.tif> <coarse inputs> <coarse log.txt> <fine snapshot.tif> <fine inputs>
                              <fine log.txt> <K> [<storativity_surface L>, default 0.01] [label]
"""
import math, os, sys
import numpy as np
import rasterio

R = 6371000.0


def V(w, por, L):
    out = por * w
    mid = (w > -L) & (w <= 0)
    out = np.where(mid, por * w + (1 - por) * (w + L) ** 2 / (2 * L), out)
    return np.where(w > 0, 0.5 * L * (1 - por) + w, out)


def areas(t, shape):
    mpd = R * math.pi / 180.0
    ns = mpd * -t.e
    lat_n = t.f + np.arange(shape[0]) * t.e
    lat_s = lat_n + t.e
    ew = 0.5 * mpd * t.a * (np.cos(np.radians(lat_n)) + np.cos(np.radians(lat_s)))
    return np.repeat((ns * ew)[:, None], shape[1], axis=1)


def load(snap, inputs, log):
    with rasterio.open(snap) as s:
        w = s.read(1).astype(np.float64)
        t = s.transform
    rd = lambda n: rasterio.open(os.path.join(inputs, f"minneopa_{n}.tif")).read(1).astype(np.float64)
    z, mk, por = rd("t0_topography"), rd("t0_mask"), rd("porosity")
    rows = [l.split() for l in open(log) if l[:1].isdigit() and len(l.split()) > 20]
    col14, col29 = float(rows[-1][13]), float(rows[-1][28])
    return dict(w=w, z=z, mk=mk, por=por, A=areas(t, w.shape), t=t, col14=col14, col29=col29)


def identity(r, L, name):
    land = r["mk"] == 1
    for label, sel in (("land (mask 1)", land), ("land and outlet", r["mk"] >= 1), ("every cell", np.isfinite(r["w"]))):
        tot = float((V(r["w"], r["por"], L) * r["A"])[sel].sum())
        print(f"IDENTITY {name}: sum V A over {label} {tot:.6e} m3; log column 14 minus 29 {r['col14'] - r['col29']:.6e}; "
              f"relative {(tot - (r['col14'] - r['col29'])) / abs(r['col14'] - r['col29']):+.2e}")
    a = float(r["A"][land].sum())
    print(f"HELD {name}: books (column 14) {r['col14']:.6e} m3 over {a / 1e6:.3f} km2 land = {r['col14'] / a:+.5f} m of water; "
          f"mean head {float((r['z'] + r['w'])[land] @ r['A'][land]) / a:.4f} m; mean wtd {float(r['w'][land] @ r['A'][land]) / a:+.4f} m")


def main():
    cs, ci, cl, fs, fi, fl, K = sys.argv[1:8]
    K = int(K)
    L = float(sys.argv[8]) if len(sys.argv) > 8 else 0.01
    label = sys.argv[9] if len(sys.argv) > 9 else os.path.basename(cs)
    c, f = load(cs, ci, cl), load(fs, fi, fl)
    print(f"=== {label}: K {K}, L {L}")
    identity(c, L, "coarse")
    identity(f, L, "fine")
    ny, nx = min(c["w"].shape[0], f["w"].shape[0] // K), min(c["w"].shape[1], f["w"].shape[1] // K)
    off = (c["t"].f - f["t"].f) / -f["t"].e
    assert abs(off) < 1e-6, f"the grids' north edges differ by {off} fine rows"
    blk = lambda a: a[:ny * K, :nx * K].reshape(ny, K, nx, K)
    Af = blk(f["A"])
    wmean = lambda a: (blk(a) * Af).sum(axis=(1, 3)) / Af.sum(axis=(1, 3))
    landf = blk(f["mk"] == 1).all(axis=(1, 3))
    sel = (c["mk"][:ny, :nx] == 1) & landf
    Ac = c["A"][:ny, :nx][sel]
    hc = (c["z"] + c["w"])[:ny, :nx][sel]
    hf = wmean(f["z"] + f["w"])[sel]
    Vc = V(c["w"], c["por"], L)[:ny, :nx][sel]
    Vf = wmean(V(f["w"], f["por"], L))[sel]
    dh, dV = hc - hf, Vc - Vf
    am = lambda x: float(x @ Ac / Ac.sum())
    print(f"COMPARED {int(sel.sum())} cells, {Ac.sum() / 1e6:.3f} km2: mean head coarse - fine {am(dh):+.4f} m; mean water "
          f"held coarse - fine {am(dV):+.4f} m (coarse {am(Vc):+.4f}, fine {am(Vf):+.4f}); total held difference "
          f"{float(dV @ Ac):+.4e} m3")
    zc = c["z"][:ny, :nx][sel]
    relief = (blk(f["z"]).max(axis=(1, 3)) - blk(f["z"]).min(axis=(1, 3)))[sel]
    standf = blk((f["w"] > 0).astype(float)).mean(axis=(1, 3))[sel]
    standc = (c["w"][:ny, :nx] > 0)[sel]
    tot = float(dV @ Ac)
    def bands(name, edges, x):
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = (x >= lo) & (x < hi) if hi != edges[-1] else (x >= lo) & (x <= hi)
            if not b.any():
                continue
            ab = Ac[b]
            print(f"  BAND {name} [{lo:.4g}, {hi:.4g}]: {int(b.sum())} cells; head {float(dh[b] @ ab / ab.sum()):+.4f} m; "
                  f"held {float(dV[b] @ ab / ab.sum()):+.4f} m; share of the held difference {float(dV[b] @ ab) / tot:+.3f}; "
                  f"fine wtd {float((wmean(f['w'])[sel])[b] @ ab / ab.sum()):+.3f}, coarse wtd {float((c['w'][:ny, :nx][sel])[b] @ ab / ab.sum()):+.3f}")
    bands("elevation", list(np.quantile(zc, [0, .2, .4, .6, .8, 1])), zc)
    bands("relief in block", list(np.quantile(relief, [0, 1 / 3, 2 / 3, 1])), relief)
    bands("fine standing share", [0, 1e-9, 0.5, 1.0], standf)
    bands("coarse standing (0/1)", [0, 0.5, 1.0], standc.astype(float))


if __name__ == "__main__":
    main()
