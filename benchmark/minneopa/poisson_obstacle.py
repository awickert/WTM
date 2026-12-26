#!/usr/bin/env python3
"""THE POISSON-OBSTACLE START: the water table as a boundary-value problem (Andy Wickert, 2026-12-26: "know where the water
level is in the lakes, and then solve Laplace's equation with a precipitation minus evapotranspiration source term
everywhere"; details PROPOSALS).

THE PROBLEM, on the land cells, steady:  sum over faces of e G (h_c - h_n) = (P - ET) A_c, with
  P, ET     the inputs' precipitation and evaporation rasters, m/yr (src/irf.cpp reads both in m/yr), as a rate over the
            cell, divided by 31536000 s (the model's seconds_in_a_year, src/irf.cpp:36); the surface value of ET
            everywhere: the model's ET falls off with depth (evaporation.extinction_depth), which this leaves out.
  T         the model's depthIntegratedTransmissivity (src/transient_groundwater.cpp, the piecewise Fan form):
            ksat (shallow + f + wtd) for -1.5 <= wtd (wtd > 0 as wtd = 0), f ksat exp((wtd + 1.5) / f) below, shallow 1.5 m;
            f from src/irf.cpp setup_fdepth: max(a / (1 + b slope), fmin), times min(1, 1.5 + 0.1 Twinter) for -14 <= Twinter
            <= -5 and max(0.05, 0.17 + 0.005 Twinter) below -14; a, b, fmin = 200, 150, 2 (benchmark/red_lakes/config.yaml,
            transmissivity.fdepth); ksat the horizontal_ksat raster, m/s.
  e         the face's harmonic mean 2 / (1/T_c + 1/T_n), as the model assembles it.
  G, A      the model's (src/grid_geometry.cpp): N-S size ns = R dlat; a row's E-W size the mean of its two edges'
            R dlon cos(lat); A = ns * that; G = ns / (row's E-W size) across an E-W face and (shared edge's E-W length) / ns
            across a N-S face; R 6371000 m.
  the outlet  a fixed head at its ground, through a face of conductance harmonic(T_c, T_c at wtd 0) (the model's ghost);
            a coast would be 0. The rest of the outline is closed (catchment boundary, no flow).
  h <= cap  the OBSTACLE: cap = the ground (variant poisson_ground) or, in a closed depression, its spill level when every
            depression is full (variant poisson_spill: the fill of depression_laplace.py's flood from the exits, read from
            its start_full.tif as ground + that start). A cell at its cap is held there and SEEPS: what the balance leaves
            over leaves at the surface. Solved by active-set iterations of the linear solve: (1) solve with the held cells
            fixed; (2) hold every free cell above its cap; release every held cell whose seepage is negative (it would take
            water in from the surface); (3) repeat to no change. Started from every leaf's pit held (leaf.i32), so every land
            piece has a fixed point at the first solve; a land piece (four neighbors) with neither outlet nor pit is held at
            its cap throughout (counted).
  T(h)      first at the surface (wtd 0) everywhere, then PICARD updates: T from the last solution's wtd, the active set
            solved again; how far h moves at each update is printed.
OUTPUT start_<variant>.tif, the model's initial water table (wtd = h - ground, positive upwards; > 0 standing water, only in
poisson_spill), float64 on the topography's grid, 0 off the land.
    python3 poisson_obstacle.py --inputs <dir> --network <dir with leaf.i32> --starts <dir with start_full.tif> --out <dir>
        [--picard 3]
"""
import argparse, os, time
import numpy as np, rasterio
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

R_EARTH, SHALLOW, SEC_YR = 6371000.0, 1.5, 31536000.0
FD_A, FD_B, FD_FMIN = 200.0, 150.0, 2.0
ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True)
ap.add_argument("--network", required=True)
ap.add_argument("--starts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--picard", type=int, default=3)
a = ap.parse_args()
T0 = time.time()
rd = lambda n: rasterio.open(os.path.join(a.inputs, f"minneopa_{n}.tif")).read(1).astype(np.float64)
print("POISSON inputs and their roles:")
for n, role in [("t0_topography", "the ground: the cap, wtd"), ("t0_mask", "land 1 (solved), outlet 2 (fixed head), sea 0 (head 0), "
                 "no data (closed)"), ("t0_precipitation", "P, m/yr"), ("t0_evaporation", "ET, m/yr (at the surface)"),
                ("horizontal_ksat", "ksat, m/s"), ("t0_slope", "f"), ("t0_winter_temperature", "f")]:
    print(f"  {os.path.join(a.inputs, f'minneopa_{n}.tif')}: {role}")
print(f"  {os.path.join(a.network, 'leaf.i32')}: the pits held at the first solve")
print(f"  {os.path.join(a.starts, 'start_full.tif')}: the spill levels (poisson_spill)")
with rasterio.open(os.path.join(a.inputs, "minneopa_t0_topography.tif")) as s:
    prof, t = s.profile, s.transform
Z = rd("t0_topography").astype(np.float32).astype(np.float64)
M = rd("t0_mask")
P, ET, KS, SL, TW = rd("t0_precipitation"), rd("t0_evaporation"), rd("horizontal_ksat"), rd("t0_slope"), rd("t0_winter_temperature")
FULL = rasterio.open(os.path.join(a.starts, "start_full.tif")).read(1).astype(np.float64)
ny, nx = Z.shape
LEAF = np.fromfile(os.path.join(a.network, "leaf.i32"), dtype=np.int32).reshape(ny, nx)
land = M == 1
ys, xs = np.nonzero(land)
n = len(ys)
idx = -np.ones((ny, nx), np.int64)
idx[ys, xs] = np.arange(n)

# geometry, src/grid_geometry.cpp
mpd = R_EARTH * np.pi / 180.0
ns = mpd * abs(t.e)
lat_line = t.f + np.arange(ny + 1) * t.e                    # line k, k cells down from the north edge
ew_edge = mpd * abs(t.a) * np.cos(np.radians(lat_line))
ew_row = 0.5 * (ew_edge[:-1] + ew_edge[1:])
area_row = ns * ew_row
geom_ew = ns / ew_row
A = area_row[ys]

# f and T, src/irf.cpp and src/transient_groundwater.cpp
f0 = np.maximum(FD_A / (1 + FD_B * SL), FD_FMIN)
f = np.where(TW > -5, f0, np.where(TW < -14, f0 * np.maximum(0.05, 0.17 + 0.005 * TW), f0 * np.minimum(1.0, 1.5 + 0.1 * TW)))
f, ks, z = f[ys, xs], KS[ys, xs], Z[ys, xs]


def T_of(w):
    w = np.minimum(w, 0.0)
    return np.where(w < -SHALLOW, f * ks * np.exp((w + SHALLOW) / f), ks * (w + SHALLOW + f))


Q = (P - ET)[ys, xs] / SEC_YR * A        # m^3/s into each cell
print(f"POISSON land {n} cells, {A.sum() / 1e6:.3f} km^2; P - ET {np.unique((P - ET)[land])[:5]} m/yr (first values), "
      f"total {Q.sum():.4f} m^3/s; f {f.min():.3f} to {f.max():.3f} m (median {np.median(f):.3f}); T at the surface "
      f"{T_of(np.zeros(n)).min():.3e} to {T_of(np.zeros(n)).max():.3e} m^2/s")

# faces: land-land (c, b, G), and to the outlet / sea (c, G, level)
fc, fb, fG = [], [], []
right = (xs + 1 < nx)
b = np.full(n, -1); b[right] = idx[ys[right], xs[right] + 1]
k = b >= 0
fc.append(np.nonzero(k)[0]); fb.append(b[k]); fG.append(geom_ew[ys[k]])
down = (ys + 1 < ny)
b = np.full(n, -1); b[down] = idx[ys[down] + 1, xs[down]]
k = b >= 0
fc.append(np.nonzero(k)[0]); fb.append(b[k]); fG.append(ew_edge[ys[k] + 1] / ns)
fc, fb, fG = np.concatenate(fc), np.concatenate(fb), np.concatenate(fG)
oc, oG, olev = [], [], []
for dyo, dxo in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
    yy, xx = ys + dyo, xs + dxo
    ok = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
    for c in np.nonzero(ok)[0]:
        mm = M[yy[c], xx[c]]
        if mm in (0, 2):
            G = geom_ew[ys[c]] if dyo == 0 else (ew_edge[ys[c] + 1] if dyo == 1 else ew_edge[ys[c]]) / ns
            oc.append(c); oG.append(G); olev.append(Z[yy[c], xx[c]] if mm == 2 else 0.0)
oc, oG, olev = np.array(oc), np.array(oG), np.array(olev)
print(f"POISSON faces: {len(fc)} between land cells, {len(oc)} to the outlet or sea (levels {olev})")
ncomp, comp = connected_components(sparse.coo_matrix((np.ones(len(fc)), (fc, fb)), shape=(n, n)), directed=False)
leaf = LEAF[ys, xs]
o = np.lexsort((np.arange(n), z, leaf))
first = np.ones(n, bool); first[1:] = leaf[o][1:] != leaf[o][:-1]
pit = o[first & (leaf[o] >= 0)]
seeded = np.zeros(ncomp, bool); seeded[comp[pit]] = True; seeded[comp[oc]] = True
lone = ~seeded[comp]
print(f"POISSON pits {len(pit)}; land pieces {ncomp}, cells in pieces with neither pit nor outlet {lone.sum()} (held at the cap)")


def operator(T):
    e = 2.0 / (1.0 / T[fc] + 1.0 / T[fb]) * fG
    eo = 2.0 / (1.0 / T[oc] + 1.0 / T_of(np.zeros(n))[oc]) * oG
    L = sparse.coo_matrix((np.r_[-e, -e], (np.r_[fc, fb], np.r_[fb, fc])), shape=(n, n)).tocsr()
    d = np.bincount(fc, e, n) + np.bincount(fb, e, n) + np.bincount(oc, eo, n)
    L = L + sparse.diags(d)
    rhs = Q + np.bincount(oc, eo * olev, n)
    return L.tocsr(), rhs


def active_set(T, cap, held0):
    L, rhs = operator(T)
    held = held0 | lone
    t1, its = time.time(), 0
    while True:
        its += 1
        free = np.nonzero(~held)[0]
        hh = np.nonzero(held)[0]
        h = cap.copy()
        Lff = L[free][:, free]
        h[free] = spsolve(Lff.tocsc(), rhs[free] - L[free][:, hh] @ cap[hh])
        seep = rhs - L @ h               # what leaves at the surface; 0 at a free cell
        add = (~held) & (h > cap + 1e-9)
        rel = held & ~lone & (seep < -1e-12 * abs(Q).max())
        print(f"    active set {its}: held {held.sum()}, above the cap {add.sum()} (max {np.max(h - cap):.3e} m), "
              f"seeping inwards {rel.sum()}; seepage {seep[held].sum():.4f} m^3/s, the rest of P - ET (to the outlet) "
              f"{Q.sum() - seep[held].sum():.4f} m^3/s")
        if not add.any() and not rel.any():
            break
        if its >= 100:
            print("    ACTIVE SET STOPPED AT 100 ITERATIONS, not converged")
            break
        held = (held | add) & ~rel
    return h, held, its, time.time() - t1


fill = Z[ys, xs] + np.maximum(FULL[ys, xs], 0.0)


def write(name, arr):
    p = dict(prof); p.update(dtype="float64", nodata=None, count=1, compress="deflate")
    r = np.zeros((ny, nx)); r[ys, xs] = arr
    with rasterio.open(os.path.join(a.out, name), "w", **p) as d:
        d.write(r, 1)


held0 = np.zeros(n, bool); held0[pit] = True
for var, cap in (("poisson_ground", z), ("poisson_spill", fill)):
    print(f"POISSON {var}: cap = {'the ground' if var.endswith('ground') else 'the spill level of a full depression, else the ground'}; "
          f"cells where the cap is above the ground {(cap > z + 1e-9).sum()}")
    T = T_of(np.zeros(n))
    h, held, its, secs = active_set(T, cap, held0)
    print(f"POISSON {var} T at the surface: {its} active-set iterations, {secs:.1f} s; held at the cap {held.sum()}; "
          f"wtd mean {np.mean(h - z):+.3f} m, min {np.min(h - z):+.3f} m")
    for p_ in range(1, a.picard + 1):
        T = T_of(h - z)
        h2, held, its, secs = active_set(T, cap, held)
        dh = np.abs(h2 - h)
        print(f"POISSON {var} Picard {p_}: {its} active-set iterations, {secs:.1f} s; h moved median {np.median(dh):.3e} m, "
              f"max {dh.max():.3e} m, cells over 1 cm {(dh > 0.01).sum()}; held {held.sum()}; wtd mean {np.mean(h2 - z):+.3f} m, "
              f"min {np.min(h2 - z):+.3f} m")
        h = h2
    write(f"start_{var}.tif", h - z)
    w = h - z
    print(f"POISSON {var} written: standing water at {(w > 0).sum()} cells, at the ground {(np.abs(w) <= 1e-9).sum()}, "
          f"below {(w < -1e-9).sum()}; depth below ground mean {np.mean(np.maximum(-w, 0)):.3f} m, max {np.max(-w):.3f} m")
print(f"POISSON done in {time.time() - T0:.0f} s")
