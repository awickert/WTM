#!/usr/bin/env python3
"""make_harmonic_start.py: A STARTING WATER TABLE FROM A HARMONIC SOLVE (Andy, 2026-12-26: "a set of planes connecting
all the pit cells ... a solution to Laplace with no source term"). A PROTOTYPE, to measure the start before the model
builds it (equilibrium-path; benchmark/minneopa/results.txt section 67).

The head h solves Laplace's equation on the land cells, with
  FIXED  the bottom of every pit: each flat of cells (8 neighbors, equal elevation) none of whose cells has a strictly
         lower LAND neighbor, at its elevation (every lake starts empty: the start from below), and every cell outside
         the mask at sea level (0 m), coupled to land only where both cells conduct (ksat > 0), as the model's faces
         are (the harmonic mean of the two transmissivities is zero where either is);
  FREE   every other land cell: sum over its 4 faces of G_face (h_n - h_c) = 0, with G_face the face's length over
         the distance between centers (dy/dx for east-west faces, dx/dy for north-south), the model's geometry with
         one uniform transmissivity and no recharge.
Then the table is wtd = min(h - z, 0) on land (where the plane runs above the ground it is clamped to the surface,
the saturated value) and 0 elsewhere.

Three steps, because the Agate environments split the libraries (rasterio in wtmtest, scipy in the anaconda module):
  prep  <mask.tif> <topo.tif> <ksat.tif | number> <work.npz>     (rasterio)
  solve <work.npz>                                                (scipy: a direct sparse solve; writes h into it)
  write <work.npz> <mask.tif> <out.tif>                           (rasterio; prints the checks)
The checks printed by `write`, each a count: the largest |discrete Laplacian| at a free cell (m; rounding), the free
cells whose head is below all of their 4 conducting neighbors, the land cells deeper than 8 m standing under all 4
neighbors' heads after the clamp (what the model's warning counts), the fixed cells and the clamped cells.
"""
import sys
from collections import deque

import numpy as np


def prep(mask_p, topo_p, ksat_a, out):
    import rasterio
    with rasterio.open(mask_p) as m:
        land = m.read(1) == 1
        tr = m.transform
    z = rasterio.open(topo_p).read(1).astype(np.float64)
    try:
        k = np.full(z.shape, float(ksat_a))
    except ValueError:
        k = rasterio.open(ksat_a).read(1).astype(np.float64)
    ny, nx = z.shape
    lat = tr.f + tr.e * ny / 2.0
    dy = abs(tr.e) * 111195.0
    dx = abs(tr.a) * 111195.0 * np.cos(np.radians(lat))
    # PITS: flats (8-connected, equal z) of land cells with no strictly lower land neighbor anywhere on the flat
    pit = np.zeros(z.shape, bool)
    seen = np.zeros(z.shape, bool)
    nb8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    has_lower = np.zeros(z.shape, bool)
    zp = np.pad(np.where(land, z, np.inf), 1, constant_values=np.inf)
    for dj, di in nb8:
        has_lower |= zp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx] < z
    has_lower &= land
    # a cell with no lower land neighbor that has an equal one belongs to a flat; follow the flat
    for j0, i0 in zip(*np.nonzero(land & ~has_lower)):
        if seen[j0, i0]:
            continue
        comp, q, lower = [], deque([(j0, i0)]), False
        seen[j0, i0] = True
        while q:
            j, i = q.popleft()
            comp.append((j, i))
            lower |= has_lower[j, i]
            for dj, di in nb8:
                jj, ii = j + dj, i + di
                if 0 <= jj < ny and 0 <= ii < nx and land[jj, ii] and not seen[jj, ii] and z[jj, ii] == z[j, i]:
                    seen[jj, ii] = True
                    q.append((jj, ii))
        if not lower:
            for j, i in comp:
                pit[j, i] = True
    np.savez(out, z=z, land=land, k=k, pit=pit, dx=dx, dy=dy)
    print(f"prep: {ny} x {nx}, land {int(land.sum())}, pit cells {int(pit.sum())}, dx {dx:.2f} m dy {dy:.2f} m")


def solve(work):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    d = dict(np.load(work))
    z, land, k, pit, dx, dy = d["z"], d["land"], d["k"], d["pit"], float(d["dx"]), float(d["dy"])
    ny, nx = z.shape
    free = land & ~pit
    fixed_val = np.where(pit, z, 0.0)              # pits at their bottom; outside the mask at sea level
    idx = -np.ones(z.shape, np.int64)
    idx[free] = np.arange(int(free.sum()))
    rows, cols, vals = [], [], []
    b = np.zeros(int(free.sum()))
    diag = np.zeros(int(free.sum()))
    for dj, di, g in ((0, 1, dy / dx), (0, -1, dy / dx), (1, 0, dx / dy), (-1, 0, dx / dy)):
        jj, ii = np.nonzero(free)
        nj, ni = jj + dj, ii + di
        inside = (nj >= 0) & (nj < ny) & (ni >= 0) & (ni < nx)
        jj, ii, nj, ni = jj[inside], ii[inside], nj[inside], ni[inside]
        cond = (k[jj, ii] > 0) & (k[nj, ni] > 0)
        jj, ii, nj, ni = jj[cond], ii[cond], nj[cond], ni[cond]
        r = idx[jj, ii]
        np.add.at(diag, r, g)
        nfree = free[nj, ni]
        rows.append(r[nfree]); cols.append(idx[nj[nfree], ni[nfree]]); vals.append(-g * np.ones(int(nfree.sum())))
        np.add.at(b, r[~nfree], g * fixed_val[nj[~nfree], ni[~nfree]])
    n = diag.size
    A = sp.csr_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))), shape=(n, n))
    floating = diag == 0.0
    if floating.any():
        print(f"solve: {int(floating.sum())} free cells with no conducting face (left at their pit-free mean)")
        A = A + sp.diags(floating.astype(float))
    h = spl.spsolve(A.tocsc(), b)
    H = np.where(free, 0.0, fixed_val)
    H[free] = h
    d["h"] = H
    np.savez(work, **d)
    print(f"solve: {n} free cells; head from {h.min():.3f} to {h.max():.3f} m")


def write(work, mask_p, out):
    import rasterio
    d = dict(np.load(work))
    z, land, k, pit, H, dx, dy = d["z"], d["land"], d["k"], d["pit"], d["h"], float(d["dx"]), float(d["dy"])
    free = land & ~pit
    ny, nx = z.shape
    # the discrete Laplacian at the free cells, and the free cells below all their conducting neighbors (before the clamp)
    lap = np.zeros(z.shape); below = np.ones(z.shape, bool); nn = np.zeros(z.shape, int)
    hp = np.pad(H, 1); kp = np.pad(k, 1)
    for dj, di, g in ((0, 1, dy / dx), (0, -1, dy / dx), (1, 0, dx / dy), (-1, 0, dx / dy)):
        hn = hp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]
        c = (k > 0) & (kp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx] > 0)
        lap += np.where(c, g * (hn - H), 0.0)
        below &= ~c | (H < hn)
        nn += c
    below &= nn > 0
    wtd = np.where(land, np.minimum(H - z, 0.0), 0.0)
    head = z + wtd
    hp2 = np.pad(np.where(land, head, np.inf), 1, constant_values=np.inf)
    under = land & (wtd < -8.0)
    for dj, di in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        under &= head < hp2[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]
    with rasterio.open(mask_p) as m:
        prof = m.profile
    prof.update(dtype="float64", count=1, nodata=None)
    with rasterio.open(out, "w", **prof) as o:
        o.write(wtd, 1)
    print(f"write: {out}; largest |Laplacian| at a free cell {np.abs(lap[free]).max():.3e} m; free cells below all "
          f"conducting neighbors {int((below & free).sum())}; land cells deeper than 8 m under all 4 neighbors after the "
          f"clamp {int(under.sum())}; fixed (pit) cells {int(pit.sum())}; clamped to the surface {int((land & (H > z)).sum())} "
          f"of {int(land.sum())}; wtd on land: min {wtd[land].min():.3f} median {np.median(wtd[land]):.3f} m")


if __name__ == "__main__":
    {"prep": prep, "solve": solve, "write": write}[sys.argv[1]](*sys.argv[2:])
