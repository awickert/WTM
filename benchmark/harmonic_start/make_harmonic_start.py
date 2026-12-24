#!/usr/bin/env python3
"""make_harmonic_start.py: STARTING WATER TABLES FROM ELLIPTIC SOLVES, a ladder of three (Andy, 2026-12-26: "a set of
planes connecting all the pit cells ... a solution to Laplace with no source term"; and "Where we know lake shoreline
positions, we can solve Laplace's equation for those + recharge (source) with Ksat structure to compute water tables
rapidly"). PROTOTYPES, to measure the starts before the model builds any of them (equilibrium-path;
benchmark/minneopa/results.txt section 67).

  laplace           (a) Laplace's equation on the land cells: no source, one uniform transmissivity, the head FIXED at
                    the bottom of every pit (each flat of cells, 8 neighbors, equal elevation, none of whose cells has
                    a strictly lower land neighbor: every lake starts empty, the start from below).
  poisson <lakes>   (b) the steady groundwater equation with the run's net recharge P - ET as the source and the model's
                    own transmissivity (the piecewise Fan T of src/transient_groundwater.cpp with the e-folding depth of
                    src/irf.cpp setup_fdepth) FROZEN at the table at the surface (wtd = 0): one linear solve.
  picard <lakes> <n>  (c) the same re-solved: the transmissivity and the evaporation (the line ramp to the extinction
                    depth, 8 m) taken from the last table, and the cells where the head reaches the ground held at the
                    ground for the next solve (seepage: the model's active set) and let go again where they would draw
                    water in; until no land cell moves 1 mm, or n solves.
  <lakes>  pit: the pits' bottoms fixed (every lake empty, from below); full: every cell of a closed depression fixed at
           the level that depression fills to before it spills (a priority flood from the cells beside the outside of
           the mask: every lake full to its sill, from above).
In every form: cells outside the mask are at sea level (0 m) and couple to land only where both cells conduct (ksat > 0:
the model's harmonic face mean of the transmissivity is zero where either is); face weights are the model's geometry,
the face's length over the distance between centers; the table written is wtd = min(h - z, 0) on land (the head
clamped to the ground, the saturated value) and 0 elsewhere.

Steps, because the Agate environments split the libraries (rasterio in wtmtest, scipy in the anaconda module):
  prep  <mask> <topo> <ksat tif | number> <slope> <winter temperature> <precipitation> <evaporation> <work.npz>
  solve <work.npz> laplace | poisson <pit|full> | picard <pit|full> <n>      (scipy; a direct sparse solve each time)
  write <work.npz> <mask.tif> <out.tif>    (rasterio; prints the checks for the head the last solve left)
The checks: the largest |discrete residual| at a free cell (m3/s for poisson and picard, m for laplace: rounding), the
free cells whose head is below all their conducting neighbors, the land cells deeper than 8 m under all 4 LAND
neighbors' heads after the clamp and not beside a cell outside the mask (what the model's warning counts), the fixed
cells and the clamped cells.
"""
import heapq
import sys
from collections import deque

import numpy as np

A_FD, B_FD, FMIN_FD = 200.0, 150.0, 2.0   # transmissivity.fdepth, the config defaults
EXT = 8.0                                 # evaporation.extinction_depth, the default
RELAX = float(__import__('os').environ.get('HARM_RELAX', '1.0'))   # picard: h <- RELAX h_new + (1 - RELAX) h_old (a PROPOSAL when < 1)
YR = 31536000.0
N4 = ((0, 1), (0, -1), (1, 0), (-1, 0))
N8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def T_fan(wtd, f, k):   # depthIntegratedTransmissivity (piecewise), g_T_bedrock 0
    shallow = 1.5
    return np.where(wtd < -shallow, f * k * np.exp((np.minimum(wtd, 0.0) + shallow) / f),
                    k * (np.minimum(wtd, 0.0) + shallow + f))


def prep(mask_p, topo_p, ksat_a, slope_p, temp_p, precip_p, evap_p, out):
    import rasterio
    with rasterio.open(mask_p) as m:
        land = m.read(1) == 1
        tr = m.transform
    rd = lambda p: rasterio.open(p).read(1).astype(np.float64)
    z = rd(topo_p)
    try:
        k = np.full(z.shape, float(ksat_a))
    except ValueError:
        k = rd(ksat_a)
    slope, temp, P, E = rd(slope_p), rd(temp_p), rd(precip_p), rd(evap_p)
    f = np.maximum(A_FD / (1.0 + B_FD * slope), FMIN_FD)
    f = np.where(temp > -5, f, np.where(temp < -14, f * np.maximum(0.05, 0.17 + 0.005 * temp), f * np.minimum(1.0, 1.5 + 0.1 * temp)))
    ny, nx = z.shape
    lat = tr.f + tr.e * ny / 2.0
    dy = abs(tr.e) * 111195.0
    dx = abs(tr.a) * 111195.0 * np.cos(np.radians(lat))
    # PITS: flats (8-connected, equal z) of land cells with no strictly lower land neighbor anywhere on the flat
    pit = np.zeros(z.shape, bool)
    seen = np.zeros(z.shape, bool)
    has_lower = np.zeros(z.shape, bool)
    zp = np.pad(np.where(land, z, np.inf), 1, constant_values=np.inf)
    for dj, di in N8:
        has_lower |= zp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx] < z
    has_lower &= land
    for j0, i0 in zip(*np.nonzero(land & ~has_lower)):
        if seen[j0, i0]:
            continue
        comp, q, lower = [], deque([(j0, i0)]), False
        seen[j0, i0] = True
        while q:
            j, i = q.popleft()
            comp.append((j, i))
            lower |= has_lower[j, i]
            for dj, di in N8:
                jj, ii = j + dj, i + di
                if 0 <= jj < ny and 0 <= ii < nx and land[jj, ii] and not seen[jj, ii] and z[jj, ii] == z[j, i]:
                    seen[jj, ii] = True
                    q.append((jj, ii))
        if not lower:
            for j, i in comp:
                pit[j, i] = True
    # FILLED: the level each land cell's water stands at with every depression full (priority flood, 8 neighbors,
    # from the land cells beside a cell outside the mask, or on the grid's edge, as the depression hierarchy drains)
    filled = np.where(land, np.inf, z)
    done = ~land.copy()
    heap = []
    landp = np.pad(land, 1, constant_values=False)
    edge = np.zeros(z.shape, bool)
    for dj, di in N8:
        edge |= ~landp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]
    edge &= land
    for j, i in zip(*np.nonzero(edge)):
        filled[j, i] = z[j, i]; done[j, i] = True
        heapq.heappush(heap, (z[j, i], j, i))
    while heap:
        lev, j, i = heapq.heappop(heap)
        for dj, di in N8:
            jj, ii = j + dj, i + di
            if 0 <= jj < ny and 0 <= ii < nx and not done[jj, ii]:
                done[jj, ii] = True
                filled[jj, ii] = max(z[jj, ii], lev)
                heapq.heappush(heap, (filled[jj, ii], jj, ii))
    np.savez(out, z=z, land=land, k=k, f=f, P=P / YR, E=E / YR, pit=pit, filled=filled, dx=dx, dy=dy)
    print(f"prep: {ny} x {nx}, land {int(land.sum())}, pit cells {int(pit.sum())}, cells under a full lake "
          f"{int((land & (filled > z)).sum())}, dx {dx:.2f} m dy {dy:.2f} m")


def assemble_solve(d, fixed, fixed_val, Tc, src, keep=None):
    """sum over faces G*Tface*(h_n - h_c) + src = 0 at free land cells; Tface = harmonic mean (0 where a side has
    ksat 0); fixed cells and cells outside the mask hold fixed_val. Returns h on the grid."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    z, land, k, dx, dy = d["z"], d["land"], d["k"], float(d["dx"]), float(d["dy"])
    ny, nx = z.shape
    free = land & ~fixed
    idx = -np.ones(z.shape, np.int64)
    n = int(free.sum())
    idx[free] = np.arange(n)
    rows, cols, vals = [], [], []
    b = src[free].copy()
    diag = np.zeros(n)
    jf, if_ = np.nonzero(free)
    for dj, di in N4:
        g = dy / dx if dj == 0 else dx / dy
        nj, ni = jf + dj, if_ + di
        inside = (nj >= 0) & (nj < ny) & (ni >= 0) & (ni < nx)
        jj, ii, nj, ni = jf[inside], if_[inside], nj[inside], ni[inside]
        cond = (k[jj, ii] > 0) & (k[nj, ni] > 0) & (Tc[jj, ii] > 0) & (Tc[nj, ni] > 0)
        jj, ii, nj, ni = jj[cond], ii[cond], nj[cond], ni[cond]
        w = g * 2.0 / (1.0 / Tc[jj, ii] + 1.0 / Tc[nj, ni])
        r = idx[jj, ii]
        np.add.at(diag, r, w)
        nfree = free[nj, ni]
        rows.append(r[nfree]); cols.append(idx[nj[nfree], ni[nfree]]); vals.append(-w[nfree])
        np.add.at(b, r[~nfree], w[~nfree] * fixed_val[nj[~nfree], ni[~nfree]])
    # A free cell with no conducting face (its transmissivity underflowed to 0 deep below the ground: the near-singular
    # operator of the Fan profile) keeps the head it had (keep), or the ground's if there is none; counted.
    floating = diag == 0.0
    diag[floating] = 1.0
    b[floating] = (keep if keep is not None else z)[free][floating]
    if floating.any():
        print(f"  {int(floating.sum())} free cells with no conducting face: held at their last head")
    A = sp.csr_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))), shape=(n, n))
    h = spl.spsolve(A.tocsc(), b)
    res = float(np.abs(A @ h - b).max()) if n else 0.0
    print(f"  linear solve: {n} unknowns, SuperLU (scipy spsolve, direct); largest |A h - b| {res:.3e}"
          f" (of largest |b| {float(np.abs(b).max()) if n else 0.0:.3e})")
    H = fixed_val.copy()
    H[free] = h
    return H


def solve(work, form, lakes="pit", nmax="1"):
    import time
    d = dict(np.load(work))
    z, land, k, f, P, E, pit, filled = (d[x] for x in ("z", "land", "k", "f", "P", "E", "pit", "filled"))
    area = float(d["dx"]) * float(d["dy"])
    if form == "laplace":
        lakes = "pit"
    lake = pit if lakes == "pit" else (land & (filled > z))
    lake_val = np.where(pit, z, 0.0) if lakes == "pit" else np.where(lake, filled, 0.0)
    fixed_val = np.where(lake, lake_val, 0.0)
    t0 = time.time()
    if form == "laplace":
        H = assemble_solve(d, lake, fixed_val, np.where(k > 0, 1.0, 0.0), np.zeros(z.shape))
        print(f"solve laplace: 1 solve, {time.time() - t0:.1f} s; head {H[land].min():.3f} to {H[land].max():.3f} m")
    else:
        wtd = np.zeros(z.shape)                     # (b): the reference state, the table at the surface
        seep = np.zeros(z.shape, bool)              # cells held at the ground (seepage)
        n = 1 if form == "poisson" else int(nmax)
        H = None
        for it in range(n):
            # outside the mask: the transmissivity of a table at the surface where the cell conducts, so that sea
            # level holds the coast as it does in the model (and in the Laplace form)
            Tc = np.where(land, T_fan(wtd, f, k), np.where(k > 0, T_fan(np.zeros(z.shape), f, k), 0.0))
            A = 1.0 if (form == "poisson" or it == 0) else np.clip(1.0 + wtd / EXT, 0.0, 1.0)
            src = np.where(land, (P - E * A) * area, 0.0)
            fx = lake | seep
            fv = np.where(lake, fixed_val, np.where(seep, z, 0.0))
            Hn = assemble_solve(d, fx, fv, Tc, src, keep=H)
            if H is not None and RELAX < 1.0:
                Hn = np.where(land & ~fx, RELAX * Hn + (1.0 - RELAX) * H, Hn)
            moved = np.abs(Hn - H)[land].max() if H is not None else np.inf
            H = Hn
            above = land & ~lake & (H > z)
            # a seepage cell is let go where, held at the ground, it would draw water in (the flux it sheds < 0)
            shed = np.zeros(z.shape)
            if seep.any():
                hp = np.pad(H, 1); Tp = np.pad(Tc, 1); kp = np.pad(k, 1)
                ny, nx = z.shape
                for dj, di in N4:
                    g = float(d["dy"]) / float(d["dx"]) if dj == 0 else float(d["dx"]) / float(d["dy"])
                    Tn = Tp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]
                    c = (k > 0) & (kp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx] > 0) & (Tc > 0) & (Tn > 0)
                    w = np.where(c, g * 2.0 / (1.0 / np.where(Tc > 0, Tc, 1.0) + 1.0 / np.where(Tn > 0, Tn, 1.0)), 0.0)
                    shed += w * (hp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx] - H)
                shed += src
            let_go = seep & (shed < 0.0)
            seep = (seep & ~let_go) | above
            H = np.where(land & ~lake, np.minimum(H, z), H)
            wtd = np.where(land, H - z, 0.0)
            print(f"solve {form} {lakes}: solve {it + 1}, {time.time() - t0:.1f} s; largest move of a land cell "
                  f"{moved:.3e} m; seepage cells {int(seep.sum())} (let go {int(let_go.sum())}, newly above {int(above.sum())})")
            if moved < 1e-3:
                break
    d["h"] = H
    d["form"] = form
    np.savez(work, **d)


def write(work, mask_p, out):
    import rasterio
    d = dict(np.load(work))
    z, land, k, pit, H, dx, dy = d["z"], d["land"], d["k"], d["pit"], d["h"], float(d["dx"]), float(d["dy"])
    free = land & ~pit & (H < z)
    ny, nx = z.shape
    below = np.ones(z.shape, bool); nn = np.zeros(z.shape, int)
    hp = np.pad(H, 1); kp = np.pad(k, 1)
    for dj, di in N4:
        hn = hp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]
        c = (k > 0) & (kp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx] > 0)
        below &= ~c | (H < hn)
        nn += c
    below &= nn > 0
    wtd = np.where(land, np.minimum(H - z, 0.0), 0.0)
    head = z + wtd
    hp2 = np.pad(np.where(land, head, np.inf), 1, constant_values=np.inf)
    landp = np.pad(land, 1, constant_values=False)
    under = land & (wtd < -EXT)
    for dj, di in N4:
        under &= (head < hp2[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]) & landp[1 + dj:1 + dj + ny, 1 + di:1 + di + nx]
    with rasterio.open(mask_p) as m:
        prof = m.profile
    prof.update(dtype="float64", count=1, nodata=None)
    with rasterio.open(out, "w", **prof) as o:
        o.write(wtd, 1)
    print(f"write: {out} ({d['form']}); free cells below all conducting neighbors {int((below & free).sum())}; land cells "
          f"deeper than {EXT:g} m under all 4 land neighbors, none outside the mask, after the clamp {int(under.sum())}; pit "
          f"cells {int(pit.sum())}; at or above the ground {int((land & (H >= z)).sum())} of {int(land.sum())}; wtd on land: "
          f"min {wtd[land].min():.3f} median {np.median(wtd[land]):.3f} m")


if __name__ == "__main__":
    {"prep": prep, "solve": solve, "write": write}[sys.argv[1]](*sys.argv[2:])
