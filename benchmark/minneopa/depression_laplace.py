#!/usr/bin/env python3
"""THE DEPRESSION LAPLACE: a starting water table from the topography alone (Andy Wickert, 2026-12-26; details PROPOSALS).

Andy's idea: take one point at every depression's pit cell; join them into a surface; where that surface stands above the
ground in a depression, empty the depression. It needs no precipitation or evapotranspiration, only the topography.

Two ways of joining the points are made here:
  laplace   the HARMONIC interpolation: laplacian(h) = 0 on the land, h fixed at the fixed points. With a uniform
            coefficient this is steady groundwater flow with uniform transmissivity and no recharge, every fixed point a
            constant head: the table such an aquifer would hold between its pits and streams. The faces are weighted by
            their length over the distance between the cell centers (E-W cells are narrower than N-S by cos(latitude)), so
            it is that flow on the real grid, not on a grid of squares. The catchment boundary is closed (no flow), as
            the model has it where the mask has an outlet.
  tri       the linear interpolation on the Delaunay triangulation of the same points (scipy LinearNDInterpolator, in
            meters east and north), the comparison variant; a land cell outside the triangulation's hull takes the
            value of its nearest fixed point (counted).
THE FIXED POINTS, each at its own ground (h = ground there):
  pit       of every leaf depression of the model's network (leaf.i32 from hierarchy_export.x), its lowest cell (of
            equal cells, the first in row order: the hierarchy's own pit cell may be another of a flat, PROPOSAL);
  outlet    the mask's outlet cell (mask 2), at its ground; a coast cell (mask 0) would be held at 0 (sea level);
  stream    (variants _s<A>km2all) a land cell whose upstream area is at least A km^2 under the routing that holds when
            every depression is full and spilling; (variants _s<A>km2) of those, only the cells no full depression floods
            (their ground is that water surface: the streams between the depressions, not the channels under their lakes).
            That routing is the model's flood (src/network_hierarchy.hpp hierarchy_of_network: eight neighbors, the lowest
            taken first and of equals the one added last, a cell drains to the cell that reaches it) started from the
            exits alone, not from the pits. The same flood started from the pits and the exits is checked against
            leaf.i32 (the cells' partition into leaves), so the reimplementation is the model's network up to ties.
THE CAP: h = min(h, ground) everywhere. A table above the ground outside depressions is cut to the ground; inside a
depression the lake is emptied (Andy: "we can empty the depressions"), which leaves the table at the ground on its sides
(his "walls of water") and no standing water anywhere. A cell of a land piece (four-neighbor) with no fixed point in it is
held at its ground (counted).

OUTPUT, in <out>: start_<variant>.tif, the model's run.initial_water_table: the water-table DEPTH wtd = h - ground,
positive upwards (src/irf.cpp; > 0 would be standing water; here every value is <= 0), float64 on the topography's grid,
0 off the land. Also fixed_<variant>.tif (1 pit, 2 stream, 0 none), upstream_area_km2.tif and flooded.tif (1 where a full
depression floods the cell).
VOLUME: the water a start lacks against the saturated start (wtd 0 everywhere), sum(porosity * (ground - h) * cell area),
the porosity raster as it is at the surface (no change with depth).
    python3 depression_laplace.py --inputs <inputs dir> --network <hierarchy_export.x out dir> --out <dir> [--streams 1,10]
"""
import argparse, heapq, os, sys, time
import numpy as np, rasterio
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

R_EARTH = 6371000.0   # m, for the cell sizes only
ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True)
ap.add_argument("--network", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--streams", default="1,10", help="upstream-area thresholds, km^2, comma separated (PROPOSALS)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
T0 = time.time()
rd = lambda n: os.path.join(a.inputs, n)
print("DEPLAP inputs and their roles:")
print(f"  {rd('minneopa_t0_topography.tif')}: the ground; the fixed points' heads; the cap; the routing")
print(f"  {rd('minneopa_t0_mask.tif')}: land (1, the cells solved for), outlet (2, a fixed head at its ground; the exit of the "
      f"routing), sea (0, head 0), no data (closed: no groundwater flow, no surface water)")
print(f"  {rd('minneopa_porosity.tif')}: the volume a start lacks against saturated only")
print(f"  {os.path.join(a.network, 'leaf.i32')}: the leaf depression of each land cell (hierarchy_export.x): the pits")
with rasterio.open(rd("minneopa_t0_topography.tif")) as s:
    Z, prof, t = s.read(1).astype(np.float64), s.profile, s.transform
with rasterio.open(rd("minneopa_t0_mask.tif")) as s:
    M = s.read(1)
with rasterio.open(rd("minneopa_porosity.tif")) as s:
    POR = s.read(1).astype(np.float64)
ny, nx = Z.shape
gx, gy = (int(v) for v in open(os.path.join(a.network, "grid.txt")).read().split())
assert (gx, gy) == (nx, ny), "the network is not on the topography's grid"
LEAF = np.fromfile(os.path.join(a.network, "leaf.i32"), dtype=np.int32).reshape(ny, nx)
land = M == 1
outlet = M == 2
sea = M == 0
print(f"DEPLAP grid {nx} x {ny}; land {land.sum()}, outlet cells {outlet.sum()}, sea cells {sea.sum()}")

# ---- geometry: cell sizes by row ----
lat = t.f + (np.arange(ny) + 0.5) * t.e
lat_face = t.f + (np.arange(ny + 1)) * t.e          # face j is the top of row j
dlon, dlat = np.radians(abs(t.a)), np.radians(abs(t.e))
dx = R_EARTH * dlon * np.cos(np.radians(lat))          # m, E-W width of row j
dxf = R_EARTH * dlon * np.cos(np.radians(lat_face))    # m, E-W length of the face between rows j-1 and j
dy = R_EARTH * dlat
AREA = np.repeat((dx * dy)[:, None], nx, axis=1)

# ---- the list of land cells, row by row ----
idx = -np.ones((ny, nx), np.int64)
ys, xs = np.nonzero(land)
n = len(ys)
idx[ys, xs] = np.arange(n)
z = Z[ys, xs]
zf32 = Z.astype(np.float32)[ys, xs].astype(np.float64)   # the network's elevations are float
OFF8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
nbr = [[] for _ in range(n)]
exit_level = np.full(n, np.nan)
for dyo, dxo in OFF8:
    yy, xx = ys + dyo, xs + dxo
    inside = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
    for c in np.nonzero(inside)[0]:
        y2, x2 = yy[c], xx[c]
        b = idx[y2, x2]
        if b >= 0:
            nbr[c].append(int(b))
        elif M[y2, x2] == 2:   # an exit at the outlet's ground
            lv = float(np.float32(Z[y2, x2]))
            exit_level[c] = lv if np.isnan(exit_level[c]) else min(exit_level[c], lv)
        elif M[y2, x2] == 0:   # a coast: an exit at sea level
            exit_level[c] = 0.0 if np.isnan(exit_level[c]) else min(exit_level[c], 0.0)
has_exit = ~np.isnan(exit_level)
print(f"DEPLAP land cells with an exit (beside the outlet or the sea): {has_exit.sum()}")


def flood(from_pits):
    """hierarchy_of_network's flood (src/network_hierarchy.hpp:118-220) on the list. Returns label (-1 the outside, else a
    depression number from 1), receiver (-1 none, -2 drains out), the order the cells were labeled in, and the fill level
    (the level of the water when every depression is full: max of the ground and the level of the cell that reached it)."""
    label = np.zeros(n, np.int64)       # 0 none yet
    OUT = -1
    recv = -np.ones(n, np.int64)
    fill = np.full(n, np.nan)
    order = []
    pq, cnt = [], 0
    if from_pits:
        for c in range(n):
            lower = has_exit[c] and exit_level[c] <= zf32[c]
            if not lower:
                for b in nbr[c]:
                    if zf32[b] < zf32[c]:
                        lower = True
                        break
            if not lower:
                cnt += 1
                heapq.heappush(pq, (zf32[c], -cnt, c))
    for c in np.nonzero(has_exit)[0]:
        cnt += 1
        heapq.heappush(pq, (exit_level[c], -cnt, n + int(c)))
    ndep = 0
    while pq:
        level, _, tk = heapq.heappop(pq)
        if tk >= n:
            c = tk - n
            if label[c] == 0:
                label[c], recv[c], fill[c] = OUT, -2, max(zf32[c], level)
                order.append(c)
                cnt += 1
                heapq.heappush(pq, (zf32[c], -cnt, c))
            continue
        c = tk
        if label[c] == 0:
            ndep += 1
            label[c], fill[c] = ndep, zf32[c]
            order.append(c)
        for b in nbr[c]:
            if label[b] == 0:
                label[b], recv[b], fill[b] = label[c], c, max(zf32[b], fill[c])
                order.append(b)
                cnt += 1
                heapq.heappush(pq, (zf32[b], -cnt, b))
    return label, recv, np.array(order), fill, ndep


# ---- check: the flood from the pits and the exits against the exported leaves ----
t1 = time.time()
lab, _, _, _, ndep = flood(True)
leaf = LEAF[ys, xs].astype(np.int64)
pairs, cnts = np.unique(np.stack([lab, leaf]), axis=1, return_counts=True)
same = len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))
best = {}   # each of my depressions: the count of its commonest leaf
for m_, k in zip(pairs[0], cnts):
    best[m_] = max(best.get(m_, 0), k)
differ = n - sum(best.values())
print(f"DEPLAP CHECK the flood from pits and exits (this script) against leaf.i32: {ndep} depressions here, "
      f"{len(np.unique(leaf[leaf >= 0]))} leaves there; cells in no depression here {(lab < 0).sum()}, in no leaf there "
      f"{(leaf < 0).sum()}; the partitions are {'THE SAME' if same else 'NOT the same'}; "
      f"cells off their depression's commonest leaf {differ} ({time.time() - t1:.1f} s)")

# ---- the pits: the lowest cell of each leaf ----
leaves = np.unique(leaf[leaf >= 0])
o = np.lexsort((np.arange(n), z, leaf))
first = np.ones(n, bool)
first[1:] = leaf[o][1:] != leaf[o][:-1]
pit = o[first & (leaf[o] >= 0)]
assert len(pit) == len(leaves)
print(f"DEPLAP pits: {len(pit)} (one per leaf), ground {z[pit].min():.3f} to {z[pit].max():.3f} m")

# ---- the routing with every depression full: from the exits alone ----
t1 = time.time()
lab0, recv0, order0, fill0, nd0 = flood(False)
assert nd0 == 0 and (lab0 == -1).all(), "a cell the exits do not reach"
acc = AREA[ys, xs].copy()
for c in order0[::-1]:
    r = recv0[c]
    if r >= 0:
        acc[r] += acc[c]
flooded = fill0 > zf32
print(f"DEPLAP routing with every depression full (flood from the exits): upstream area at the exits' cells "
      f"{acc[recv0 == -2].sum() / 1e6:.2f} km^2 of {AREA[ys, xs].sum() / 1e6:.2f} km^2 land; cells a full depression "
      f"floods {flooded.sum()} ({time.time() - t1:.1f} s)")


def put(v, fillv=0.0, dtype=np.float64):
    r = np.full((ny, nx), fillv, dtype)
    r[ys, xs] = v
    return r


def write(name, arr, dtype="float64"):
    p = dict(prof)
    p.update(dtype=dtype, nodata=None, count=1, compress="deflate")
    with rasterio.open(os.path.join(a.out, name), "w", **p) as d:
        d.write(arr.astype(dtype), 1)


write("upstream_area_km2.tif", put(acc / 1e6))
write("flooded.tif", put(flooded.astype(np.float64)), "float32")

# ---- the groundwater graph: four neighbors, faces weighted ----
oy, ox = np.nonzero(outlet)
sy, sx = np.nonzero(sea)
# nodes: land 0..n-1, outlet cells n.., sea cells beside land after them
extra = {}
for y, x in zip(oy, ox):
    extra[(y, x)] = (n + len(extra), float(np.float32(Z[y, x])))
I, J, W = [], [], []
for dyo, dxo in [(0, 1), (1, 0)]:
    for c in range(n):
        y, x = ys[c], xs[c]
        y2, x2 = y + dyo, x + dxo
        if y2 >= ny or x2 >= nx:
            continue
        g = dy / dx[y] if dyo == 0 else dxf[y + 1] / dy
        b = idx[y2, x2]
        if b < 0:
            if M[y2, x2] == 2:
                b = extra[(y2, x2)][0]
            elif M[y2, x2] == 0:
                extra.setdefault((y2, x2), (n + len(extra), 0.0))
                b = extra[(y2, x2)][0]
            else:
                continue
        I.append(c); J.append(b); W.append(g)
    # the faces to the west and north of a land cell from an outlet or sea cell
    for c in range(n):
        y, x = ys[c], xs[c]
        y2, x2 = y - dyo, x - dxo
        if y2 < 0 or x2 < 0 or idx[y2, x2] >= 0 or M[y2, x2] not in (0, 2):
            continue
        if M[y2, x2] == 0:
            extra.setdefault((y2, x2), (n + len(extra), 0.0))
        g = dy / dx[y] if dyo == 0 else dxf[y] / dy
        I.append(c); J.append(extra[(y2, x2)][0]); W.append(g)
N = n + len(extra)
headfix = np.full(N, np.nan)
for (y, x), (k, h) in extra.items():
    headfix[k] = h
G = sparse.coo_matrix((W, (I, J)), shape=(N, N)).tocsr()
G = G + G.T
print(f"DEPLAP groundwater graph: {n} land cells, {len(extra)} outlet or sea cells held at their head, {G.nnz // 2} faces")
ncomp, comp = connected_components(G, directed=False)


def stream_cells(A_km2, dry):
    return np.nonzero((acc >= A_km2 * 1e6) & (~flooded if dry else True))[0]


def solve_laplace(fixed_land):
    fix = ~np.isnan(headfix)
    fix[fixed_land] = True
    h = headfix.copy()
    h[fixed_land] = zf32[fixed_land]
    # land pieces with no fixed point: held at their ground
    have = np.zeros(ncomp, bool)
    have[np.unique(comp[fix])] = True
    lone = np.nonzero(~have[comp[:n]])[0]
    fix[lone] = True
    h[lone] = zf32[lone]
    free = np.nonzero(~fix)[0]
    D = np.asarray(G.sum(axis=1)).ravel()
    Gff = G[free][:, free]
    A = sparse.diags(D[free]) - Gff
    b = G[free][:, np.nonzero(fix)[0]] @ h[fix]
    t1 = time.time()
    h[free] = spsolve(A.tocsc(), b)
    res = np.abs(A @ h[free] - b).max()
    return h[:n], len(lone), time.time() - t1, res


XM = R_EARTH * np.radians(t.c + (xs + 0.5) * t.a) * np.cos(np.radians(lat.mean()))
YM = R_EARTH * np.radians(lat[ys])


def solve_tri(fixed_land):
    px = np.concatenate([XM[fixed_land], [R_EARTH * np.radians(t.c + (x + 0.5) * t.a) * np.cos(np.radians(lat.mean())) for (y, x) in extra]])
    py = np.concatenate([YM[fixed_land], [R_EARTH * np.radians(lat[y]) for (y, x) in extra]])
    pv = np.concatenate([zf32[fixed_land], [h for (_, h) in extra.values()]])
    t1 = time.time()
    h = LinearNDInterpolator(np.c_[px, py], pv)(XM, YM)
    out = np.isnan(h)
    h[out] = NearestNDInterpolator(np.c_[px, py], pv)(XM[out], YM[out])
    return h, int(out.sum()), time.time() - t1


por = POR[ys, xs]
area = AREA[ys, xs]
vol_below2 = (por * 2.0 * area).sum()
print(f"DEPLAP land area {area.sum() / 1e6:.3f} km^2; the 2 m below start lacks {vol_below2:.4e} m^3 against saturated "
      f"(porosity at the surface, no change with depth)")
thresholds = [float(v) for v in a.streams.split(",") if v]
variants = [("pits", np.array([], np.int64))]
for v in thresholds:
    variants += [(f"s{v:g}km2", stream_cells(v, True)), (f"s{v:g}km2all", stream_cells(v, False))]
    print(f"DEPLAP stream cells at upstream area >= {v:g} km^2: {len(variants[-1][1])}, of them not flooded by a full "
          f"depression {len(variants[-2][1])}")
print("DEPLAP VARIANT | fixed: pits, streams (not pits), outlet/sea | lone cells held | outside hull | cells cut to ground "
      "(in full depressions) | mean depth below ground m | max m | lacks m^3 vs saturated | / the 2 m below start's")
for method in ("laplace", "tri"):
    for tag, st in variants:
        fixed_land = np.union1d(pit, st)
        kind = np.zeros(n)
        kind[st] = 2
        kind[pit] = 1
        if method == "laplace":
            h, lone, secs, res = solve_laplace(fixed_land)
            extra_note, hull = f"solve {secs:.1f} s, residual max {res:.2e}", "-"
        else:
            h, hull, secs = solve_tri(fixed_land)
            lone, extra_note = "-", f"interpolation {secs:.1f} s"
        above = h > zf32 + 1e-9
        hc = np.minimum(h, zf32)
        depth = zf32 - hc
        lacks = (por * depth * area).sum()
        name = f"{method}_{tag}"
        print(f"DEPLAP {name} | {len(pit)}, {len(np.setdiff1d(st, pit))}, {len(extra)} | {lone} | {hull} | {above.sum()} "
              f"({(above & flooded).sum()}) | {depth.mean():.3f} | {depth.max():.3f} | {lacks:.4e} | {lacks / vol_below2:.3f}"
              f"   [{extra_note}; head before the cut {h.min():.2f} to {h.max():.2f} m]")
        write(f"start_{name}.tif", put(hc - zf32))   # wtd = h - ground, <= 0
        write(f"fixed_{name}.tif", put(kind), "float32")

# ---- SATURATED WITH EVERY DEPRESSION FULL (coordinator, 2026-12-26): wtd = 0 on the land and, where a full depression
# floods a cell, standing water up to its spill level: wtd = fill - ground, fill from the flood from the exits above (the
# model's routing with the outlet and the closed outline). Checked against the exported hierarchy: a cell's level when
# everything is full is the sill of the top node (no parent) above its leaf, or its ground if that is higher.
nodes = np.genfromtxt(os.path.join(a.network, "nodes.tsv"), names=True, delimiter="\t")
parent = nodes["parent"].astype(np.int64)
top = np.arange(len(parent))
for _ in range(len(parent)):
    up = parent[top]
    if (up < 0).all():
        break
    top = np.where(up >= 0, up, top)
level = np.where(leaf >= 0, np.maximum(zf32, nodes["sill"][top[np.maximum(leaf, 0)]]), zf32)
dfill = np.abs(level - fill0)
print(f"DEPLAP CHECK full depressions: the flood from the exits against the hierarchy's sills (top node above each leaf): "
      f"cells that differ by more than 1e-4 m {(dfill > 1e-4).sum()}, max {dfill.max():.3e} m; flooded here {flooded.sum()}, "
      f"there {(level > zf32).sum()}")
full = fill0 - zf32
write("start_full.tif", put(full))
print(f"DEPLAP full: {flooded.sum()} cells with standing water, depth mean {full[flooded].mean():.3f} m, max {full.max():.3f} m, "
      f"lake volume {(full * area).sum():.4e} m^3")
print(f"DEPLAP done in {time.time() - T0:.0f} s; out {a.out}")
