#!/usr/bin/env python3
"""bowl_spilling_flat_sill: (A) the lake's budget in the BVP's spill arm, the crest held; (B) the time run's crest, face by face.

    flat_sill_budget.py <inputs dir> <BVP stem (path prefix of ..._st)> <time run's settled table .tif> [<time run's .give>]

(A) FROM THE BVP's OWN OUTPUTS (<stem>_000000000_0yr.tif, <stem>_bvp_lake_exchange.tif, <stem>_bvp_seepage.tif):
    R_a = rain on the held cells + the seepage shed inside the lake's catchment - the held cells' net groundwater outflow.
    The held cells are the BVP's (those with a number in bvp_lake_exchange). The catchment is NOT the model's label: it
    is made here by steepest descent over the 8 neighbors (drop over distance) on the fixture's ground, a path ending
    at a held cell or at the ocean; R_a is also printed with no seepage and with all of it, which bound it.
(B) FROM THE TIME RUN'S SETTLED TABLE: heads in columns 8 to 12, and the Darcy flux out of each crest cell through each
    face, with the model's rule ported here (src/face_flux.hpp: harmonic mean of the two sides' T; T the piecewise Fan
    form of src/transient_groundwater.cpp depthIntegratedTransmissivity; fdepth = max(200 / (1 + 150 slope), 2);
    G of src/grid_geometry.cpp). The port is checked against the model: a crest cell's four faces summed, over its
    area, must be minus the inflow the model's own give trace prints for it (<.give>, GIVECELL inflow).
Every definition is printed above its numbers.
"""
import sys

import numpy as np
import rasterio

inputs, stem, eqp = sys.argv[1:4]
givep = sys.argv[4] if len(sys.argv) > 4 else None
R = "bowl_spilling_flat_sill"
YEAR = 31536000.0
EARTH = 6371000.0   # checked below against the areas the model prints
P = 0.3


def rd(p):
    with rasterio.open(p) as s:
        return s.read(1).astype(np.float64), s.nodata, s.transform


z, _, tr = rd(f"{inputs}/{R}_t0_topography.tif")
mask = rd(f"{inputs}/{R}_t0_mask.tif")[0]
slope = rd(f"{inputs}/{R}_t0_slope.tif")[0]
ksat = rd(f"{inputs}/{R}_horizontal_ksat.tif")[0]
precip = rd(f"{inputs}/{R}_t0_precipitation.tif")[0]
ny, nx = z.shape
land = mask == 1
pix = tr.a
north = tr.f
lat_line = np.radians(north - np.arange(ny + 1) * pix)       # line k: k cells down from the north edge
dy = EARTH * np.radians(pix)
dx_line = EARTH * np.radians(pix) * np.cos(lat_line)
dx_row = 0.5 * (dx_line[:-1] + dx_line[1:])
area = (dx_row * dy)[:, None] * np.ones((1, nx))
G_ew = dy / dx_row
G_jp1 = dx_line[1:] / dy
G_jm1 = dx_line[:-1] / dy
print(f"GRID {ny} x {nx}, pixel {pix} deg, north edge {north}; land cells {int(land.sum())}; precipitation raster min/max "
      f"{precip[land].min():.6f}/{precip[land].max():.6f} m/yr; ksat {ksat[land].min():.3e} to {ksat[land].max():.3e} m/s")
print(f"     cell area row 4: {area[4, 0]:.9f} m2, row 10: {area[10, 0]:.9f} m2")

# ---------------------------------------------------------------- (A)
w_st = rd(stem + "_000000000_0yr.tif")[0]
ex, exnd, _ = rd(stem + "_bvp_lake_exchange.tif")
seep = rd(stem + "_bvp_seepage.tif")[0]
held = land & np.isfinite(ex) & (ex != exnd if exnd is not None else True)
ex = np.where(held, ex, 0.0)
crest = held & (np.abs(z - 12.0) < 1e-9) & (w_st <= 1e-9)
wet = held & ~crest
print("\n(A) THE BVP's SPILL ARM: THE LAKE'S BUDGET WITH THE CREST HELD")
print(f"  inputs: {stem}_000000000_0yr.tif (table), _bvp_lake_exchange.tif (m3/yr, > 0: the cell gives water to the ground), _bvp_seepage.tif (m/yr)")
print(f"  held cells (a number in bvp_lake_exchange): {int(held.sum())}; of them the crest (ground 12.000 m, no depth of water): "
      f"{int(crest.sum())} at {[(int(r), int(c)) for r, c in np.argwhere(crest)]}; the others (water above their ground): {int(wet.sum())}")
print(f"  head of the held cells: min {(z + w_st)[held].min():.12f} max {(z + w_st)[held].max():.12f} m; area held {area[held].sum():.4f} m2 "
      f"(crest {area[crest].sum():.4f}, wet {area[wet].sum():.4f})")
rain_held, rain_wet, rain_crest = (float((precip * area)[m].sum()) for m in (held, wet, crest))
ex_wet, ex_crest = float(ex[wet].sum()), float(ex[crest].sum())
print(f"  rain on the held cells: {rain_held:.6e} m3/yr (wet {rain_wet:.6e}, crest {rain_crest:.6e})")
print(f"  net groundwater outflow of the held cells (bvp_lake_exchange summed): {ex_wet + ex_crest:.9e} m3/yr = wet cells {ex_wet:.9e} + crest cells {ex_crest:.9e}")
print("  crest cells one by one, net groundwater outflow, m3/yr and m/yr over the cell:")
for r, c in np.argwhere(crest):
    print(f"     ({r},{c}) {ex[r, c]:.6e} m3/yr = {ex[r, c] / area[r, c]:.6f} m/yr")
seep_m3 = np.where(land, seep, 0.0) * area
# steepest descent to a held cell or the ocean
end = np.zeros(z.shape, int)   # 1 lake, 2 ocean
end[held] = 1
end[mask == 0] = 2
order = np.argsort(z, axis=None)
flat_stuck = 0
for i in order:
    r, c = divmod(int(i), nx)
    if end[r, c]:
        continue
    best, to = 0.0, None
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            rr, cc = r + dj, c + di
            if (dj or di) and 0 <= rr < ny and 0 <= cc < nx:
                dist = np.hypot(dj * dy, di * dx_row[r])
                s = (z[r, c] - z[rr, cc]) / dist
                if s > best:
                    best, to = s, (rr, cc)
    if to is None:
        flat_stuck += 1
        continue
    end[r, c] = end[to]   # the lower cell was reached before this one
tolake = land & (end == 1) & ~held
toocean = land & (end == 2)
print(f"  seepage at the ground (bvp_seepage x area), all land: {seep_m3[land].sum():.9e} m3/yr over {int((land & (seep > 0)).sum())} cells")
print(f"  steepest descent (mine, not the model's label): land cells whose path ends at a held cell {int(tolake.sum())}, at the ocean "
      f"{int(toocean.sum())}, with no lower neighbor {flat_stuck}")
s_lake, s_ocean = float(seep_m3[tolake].sum()), float(seep_m3[toocean].sum())
print(f"  seepage shed where the path ends at the lake: {s_lake:.9e} m3/yr; where it ends at the ocean: {s_ocean:.9e} m3/yr")
cols = sorted(set(int(c) for r, c in np.argwhere(land & (seep > 0))))
print("  seepage by column (m3/yr): " + "  ".join(f"{c}: {seep_m3[:, c][land[:, c]].sum():.4e}" for c in cols))
for name, s in (("no seepage counted (a lower bound)", 0.0), ("seepage of the paths ending at the lake", s_lake),
                ("ALL the land's seepage (an upper bound)", float(seep_m3[land].sum()))):
    Ra = rain_held + s - (ex_wet + ex_crest)
    print(f"  R_a = rain on held + seepage - outflow of held, with {name}: {rain_held:.6e} + {s:.6e} - {ex_wet + ex_crest:.6e} = {Ra:.6e} m3/yr "
          f"({Ra / area[held].sum():.6f} m/yr over the held area)")
Rb = rain_wet + s_lake - ex_wet
print(f"  for scale: the wet cells alone, rain + seepage of the paths ending at the lake - their own outflow WITH THE CREST HELD: {Rb:.6e} m3/yr; "
      f"the held crest's own claim (its outflow less its rain): {ex_crest - rain_crest:.6e} m3/yr")

# ---------------------------------------------------------------- (B)
w = rd(eqp)[0]
h = np.where(land, z + w, 0.0)
fdepth = np.maximum(200.0 / (1.0 + 150.0 * slope), 2.0)


def T(wv, f, k):
    if wv < -1.5:
        return f * k * np.exp((wv + 1.5) / f)
    if wv > 0:
        return k * (1.5 + f)
    return k * (wv + 1.5 + f)


Tc = np.array([[T(w[r, c], fdepth[r, c], ksat[r, c]) for c in range(nx)] for r in range(ny)])
print(f"\n(B) THE TIME RUN'S SETTLED TABLE {eqp}")
print("  head (m) and, in brackets, water table against the ground (m), rows 3 to 11, columns 8 to 12 (column 10 is the crest, ground 12.000):")
print("     row  " + "  ".join(f"      col {c:2d}        " for c in range(8, 13)))
for r in range(3, 12):
    print(f"     {r:3d}  " + "  ".join(f"{h[r, c]:9.4f} [{w[r, c]:8.4f}]" for c in range(8, 13)))
print("  ground (m), same cells:")
for r in range(3, 12):
    print(f"     {r:3d}  " + "  ".join(f"{z[r, c]:9.4f}" for c in range(8, 13)))


def out(r, c, rr, cc, G):
    """water leaving (r, c) through its face with (rr, cc), m3/yr"""
    hf = 0.0 if mask[rr, cc] == 0 else h[rr, cc]
    return 2.0 / (1.0 / Tc[r, c] + 1.0 / Tc[rr, cc]) * G * (h[r, c] - hf) * YEAR


give = {}
if givep:
    for line in open(givep):
        t = line.split()
        if t and t[0] == "GIVECELL":
            d = dict(x.split("=", 1) for x in t[1:])
            give[float(d["area"])] = d
print("  each crest cell: water LEAVING through each face, m3/yr (negative: entering), their sum over the cell's area (m/yr),")
print("  and the model's own net inflow for the cell of that area from the give trace (GIVECELL inflow x year, m/yr; the port's check)")
print("     cell     to WEST (col 9)   to EAST (col 11)   to row-1 (north)   to row+1 (south)   sum/area    -(model inflow)   give (m/yr)")
tot = dict(W=0.0, E=0.0, N=0.0, S=0.0)
for r in range(4, 11):
    c = 10
    fw, fe = out(r, c, r, c - 1, G_ew[r]), out(r, c, r, c + 1, G_ew[r])
    fn, fs = out(r, c, r - 1, c, G_jm1[r]), out(r, c, r + 1, c, G_jp1[r])
    tot["W"] += fw; tot["E"] += fe; tot["N"] += fn; tot["S"] += fs
    near = min(give, key=lambda v: abs(v - area[r, c])) if give else None   # the trace's cell of this row, by its area
    g = give[near] if near is not None and abs(near - area[r, c]) < 1e-6 * area[r, c] else None
    mi = f"{-float(g['inflow']) * YEAR:.6f}" if g else "(no trace)"
    gv = f"{float(g['give']) * YEAR:.6f}" if g else ""
    print(f"     ({r},{c})  {fw: .6e}     {fe: .6e}      {fn: .6e}      {fs: .6e}     {(fw + fe + fn + fs) / area[r, c]:.6f}    {mi}         {gv}")
print(f"  the 7 crest cells together, m3/yr: to the west {tot['W']:.6e}; to the east {tot['E']:.6e} (negative: FROM the lake side); "
      f"to the north {tot['N']:.6e}; to the south {tot['S']:.6e}")
print(f"  so, of what leaves the crest westward and to its ends ({tot['W'] + tot['N'] + tot['S']:.6e} m3/yr), the lake side supplies "
      f"{-tot['E']:.6e} m3/yr through the ground and the rest comes from above (the sheet and the rain): "
      f"{tot['W'] + tot['N'] + tot['S'] + tot['E']:.6e} m3/yr")

# ---------------------------------------------------------------- (C)
print("\n(C) THE TIME RUN'S SEEPAGE, AND HOW MUCH OF IT THE MODEL GIVES THE LAKE")
print("  with the same port: a land cell's net groundwater outflow over its four faces (a face on the raster's north, south or east")
print("  edge by boundaries.land: neumann_toposlope, the head beyond it the cell's own plus the ground's rise; the ocean at head 0),")
print("  and what the cell sheds = rain - that outflow (0 at a cell below its ground, to the solve's tolerance; the sheet at the crest)")


def net_out(r, c):
    tot_ = 0.0
    for dj, di, G in ((0, 1, G_ew[r]), (0, -1, G_ew[r]), (1, 0, G_jp1[r]), (-1, 0, G_jm1[r])):
        rr, cc = r + dj, c + di
        if 0 <= rr < ny and 0 <= cc < nx:
            tot_ += out(r, c, rr, cc, G)
        else:   # EDGE_TOPOSLOPE: the far head is the cell's plus the rise from the opposite neighbor, 1/T the cell's own
            rise = z[r, c] - z[r - dj, c - di]
            tot_ += Tc[r, c] * G * (-rise) * YEAR
    return tot_


wet_t = land & (w > 1e-9)
crest_t = np.zeros(z.shape, bool)
crest_t[4:11, 10] = True
shed = np.zeros(z.shape)
outw = 0.0
for r in range(ny):
    for c in range(nx):
        if not land[r, c]:
            continue
        o = net_out(r, c)
        if wet_t[r, c]:
            outw += o
        else:
            shed[r, c] = precip[r, c] * area[r, c] - o
other = land & ~wet_t & ~crest_t
below = other & (w < -1e-6)
print(f"  cells with water above their ground: {int(wet_t.sum())}; their net groundwater outflow {outw:.6e} m3/yr; rain on them {float((precip * area)[wet_t].sum()):.6e} m3/yr")
print(f"  the crest's 7 cells shed {shed[crest_t].sum():.6e} m3/yr (negative: they take the sheet)")
print(f"  the {int(below.sum())} other land cells with the table more than 1e-6 m below the ground shed {shed[below].sum():.3e} m3/yr in all, largest |cell| {np.abs(shed[below]).max():.3e} (the port's error and the solve's)")
at = other & ~below
print(f"  the {int(at.sum())} other land cells within 1e-6 m of their ground shed {shed[at].sum():.9e} m3/yr: the time run's seepage")
print(f"     of it, where my steepest descent ends at the lake: {shed[at & (end == 1)].sum():.6e}; at the ocean: {shed[at & (end == 2)].sum():.6e} m3/yr")
R_lake = None
if givep:
    for line in open(givep):
        t = line.split()
        if t and t[0] == "GIVELAKE":
            R_lake = float(dict(x.split("=", 1) for x in t[1:])["R"]) * YEAR
if R_lake is not None:
    rain_w = float((precip * area)[wet_t].sum())
    seep_in = R_lake - rain_w + outw
    print(f"  the lake's own rate in the model (GIVELAKE R of the trace's last call): {R_lake:.6e} m3/yr = rain on it {rain_w:.6e} - its groundwater outflow {outw:.6e} + SEEPAGE REACHING IT {seep_in:.6e}")
    print(f"  so the model gives the lake {seep_in:.6e} of the {shed[at].sum():.6e} m3/yr of seepage, and {shed[at].sum() - seep_in:.6e} m3/yr leaves as surface water another way "
          f"(the run log's surface water out, swout_eq of the suite's SSE line, is the check)")
print("  the time run's seepage by row, columns 20 to 29 (the plane east of the bowl), m3/yr, with [where my steepest descent ends: L lake, O ocean, by the row's column 25]:")
print("     " + "  ".join(f"{r}: {shed[r, 20:][at[r, 20:]].sum():.4e}[{'L' if end[r, 25] == 1 else 'O'}]" for r in range(ny)))
print(f"  the time run's seepage in columns 11 to 19 (inside the bowl's rim): {shed[:, 11:20][at[:, 11:20]].sum():.6e} m3/yr; in columns 1 to 9: {shed[:, 1:10][at[:, 1:10]].sum():.6e}")
