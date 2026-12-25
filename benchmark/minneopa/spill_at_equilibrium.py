#!/usr/bin/env python3
"""Which depressions FILL AND SPILL at equilibrium, and the area that sends surface water to the outlet.

Andy, 2026-12-25: "Why is the HUC10 so different from the DEM routed flow? This is a lot!" The DEM watershed
(make_inputs.py ... dem) holds every cell whose water reaches the outlet once EVERY depression is full. Whether a
depression is full is the climate's to say. This script reads it from a run that the model took to equilibrium.

FROM WHAT. For each run: its inputs (topography and mask), its last snapshot (band 1, the water table of record, as
depth relative to the ground, positive above it; the band `lake_evap_fraction`), and the lake network of its inputs as
benchmark/region_partition/hierarchy_export.x writes it (leaf.i32, nodes.tsv: the model's own lakes_from_hierarchy).

THE RULE.
  a lake's level   the water surface (ground + water table) at the lowest cell of the deepest leaf under the node,
                   its contained children only (the lake is flat: checked below, as the spread of the surface over
                   the cells it covers)
  full             level >= sill - TOL. TOL is a PROPOSAL, given on the command line; the areas for a range of TOL
                   are printed beside it, with the distribution of sill - level over every node.
  where a cell's water goes   to its leaf (no leaf: straight to the outlet, the only exit of these inputs). At a node
                   that is not full it stays. At a full node: if it is contained, has a parent, and the other child
                   of that parent is full too, the two are one lake, the parent; otherwise it runs on to the node's
                   spill leaf, or out by the outlet if it has none (src/lake_network.hpp: "at a sill", "a merge").
  contributes      the water of the cell reaches the outlet.

PRINTS, for each run, every number with its definition; and, on one grid of whole cells, the HUC-10 against the DEM
watershed against the contributing areas, with the patches where the HUC-10 and the DEM watershed part.
WRITES <outdir>/spill_<name>.npz (per run) and <outdir>/spill_joint.npz (the joint grid, for spill_map.py).

Usage: spill_at_equilibrium.py <TOL m> <outdir> <dem inputs> <dem run> <huc inputs> <huc run>
       (a run directory holds list_*.tif, list.txt, list.out and network/; <run>:<network dir> reads the network from
       elsewhere, for a run whose network/ was written by an older hierarchy_export.x; numpy and rasterio alone)
"""
import glob, math, os, sys
import numpy as np, rasterio

TOL = float(sys.argv[1])
OUTDIR = sys.argv[2]
RUNS = {"dem": (sys.argv[3], sys.argv[4]), "huc": (sys.argv[5], sys.argv[6])}
CPD = 3600
SOUTH, NORTH = 44.02, 44.18                                  # make_inputs.py's: one cell area for every row
DY = math.radians(1.0 / CPD) * 6371000.0
DX = DY * math.cos(math.radians(0.5 * (SOUTH + NORTH)))
A = DX * DY                                                   # m^2 a cell
KM2 = A / 1e6
YEAR = 365.0 * 86400.0
# -inf and inf are identities: no node full leaves only the cells in no leaf; every node full must give every land
# cell of the DEM inputs, which ARE the outlet's watershed with every depression full
TOLS = [-np.inf, 0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.5, np.inf]
os.makedirs(OUTDIR, exist_ok=True)
print(f"TOL (a proposal): {TOL} m. Cell area {DX:.2f} m by {DY:.2f} m = {A:.1f} m^2, one for every row "
      f"(make_inputs.py's, as dem_watershed.py)")

OUT, END_ = -1, -2


def analyse(name, inputs, run):
    run, _, net = run.partition(":")
    net = net or os.path.join(run, "network")
    print(f"\n======== {name}: inputs {inputs}\n         run {run}\n         network {net}")
    with rasterio.open(os.path.join(inputs, "minneopa_t0_topography.tif")) as s:
        z = s.read(1).astype(np.float64)
        t = s.transform
    with rasterio.open(os.path.join(inputs, "minneopa_t0_mask.tif")) as s:
        mask = s.read(1)
    with rasterio.open(os.path.join(inputs, "minneopa_t0_evaporation.tif")) as s:
        e_land = s.read(1).astype(np.float64)
    with rasterio.open(os.path.join(inputs, "minneopa_t0_open_water_evaporation.tif")) as s:
        e_open = s.read(1).astype(np.float64)
    with rasterio.open(os.path.join(inputs, "minneopa_t0_precipitation.tif")) as s:
        precip = s.read(1).astype(np.float64)
    snap = sorted(glob.glob(os.path.join(run, "list_*yr.tif")))[-1]
    with rasterio.open(snap) as s:
        names = list(s.descriptions)
        wtd = s.read(1).astype(np.float64)
        frac = s.read(names.index("lake_evap_fraction") + 1).astype(np.float64) if "lake_evap_fraction" in names else None
    ny, nx = z.shape
    land = mask == 1
    (oy,), (ox,) = np.nonzero(mask == 2)
    print(f"snapshot {os.path.basename(snap)}, bands {names}")
    print(f"grid {ny} x {nx}; land cells {int(land.sum())} = {land.sum() * KM2:.2f} km^2; outlet row {oy}, column {ox}, "
          f"ground {z[oy, ox]:.3f} m")
    print(f"climate on land (m/yr): precipitation {np.unique(precip[land])}, land evaporation {np.unique(e_land[land])}, "
          f"open water {np.unique(e_open[land])}")
    surf = z + wtd                                            # the water surface, or the water table below ground
    standing = land & (wtd > 0)
    print(f"water table on land: {int(standing.sum())} cells with water above the ground ({standing.sum() * KM2:.2f} km^2), "
          f"deepest {wtd[land].max():.3f} m; lowest table {wtd[land].min():.3f} m")

    nx_t, ny_t = map(int, open(os.path.join(net, "grid.txt")).read().split())
    assert (nx_t, ny_t) == (nx, ny), "the network's grid is not the inputs'"
    leaf = np.fromfile(os.path.join(net, "leaf.i32"), dtype=np.int32).reshape(ny, nx)
    tab = np.genfromtxt(os.path.join(net, "nodes.tsv"), delimiter="\t", names=True)
    nn = len(tab)
    parent, lch, rch = tab["parent"].astype(int), tab["lchild"].astype(int), tab["rchild"].astype(int)
    spill, contained, sill = tab["spill_leaf"].astype(int), tab["contained"].astype(int) == 1, tab["sill"]
    assert (tab["k"].astype(int) == np.arange(nn)).all()
    # THE NETWORK MUST BE THE RUN'S: the model prints its count of leaves and their cells (HierarchyCounts::said)
    nleaves, ncells = int(((lch < 0) & (rch < 0) & (tab["leaf_cells"] > 0)).sum()), int(tab["leaf_cells"].sum())
    said = next((l for l in open(os.path.join(run, "list.out"), errors="replace") if "leaf depressions with" in l), "")
    theirs = said.split("lakes in the solve: ")[1].split(" leaf depressions with ") if said else ["?", "? "]
    print(f"CHECK, the network is the run's: {nleaves} leaves with {ncells} cells here; the run printed {theirs[0]} with "
          f"{theirs[1].split()[0]}")
    if [str(nleaves), str(ncells)] != [theirs[0], theirs[1].split()[0]]:
        sys.exit(f"the network in {net} is not the one the run used")
    print(f"network: {nn} nodes (node 0 the ocean), {int(((lch < 0) & (rch < 0) & (tab['leaf_cells'] > 0)).sum())} leaves with "
          f"cells; land cells in no leaf {int((land & (leaf < 0)).sum())}; off the land with a leaf {int((~land & (leaf >= 0)).sum())}; "
          f"tops that spill out (parent -1, spill leaf -1, k > 0): {int(((parent < 0) & (spill < 0) & (np.arange(nn) > 0)).sum())}")

    # ---- each leaf's pit (lowest ground; of equals the lowest index), its level ----
    cells = np.flatnonzero((leaf.ravel() >= 0) & land.ravel())
    lv = leaf.ravel()[cells]
    order = np.lexsort((cells, z.ravel()[cells], lv))
    first = np.ones(len(order), bool)
    first[1:] = lv[order][1:] != lv[order][:-1]
    pit = np.full(nn, -1, np.int64)
    pit[lv[order][first]] = cells[order][first]
    # ---- the deepest contained leaf under each node ----
    deep = np.full(nn, -1, np.int64)
    def deepest(k):
        if deep[k] >= 0 or k <= 0:
            return deep[k]
        if lch[k] < 0 and rch[k] < 0:
            deep[k] = k if pit[k] >= 0 else -1
            return deep[k]
        best = -1
        for c in (lch[k], rch[k]):
            if c >= 0 and contained[c]:
                d = deepest(c)
                if d >= 0 and (best < 0 or z.ravel()[pit[d]] < z.ravel()[pit[best]]):
                    best = d
        deep[k] = best
        return best
    sys.setrecursionlimit(100000)
    for k in range(1, nn):
        deepest(k)
    level = np.full(nn, np.nan)
    has = deep >= 0
    level[has] = surf.ravel()[pit[deep[has]]]
    gap = sill - level                                        # > 0: below its sill
    finite = has & np.isfinite(sill) & (np.arange(nn) > 0)
    g = gap[finite]
    edges = [-np.inf, -1e-3, -1e-6, 0.0, 1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0, np.inf]
    hist = np.histogram(g, bins=edges)[0]
    print(f"sill - level over the {finite.sum()} nodes with a sill and a lake (m), counts by bin:")
    for a, b, c in zip(edges[:-1], edges[1:], hist):
        print(f"   ({a:>8g}, {b:<8g}]  {c}")
    print(f"   smallest positive {g[g > 0].min():.3e}; largest negative {g[g < 0].min() if (g < 0).any() else float('nan'):.3e}")

    def fates(tol):
        full = finite & (gap <= tol)
        fate = np.zeros(nn, np.int64)                         # 0 unknown; OUT; or END_-k: stops in node k
        def route(k0):
            path, k, seen = [], k0, set()
            while True:
                if fate[k] != 0:
                    r = fate[k]
                    break
                if k in seen:
                    raise RuntimeError(f"a ring of overflow at node {k}")
                seen.add(k)
                path.append(k)
                if not full[k]:
                    r = END_ - k
                    break
                p = parent[k]
                if contained[k] and p >= 0:
                    sib = rch[p] if lch[p] == k else lch[p]
                    if sib >= 0 and full[sib] and contained[sib]:
                        k = p
                        continue
                if spill[k] < 0:
                    r = OUT
                    break
                k = spill[k]
            for q in path:
                fate[q] = r
            return r
        cell = np.full(ny * nx, 0, np.int64)                  # OUT, END_-k, or 0 off the land
        lr = leaf.ravel()
        landr = land.ravel()
        cell[landr & (lr < 0)] = OUT
        for k in np.unique(lr[landr & (lr >= 0)]):
            route(int(k))
        cell[landr & (lr >= 0)] = fate[lr[landr & (lr >= 0)]]
        return cell.reshape(ny, nx), full, fate

    print(f"contributing area against TOL (the cells whose water reaches the outlet):")
    for tol in TOLS:
        c, full, _ = fates(tol)
        print(f"   TOL {tol:<7g} m: contributes {int((c == OUT).sum())} cells = {(c == OUT).sum() * KM2:.2f} km^2; "
              f"full nodes {int(full.sum())} of {int(finite.sum())}")
    cell, full, fate = fates(TOL)
    contrib = cell == OUT
    closed = land & ~contrib
    ends = np.unique(cell[closed])
    print(f"AT TOL {TOL} m: contributes {int(contrib.sum())} cells = {contrib.sum() * KM2:.2f} km^2 of {land.sum() * KM2:.2f}; "
          f"the rest, {int(closed.sum())} cells = {closed.sum() * KM2:.2f} km^2, ends in {len(ends)} lakes below their sills")
    # THE LEVEL IS READ AT ONE CELL, SO EACH LAKE MUST BE FLAT: within every leaf, the spread of the water surface over
    # its cells with water above the ground (a leaf lies in one lake, its own or the one it has merged into); and the
    # leaves whose pit is dry while some other cell of theirs has water above the ground
    sl = standing.ravel() & (leaf.ravel() >= 0)
    lk, sv = leaf.ravel()[sl], surf.ravel()[sl]
    hi = np.full(nn, -np.inf); lo = np.full(nn, np.inf)
    np.maximum.at(hi, lk, sv); np.minimum.at(lo, lk, sv)
    wet = np.isfinite(hi)
    sp = np.where(wet, hi - lo, 0.0)
    dry_pit = wet & (pit >= 0) & (wtd.ravel()[np.maximum(pit, 0)] <= 0)
    print(f"CHECK, a lake is flat: over the {int(wet.sum())} leaves with standing water, the largest spread of the surface "
          f"{sp.max():.3e} m (leaf {int(np.argmax(sp))}), leaves with a spread over 1 mm {int((sp > 1e-3).sum())}; leaves with a "
          f"dry pit and standing water elsewhere {int(dry_pit.sum())}")
    # EVAPORATION. The snapshot does not hold the lakes' rates (no lake_evap_fraction band in this version), and the
    # land's evaporation from the water table is not written per cell: only an ESTIMATE is made here, the open-water
    # rate over the cells with water above the ground (m^3/yr). Not the model's booking.
    if frac is not None:
        rate = np.where(land & np.isfinite(frac), e_land + np.nan_to_num(frac) * (e_open - e_land), 0.0) * A
        print("lake evaporation from lake_evap_fraction")
    else:
        rate = np.where(standing, e_open, 0.0) * A
    print(f"ESTIMATE, open-water rate x standing-water area: {rate.sum():.4e} m^3/yr in all; in the area that does not "
          f"contribute {rate[closed].sum():.4e} m^3/yr over {(standing & closed).sum() * KM2:.2f} km^2 of standing water; "
          f"precipitation on that area {(precip * A)[closed].sum():.4e} m^3/yr")
    # THE RUN'S BOOKS: the last report interval of list.txt (cumulative columns)
    rows = [l.split() for l in open(os.path.join(run, "list.txt")) if l[:1].isdigit()]
    hdr = next(l.split() for l in open(os.path.join(run, "list.txt")) if l.startswith("Cycles_done"))
    a, b = rows[-2], rows[-1]
    dt = (float(b[hdr.index("elapsed_time_s")]) - float(a[hdr.index("elapsed_time_s")])) / YEAR
    def rate_of(col):
        return (float(b[hdr.index(col)]) - float(a[hdr.index(col)])) / dt
    books = {c: rate_of(c) for c in ("total_recharge_added", "total_evap_removed", "total_surface_removed", "total_ocean_outflow")}
    print(f"books over the last report interval ({dt:.1f} yr, list.txt cycles {a[0]} to {b[0]}), m^3/yr: "
          + ", ".join(f"{k} {v:.4e}" for k, v in books.items())
          + f"; total_surface_removed at the end {float(b[hdr.index('total_surface_removed')]):.6e} m^3")
    print(f"   surface outflow per km^2 of land {books['total_surface_removed'] / (land.sum() * KM2):.4e}, per km^2 contributing "
          f"{books['total_surface_removed'] / (contrib.sum() * KM2):.4e} m^3/yr")
    # the nodes, for the record
    with open(os.path.join(OUTDIR, f"nodes_{name}.tsv"), "w") as f:
        f.write("k\tparent\tcontained\tsill\tlevel\tgap\tfull\tfate\n")
        for k in range(1, nn):
            fa = "out" if fate[k] == OUT else (str(END_ - fate[k]) if fate[k] != 0 else "-")
            f.write(f"{k}\t{parent[k]}\t{int(contained[k])}\t{sill[k]:.6f}\t{level[k]:.6f}\t{gap[k]:.6e}\t{int(full[k])}\t{fa}\n")
    np.savez_compressed(os.path.join(OUTDIR, f"spill_{name}.npz"), z=z, land=land, contrib=contrib, wtd=wtd, evap=rate,
                        cell=cell, outlet=np.array([oy, ox]))
    return dict(z=z, land=land, contrib=contrib, standing=standing, evap=rate, precip=precip * A, outlet=(oy, ox),
                west=round(t.c * CPD), north=round(t.f * CPD), books=books)


R = {n: analyse(n, *RUNS[n]) for n in ("dem", "huc")}

# ---- one grid of whole cells for both boxes (dem_watershed_map.py's) ----
W = min(r["west"] for r in R.values())
N = max(r["north"] for r in R.values())
E = max(r["west"] + r["z"].shape[1] for r in R.values())
S = min(r["north"] - r["z"].shape[0] for r in R.values())
ny, nx = N - S, E - W
J = {}
for n, r in R.items():
    y0, x0 = N - r["north"], r["west"] - W
    r["box"] = np.ones_like(r["land"])
    for key in ("land", "contrib", "standing", "evap", "precip", "z", "box"):
        J[key + "_" + n] = np.zeros((ny, nx), r[key].dtype)
        J[key + "_" + n][y0:y0 + r["z"].shape[0], x0:x0 + r["z"].shape[1]] = r[key]
huc, dem, cd, ch = J["land_huc"], J["land_dem"], J["contrib_dem"], J["contrib_huc"]
both = huc & dem
z_joint = np.where(J["box_dem"], J["z_dem"], np.where(J["box_huc"], J["z_huc"], np.nan))
same = both & (J["z_dem"] != J["z_huc"])
print(f"\n======== JOINT GRID {ny} x {nx}; ground differs where both are land at {int(same.sum())} cells")
km = lambda m: f"{int(m.sum())} cells = {m.sum() * KM2:.2f} km^2"
print(f"HUC-10 (its inputs' land)                        {km(huc)}")
print(f"DEM watershed, every depression full             {km(dem)}")
print(f"contributing at equilibrium, DEM run             {km(cd)}")
print(f"contributing at equilibrium, HUC-10 run          {km(ch)}")
print(f"HUC-10 and DEM watershed                         {km(both)}; HUC-10 only {km(huc & ~dem)}; DEM only {km(dem & ~huc)}")
print(f"DEM run contributing, inside the HUC-10          {km(cd & huc)}; outside it {km(cd & ~huc)}")
print(f"HUC-10 run contributing, in the DEM watershed    {km(ch & dem)}; outside it {km(ch & ~dem)}")
print(f"both runs contribute                             {km(cd & ch)}; DEM run only {km(cd & ~ch)}; HUC-10 run only {km(ch & ~cd)}")
print(f"IoU HUC-10 / DEM run contributing {(huc & cd).sum() / (huc | cd).sum():.4f}; HUC-10 / DEM full {both.sum() / (huc | dem).sum():.4f}; "
      f"HUC-10 run contributing / DEM run contributing {(ch & cd).sum() / (ch | cd).sum():.4f}")


def label8(where):   # the 8-connected patches of `where`, numbered from 1 (dem_watershed.py's)
    lab = np.zeros(where.shape, np.int32)
    k = 0
    for y0, x0 in zip(*np.nonzero(where)):
        if lab[y0, x0]:
            continue
        k += 1
        lab[y0, x0] = k
        stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for yy in (y - 1, y, y + 1):
                for xx in (x - 1, x, x + 1):
                    if 0 <= yy < ny and 0 <= xx < nx and where[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = k
                        stack.append((yy, xx))
    return lab, k


patch_labels = {}
for where, name in ((dem & ~huc, "DEM only"), (huc & ~dem, "HUC-10 only")):
    lab, k = label8(where)
    sizes = np.bincount(lab.ravel(), minlength=k + 1)[1:]
    print(f"\n{name}: {k} patches (8-connected); the largest (cells, km^2, centroid row/col on the joint grid, contributing "
          f"in the DEM run, in the HUC-10 run, standing water, lake evaporation and precipitation in m^3/yr from the DEM run's "
          f"cells not contributing):")
    for i in np.argsort(sizes)[::-1][:6]:
        p = lab == i + 1
        ys, xs = np.nonzero(p)
        nc = p & dem & ~cd
        print(f"   {int(sizes[i]):6d}  {sizes[i] * KM2:6.2f}  centroid {ys.mean():6.1f} {xs.mean():7.1f}  "
              f"DEM run {(p & cd).sum() * KM2:6.2f} km^2, HUC-10 run {(p & ch).sum() * KM2:6.2f} km^2, standing water: DEM run "
              f"{(p & J['standing_dem']).sum() * KM2:5.2f} km^2, HUC-10 run {(p & J['standing_huc']).sum() * KM2:5.2f} km^2")
        print(f"          not contributing in the DEM run {nc.sum() * KM2:6.2f} km^2, of it standing water "
              f"{(nc & J['standing_dem']).sum() * KM2:5.2f} km^2: open-water ESTIMATE {J['evap_dem'][nc].sum():.4e}, "
              f"precipitation {J['precip_dem'][nc].sum():.4e} m^3/yr")
    patch_labels[name] = lab
oy, ox = R["dem"]["outlet"]
np.savez_compressed(os.path.join(OUTDIR, "spill_joint.npz"), z=z_joint, huc=huc, dem=dem, contrib_dem=cd, contrib_huc=ch,
                    standing_dem=J["standing_dem"], standing_huc=J["standing_huc"], dem_only=patch_labels["DEM only"],
                    huc_only=patch_labels["HUC-10 only"],
                    outlet=np.array([oy + N - R["dem"]["north"], ox + R["dem"]["west"] - W]), box=np.array([W, E, S, N]),
                    cpd=CPD, tol=TOL)
print(f"\nwrote {OUTDIR}/spill_joint.npz, spill_dem.npz, spill_huc.npz, nodes_dem.tsv, nodes_huc.tsv")
