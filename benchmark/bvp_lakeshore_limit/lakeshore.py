#!/usr/bin/env python3
"""THE BVP AGAINST A SETTLED TIME RUN ON MINNEOPA, AND WHERE THE TWO DIFFER (benchmark/BVP_DESIGN.md, 2026-12-29).

    lakeshore.py settled  <settled .tif> <the report before .tif> <inputs dir>
    lakeshore.py levels   <settled .tif> <inputs dir> <out dir>
    lakeshore.py stats    <BVP answer .tif> <settled .tif> <levels .tif> <inputs dir> [<name> [<the report before .tif>]]
    lakeshore.py residual <bvp_cell_equation .tif> <levels .tif> <settled .tif> <inputs dir> <out dir> <give file> [...]
    lakeshore.py same     <a .tif> <b .tif> <inputs dir>

Every table (band 1 of a model raster) is the water table against the ground, m (negative below). Land = mask == 1.
Every definition is printed above its numbers, and every threshold is a PROPOSAL (Andy decides) and is printed.

settled   the last report's change: |last - before| over the land, in head and in stored water.
levels    the lake rasters for bvp.lakes: raster:<path>, level = ground + max(w, 0) on the cells held, -9999 elsewhere:
            wet.tif       cells with water above their ground (w > 0)
            at1e-6.tif    cells with w >= -AT_GROUND = -1e-6 m, the width accepted by Andy 2026-12-29 (the arm A3 of
                          2026-12-26, $G/steady_consistency.sbatch; raster:atground of tests/bvp_equals_equilibrium)
            at1e-9.tif    cells with w >= -1e-9 m, the suite's width until 2026-12-29, kept as the arm that shows why
                          it was too narrow (benchmark/BVP_DESIGN.md, section 10)
stats     BVP answer less settled table at the land cells NOT held (levels raster <= -9000): the statistics of
          2026-12-26 ($G/analyze_eqlakes.py): median and max |d|, cells over 1 mm and over 1 cm with their sign, the
          8-connected patches of the over-1-mm cells, and the distance (Euclidean, in cells) to the nearest held cell.
residual  F = the BVP's own cell equation evaluated at the settled table (WTM_BVP_CELL_EQUATION, m/yr; F > 0: the source
          the cell would need for the BVP's equation to hold there), against the extended FSM's give in the settled
          state (WTM_TRACE_GIVE, one file a rank: GIVELAKE and GIVECELL of the run's last call), cell by cell. Also the
          lakes counted by what they are doing, and <out dir>/give.tif (m/yr) and <out dir>/sheet_inputs (the inputs
          with the give of the cells below their surface added to their precipitation: the switch test).
same      two tables over the land: max |a - b|, and whether they are identical.
"""
import glob
import os
import sys

import numpy as np
import rasterio
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
import wtm_volume as VOL  # noqa: E402

# THE WIDTH OF "AT ITS GROUND" when a lake map is made from a settled run: ONE value, defined once, in
# tests/bvp_equals_equilibrium/compare.py (1e-6 m, accepted by Andy 2026-12-29; it must exceed the solver's scatter at
# a full cell, measured up to 1.472e-08 m). The arm's and the file's name say 1e-6, so the two are held together here.
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "bvp_equals_equilibrium"))
from compare import AT_GROUND  # noqa: E402
assert AT_GROUND == 1e-6, f"the arm at1e-6 is named for AT_GROUND = 1e-6 m, and compare.py now says {AT_GROUND}"

YEAR = 31536000.0
EARTH = 6371000.0
SMOOTH = 0.01          # solver.smoothing.storativity_surface of the Minneopa config (make_config.sh)
REGIME = {0: "MOVING", 1: "STAYING", 2: "GIVING", 3: "FULL"}   # src/extended_fsm.hpp, LakeRulesDue::Regime


def band1(p):
    with rasterio.open(p) as s:
        return s.read(1).astype(np.float64), s.dtypes[0]


def inputs_of(d):
    with rasterio.open(f"{d}/minneopa_t0_topography.tif") as s:
        z, prof, tr = s.read(1).astype(np.float64), s.profile, s.transform
    land = rasterio.open(f"{d}/minneopa_t0_mask.tif").read(1) == 1
    phi = rasterio.open(f"{d}/minneopa_porosity.tif").read(1).astype(np.float64)
    return z, land, phi, prof, tr


def stored(w, phi):
    return VOL.stored_volume(w, phi, smoothing=SMOOTH, taper=True)


def cmd_settled(sat, prev, inp):
    z, land, phi, _, _ = inputs_of(inp)
    (a, dt), (b, _) = band1(sat), band1(prev)
    dh = np.abs(a - b)[land]
    dv = np.abs(stored(a, phi) - stored(b, phi))[land]
    print(f"SETTLED last = {sat} (band 1 stored as {dt})\n        before = {prev}\n        land cells {int(land.sum())}")
    print(f"SETTLED |last - before| over the land, head, m: median {np.median(dh):.3e}, 99th percentile {np.percentile(dh, 99):.3e}, "
          f"max {dh.max():.3e}; cells over 1 mm {int((dh > 1e-3).sum())}")
    print(f"SETTLED |last - before| over the land, stored water, m: median {np.median(dv):.3e}, 99th percentile {np.percentile(dv, 99):.3e}, "
          f"max {dv.max():.3e}; cells over 1 mm {int((dv > 1e-3).sum())}")
    print(f"SETTLED the last table: cells with water above the ground (w > 0) {int((land & (a > 0)).sum())}; with w >= -1e-9 m "
          f"{int((land & (a >= -1e-9)).sum())}; with w >= -1e-6 m {int((land & (a >= -1e-6)).sum())}; with w >= -1e-3 m {int((land & (a >= -1e-3)).sum())}")


def cmd_levels(sat, inp, out):
    z, land, _, prof, _ = inputs_of(inp)
    w, _ = band1(sat)
    prof.update(dtype="float64", count=1, nodata=-9999.0)
    for name, held in (("wet", land & (w > 0.0)), ("at1e-6", land & (w >= -AT_GROUND)), ("at1e-9", land & (w >= -1e-9))):
        lv = np.where(held, z + np.maximum(w, 0.0), -9999.0)
        with rasterio.open(f"{out}/{name}.tif", "w", **prof) as d:
            d.write(lv, 1)
        print(f"LEVELS {name}.tif: {int(held.sum())} cells held of {int(land.sum())} land cells; level = ground + max(w, 0)")


def cmd_stats(st, sat, lvp, inp, name="arm", prev=None):
    z, land, phi, _, _ = inputs_of(inp)
    S, _ = band1(st)
    E, _ = band1(sat)
    held = land & (band1(lvp)[0] > -9000)
    free = land & ~held
    d = S - E
    ad = np.abs(d)
    dv = np.abs(stored(S, phi) - stored(E, phi))
    big, big2 = free & (ad > 1e-3), free & (ad > 1e-2)
    T = f"STATS {name}:"
    print(f"{T} BVP answer {st}\n{T} settled table {sat}\n{T} held = land cells with a level in {lvp}: {int(held.sum())}; "
          f"the cell set of every number below = land cells NOT held: {int(free.sum())} of {int(land.sum())} land cells")
    print(f"{T} |BVP - settled| of the water table over the cells not held, m: median {np.median(ad[free]):.3e}, max {ad[free].max():.3e}; "
          f"over 1 mm {int(big.sum())} ({100.0 * big.sum() / free.sum():.2f} % of them): BVP lower {int((big & (d < 0)).sum())}, higher {int((big & (d > 0)).sum())}; "
          f"over 1 cm {int(big2.sum())}: BVP lower {int((big2 & (d < 0)).sum())}, higher {int((big2 & (d > 0)).sum())}")
    print(f"{T} the same in stored water, m: median {np.median(dv[free]):.3e}, max {dv[free].max():.3e}; over 1 mm {int((free & (dv > 1e-3)).sum())}")
    print(f"{T} the largest with the BVP LOWER {(-d[free]).max():.3e} m; with the BVP HIGHER {d[free].max():.3e} m")
    dist = ndimage.distance_transform_edt(~held)
    for lo, hi in ((0, 1.5), (1.5, 3), (3, 10), (10, 30), (30, 1e9)):
        sel = free & (dist >= lo) & (dist < hi)
        print(f"{T}   distance to the nearest held cell {lo:g} to {hi:g} cells: {int(sel.sum())} cells, {int((sel & big).sum())} over 1 mm, "
              f"max |d| {ad[sel].max() if sel.any() else 0.0:.3e} m")
    if big.any():
        lab, n = ndimage.label(big, structure=np.ones((3, 3)))
        sizes = np.sort(np.bincount(lab.ravel())[1:])
        print(f"{T} the over-1-mm cells: {n} patches (8-connected), the five largest {[int(x) for x in sizes[-5:]]} cells; farthest from a held cell "
              f"{dist[big].max():.1f} cells, median distance {np.median(dist[big]):.1f}; settled depth there: median {np.median(E[big]):.3f} m, "
              f"5th percentile {np.percentile(E[big], 5):.3f}, 95th {np.percentile(E[big], 95):.3f}")
    if prev and big.any():   # is the time run still moving where the two differ, and which way?
        dw = E - band1(prev)[0]
        for said, sel in (("BVP LOWER", big & (d < 0)), ("BVP HIGHER", big & (d > 0))):
            if sel.any():
                print(f"{T} the time run's last report ({prev} to the settled table) at the over-1-mm cells with the {said} ({int(sel.sum())}): "
                      f"|change| median {np.median(np.abs(dw[sel])):.3e}, max {np.abs(dw[sel]).max():.3e} m; moving TOWARDS the BVP's answer at "
                      f"{int(((dw * d) > 0)[sel].sum())} of them; |BVP - settled| there median {np.median(ad[sel]):.3e} m, settled depth median {np.median(E[sel]):.3f} m")
    print(f"{T} the ten largest: (row, col) BVP, settled, ground, distance to a held cell")
    for k in np.argsort(-np.where(free, ad, 0.0).ravel())[:10]:
        r, c = divmod(int(k), S.shape[1])
        print(f"{T}   ({r},{c}) {S[r, c]: .4f} {E[r, c]: .4f} {z[r, c]:.3f} {dist[r, c]:.1f}")


def cmd_same(a, b, inp):
    _, land, _, _, _ = inputs_of(inp)
    A, B = band1(a)[0], band1(b)[0]
    d = np.abs(A - B)[land]
    print(f"SAME {a}\n     {b}\n     over the {int(land.sum())} land cells: max |a - b| {d.max():.3e} m, median {np.median(d):.3e}, cells that differ {int((d > 0).sum())}, over 1 mm {int((d > 1e-3).sum())}")


def read_gives(files):
    """One file a rank (WTM_TRACE_GIVE, the last call of the extended FSM on that rank). -> lakes, cells (lists of dicts)."""
    lakes, cells = [], []
    for rk, f in enumerate(sorted(files)):
        cur = None
        for line in open(f):
            t = line.split()
            if not t:
                continue
            if t[0] == "GIVECALL":
                d = dict(x.split("=", 1) for x in t[1:])
                print(f"GIVE {f}: call {d['call']} tau {float(d['tau']):.6e} s ({float(d['tau']) / YEAR:.3f} yr)")
            elif t[0] == "GIVELAKE":
                d = dict(x.split("=", 1) for x in t[1:])
                cur = dict(rank=rk, k=int(d["k"]), regime=int(d["regime"]), mg=int(d["mg"]), gs=int(d["gs"]), ng=int(d["ng"]),
                           ground_z=float(d["ground_z"]), sill=float(d["sill"]), level=float(d["level"]), W=float(d["W"]),
                           R=float(d["R"]), s=float(d["s"]), giving=float(d["giving"]), to_ocean=float(d["to_ocean"]), cells=[])
                lakes.append(cur)
            elif t[0] == "GIVECELL":
                d = dict(x.split("=", 1) for x in t[1:])
                c = dict(lake=cur, made=d["made"] == "1", z=float(d["z"]), area=float(d["area"]), inflow=float(d["inflow"]),
                         give=float(d["give"]), pin=int(d["pin"]), held=int(d["held"]), wet=int(d["wet"]),
                         S_minus_surf=float(d["S_minus_surf"]), stored_end=float(d["stored_end"]), land=float(d["land"]),
                         precip=float(d["precip"]))
                cur["cells"].append(c)
                cells.append(c)
    return lakes, cells


def cmd_residual(feq, lvp, sat, inp, out, gives):
    z, land, phi, prof, tr = inputs_of(inp)
    ny, nx = z.shape
    F, _ = band1(feq)
    w, wdt = band1(sat)
    held = land & (band1(lvp)[0] > -9000)
    free = land & ~held
    lat_line = np.radians(tr.f - np.arange(ny + 1) * tr.a)
    dxl = EARTH * np.radians(tr.a) * np.cos(lat_line)
    area_row = 0.5 * (dxl[:-1] + dxl[1:]) * EARTH * np.radians(tr.a)
    area = area_row[:, None] * np.ones((1, nx))
    precip = rasterio.open(f"{inp}/minneopa_t0_precipitation.tif").read(1).astype(np.float64)
    evap = rasterio.open(f"{inp}/minneopa_t0_evaporation.tif").read(1).astype(np.float64)
    V = stored(w, phi)
    T = "RESIDUAL"
    print(f"{T} F = {feq}: the BVP's cell equation at the settled table {sat} (band 1 stored as {wdt}), m/yr; F > 0: the cell lacks that source")
    print(f"{T} held = land cells with a level in {lvp}: {int(held.sum())}; they have no equation. Cells not held (the cell set below): {int(free.sum())}")
    print(f"{T} inputs {inp}: precipitation {precip[land].min():.4f} to {precip[land].max():.4f} m/yr, land evaporation {evap[land].min():.4f} to "
          f"{evap[land].max():.4f} m/yr; land cells with evaporation above precipitation {int((land & (evap > precip)).sum())}; area of a cell "
          f"{area_row.min():.2f} to {area_row.max():.2f} m2 (my formula, R = {EARTH:g} m, checked against the trace's areas below)")
    Ff, Af = F[free], area[free]
    print(f"{T} F over the cells not held: median |F| {np.median(np.abs(Ff)):.3e}, 99th percentile of |F| {np.percentile(np.abs(Ff), 99):.3e}, "
          f"max F {Ff.max():.6e}, min F {Ff.min():.6e} m/yr")
    print(f"{T} F x area summed over the cells not held: where F > 0, {(Ff * Af)[Ff > 0].sum():.6e} m3/yr; where F < 0, {(Ff * Af)[Ff < 0].sum():.6e} m3/yr")

    # ---- the give, located on the raster
    lakes, cells = read_gives(gives)
    by_z = {}
    for r, c in np.argwhere(land):
        by_z.setdefault(z[r, c], []).append((int(r), int(c)))
    taken, G, Gfree, pinned_at, worst_V, worst_A, no_row, lost = set(), np.zeros(z.shape), np.zeros(z.shape), np.zeros(z.shape, bool), 0.0, 0.0, 0, 0
    for c in sorted((c for c in cells if c["made"]), key=lambda c: -c["give"]):
        cand = [p for p in by_z.get(c["z"], []) if p not in taken]
        row = [p for p in cand if abs(area_row[p[0]] - c["area"]) < 1e-6 * c["area"]]
        if not row:
            no_row += 1
        cand = row or cand
        if not cand:
            lost += 1
            continue
        err = [abs(V[p] - c["stored_end"]) for p in cand]
        p = cand[int(np.argmin(err))]
        taken.add(p)
        c["at"] = p
        worst_V = max(worst_V, min(err)) if c["give"] > 0 else worst_V
        worst_A = max(worst_A, abs(area_row[p[0]] - c["area"]) / c["area"])
        G[p] += c["give"] * YEAR
        if c["give"] > 0 and c["pin"] == 0 and c["held"] == 0:
            Gfree[p] += c["give"] * YEAR
        if c["give"] > 0 and c["pin"] == 1:
            pinned_at[p] = True
    made = [c for c in cells if c["made"]]
    print(f"{T} THE GIVE: {len(lakes)} GIVELAKE lines and {len(cells)} GIVECELL lines in {len(gives)} files ({len(made)} cells made). A cell is found "
          f"on the raster as tests/bvp_equals_equilibrium/compare.py finds it: its ground (exactly), its row (its area within 1e-6 of the row's), "
          f"then the stored water nearest its stored_end, each raster cell taken once.")
    print(f"{T}   cells not found {lost}; found without the row test {no_row}; worst area mismatch of a found cell {worst_A:.3e} (relative); "
          f"worst |stored water - stored_end| among the cells given water {worst_V:.3e} m")
    gv = [c for c in made if c["give"] > 0 and "at" in c]
    sheet = [c for c in gv if c["pin"] == 0 and c["held"] == 0]
    pin = [c for c in gv if c["pin"] == 1]
    vol = lambda cs: sum(c["give"] * c["area"] for c in cs) * YEAR   # noqa: E731
    print(f"{T}   cells given water (give > 0): {len(gv)}, {vol(gv):.6e} m3/yr. Of them BELOW THEIR SURFACE, given the sheet (pin 0, held 0): "
          f"{len(sheet)}, {vol(sheet):.6e} m3/yr; AT THEIR SURFACE, given what they lack (pin 1): {len(pin)}, {vol(pin):.6e} m3/yr; other "
          f"{len(gv) - len(sheet) - len(pin)}")
    if sheet:
        g = np.array([c["give"] for c in sheet]) * YEAR
        print(f"{T}   the sheet on the cells below their surface, m/yr: min {g.min():.6f}, median {np.median(g):.6f}, max {g.max():.6f}")

    # ---- the identity: F = give at the cells given water that have an equation, 0 elsewhere
    has = free & (Gfree > 0)
    print(f"\n{T} THE IDENTITY UNDER TEST: F = the give at the cells given the sheet, and 0 at every other cell not held.")
    print(f"{T} (a) cells given the sheet that are not held (they have an equation): {int(has.sum())} of {len(sheet)} "
          f"(the others are held: {int((held & (Gfree > 0)).sum())})")
    if has.any():
        e = (F - Gfree)[has]
        print(f"{T}     sum of F x area there {(F * area)[has].sum():.6e} m3/yr; sum of give x area {(Gfree * area)[has].sum():.6e} m3/yr; "
              f"F - give, m/yr: median {np.median(e):.3e}, median |.| {np.median(np.abs(e)):.3e}, max |.| {np.abs(e).max():.3e}; "
              f"cells with |F - give| over 1e-3 m/yr {int((np.abs(e) > 1e-3).sum())}, over 1e-2 {int((np.abs(e) > 1e-2).sum())}; "
              f"sum of |F - give| x area {(np.abs(F - Gfree) * area)[has].sum():.6e} m3/yr")
    # THE OTHER CELLS NOT HELD, in two sets by the width of "at its ground" (EDGE = AT_GROUND, 1e-6 m):
    #   deep   more than EDGE below their ground: the BVP's equation F = 0 applies as it stands
    #   edge   within EDGE of their ground (none when the hold is at1e-6): F < 0 there is seepage, which the BVP's cap at
    #          the ground sheds as well (no difference); F > 0 there is a cell that loses water through the ground and is
    #          kept at its ground all the same, so it is supplied from above
    EDGE = AT_GROUND
    rest = free & ~has
    deep, edge = rest & (w < -EDGE), rest & (w >= -EDGE)
    dist = ndimage.distance_transform_edt(~held)
    R = F - Gfree
    print(f"{T} (b) the other cells not held, MORE than {EDGE:g} m below their ground ({int(deep.sum())}): F should be 0.")
    if deep.any():
        Fd = F[deep]
        print(f"{T}     median |F| {np.median(np.abs(Fd)):.3e}, 99th percentile {np.percentile(np.abs(Fd), 99):.3e}, max F {Fd.max():.6e}, min F {Fd.min():.6e} m/yr; "
              f"sum of F x area where F > 0 {(F * area)[deep & (F > 0)].sum():.6e}, where F < 0 {(F * area)[deep & (F < 0)].sum():.6e} m3/yr; cells with |F| over "
              f"1e-4 m/yr {int((np.abs(Fd) > 1e-4).sum())}, over 1e-3 {int((np.abs(Fd) > 1e-3).sum())}, over 1e-2 {int((np.abs(Fd) > 1e-2).sum())}")
        lb = deep & (np.abs(F) > 1e-3)
        if lb.any():
            print(f"{T}     those over 1e-3 m/yr: settled depth median {np.median(w[lb]):.4f} m, shallowest {w[lb].max():.3e}, deepest {w[lb].min():.3f}; distance to the "
                  f"nearest held cell median {np.median(dist[lb]):.1f}, max {dist[lb].max():.1f} cells; the fifteen largest: (row, col) F, settled w, ground, distance")
            for k in np.argsort(-np.where(lb, np.abs(F), 0.0).ravel())[:15]:
                r, c = divmod(int(k), nx)
                print(f"{T}       ({r},{c}) {F[r, c]: .6f} {w[r, c]: .3e} {z[r, c]:.4f} {dist[r, c]:.1f}")
    print(f"{T} (c) the other cells not held, WITHIN {EDGE:g} m of their ground ({int(edge.sum())}):")
    if edge.any():
        neg, pos = edge & (F < 0), edge & (F > 1e-3)
        print(f"{T}     F < 0 (seepage; the BVP's cap sheds it too): {int(neg.sum())} cells, {(F * area)[neg].sum():.6e} m3/yr")
        print(f"{T}     F > 1e-3 m/yr (losing water through the ground, and kept at the ground: SUPPLIED FROM ABOVE, with no give in the trace): "
              f"{int(pos.sum())} cells, {(F * area)[pos].sum():.6e} m3/yr, F max {F[pos].max() if pos.any() else 0.0:.6f}, median {np.median(F[pos]) if pos.any() else 0.0:.6f} m/yr; "
              f"settled depth min {w[pos].min() if pos.any() else 0.0:.3e} m; distance to the nearest held cell max {dist[pos].max() if pos.any() else 0.0:.1f} cells")
        # what those cells are: a neighbor (of 8) with water above its ground whose level is their ground; and the lake whose ground the trace says they are
        wet = land & (w > 0)
        lev = np.where(wet, z + w, np.nan)
        gap = np.full(z.shape, np.inf)
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                if dj == 0 and di == 0:
                    continue
                sh = np.full(z.shape, np.nan)
                js, je, is_, ie = max(0, dj), ny + min(0, dj), max(0, di), nx + min(0, di)
                sh[js - dj:je - dj, is_ - di:ie - di] = lev[js:je, is_:ie]
                g = np.abs(z - sh)
                gap = np.where(np.isfinite(g) & (g < gap), g, gap)
        ground_of = {}
        for c in cells:   # every GIVECELL line, made or not: the row (by its area) and the ground of a cell of a lake's level ground
            ground_of.setdefault((int(np.argmin(np.abs(area_row - c["area"]))), c["z"]), set()).add(c["lake"]["regime"])
        named = np.zeros(z.shape, bool)
        by_reg = {r: 0 for r in REGIME}
        for r, c in np.argwhere(pos):
            regs = ground_of.get((int(r), z[r, c]))
            if regs:
                named[r, c] = True
                for g in regs:
                    by_reg[g] += 1
        print(f"{T}     of those {int(pos.sum())}: with a neighbor (of 8) under water whose level is within 1e-6 m of their ground {int((pos & (gap < 1e-6)).sum())} "
              f"(within 1e-3 m: {int((pos & (gap < 1e-3)).sum())}); on a row and ground that a GIVECELL line names (the ground at a lake's level) {int(named.sum())}, "
              f"by that lake's regime " + ", ".join(f"{REGIME[g]} {by_reg[g]}" for g in (3, 2, 1, 0)) + f"; neither {int((pos & ~named & ~(gap < 1e-6)).sum())}")
    print(f"{T} (d) HOW MUCH OF THE SOURCE THE GIVE ACCOUNTS FOR. The source = F > 0 at a cell not held (what the settled table has there and the BVP's equation lacks):")
    src = free & (F > 1e-3)
    tot = (F * area)[src].sum()
    print(f"{T}     cells not held with F > 1e-3 m/yr: {int(src.sum())}, {tot:.6e} m3/yr. Of them: given the sheet {int((src & has).sum())} cells, "
          f"{(F * area)[src & has].sum():.6e} m3/yr ({100.0 * (F * area)[src & has].sum() / tot if tot > 0 else 0.0:.1f} % of the volume); within {EDGE:g} m of their ground and "
          f"not in the trace's give {int((src & edge).sum())} cells, {(F * area)[src & edge].sum():.6e} m3/yr; more than {EDGE:g} m below their ground and not given the sheet "
          f"{int((src & deep).sum())} cells, {(F * area)[src & deep].sum():.6e} m3/yr")
    print(f"{T}     after the give is taken off (F - give), cells not held and more than {EDGE:g} m below their ground with |F - give| over 1e-3 m/yr: "
          f"{int(((deep | has) & (w < -EDGE) & (np.abs(R) > 1e-3)).sum())}")

    # ---- the lakes, counted
    print(f"\n{T} THE LAKES OF THE SETTLED STATE, from the trace. A GIVELAKE line is written for every active node of the extended FSM that has "
          f"ground above its water (src/extended_fsm.hpp: skipped when ng == 0 or mg + 1 >= ng; the skipped are NOT COUNTED here). mg = the "
          f"grounds it has under water; a lake PRESENT = mg > 0.")
    for present, said in ((True, "PRESENT (mg > 0)"), (False, "no ground under water (mg = 0)")):
        sel = [k for k in lakes if (k["mg"] > 0) == present]
        line = ", ".join(f"{REGIME[r]} {sum(1 for k in sel if k['regime'] == r)}" for r in (3, 2, 1, 0))
        print(f"{T}   {said}: {len(sel)}: {line}  [FULL: at its sill, sending on its surplus; GIVING: gives to a ground whose pores are not "
              f"full; STAYING: rests on a ground, every cell of it full; MOVING: its level within a ground's reach]")
    giving = [k for k in lakes if any(c["give"] > 0 for c in k["cells"])]
    gp = [k for k in giving if k["mg"] > 0]
    print(f"{T}   lakes with at least one cell given water: {len(giving)} (present {len(gp)}, without standing water {len(giving) - len(gp)}); by regime "
          + ", ".join(f"{REGIME[r]} {sum(1 for k in giving if k['regime'] == r)}" for r in (3, 2, 1, 0)))
    gs_ = [k for k in lakes if any(c["give"] > 0 and c["pin"] == 0 and c["held"] == 0 for c in k["cells"])]
    print(f"{T}   lakes that give the sheet to at least one cell below its surface: {len(gs_)} (present {sum(1 for k in gs_ if k['mg'] > 0)})")
    stuck = [k for k in gp if k["regime"] == 2 and abs(k["level"] - k["ground_z"]) < 1e-9]
    print(f"{T}   present, GIVING, and standing at the ground they give to (|level - ground_z| < 1e-9 m): {len(stuck)}")
    n1 = sum(1 for c in gv if len(c["lake"]["cells"]) > 1)
    ns1 = sum(1 for c in sheet if len(c["lake"]["cells"]) > 1)
    sizes = sorted(len(k["cells"]) for k in giving)
    print(f"{T}   cells given water on a level ground of more than one cell: {n1} of {len(gv)}; of the cells given the sheet: {ns1} of {len(sheet)}; "
          f"the grounds given to hold {sizes[0] if sizes else 0} to {sizes[-1] if sizes else 0} cells, median {int(np.median(sizes)) if sizes else 0}")
    lab, nwet = ndimage.label(land & (w > 0), structure=np.ones((3, 3)))
    print(f"{T}   for scale, from the settled table alone: {nwet} 8-connected bodies of cells with water above the ground ({int((land & (w > 0)).sum())} cells)")

    # ---- written for the switch test
    os.makedirs(out, exist_ok=True)
    p2 = dict(prof)
    p2.update(dtype="float64", count=1, nodata=-9999.0)
    with rasterio.open(f"{out}/give.tif", "w", **p2) as d:
        d.write(np.where(land, G, -9999.0), 1)
    si = f"{out}/sheet_inputs"
    os.makedirs(si, exist_ok=True)
    for f in glob.glob(f"{inp}/minneopa_*"):
        dst = os.path.join(si, os.path.basename(f))
        if os.path.lexists(dst):
            os.remove(dst)
        if not f.endswith("_t0_precipitation.tif"):
            os.symlink(os.path.abspath(f), dst)
    with rasterio.open(f"{inp}/minneopa_t0_precipitation.tif") as s:
        pp, pprof = s.read(1), s.profile
    newp = (pp.astype(np.float64) + Gfree).astype(pprof["dtype"])
    with rasterio.open(f"{si}/minneopa_t0_precipitation.tif", "w", **pprof) as d:
        d.write(newp, 1)
    under = (Gfree > 0) & (evap > precip)
    print(f"\n{T} WRITTEN {out}/give.tif (m/yr, every cell given water) and {si} (the inputs, the precipitation of the {int((Gfree > 0).sum())} cells "
          f"given the sheet raised by it; stored as {pprof['dtype']}). Of those cells, land evaporation above precipitation at {int(under.sum())}: "
          f"there the BVP's evaporation min(L, R) rises with the added water and the switch is not exact.")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "settled":
        cmd_settled(*args)
    elif cmd == "levels":
        cmd_levels(*args)
    elif cmd == "stats":
        cmd_stats(*args)
    elif cmd == "same":
        cmd_same(*args)
    elif cmd == "residual":
        cmd_residual(args[0], args[1], args[2], args[3], args[4], args[5:])
    else:
        sys.exit(__doc__)
