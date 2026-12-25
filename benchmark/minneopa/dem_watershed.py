#!/usr/bin/env python3
"""The watershed of the Minneopa outlet from the DEM, by the model's own routing, against the HUC-10.

Andy, 2026-12-25: "Rebuild the HUC10 based on the DEM. Use the same outlet and ensure that they approximate one another."
And: "The goal would be for the HUC10 to also then align with the depression hierarchy (same flow routing approach)."

THE WATERSHED is made by benchmark/region_partition/watershed_of_outlet.x: every cell of the topography land, the
outlet of the `outlet` inputs (mask value 2) an exit at its own ground, the raster's border a coast, and the network, the
depression hierarchy and each cell's way out (wtm::cells_leave_by) the model's. Its cells are those whose water leaves by
the outlet once the depressions on the way are full. This script reads what that program wrote and:

1. CHECKS it against an independent flood written here in plain Python: a priority flood from the exits (the border at
   0 m, the outlet at its ground, beside its eight neighbors), each cell taking the exit of the cell that first reaches
   it, lowest first and of equals the one added last, as the model's queue has it (src/network_hierarchy.hpp). Every
   depression spills, so a closed depression is in the watershed of whatever its sill leads to.
2. COMPARES it with the HUC-10 (the land of the `outlet` inputs' mask): areas, cells in both or one, intersection over
   union, and the patches where they disagree, largest first.
   Twice: the watershed with every depression full, and the cells of it whose water ends in no depression on its
   way (watershed_of_outlet.x's direct.u8), the watershed with none filled. Where the climate fills some and not
   others, the watershed lies between the two.
3. WRITES <outdir>/watershed_<cpd>.tif and watershed_direct_<cpd>.tif (1 in the watershed, 0 outside).
The map is dem_watershed_map.py's. Needs numpy and rasterio alone.

Usage: dem_watershed.py <cells per degree> <directory of watershed_of_outlet.x's output> <outdir>
"""
import heapq, math, os, sys
import numpy as np, rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
CPD = int(sys.argv[1])
TOOL, OUTDIR = sys.argv[2], sys.argv[3]
INPUTS = os.path.join(HERE, f"inputs_{CPD}_basin_outlet")
WEST, EAST, SOUTH, NORTH = -94.43, -94.07, 44.02, 44.18     # make_inputs.py
COAST, BOUNDARY, OUTLET = 1, 2, 3                            # wtm::ExitKind

with rasterio.open(os.path.join(INPUTS, "minneopa_t0_topography.tif")) as s:
    z = s.read(1).astype(np.float32)
    profile = s.profile
with rasterio.open(os.path.join(INPUTS, "minneopa_t0_mask.tif")) as s:
    mask = s.read(1)
ny, nx = z.shape
(oy,), (ox,) = np.nonzero(mask == 2)
huc = mask == 1
nx_t, ny_t = map(int, open(os.path.join(TOOL, "grid.txt")).read().split())
assert (nx_t, ny_t) == (nx, ny), "the program's grid is not the inputs'"
by = np.fromfile(os.path.join(TOOL, "leaves_by.u8"), dtype=np.uint8).reshape(ny, nx)
depth = np.fromfile(os.path.join(TOOL, "depth.f32"), dtype=np.float32).reshape(ny, nx)
dem = by == OUTLET
dy = math.radians(1.0 / CPD) * 6371000.0
dx = dy * math.cos(math.radians(0.5 * (SOUTH + NORTH)))
km2 = dx * dy / 1e6                                         # make_inputs.py's cell area
print(f"inputs {INPUTS}: {ny} x {nx}; the outlet at row {oy}, column {ox}, ground {z[oy, ox]:.3f} m")
print(f"watershed_of_outlet.x ({TOOL}): to the outlet {int(dem.sum())} cells, to the border {int((by == COAST).sum())}, "
      f"over a catchment boundary {int((by == BOUNDARY).sum())}, the outlet cell itself {int((by == 0).sum())}")

# ---- 1. the independent flood ----
zl = z.astype(np.float64).ravel().tolist()
n = nx * ny
kind = [0] * n
parent = [-1] * n     # the cell that first reached it, where its water goes; -1 for one reached from an exit
heap, count = [], 0
def push(level, c, k, frm):
    # a cell takes the exit and the next cell of the FIRST that reaches it, as in the model's flood, never a later one
    global count
    if kind[c]:
        return
    kind[c], parent[c] = k, frm
    count += 1
    heapq.heappush(heap, (level, -count, c))   # lowest first; of equals the one added last
outlet = oy * nx + ox
kind[outlet] = -1                                         # not a cell: the outlet itself
for y in range(ny):
    for x in range(nx):
        if y in (0, ny - 1) or x in (0, nx - 1):
            push(0.0, y * nx + x, COAST, -1)              # the coast, at sea level
for ddy in (-1, 0, 1):
    for ddx in (-1, 0, 1):
        c = (oy + ddy) * nx + ox + ddx
        if c != outlet:
            push(zl[outlet], c, OUTLET, -1)               # the outlet, at its own ground
while heap:
    level, _, c = heapq.heappop(heap)
    k = kind[c]
    surface = max(level, zl[c])                           # the water surface on c once it is full
    y, x = divmod(c, nx)
    for ddy in (-1, 0, 1):
        for ddx in (-1, 0, 1):
            yy, xx = y + ddy, x + ddx
            if 0 <= yy < ny and 0 <= xx < nx:
                b = yy * nx + xx
                push(max(zl[b], surface), b, k, c)
flood = (np.array(kind).reshape(ny, nx) == OUTLET)
differ = flood != dem
print(f"CHECK, the plain flood against the model's routing: to the outlet {int(flood.sum())} against {int(dem.sum())} cells; "
      f"{int(differ.sum())} cells differ")
receiver = np.fromfile(os.path.join(TOOL, "receiver.i32"), dtype=np.int32)
if differ.any():
    # WHERE THE TWO PART: a differing cell whose water goes to the same next cell in both inherits the difference from
    # below; the others are where the routing itself differs. Of those, the ones whose next cell in the model is lower
    # ground than the flood's next cell, and is flooded when the depressions are full: there the model sends water down
    # the ground into a depression, and the flood sends it along the full water surface to a lower one.
    zf, dep = z.ravel(), depth.ravel()
    split = [c for c in np.flatnonzero(differ) if receiver[c] != parent[c]]
    into_lake = [c for c in split if receiver[c] >= 0 and parent[c] >= 0 and zf[receiver[c]] < zf[parent[c]] and dep[receiver[c]] > 0]
    print(f"  of the {int(differ.sum())}: {int(differ.sum()) - len(split)} go on to the same next cell in both (the difference "
          f"comes from below); {len(split)} go to different next cells, {len(into_lake)} of them in the model to lower ground "
          f"that is under water when full, where the flood goes to the lower full water surface")
    for y, x in list(zip(*np.nonzero(differ)))[:20]:
        print(f"  differs at row {y}, column {x}: ground {z[y, x]:.3f} m, model {'in' if dem[y, x] else 'out'}, depth when full "
              f"{depth[y, x]:.3f} m")

def label8(where):   # the 8-connected patches of `where`, numbered from 1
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
def patches(where, name):
    lab, k = label8(where)
    sizes = np.bincount(lab.ravel(), minlength=k + 1)[1:].astype(float)
    print(f"{name}: {k} patches (8-connected); the largest:")
    print("   cells    km^2   centroid row col   rows        cols        ground m        in a depression  deepest m  "
          "the rest leaves by")
    rows = []
    for i in np.argsort(sizes)[::-1][:10]:
        p = lab == i + 1
        ys, xs = np.nonzero(p)
        leave = {COAST: 0, OUTLET: 0, BOUNDARY: 0, 0: 0}
        for v, m in zip(*np.unique(by[p], return_counts=True)):
            leave[int(v)] = int(m)
        print(f"  {int(sizes[i]):6d}  {sizes[i] * km2:6.2f}   {ys.mean():7.1f} {xs.mean():7.1f}   {ys.min():4d}-{ys.max():<4d}  "
              f"{xs.min():4d}-{xs.max():<4d}  {z[p].min():7.2f}-{z[p].max():<7.2f}  {int((depth[p] > 0).sum()):6d}"
              f"           {depth[p].max():6.2f}    border {leave[COAST]}, outlet {leave[OUTLET]}")
        rows.append((ys.mean(), xs.mean(), sizes[i] * km2))
        # WHERE ITS WATER GOES, on the plain flood's way: from the patch's cell nearest its centroid, the first cell
        # where the path leaves the patch, the highest ground on the path (its sill), and where it ends
        y0, x0 = min(zip(ys, xs), key=lambda p: (p[0] - ys.mean()) ** 2 + (p[1] - xs.mean()) ** 2)
        c, crossed, sill, steps = int(y0 * nx + x0), None, -1e9, 0
        while parent[c] >= 0:
            c = parent[c]
            steps += 1
            sill = max(sill, zl[c])
            if crossed is None and not p.ravel()[c]:
                crossed = divmod(c, nx)
        yE, xE = divmod(c, nx)
        print(f"          its water from row {y0}, column {x0} leaves the patch at row {crossed[0] if crossed else '-'}, column "
              f"{crossed[1] if crossed else '-'}, passes ground up to {sill:.2f} m, and leaves the raster by "
              f"{'the outlet' if kind[c] == OUTLET else 'the border'} at row {yE}, column {xE} after {steps} cells")
    return rows

# ---- 2. against the HUC-10: the watershed with every depression full, and with none filled ----
direct = dem & (np.fromfile(os.path.join(TOOL, "direct.u8"), dtype=np.uint8).reshape(ny, nx) > 0)
print(f"cell area {dx:.2f} m by {dy:.2f} m = {km2 * 1e6:.1f} m^2 (make_inputs.py's, one for every row)")
def compare(shed, name):
    both, only_huc, only_dem = huc & shed, huc & ~shed, shed & ~huc
    print(f"\n==== {name} ====")
    print(f"HUC-10 {int(huc.sum())} cells = {huc.sum() * km2:.2f} km^2; DEM watershed {int(shed.sum())} cells = {shed.sum() * km2:.2f} km^2")
    print(f"in both {int(both.sum())} ({both.sum() * km2:.2f} km^2); HUC-10 only {int(only_huc.sum())} ({only_huc.sum() * km2:.2f}); "
          f"DEM only {int(only_dem.sum())} ({only_dem.sum() * km2:.2f}); intersection over union {both.sum() / (huc | shed).sum():.4f}")
    print(f"DEM watershed cells in a closed depression (water stands there when all are full): {int((shed & (depth > 0)).sum())}; "
          f"its cells within 1 cell of the raster's border: {int(shed[:2].sum() + shed[-2:].sum() + shed[:, :2].sum() + shed[:, -2:].sum())}")
    patches(only_huc, "HUC-10 only")
    patches(only_dem, "DEM only")
compare(dem, "EVERY DEPRESSION FULL (the model's routing, cells_leave_by)")
compare(direct, "NO DEPRESSION FILLED (of those, the cells whose water ends in no depression on its way)")

# ---- 3. the watersheds for make_inputs.py ----
os.makedirs(OUTDIR, exist_ok=True)
profile.update(dtype="uint8", nodata=None, count=1)
for shed, name in ((dem, f"watershed_{CPD}.tif"), (direct, f"watershed_direct_{CPD}.tif")):
    out = os.path.join(OUTDIR, name)
    with rasterio.open(out, "w", **profile) as d:
        d.write(shed.astype(np.uint8), 1)
        d.update_tags(outlet_row=int(oy), outlet_column=int(ox), made_by="benchmark/minneopa/dem_watershed.py")
    print(f"wrote {out}")

