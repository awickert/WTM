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
3. WRITES <outdir>/watershed_<cpd>.tif (1 in the watershed, 0 outside), which make_inputs.py ... dem reads, and the map.

Usage: dem_watershed.py <cells per degree> <directory of watershed_of_outlet.x's output> <outdir> [map.png]
"""
import heapq, math, os, sys
import numpy as np, rasterio
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
CPD = int(sys.argv[1])
TOOL, OUTDIR = sys.argv[2], sys.argv[3]
MAP = sys.argv[4] if len(sys.argv) > 4 else None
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
heap, count = [], 0
def push(level, c, k):
    global count
    count += 1
    heapq.heappush(heap, (level, -count, c, k))   # lowest first; of equals the one added last
outlet = oy * nx + ox
for y in range(ny):
    for x in range(nx):
        if y in (0, ny - 1) or x in (0, nx - 1):
            push(max(zl[y * nx + x], 0.0), y * nx + x, COAST)
for ddy in (-1, 0, 1):
    for ddx in (-1, 0, 1):
        c = (oy + ddy) * nx + ox + ddx
        if c != outlet:
            push(max(zl[c], zl[outlet]), c, OUTLET)
kind[outlet] = -1
while heap:
    level, _, c, k = heapq.heappop(heap)
    if kind[c]:
        continue
    kind[c] = k
    y, x = divmod(c, nx)
    for ddy in (-1, 0, 1):
        for ddx in (-1, 0, 1):
            yy, xx = y + ddy, x + ddx
            if 0 <= yy < ny and 0 <= xx < nx:
                b = yy * nx + xx
                if not kind[b]:
                    push(max(zl[b], level), b, k)
flood = (np.array(kind).reshape(ny, nx) == OUTLET)
differ = flood != dem
print(f"CHECK, the plain flood against the model's routing: to the outlet {int(flood.sum())} against {int(dem.sum())} cells; "
      f"{int(differ.sum())} cells differ")
if differ.any():
    for y, x in list(zip(*np.nonzero(differ)))[:20]:
        print(f"  differs at row {y}, column {x}: ground {z[y, x]:.3f} m, model {'in' if dem[y, x] else 'out'}, depth when full "
              f"{depth[y, x]:.3f} m")

# ---- 2. against the HUC-10 ----
both, only_huc, only_dem = huc & dem, huc & ~dem, dem & ~huc
print(f"cell area {dx:.2f} m by {dy:.2f} m = {km2 * 1e6:.1f} m^2 (make_inputs.py's, one for every row)")
print(f"HUC-10 {int(huc.sum())} cells = {huc.sum() * km2:.2f} km^2; DEM watershed {int(dem.sum())} cells = {dem.sum() * km2:.2f} km^2")
print(f"in both {int(both.sum())} ({both.sum() * km2:.2f} km^2); HUC-10 only {int(only_huc.sum())} ({only_huc.sum() * km2:.2f}); "
      f"DEM only {int(only_dem.sum())} ({only_dem.sum() * km2:.2f}); intersection over union "
      f"{both.sum() / (huc | dem).sum():.4f}")
print(f"DEM watershed cells in a closed depression (water stands there when full): {int((dem & (depth > 0)).sum())}; "
      f"its cells within 1 cell of the raster's border: {int(dem[:2].sum() + dem[-2:].sum() + dem[:, :2].sum() + dem[:, -2:].sum())}")
eight = np.ones((3, 3), bool)
def patches(where, name, other):
    lab, k = ndimage.label(where, structure=eight)
    sizes = ndimage.sum(where, lab, range(1, k + 1))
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
    return rows
big_huc = patches(only_huc, "HUC-10 only", dem)
big_dem = patches(only_dem, "DEM only", huc)

# ---- 3. the watershed for make_inputs.py, and the map ----
os.makedirs(OUTDIR, exist_ok=True)
out = os.path.join(OUTDIR, f"watershed_{CPD}.tif")
profile.update(dtype="uint8", nodata=None, count=1)
with rasterio.open(out, "w", **profile) as d:
    d.write(dem.astype(np.uint8), 1)
    d.update_tags(outlet_row=int(oy), outlet_column=int(ox), made_by="benchmark/minneopa/dem_watershed.py")
print(f"wrote {out}")

if MAP:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, ListedColormap
    try:
        sys.path.insert(0, os.path.expanduser("~/.claude/skills/wickert-figures/scripts"))
        from figcheck import check_figure
    except ImportError:
        check_figure = None
    plt.rcParams.update({"axes.labelweight": "bold", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    ext = (WEST, EAST, SOUTH, NORTH)
    shade = LightSource(azdeg=315, altdeg=45).hillshade(z.astype(float), vert_exag=5, dx=dx, dy=dy)
    fig, ax = plt.subplots(figsize=(10, 5.2), constrained_layout=True)
    ax.imshow(shade, cmap="gray", extent=ext, vmin=-0.2, vmax=1.2, interpolation="nearest")
    diff = np.where(only_huc, 1, np.where(only_dem, 2, 0)).astype(float)
    ax.imshow(np.ma.masked_equal(diff, 0), cmap=ListedColormap(["#d95f02", "#1b9e77"]), vmin=1, vmax=2, alpha=0.75,
              extent=ext, interpolation="nearest")
    lon = WEST + (np.arange(nx) + 0.5) / CPD
    lat = NORTH - (np.arange(ny) + 0.5) / CPD
    ax.contour(lon, lat, huc.astype(float), levels=[0.5], colors="k", linewidths=2.2)
    ax.contour(lon, lat, dem.astype(float), levels=[0.5], colors="0.55", linewidths=2.2, linestyles="--")
    olon, olat = WEST + (ox + 0.5) / CPD, NORTH - (oy + 0.5) / CPD
    ax.plot(olon, olat, "o", ms=8, mfc="w", mec="k", mew=2)
    ax.text(olon + 0.004, olat + 0.004, "outlet", fontweight="bold", ha="left", va="bottom",
            bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
    for (r, c, a), lab in ((big_huc[0], "HUC-10 only"), (big_dem[0], "DEM only")):
        ax.annotate(f"{lab}\n{a:.2f} km$^2$", (WEST + (c + 0.5) / CPD, NORTH - (r + 0.5) / CPD),
                    xytext=(0, -38), textcoords="offset points", ha="center", va="top", fontweight="bold",
                    bbox=dict(fc="w", ec="none", alpha=0.85, pad=1), arrowprops=dict(arrowstyle="-", lw=1.2, color="k"))
    ax.text(0.01, 0.02, "black: HUC-10 outline   gray dashed: DEM watershed (the model's routing)\n"
            "orange: HUC-10 only   green: DEM only", transform=ax.transAxes, fontweight="bold", fontsize=9,
            bbox=dict(fc="w", ec="none", alpha=0.85, pad=2))
    ax.set_xlim(WEST, EAST)
    ax.set_ylim(SOUTH, NORTH)
    ax.set_aspect(1.0 / math.cos(math.radians(0.5 * (SOUTH + NORTH))))
    ax.set_xlabel("Longitude [°E]")
    ax.set_ylabel("Latitude [°N]")
    if check_figure:
        check_figure(fig)
    fig.savefig(MAP, dpi=150)
    print(f"wrote {MAP}")
