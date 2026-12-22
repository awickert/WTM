# analyze.py : the land cells on Esquibel's last grid row (the only land on the grid edge), from the 100-yr table.
# Arms (edge/<arm>.yaml): d18, d9, d4 = fixed steps of 18.25, 9.125, 4.5625 d, boundaries.land neumann_toposlope;
# dir18 = 18.25 d, dirichlet_sea_level. Tables saved every 18.25 d for 2 yr. Start: A/e_000000010_100yr.tif.
import glob, re, sys, numpy as np, rasterio
sys.path.insert(0, "/home/awickert/models/WTM/tests")
from wtm_log import RunLog
rd = lambda p: rasterio.open(p).read(1).astype(float)
D = "/home/awickert/models/WTM/benchmark/esquibel/domain/"
m = rd(D + "Esquibel_010000_mask.tif") > 0; z = rd(D + "Esquibel_010000_topography.tif")
ny, nx = z.shape
edge = np.argwhere(m[ny - 1])[:, 0]
print(f"land cells on the last row (row {ny-1}): {len(edge)}, cols {edge.min()}..{edge.max()}")
rise = z[ny - 1, edge] - z[ny - 2, edge]
print("terrain rise from the inland row to the edge row (m), by col:", {int(c): round(float(r), 1) for c, r in zip(edge, rise)})
print(f"   rising towards the edge (inflow from off the map): {int((rise > 0).sum())} cells; falling (outflow): {int((rise < 0).sum())}")
def series(arm):
    fs = sorted(glob.glob(f"edge/{arm}/e_*.tif"), key=lambda f: int(re.search(r"e_(\d+)_", f).group(1)))
    return np.array([rd(f) for f in fs])
S = {a: series(a) for a in ("d18", "d9", "d4", "dir18")}
for a, s in S.items(): print(f"{a}: {len(s)} saved tables")
print("\nwtd (m) on the edge row through the 2 yr, arm d18. Per col: start, min, max, end, and the largest change between consecutive saves (18.25 d):")
s = S["d18"][:, ny - 1, :]
for c in edge:
    v = s[:, c]; print(f"   col {c}: ground {z[ny-1,c]:6.1f} rise {z[ny-1,c]-z[ny-2,c]:+6.1f} | start {v[0]:9.3f} min {v.min():9.3f} max {v.max():9.3f} end {v[-1]:9.3f} | largest jump {np.abs(np.diff(v)).max():7.3f}")
cmax = edge[np.argmax([np.abs(np.diff(s[:, c])).max() for c in edge])]
print(f"\nthe most active edge cell, col {cmax}: wtd at every save, by arm (every 2nd save printed):")
for a, s_ in S.items(): print(f"   {a:6s}", " ".join(f"{x:8.3f}" for x in s_[::2, ny - 1, cmax]))
print(f"and the cell inland of it (row {ny-2}):")
for a, s_ in S.items(): print(f"   {a:6s}", " ".join(f"{x:8.3f}" for x in s_[::2, ny - 2, cmax]))
print("\nhow far from the edge the activity reaches, arm d18: max over the 2 yr of |wtd - start|, by row (max over cols 820..848):")
for r in range(ny - 1, ny - 12, -1):
    d = np.abs(S["d18"][:, r, 820:849] - S["d18"][0, r, 820:849]); d = np.where(m[r, 820:849], d, 0)
    print(f"   row {r}: {d.max():8.3f}")
dall = np.where(m, np.abs(S["d18"] - S["d18"][0]).max(axis=0), 0)
far = dall.copy(); far[ny - 12:, 800:] = 0
print(f"everywhere else on the map (outside rows {ny-12}.., cols 800..), max |wtd - start| over the 2 yr: {far.max():.3e} m at {np.unravel_index(far.argmax(), far.shape)}")
print("\nrun-log totals over the 2 yr, m^3: boundary_inflow_gw, total_recharge_added, and their ratio")
for a in S:
    L = RunLog(f"edge/{a}.txt"); print(f"   {a:6s} {L.last('boundary_inflow_gw'):.4e}  {L.last('total_recharge_added'):.4e}  {L.last('boundary_inflow_gw')/L.last('total_recharge_added'):.3e}")
