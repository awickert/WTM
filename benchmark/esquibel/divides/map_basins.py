#!/usr/bin/env python3
"""map_basins.py : which Esquibel drainage basins lie whole inside the data?

Inputs (../domain): Esquibel_010000_topography.tif, Esquibel_010000_mask.tif (1 = land).
Cell kinds:
  land   mask = 1
  ring   masked, ground exactly 0.0 m  (the legacy padding / the edge of the data). UNKNOWN ground: a wall here.
  ocean  every other masked cell       (real sea floor; 455 of them lie between 0 and 10.4 m)
  the grid edge is a wall too.
Method: a priority flood (Barnes et al. 2014) seeded from the OCEAN cells only, walking uphill over land; the
cell a land cell is first reached from is its receiver, so every land cell gets a path to the sea that never
crosses the ring or the grid edge. RichDEM's own FillDepressions was tried first and is not used: it takes
only the GRID EDGE as an outlet (tested on a cone draining to a NoData center: it filled the cone), and here
the outlets are interior ocean cells while the grid edge is the unknown.
A BASIN is the set of land cells that reach the sea through one coastal land cell. A basin is WHOLE if none of
its cells touches a ring cell or the grid edge (4 neighbors): then the data hold all of it. Otherwise ground
that drains into it, or that it drains to, may lie off the map.
Outputs: basins.tif (basin id, 0 = not land), whole.tif (1 = land in a whole basin, 2 = land in a cut basin),
and the table printed. No number here is tuned; the definitions above are all there is.
"""
import heapq, numpy as np, rasterio
D = "../domain/"
with rasterio.open(D + "Esquibel_010000_topography.tif") as r: z = r.read(1).astype("float64"); prof = r.profile
m = rasterio.open(D + "Esquibel_010000_mask.tif").read(1) > 0
ny, nx = z.shape
ring = (~m) & (z == 0.0); ocean = (~m) & ~ring
print(f"grid {ny} x {nx}: land {int(m.sum())}, ocean {int(ocean.sum())}, ring {int(ring.sum())}")
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
basin = np.zeros((ny, nx), np.int32); done = np.zeros((ny, nx), bool); heap = []; nb = 0; count = 0
for j, i in np.argwhere(m):                    # seeds: land cells with an ocean neighbor (8), each its own basin
    for dj, di in N8:
        a, b = j + dj, i + di
        if 0 <= a < ny and 0 <= b < nx and ocean[a, b]:
            nb += 1; basin[j, i] = nb; done[j, i] = True; heapq.heappush(heap, (z[j, i], count, j, i)); count += 1
            break
print("coastal land cells (basin outlets):", nb)
while heap:
    e, _, j, i = heapq.heappop(heap)
    for dj, di in N8:
        a, b = j + dj, i + di
        if 0 <= a < ny and 0 <= b < nx and m[a, b] and not done[a, b]:
            done[a, b] = True; basin[a, b] = basin[j, i]
            heapq.heappush(heap, (max(z[a, b], e), count, a, b)); count += 1
unreached = m & ~done
print("land cells with no path to the sea over land (walled in by the ring or the grid edge):", int(unreached.sum()))
touch = np.zeros((ny, nx), bool)
touch[1:] |= ring[:-1]; touch[:-1] |= ring[1:]; touch[:, 1:] |= ring[:, :-1]; touch[:, :-1] |= ring[:, 1:]
touch[0] = touch[-1] = True; touch[:, 0] = touch[:, -1] = True; touch &= m
cut = np.zeros(nb + 1, bool); cut[np.unique(basin[touch & done])] = True
whole = done & ~cut[basin]; N = int(m.sum())
area = np.bincount(basin[done], minlength=nb + 1)
print(f"land touching a ring cell or the grid edge: {int(touch.sum())} cells, in {int(cut.sum())} basins")
print(f"WHOLE basins: {int(whole.sum())} cells ({whole.sum()/N:.3f} of land) in {int((~cut[1:] & (area[1:] > 0)).sum())} basins")
print(f"CUT basins:   {int((done & ~whole).sum())} cells ({(done & ~whole).sum()/N:.3f} of land) in {int(cut.sum())} basins")
print("the 10 largest basins: id, cells, whole?")
for b in np.argsort(-area)[:10]: print(f"  {b:6d} {area[b]:7d} {'whole' if not cut[b] else 'CUT'}")
cb = np.argsort(-(area * cut))[:6]
print("the 6 largest CUT basins: id, cells, cells touching the data edge, rows and cols of those")
for b in cb:
    t = np.argwhere(touch & (basin == b)); print(f"  {b:6d} {area[b]:7d} {len(t):5d}  rows {t[:,0].min()}..{t[:,0].max()} cols {t[:,1].min()}..{t[:,1].max()}")
zt = z[touch]; print(f"ground at land cells touching the data edge (m): median {np.median(zt):.1f}, above 50 m: {int((zt > 50).sum())}, max {zt.max():.1f}")
zw = z[whole]; coast = np.zeros((ny, nx), bool)
print(f"in WHOLE basins: highest ground {zw.max():.1f} m; land cells above 50 m with a masked 4-neighbor: ", end="")
mk = ~m; nbm = np.zeros((ny, nx), bool); nbm[1:] |= mk[:-1]; nbm[:-1] |= mk[1:]; nbm[:, 1:] |= mk[:, :-1]; nbm[:, :-1] |= mk[:, 1:]
print(int((whole & nbm & (z > 50)).sum()), "(real sea cliffs, if any)")
p = dict(prof); p.update(dtype="int32", count=1, nodata=0)
with rasterio.open("basins.tif", "w", **p) as w: w.write(basin, 1)
p.update(dtype="uint8")
with rasterio.open("whole.tif", "w", **p) as w: w.write(np.where(whole, 1, np.where(m, 2, 0)).astype("uint8"), 1)
