#!/usr/bin/env python3
"""How much water the closed depressions of a Minneopa grid can hold, and how much stands in them in a run.

The ground of each grid is filled from its outlet (mask 2) inward by priority flood over the land cells (mask 1;
the rest of the outline is closed, as in the model with an outlet: src/study_area.hpp), with 4-neighbors. The FILL
VOLUME is the sum over land of (filled - ground) x cell area: the water the depressions hold when every one is full
to its spill point. Beside it, for each run given: the water standing on the ground (sum of max(wtd, 0) x area), the
area of standing water, and the share of the standing water that lies in cells the fill reaches (fill depth > 1 mm).
Cell areas as src/grid_geometry.cpp:120-128.

Usage: minneopa_depressions.py <inputs folder> [<run snapshot.tif> ...]
"""
import heapq, math, os, sys
import numpy as np
import rasterio

R = 6371000.0


def areas(t, shape):
    mpd = R * math.pi / 180.0
    lat_n = t.f + np.arange(shape[0]) * t.e
    ew = 0.5 * mpd * t.a * (np.cos(np.radians(lat_n)) + np.cos(np.radians(lat_n + t.e)))
    return np.repeat((mpd * -t.e * ew)[:, None], shape[1], axis=1)


def fill_from_outlet(z, land, outlet):
    ny, nx = z.shape
    filled = np.full(z.shape, np.nan)
    done = np.zeros(z.shape, bool)
    heap = []
    for y, x in zip(*np.nonzero(outlet)):
        filled[y, x] = z[y, x]
        done[y, x] = True
        heapq.heappush(heap, (z[y, x], y, x))
    while heap:
        h, y, x = heapq.heappop(heap)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            v, u = y + dy, x + dx
            if 0 <= v < ny and 0 <= u < nx and land[v, u] and not done[v, u]:
                done[v, u] = True
                filled[v, u] = max(z[v, u], h)
                heapq.heappush(heap, (filled[v, u], v, u))
    return filled, done


def main():
    d = sys.argv[1]
    with rasterio.open(os.path.join(d, "minneopa_t0_topography.tif")) as s:
        z = s.read(1).astype(np.float64)
        t = s.transform
    mk = rasterio.open(os.path.join(d, "minneopa_t0_mask.tif")).read(1)
    land, outlet = mk == 1, mk == 2
    A = areas(t, z.shape)
    filled, reached = fill_from_outlet(z, land, outlet)
    depth = np.where(land & reached, filled - z, 0.0)
    la = float(A[land].sum())
    print(f"DEPRESSIONS {d}: {z.shape}, {t.a * 3600:.1f}\" cells; land {la / 1e6:.3f} km2, reached from the outlet "
          f"{int((land & reached).sum())} of {int(land.sum())}; fill volume {float((depth * A)[land].sum()):.4e} m3 = "
          f"{float((depth * A)[land].sum()) / la:.4f} m over the land; area under fill (> 1 mm) "
          f"{float(A[land & (depth > 1e-3)].sum()) / la:.4f} of the land; mean fill depth there "
          f"{float((depth * A)[land & (depth > 1e-3)].sum() / A[land & (depth > 1e-3)].sum()):.3f} m")
    for snap in sys.argv[2:]:
        w = rasterio.open(snap).read(1).astype(np.float64)
        st = np.where(land, np.maximum(w, 0.0), 0.0)
        vol = float((st * A).sum())
        inside = float((st * A)[depth > 1e-3].sum())
        print(f"  STANDING {os.path.basename(snap)}: {vol:.4e} m3 = {vol / la:.4f} m over the land; on "
              f"{float(A[land & (w > 0)].sum()) / la:.4f} of the land; share in filled depressions {inside / vol if vol else 0:.4f}; "
              f"standing / fill volume {vol / float((depth * A)[land].sum()):.4f}")


if __name__ == "__main__":
    main()
