#!/usr/bin/env python3
"""Minneopa inputs on a grid of K x K blocks of the 3600 cells-per-degree outlet inputs (K 30: Callaghan's 30").

make_inputs.py cannot make a 30" grid of this box right (0.16 degrees is 19.2 cells of 30"; it stretches the box onto
19 cells: minneopa_slope_variants.py's caution), so the 30" grid is built here from the 3600 inputs: the whole K x K
blocks from the northwest corner (19 x 43 at K 30; the 0.2-cell strips at the south and east, outside the watershed,
are dropped). Each raster is the block mean (topography: the mean of the 1 m averages, so the mean of the 1 m cells up
to gdalwarp's weights; the uniform rasters keep their value). The mask is made by make_inputs.py's rules on the
blocks: land where at least half of the block's fine cells are land, no data (-9999) elsewhere; then the outlet (2),
of the land cells beside the outside the lowest, and of the outside cells beside it the lowest. The slope is written by
fdepth_from_30s.py (the caller's choice), not here.

Usage: minneopa_block_inputs.py <inputs 3600 outlet folder> <out folder> <K>
"""
import os, sys
import numpy as np
import rasterio
from rasterio.transform import Affine


def main():
    src, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    with rasterio.open(os.path.join(src, "minneopa_t0_mask.tif")) as s:
        m = s.read(1)
        prof = s.profile
    ny, nx = m.shape[0] // K, m.shape[1] // K
    t = prof["transform"]
    tk = Affine(t.a * K, 0, t.c, 0, t.e * K, t.f)
    blk = lambda a: a[:ny * K, :nx * K].reshape(ny, K, nx, K)
    for f in sorted(os.listdir(src)):
        if not f.endswith(".tif") or f in ("minneopa_t0_mask.tif", "minneopa_t0_slope.tif"):
            continue
        with rasterio.open(os.path.join(src, f)) as s:
            a = s.read(1).astype(np.float64)
            p = s.profile
        p.update(height=ny, width=nx, transform=tk)
        with rasterio.open(os.path.join(out, f), "w", **p) as d:
            d.write(blk(a).mean(axis=(1, 3)).astype(p["dtype"]), 1)
    z = blk(rasterio.open(os.path.join(src, "minneopa_t0_topography.tif")).read(1).astype(np.float64)).mean(axis=(1, 3))
    landf = blk((m >= 1).astype(float)).mean(axis=(1, 3))   # the fine outlet cell counts with the land
    land = landf >= 0.5
    beside = lambda y, x: [(y + dy, x + dx) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))
                           if 0 <= y + dy < ny and 0 <= x + dx < nx and not land[y + dy, x + dx]]
    edge = [(z[y, x], y, x) for y, x in zip(*np.nonzero(land)) if beside(y, x)]
    _, ey, ex = min(edge)
    oy, ox = min(beside(ey, ex), key=lambda q: z[q])
    mask = np.where(land, 1.0, -9999.0)
    mask[oy, ox] = 2.0
    fy, fx = [int(v[0]) for v in np.nonzero(m == 2)]
    print(f"{ny} x {nx} cells of {K} x {K}; land {int(land.sum())} (fine land {int((m == 1).sum())} / {K * K} = "
          f"{(m == 1).sum() / K / K:.1f}); outlet at row {oy}, column {ox}, ground {z[oy, ox]:.3f} m, beside row {ey}, column "
          f"{ex}, ground {z[ey, ex]:.3f} m; the fine outlet (row {fy}, column {fx}) lies in block ({fy // K}, {fx // K})")
    prof.update(height=ny, width=nx, transform=tk, nodata=-9999.0, dtype="float32")
    with rasterio.open(os.path.join(out, "minneopa_t0_mask.tif"), "w", **prof) as d:
        d.write(mask.astype(np.float32), 1)


if __name__ == "__main__":
    main()
