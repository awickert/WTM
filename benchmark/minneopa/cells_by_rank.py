#!/usr/bin/env python3
"""
THE LAND CELLS EACH RANK'S RECTANGLE HOLDS, BESIDE THE SECONDS OF ITS PASS OVER ITS CELLS (results.txt, 46).

    cells_by_rank.py <mask.tif> <ranks> <job output with exchange_trace.py part (5)> <owners, e.g. catchment>

The grid is cut as PETSc's DMDA cuts it when left to decide (m columns by n rows of rectangles, m the whole number
nearest sqrt(M * ranks / N) or the next below it that divides the ranks; equal widths, the remainder to the first).
Whether row 0 of the raster is the DMDA's j = 0 is not assumed: both are tried, and the one whose land cells follow
the measured seconds better is used and named.
Then, for the same mask: the most land cells in any rectangle (the rank every other waits for) under other cuts of
the grid into the same number of rectangles in rows and columns: with equal widths; with each cut where the running
count of land cells crosses an equal share, the columns and the rows each from the whole grid; and the same made
again eight times from the strip that holds the busiest rectangle.
A COUNT OF CELLS, NOT A RUN: nothing here was built or timed with another cut.
"""
import sys

import numpy as np
from osgeo import gdal

gdal.UseExceptions()


def petsc_shape(M, N, size):
    m = int(0.5 + (M * size / N) ** 0.5)
    m = max(1, min(m, size))
    while m > 0 and size % m:
        m -= 1
    return m, size // m


def even(M, m):
    return [M // m + (1 if i < M % m else 0) for i in range(m)]


def counts(land, lx, ly):
    xs, ys = np.cumsum([0] + lx), np.cumsum([0] + ly)
    return np.array([[int(land[ys[j]:ys[j + 1], xs[i]:xs[i + 1]].sum()) for i in range(len(lx))] for j in range(len(ly))])


def by_share(profile, parts):
    """Cut a row of counts into `parts` runs, each cut where the running count crosses an equal share."""
    c = np.cumsum(profile)
    cuts = [0] + [int(np.searchsorted(c, c[-1] * k / parts)) + 1 for k in range(1, parts)] + [len(profile)]
    return [cuts[k + 1] - cuts[k] for k in range(parts)]


def main():
    mask, size, out, owners = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    ds = gdal.Open(mask)                                   # (kept: the band is the dataset's)
    land = ds.GetRasterBand(1).ReadAsArray() != 0
    N, M = land.shape
    m, n = petsc_shape(M, N, size)
    secs = {}
    on = False
    for line in open(out, errors="replace"):
        if not line.startswith(f"EXCHTRACE {owners} |"):
            continue
        body = line.split("|", 1)[1]
        if body.strip().startswith("rank  cells  lake_in"):
            on = True
            continue
        if on:
            p = body.split()
            if len(p) > 3 and p[0].isdigit():
                secs[int(p[0])] = float(p[1])
            else:
                on = False
    if len(secs) != size:
        sys.exit(f"{out}: found the cells' seconds of {len(secs)} ranks, not {size}")
    s = np.array([secs[r] for r in range(size)])
    best = None
    for name, grid in (("row 0 of the raster is j = 0", land), ("row 0 of the raster is the last j", land[::-1])):
        c = counts(grid, even(M, m), even(N, n)).ravel()
        r = float(np.corrcoef(c, s)[0, 1])
        if best is None or r > best[0]:
            best = (r, name, grid, c)
    r, name, grid, c = best
    print(f"{mask.split('/')[-1]}: {M} by {N} cells, {int(land.sum())} of them land; {size} ranks as {m} columns by {n} rows of rectangles; {name} "
          f"(correlation of land cells with seconds {r:.4f})")
    print(f"the pass over the cells, {owners} run of {out.split('/')[-1]}: seconds summed over the evaluations, by rank")
    print("rank  land cells  share of the land  seconds  seconds per million land cells")
    for k in range(size):
        print(f"{k:4d}  {c[k]:10d}  {100 * c[k] / c.sum():16.2f}%  {s[k]:7.3f}  {1e6 * s[k] / max(c[k], 1):10.3f}")
    slope, at0 = (float(v) for v in np.polyfit(c, s, 1))
    print(f"the line through the {size} ranks: {1e6 * slope:.3f} s per million land cells, and {at0:.3f} s at no land cells")
    print(f"land cells: the most in a rectangle {c.max()}, the mean {c.mean():.0f}, most / mean {c.max() / c.mean():.3f}; "
          f"seconds: most {s.max():.3f}, mean {s.mean():.3f}, most / mean {s.max() / s.mean():.3f}")
    print("\nOTHER CUTS OF THE SAME GRID INTO THE SAME NUMBER OF RECTANGLES (land cells; 'most / mean' is what the slowest rank's pass would be of an even one):")
    print("columns x rows   cuts                              most in a rectangle   most / mean   fewest")
    col, row = grid.sum(axis=0), grid.sum(axis=1)
    for mm in range(1, size + 1):
        if size % mm:
            continue
        nn = size // mm
        tries = [("equal widths", even(M, mm), even(N, nn)), ("by land, each way by itself", by_share(col, mm), by_share(row, nn))]
        lx, ly = by_share(col, mm), by_share(row, nn)
        for _ in range(8):
            cc = counts(grid, lx, ly)
            j = int(np.argmax(cc.max(axis=1)))
            ys = np.cumsum([0] + ly)
            lx = by_share(grid[ys[j]:ys[j + 1]].sum(axis=0), mm)
            cc = counts(grid, lx, ly)
            i = int(np.argmax(cc.max(axis=0)))
            xs = np.cumsum([0] + lx)
            ly = by_share(grid[:, xs[i]:xs[i + 1]].sum(axis=1), nn)
        tries.append(("by land, by the busiest strip", lx, ly))
        for label, lx, ly in tries:
            if min(lx) < 2 or min(ly) < 2:
                continue
            cc = counts(grid, lx, ly)
            print(f"{mm:3d} x {nn:<3d}        {label:32s}  {cc.max():19d}   {cc.max() / cc.mean():11.3f}   {cc.min()}")


if __name__ == "__main__":
    main()
