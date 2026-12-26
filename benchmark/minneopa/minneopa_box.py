"""The Minneopa box and its grid of cells, one definition for make_inputs.py and dem_watershed_widen.py.

The box is the HUC-10 polygon's (-94.4177 -94.0757 44.0337 44.1769), padded. A grid of cpd cells per degree hangs from
the box's NORTHWEST corner, and its cells are exactly 1/cpd degree. Where the box is not a whole number of cells (0.36
by 0.16 degree: 360 cells per degree gives 129.6 by 57.6, 120 gives 43.2 by 19.2), the grid takes the next whole cell
to the east and to the south, so it still covers the whole box. Every grid then shares the northwest corner, and a grid
of cpd cells per degree nests K x K in one of K cpd, row 0 and column 0 at the same corner, as
benchmark/fdepth_scale's comparisons and coarse_watershed_from_fine.py read them. Where the box is whole cells (3600,
1800, 1200, 600, 300, 150, 100 and 10800 cells per degree), the edges are the box's own numbers, unchanged, so inputs
made before this was written are made again to the byte.

Until 2026-12-26 make_inputs.py took round(0.36 cpd) by round(0.16 cpd) cells, which gdalwarp stretched over the box,
and wrote them as 1/cpd-degree cells from the box's southwest corner: at 360 and 120 cells per degree the ground stood
up to about 21 m from where the rasters placed it (benchmark/fdepth_scale/results.txt, Agate job 11229951).
"""
import math

WEST, EAST, SOUTH, NORTH = -94.43, -94.07, 44.02, 44.18   # the HUC-10 polygon's box, padded
LAT0 = 0.5 * (SOUTH + NORTH)   # the latitude of the cells' east-west size: this box's middle, at every grid


def cells(span, cpd):
    """(n, whole): the cells of 1/cpd degree that cover span degrees, and whether span is exactly n of them."""
    n = round(span * cpd)
    if abs(span * cpd - n) < 1e-6:
        return n, True
    return math.ceil(span * cpd), False


def grid(cpd):
    """(west, east, south, north, nx, ny): the box at cpd cells per degree, hung from its northwest corner."""
    nx, whole_x = cells(EAST - WEST, cpd)
    ny, whole_y = cells(NORTH - SOUTH, cpd)
    east = EAST if whole_x else WEST + nx / cpd
    south = SOUTH if whole_y else NORTH - ny / cpd
    return WEST, east, south, NORTH, nx, ny
