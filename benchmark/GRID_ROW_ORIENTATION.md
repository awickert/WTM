# The latitude geometry is assigned to raster rows upside down

**Status, 2026-12-10: established by reading the code; NOT yet confirmed by a run, and NOT fixed.**
Found while writing `tests/et_eff`, whose AREA check only matched the model with the row order
reversed. A fix changes every answer on every domain, so it waits for Andy's decision.

## The chain

1. **Rasters must be north-up.** `src/grid_geometry.cpp:53` refuses a geotransform with `dy >= 0`.
2. **Row 0 of every array is the NORTH row.** GDAL reads top-down into `rd::Array2D`
   (`common/richdem/include/richdem/common/Array2D.hpp`, `RasterIO` into `_data`, index
   `y*width + x`), nothing in `src/` flips an array, and `src/dmda_gather.hpp` maps row `j` of the
   rank-0 array to row `j` of the DMDA.
3. **The geometry gives row 0 the SOUTHERN band.** `src/grid_geometry.cpp:98-106`:
   `latitude(j) = southern_edge + j * ns_deg_per_cell`, used for `cellsize_e_w_metres[j]`,
   `cell_area[j]`, `geom_ew[j]`, `geom_n[j]` and `geom_s[j]`.

So row `k` of the data gets the geometry of row `ny-1-k`. The solver's "north face" (`j+1`) is the
raster's southern neighbor. The scheme is still exactly conservative and self-consistent; it is the
correct discretization of the domain mirrored about its middle latitude.

Everything that reads `cell_area[j]` inherits it: the flux coefficients, every budget volume, and
the depression-hierarchy volumes that set lake levels in FillSpillMerge.

The same indexing is in upstream `master` (`git show master:src/irf.cpp`, the
`southern_edge + cell_idx/cells_per_degree` formula), so this predates the branch. It survived the
2026-07 flux-swap fix and the #124 geotransform migration, neither of which examined which raster
row is `j = 0`. `benchmark/GRID_CONVENTION.md` says "`j` increases northward", which is true of the
formula and false of the data as loaded. `tests/wtm_testgrid.py` and
`examples/island_equilibrium/demo.py` both treat row 0 as north. `src/test_geometry.cpp` checks the
per-`j` formula against its own copy and cannot see the mapping.

## Size

Computed independently in Python from the geotransforms (script and output were in a session
scratch directory; the numbers below are pasted from its output):

    corsica_gebco.tif   H=240  north=43.2  south=41.2
      true area raster row 0 (north, lat 43.1958): 6.259591e+05 m2
      true area raster row H-1 (south, lat 41.2042): 6.460070e+05 m2
      model cell_area[0] (array row 0 = raster row 0 = north): 6.460070e+05  rel err vs true north = +3.2027e-02
      model cell_area[H-1] (= raster south row): 6.259591e+05  rel err vs true south = -3.1034e-02
    continental 25-50 N, 30 arcsec:
      true north row 5.519663e+05  true south row 7.781592e+05  ratio s/n 1.409795
      model row0 gets south area: rel err north row +4.0979e-01; south row -2.9068e-01

The error is zero at the middle latitude and grows towards both edges: about 3% at the edges of a
2-degree island, about 41% and 29% at the edges of a domain spanning 25-50 N.

## The run that would confirm it

A fixture spanning 25-50 N at one cell per degree (NY = 25, NX = 5), land only in the northern
half, uniform precipitation. After one step, compare the booked recharge volume with
`P * dt * sum(true area of the land rows)` and with the same sum over the mirrored rows. The two
predictions differ by tens of percent.

## What a fix involves

Index the latitude from the north edge (`north_edge - (j+1) * ns` for the southern edge of row `j`)
and swap which of `geom_n` / `geom_s` belongs to `j+1` and `j-1` at every stencil site, or flip the
arrays on load and on save. Either way: a regression test on the row mapping itself, every golden
reference regolded, and `GRID_CONVENTION.md` corrected.
