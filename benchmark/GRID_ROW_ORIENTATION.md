# The latitude geometry is assigned to raster rows upside down

**Status, 2026-12-10: FIXED** in `a8c0f52` (option (iii) below: one function, no stencil edit), with
the face factors renamed by index direction in `082aeeb` (`geom_n`/`geom_s` are now
`geom_jp1`/`geom_jm1`). The fix, its proof and what it moved are in "The fix" at the end. Everything
before that section is the diagnosis as it was written before the fix, kept as the record; its line
numbers and names are those of `0400c29`.

Found while writing `tests/et_eff`, whose AREA check only matched the model with the row order
reversed. The working files for everything below (scripts, configs, run outputs, a running log of
every place checked) were in a session scratch directory, `mirror/`; the numbers are pasted from
their output.

## Summary of the diagnosis

- **One source, inherited consistently everywhere.** The only place a row index becomes a latitude
  is `src/grid_geometry.cpp:98-106`. Every consumer (flux stencil, storage, budgets, recharge
  volumes, FillSpillMerge and depression-hierarchy volumes, the boundary condition, MPI) indexes
  that geometry by array row, so the whole model is the exact, conservative discretization of the
  domain **reflected about its middle latitude**. Outputs overlay the inputs correctly; only the
  physics applied to each row is mirrored.
- **Size.** Corsica (41.2-43.2 N), C4 configuration: water table differs by up to 1.18 m, median
  0.043 m over land; lakes unchanged. A synthetic 25-50 N domain: up to 82.7 m, median 2.05 m,
  with the northern fifth too wet by 5.7 m on average and the southern fifth too dry by 8.4 m;
  lakes unchanged. Controls on equator-centered copies of both domains (where mirrored and true
  geometry coincide) differ by less than 1e-9 m, so all of it is geometry.
- **Since when.** Since 2021-02-19 (`2af9ecc`, inputs switched from NetCDF to GeoTIFF read through
  GDAL) for any north-up input. v2.0.1 carries it. Earlier NetCDF-era results were correct if their
  files stored latitude ascending, which the code cannot tell us.
- **Recommended fix.** Compute the true latitude of each row in `cell_size_area` and define the two
  north-south face factors by index direction, touching one function and no stencil.

## Confirmed by a run

`tests/et_eff` has precipitation that varies by row, so the volume the model books in its first step
depends on which area each raster row is given. The model's booking (run-log columns 19 + 27 at step
0, arm `e1`) against two predictions computed in Python from the input rasters, read north-first:

    raster rows read north-first (rasterio); domain lat -45.00 to -44.76
    model, col 19 + col 27 at step 0 (pasted from the suite's AREA line): 6.107854999090e+07
    prediction, raster row k given the area of band k counted from the SOUTH edge (mirrored): 6.107854999092e+07  rel diff 2.501e-13
    prediction, raster row k given its own latitude's area (true):                            6.106186346892e+07  rel diff 2.733e-04

The model matches the mirrored assignment at the run log's print precision and misses the true one
by nine orders more. The suite's AREA check asserts the mirrored assignment on every run, so it will
fail, as it should, the day the geometry is fixed.

## The chain

1. **Rasters must be north-up.** `src/grid_geometry.cpp:53` refuses a topography geotransform with
   `dy >= 0`.
2. **Row 0 of every array is the NORTH row.** GDAL reads top-down into `rd::Array2D`
   (`common/richdem/include/richdem/common/Array2D.hpp:453`, `RasterIO` into `_data`, index
   `y*width + x`), nothing in `src/` flips an array, and `src/dmda_gather.hpp` maps row `j` of the
   rank-0 array to row `j` of the DMDA.
3. **The geometry gives row 0 the SOUTHERN band.** `src/grid_geometry.cpp:98-106`:
   `latitude(j) = southern_edge + j * ns_deg_per_cell`, used for `cellsize_e_w_metres[j]`,
   `cell_area[j]`, `geom_ew[j]`, `geom_n[j]` and `geom_s[j]` (lines 117-131). `southern_edge`
   itself (line 59) is correct.

So row `k` of the data gets the geometry of row `ny-1-k`. The solver's "north face" (`j+1`) is the
raster's southern neighbor.

## Inventory: where a row index meets geometry

Every site below was read; "clean" means direction-independent apart from the geometry it is handed.

| what | where | sees mirrored geometry? | what comes out wrong |
|---|---|---|---|
| geometry itself | `grid_geometry.cpp:98-131`, called by `WTM.cpp:165-170, 182-187, 199-204` and `run_dephier.cpp:51-52` | the source | every per-row size |
| flux stencil | `transient_groundwater.cpp` 656-657, 677-678, 684-685, 959, 2950, 3254, 3484-3485, 3659; per-row vectors filled in `DMDA_array_pack.cpp:26-30` | yes; `gn[j]` always pairs with `j+1`, `gs[j]` with `j-1`, and `geom_n[j] == geom_s[j+1]` exactly | lateral conductances: the E-W conductance and the N-S face lengths of the reflected domain |
| storage and budget volumes | `irf.cpp:420, 516-518`; `WTM.cpp:413, 420, 516-518, 665, 678, 743, 824, 826, 872, 1148, 1218, 1234, 1637`; `transient_groundwater.cpp:514-516, 775, 782, 884-885, 2368, 2381, 2394, 2428, 2446, 2562, 2569` | yes | every reported volume, by the per-row area error; budgets still close because both sides use the same areas |
| depression hierarchy | `dephier.hpp:850-851` | yes | depression areas and volumes, hence how much water a lake holds before it spills |
| FillSpillMerge | `fill_spill_merge.hpp:349-353, 439, 452-458, 501, 578-581, 949-992, 1574-1639, 1765` | yes | water moved between rows (`501` rescales by the area ratio), flow distances, lake filling |
| land boundary `neumann_toposlope` | `transient_groundwater.cpp:677-678, 684-685` | face length only | the slope extrapolation (`topo[j]-topo[j∓1]`) is orientation-symmetric: clean |
| MPI decomposition, gather/scatter | `dmda_gather.hpp:9`; geometry broadcast per global row, `WTM.cpp:167-170` | identically at any rank count | clean |
| raster output | `Array2D::saveGDAL`, `Array2D.hpp:1095-1167`; `WTM.cpp:1309, 1315, 1963, 1967` | n/a | clean: rows written in the order read, with the input's geotransform, so outputs overlay inputs |
| restart, snapshot | the same rasters; `coupling_snapshot.hpp:163-164` stores the geometry as built | consistent | clean |
| climate, fdepth | `irf.cpp:34, 96, 160, 261, 396` (`setup_fdepth(slope, winter_temp)`, pointwise) | no | clean; nothing else in `src/` reads a latitude |
| east-west, longitude | `geom_ew[j]` serves both E and W faces; `gt[0]` is read only for the missing-geotransform sentinel (`grid_geometry.cpp:30`) | no | clean |
| hemisphere | only `cos(lat)`, which is even | no | clean; nothing assumes a hemisphere, and a domain may cross the equator |

Two things found on the way, separate from the mirroring. Only the topography's geotransform is
read (`grid_geometry.cpp:26-55`); every other raster's orientation and extent are accepted
unchecked. The D8 neighbor order (`common/richdem/include/richdem/common/constants.hpp:44-45`) is
direction-dependent, so tie-breaking could in principle differ between orientations; the controls
below measured no effect from it.

## History

- **2018, Fortran** (`d2e1569` area.f90; the Fan-lineage program in `7f9b1be`, `SEDGE = -27` for
  Madagascar): latitude `SEDGE + j/delta`, counted from the south. Correct for arrays stored
  south-first.
- **2019-07-29 to 2021-02-18, C++ reading NetCDF** (`11517db` onward): `xlat[j] = j/dltxy + sedge`,
  inputs read by `common/netcdf.hpp` `LoadNetCDF`, which copies the file's storage order with no
  flip. Files were named `*_rotated.nc`, so some reorientation happened outside the code. A NetCDF
  stored with latitude ascending (the climate-model convention, and GDAL's netCDF writer default)
  puts the south in row 0, and then the geometry was **correct**. Which way those files ran cannot
  be determined from the repository.
- **2021-02-19, `2af9ecc` "Removing netcdf dependency"**: inputs become GeoTIFF through GDAL, read
  top-down. From here a standard north-up GeoTIFF is **mirrored**. No commit in WTM's own `src/`
  has ever called `flipVert` or `flipHorz` (checked at `11517db`, `f23ebbd`, `2af9ecc`, `a602366`,
  `26a6035` and `master`).
- **v2.0.1** (`master` `4523547`, 2024-07-03; the clean baseline at
  `/home/awickert/models/kcallaghan-wtm`): `irf.cpp:279`, latitude = `cell_idx/cells_per_degree +
  southern_edge` with `southern_edge` from the config; its README (line 24) says inputs are all
  GeoTIFF. North-up inputs: mirrored. A south-up GeoTIFF (`dy > 0`) was accepted with no check and
  would have been geometrically correct, with outputs that overlay, since `saveGDAL` copies the
  geotransform.
- **2026-08-22, `77dd52f` (#124)**: geometry from the geotransform, and the first refusal of
  `dy >= 0`. From this commit the one orientation that was correct is refused.
- **Uma Shrani's fork** (github.com/uashrani/WTM, four commits after v2.0.1): the same south-first
  formula for lat-lon grids; its new xy (meters) grid (`4895281`) has no latitude dependence and so
  no mirroring.

As far as the code shows: any result produced since February 2021 from north-up GeoTIFFs,
including anything run with v2.0.1, carries the error. A result produced from south-up GeoTIFFs
before #124 does not. What the inputs of any particular published run looked like is not in the
repository and cannot be determined here.

## Size on real answers

**Per-row area error**, computed independently in Python from the geotransforms (first pass,
before the runs below):

    corsica_gebco.tif   H=240  north=43.2  south=41.2
      true area raster row 0 (north, lat 43.1958): 6.259591e+05 m2
      true area raster row H-1 (south, lat 41.2042): 6.460070e+05 m2
      model cell_area[0] (array row 0 = raster row 0 = north): 6.460070e+05  rel err vs true north = +3.2027e-02
      model cell_area[H-1] (= raster south row): 6.259591e+05  rel err vs true south = -3.1034e-02
    continental 25-50 N, 30 arcsec:
      true north row 5.519663e+05  true south row 7.781592e+05  ratio s/n 1.409795
      model row0 gets south area: rel err north row +4.0979e-01; south row -2.9068e-01

The error is zero at the middle latitude and grows towards both edges.

**Method: flipped inputs.** Flip every input raster vertically and leave the geotransform alone.
Then array row `k` holds the data of raster row `ny-1-k` and receives the band `k` up from the
south, which is that data row's own latitude: the run is the corrected model, with flipped output.
Flipping the output back gives the corrected answer on the original grid, from the current binary,
with no code change.

**The method, checked on the known answer** (`tests/et_eff`, arm `e1`, 2 yr; col 19 + col 27 at
step 0; 0.83 s and 0.80 s wall):

    original inputs:  6.107854999090e+07  rel diff vs MIRRORED pred 2.502e-13   vs TRUE pred 2.733e-04
    flipped inputs:   6.106186346900e+07  rel diff vs MIRRORED pred 2.732e-04   vs TRUE pred 1.313e-12

**Controls for anything else that depends on orientation.** cos(latitude) is even, so on a domain
symmetric about the equator the mirrored and true geometries are identical, and a flipped run can
differ from an unflipped one only through orientation-dependent behavior (tie-breaking, ordering,
round-off). Each domain below was rerun re-georeferenced to straddle the equator, both ways.

**Definitions** (printed by the comparison script above its results): `d = wtd_current -
wtd_corrected`, in meters of head, on land cells; "ponded" is a land cell with `wtd > 0` (a
choice); lakes are 8-connected ponded components of the corrected run (a choice), and a lake's
level is the mean of `topo + wtd` over its cells, compared on the same cells in both runs. Run-log
volumes are each model's own bookings.

### (a) Corsica, `_work_137/cfg_C4.yaml`

Changed only `io.source`, `run.initial_water_table` (the 20000-yr restart, flipped for the
corrected run) and `output.directory`. The unflipped run reproduces the committed C4 630-yr table to
max |d| 1.326e-09 m. Wall: 878.77 s and 857.23 s (four runs in parallel on a machine loaded ~70 by
other work; C4 alone took ~2.5 min).

    land cells 14064
    630 yr: max|d| 1.1828 m  median|d| 4.3332e-02 m  mean d -1.2892e-02 m  p99|d| 0.5249 m
            cells |d|>0.1 m: 3944   >1 m: 8
    time-mean over the last 210 yr (one limit-cycle period): max|d| 1.1827 m  median|d| 4.3332e-02 m
    by band, mean d:  42.8-43.2 N +0.182 m | 42.4-42.8 +0.079 | 42.0-42.4 +0.002 | 41.6-42.0 -0.087 | 41.2-41.6 -0.166
    largest |d|: lat 42.938, topo 350 m, wtd -32.138 (current) vs -33.320 (corrected)
    ponded cells 254 vs 254; sum of positive wtd 4777.0000 m vs 4777.0000 m
    142 lakes: level difference 0.0000 m on every one
    run log, 630 yr:  total_recharge_added 2.269614e+12 vs 2.270814e+12 m3
                      recharge_direct      6.531824e+11 vs 6.544756e+11 m3
                      total_evap_removed   6.770121e+10 vs 6.788803e+10 m3
    max|d| over time: 1.071 (105 yr), 1.152 (210), 1.180 (315), 1.183 (420, 525, 630)
    CONTROL at -1..1 N: max|d| 0.0000 m, median|d| 5.1159e-13 m; run-log totals identical

The restart began from the mirrored model's settled state; the difference stops growing by 420 yr,
so 630 yr is long enough for this comparison.

### (b) A synthetic domain spanning 25-50 N

Every one of these is a choice, made to keep the run short and the cause clean: 8 cells per degree;
200 rows by 48 columns (6 degrees of longitude, west edge 100 W); terrain from
`tests/spectral_terrain.fractal_terrain` (beta 2.0, relief 2000 m, base -300 m, seed 7, kmax 24),
ocean where it falls below 0 m plus the one-cell ring (8776 land cells of 9600); slope by central
differences at each row's true latitude, as `examples/island_equilibrium/demo.py` does; forcing
uniform and equal to the Corsica demo's (P 0.22, E 0.10, open-water E 0.30 m/yr, runoff ratio 0.5,
ksat 1e-4 m/s, porosity 0.25, winter temperature 0 C); cold start at -20 m; C4's solver and
coupling settings at a fixed 100-yr step for 300 steps. Wall: 58.51 s and 54.27 s.

    30 kyr: max|d| 82.6872 m  median|d| 2.0466 m  mean d -0.3255 m  p99|d| 47.8926 m
            cells |d|>0.1 m: 7216   >1 m: 5542   (of 8776)
    by band, mean d:  45-50 N +5.672 m | 40-45 +2.798 | 35-40 -0.175 | 30-35 -1.974 | 25-30 -8.416
    largest |d|: lat 25.938, wtd -160.174 (current) vs -77.487 (corrected)
    ponded cells 1205 vs 1205; sum of positive wtd 120303.9914 m vs 120303.9914 m
    37 lakes: level difference 0.0000 m on every one
    run log, 30 kyr:  total_recharge_added 9.232009e+15 vs 9.210572e+15 m3
                      stored_volume        6.630058e+12 vs 6.582341e+12 m3
    max|d| 82.687 m at every snapshot from 5 kyr to 30 kyr (settled)
    CONTROL at -12.5..12.5: max|d| 0.0000 m, median|d| 1.1369e-13 m; run-log totals identical

### Reading these numbers (hypothesis, not measured)

Lakes did not move on either domain because at these settled states every lake stands at its spill
elevation, which geometry cannot change; a lake that is not full, or a transient, would see the
depression volumes directly. The water table below ground moves because the reflected domain has
the wrong E-W conductance and face lengths row by row: the current model makes the high-latitude
rows behave like low-latitude ones and the reverse, so the error changes sign across the middle
latitude and grows towards both edges, as the per-row area error does (about 3% at Corsica's
edges, 41% and 29% at the edges of 25-50 N). Uniform forcing was used on purpose; a forcing that
varies with latitude would add a direct volume error on top.

## Tests

Survey of every test fixture's latitude span (largest per-row area error of the mirrored
assignment):

| moves when fixed | equator-adjacent, error <= 4.0e-06 | immune |
|---|---|---|
| fsm_cascade 1.5e-01 (local file 0-30 N), fsm_fullness 9.0e-02, multilake 6.6e-02, coupling_iteration 3.9e-02, local_ledger 3.9e-02, recharge_consistency 3.8e-02, golden 2.6e-02, fsm_consistency 2.6e-02, fsm_exit_path (-45 inputs) 2.6e-02, lake_evap_equals_et 2.6e-02, snapshot_restart 8.6e-03, et_eff 4.0e-03, ghost_cell 3.5e-03 | adaptive_restart, adaptive_water, boundary_analytic, boundary_consistency, direct_to_runoff, dt_sensitivity, flicker_evap, ghost_boundary, limit_cycle, runoff_collector, solver_consistency, storage_equivalence, tolerance_independence, variable_porosity | fsm_exit_path `inputs_centre_eq` (symmetric about the equator) |

- **Assume the mirrored assignment, and fail on a fix:** `tests/et_eff` AREA (`run.sh:328-338`
  copies the south-first formula); the committed `tests/golden` references (-45 to -43.4);
  `src/test_geometry.cpp:52-53`, which asserts the E-W width shrinks as `j` increases and calls that
  "northward".
- **Assume the true assignment, silently inconsistent today:** `tests/wtm_testgrid.py:33` (row 0 =
  north) and `examples/island_equilibrium/demo.py:244`, whose slope uses each row's true latitude
  while WTM applies the mirrored geometry to the same row. No test recomputes a true-oriented area.
- **Insensitive by construction:** every identity test (conservation, rank invariance, ledgers),
  because the reflected domain is self-consistent; `boundary_consistency`, whose padding is one
  cell on each side and so lines up either way; the left-right mirror checks of `fsm_exit_path`.
- Unrelated, seen on the way: `tests/fsm_cascade/inputs` is an untracked local file dated Aug 21,
  georeferenced 0-30 N at one cell per degree, while `make_inputs.py` (changed 2026-08-22) writes
  ten cells per degree from 45 S. The local fixture is stale against its generator.

**Why nothing caught it.** `test_geometry.cpp` checks `cell_size_area` from a hand-set
`southern_edge` and never passes through a raster, so the row-to-raster mapping is outside what it
can see. The 2026-07 flux-swap fix was proven by exact conservation, which the reflected domain
satisfies exactly. Golden references are captured from the model itself. Most small fixtures sit
between 0 and 0.17 N, where the error is below 4e-6. `GRID_CONVENTION.md` stated "`j` increases
northward" from the formula without checking the loader.

**The single test that would have caught it:** a north-up raster with forcing in only its north row,
one step, booked volume equal to `P * dt * A(northernmost band)`. At unit level:
`derive_grid_geometry` plus `cell_size_area` from a `dy < 0` geotransform, asserting `cell_area[0]`
equals the analytic area of the band `[north - ns, north]`.

## Fix options (costed, not implemented)

| option | sites touched | risk | MPI, vendored code |
|---|---|---|---|
| (i) latitude from the north edge, and swap `gn`/`gs` pairing at every stencil site | `cell_size_area` + 8 stencil sites (12 lines) in `transient_groundwater.cpp`: 656-657, 677-678, 684-685, 959, 2950, 3254, 3484-3485, 3659 | a half-swapped site breaks conservation at one face (the budget tests would see it); a consistently mis-swapped pair would not be seen | unaffected |
| (ii) flip every array on load and on save | 34 load sites (`irf.cpp` 32, `run_dephier.cpp` 2), 6 save sites (`WTM.cpp` 1309, 1315, 1963, 1967; `run_dephier.cpp` 73-74), the restart path | one raster left unflipped misaligns data by row, silently: a worse bug than this one | rank 0 then holds the south; vendored code unaffected |
| (iii) **recommended:** fix at the source | `cell_size_area` only: the true latitude of row `j` (north edge minus `j` cells), and the two N-S face factors defined by index direction (the face toward `j+1` is the raster-south face, the face toward `j-1` the north face). Then, as its own commit, rename `geom_n`/`geom_s` to names that say "toward `j+1`/`j-1`" | lowest: one function, no stencil edit; `geom_n[j] == geom_s[j+1]` still holds | unaffected |

The reason for (iii): the defect lives in one function, and every consumer already treats the
geometry as a per-row lookup paired with an index direction, so correcting the lookup corrects all
of them at once. (i) reaches the same physics by editing twelve stencil lines that are correct
today; (ii) moves the data, which is where the risk is highest.

Every option needs: `tests/golden` regolded; et_eff AREA pointed at the true area (it fails today at
rel 2.733e-04 against a tolerance of 2e-11, so it is already proven to bite); the wording of
`test_geometry.cpp:52-53`; `GRID_CONVENTION.md` corrected; and every off-equator fixture in the table
above rechecked.

**How to prove the fix.** (1) The unit test on the mapping above. (2) et_eff AREA against the true
area. (3) The flipped-input runs here as an independent reference: the fixed binary on the
original inputs must reproduce the current binary on flipped inputs, flipped back, to the control
floor measured above (below 1e-9 m on both Corsica and the 25-50 N domain).

## The fix (2026-12-10)

**What changed.** `cell_size_area` (`src/grid_geometry.cpp`) gives array row `j` the band between the
lines of latitude `j` and `j+1` cells DOWN from the north edge, written `southern_edge + (ny - k) *
ns_deg_per_cell` for line `k`. The face factor toward `j+1` (the raster's south face) is the E-W
length at line `j+1`, the one toward `j-1` the length at line `j`, so row `j`'s face toward `j+1` and
row `j+1`'s face toward `j` are the same line by the same expression, bit for bit. Every stencil site
listed above already paired them by index and was read again; none changed.

**Tests that act where it happens** (written first, failing on the pre-fix binary):
`src/test_geometry.cpp` builds the geometry through `derive_grid_geometry` from a north-up
geotransform (60 N to the equator, 6-degree rows) and asserts each row's area and each shared face
against its edge latitudes (pre-fix: 38 assertions failed); `tests/row_geometry` (in the required set,
tag `row-geometry`) puts precipitation on the northernmost land row and checks the step-0 booking
against `P * dt * A(48-54 N)`: pre-fix `|rel|` 5.695e-01, fixed 3.011e-13. `tests/et_eff` AREA now
copies the true assignment: 1.313e-12 (the mirrored copy misses by 2.733e-04).

**Proof against references the fix was not fitted to**, |d wtd| over land, fixed binary on the
original inputs:

| reference (pre-fix binary) | Corsica C4ow, 630 yr | 25-50 N, 30 kyr |
|---|---|---|
| same arrays georeferenced to the mirror hemisphere (true geometry, same memory order) | 0.0 at every one of 631 snapshots | 0.0 at every one of 31 snapshots |
| every input flipped vertically, output flipped back (the method above) | final max 2.1223e-09 m, median 3.4106e-13 m; max over snapshots 5.7909e-07 m | final max 1.5916e-12 m, median 1.1369e-13 m; max over snapshots 5.2557e-09 m |
| equator-straddling copies, fixed vs pre-fix binary | 0.0 at every snapshot | 0.0 at every snapshot |

Run-log totals agree to all 13 printed digits in every row. The hemisphere-mirror reference is the
sharper one: the pre-fix binary given latitudes of the opposite sign assigns every row its own
|latitude|, and `cos` is even, so the two runs do the same arithmetic in the same order.

**A correction to the diagnosis above.** It reports the equator controls as "max|d| 0.0000 m" and
summarizes them as "less than 1e-9 m". That was four-decimal printing. At full precision the Corsica
control (same binary, flipped against unflipped, equator-centered) reaches 6.534e-06 m (yr 592) and
ends at 1.7367e-06 m, median 5.1e-13 m: the limit cycle amplifies round-off once its plunge limb
arrives, about 240 yr in. That is the orientation floor on Corsica, and the flipped-input agreement
above (5.79e-07 m) sits below it. On the `tests/golden` runoff fixtures the floor is much larger: the
pre-fix binary moves 39.0, 39.0 and 5.7 m (`default_runoff`, `fsm_runoff`, `fsm_runoff_hi`) between
flipped and unflipped equator-centered copies, where the geometry is identical, so FillSpillMerge's
routing there depends on orientation (D8 tie-breaks) apart from geometry. The flip method cannot
validate those cases; the hemisphere-mirror method reproduces all eleven golden references to at most
1.10e-08 m.

**What moved, measured with today's binary** (pre-fix against fixed, original inputs, land):
Corsica C4ow final max 1.1828 m, median 4.3332e-02 m; 25-50 N final max 82.689 m, median 2.0579 m;
every `tests/golden` reference (all sit near 45 S), from 1.30e-09 m (`below_ground`) to 2.27e+01 m
(`default_runoff`, two cells switching state); details in the regold commit `85d1f14`.

**Corsica C4 after the fix** (`examples/island_equilibrium/_work_137/C4fix`, `cfg_C4ow.yaml` with only
the output directory changed, `analyze_C4fix.py`): both sites still have a 0.000 m span over yr
315-630 (site 1 at wtd -3.594 m against -3.576 m before), the same 254 ponded cells holding
4777.000 m, the largest land span 0.986 m (1.001 m before), `|col 17|/col 9` 4.139e-09. It restarts
from the 20000-yr table the mirrored model settled to, so the first centuries are an adjustment: the
difference from C4ow grows from 0.194 m (yr 1) to 1.152 m (yr 210) and holds at 1.1828 m from yr 525,
median 4.33e-02 m from yr 315. The window yr 315-630 is past that, but the restart itself was never
the fixed model's own equilibrium.

