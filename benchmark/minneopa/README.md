# Minneopa Creek

The updated model (`model: fully_coupled`) on the Minneopa Creek watershed (Blue Earth County, Minnesota), from the 1 m
lidar, to equilibrium. Set up 2026-12-22 as a test useful for Uma Ashrani's doctoral work.

**The watershed is the DEM's, not the HUC-10 (Andy, 2026-12-25).** The study area is the outlet's watershed taken from
the DEM with the model's own routing and depression hierarchy (`make_inputs.py 3600 dem`, `inputs_3600_dem_outlet`):
273.37 km^2, against the HUC-10 0702000709's 220.45. The HUC-10 was drawn by hand in 1995-2008 on scanned 1:24,000
topographic maps, a legacy line the Minnesota metadata calls "somewhat subjective"; Andy: "HUCs seem practical for many
purposes but unfit for ours." The HUC-10 inputs below stay for comparison with the earlier sections of `results.txt`,
which were all run on them.

**The result to remember (2026-12-22): two starts, one equilibrium.** At about 30 m (321,763 land
cells), the run from a saturated start and the run from a water table 2 m below ground settle on the
same water table: the largest difference at any cell is 1.2e-09 m, the median 3.4e-12 m, and the two
budgets close to 1.6e-09 and 5.6e-10 of the recharge. One fills from below; the other drains from
every depression full and spilling at once. Nothing was fitted to make them agree (`results.txt`,
section 9). The saturated start ran only after the saddle rule of the same day (section 8).

- `make_inputs.py <cells per degree>`: stitches the twelve USGS 3DEP 1 m tiles and averages them onto a
  latitude-longitude grid (the model takes no other), masks to the HUC-10, writes uniform climate from
  the ERA5 reanalysis. Its header says what is data and what is not. `3600` gives about 30 m cells,
  `10800` about 10 m.
  With `basin` after it, the outside of the watershed has no data in the mask, so that its edge is a
  catchment boundary (`inputs_3600_basin`). With `outlet`, one cell beyond the lowest point of the outline is an
  outlet (2 in the mask) and the rest of the outline is closed (`inputs_3600_basin_outlet`). With `dem`, the land
  is that outlet's watershed from the DEM under the model's own routing and depression hierarchy, every depression
  full, in place of the HUC-10 (`inputs_3600_dem_outlet`, 273.37 km^2 against the HUC-10's 220.45, intersection over
  union 0.6321). It reaches far west of the HUC-10's box, so its box is larger, on the same grid of cells, with the
  HUC-10 inputs' own ground wherever the two overlap.
- The DEM watershed: `benchmark/region_partition/watershed_of_outlet.x` finds it with the model's own network,
  hierarchy and `cells_leave_by`; `dem_watershed.py` checks it against a plain priority flood and compares it with the
  HUC-10 on the HUC-10's box; `dem_watershed_widen.py` widens the box with more tiles of the same lidar project until
  it closes; `dem_watershed_crop.py` cuts the box to it with a margin that changes nothing; `dem_watershed_map.py`
  draws the two outlines over a hillshade. Jobs: `agate_dem_watershed.sbatch`, `agate_dem_watershed_widen.sbatch`.
  Since 2026-12-26 the 30 m topography of `make_inputs.py` is the average of the 1 m cells (`gdalwarp -ovr NONE -et 0`,
  GDAL in its own environment with PROJ_NETWORK off). Against the plain mean of the 1 m cells by center
  (`check_true_average.py`) it differs by a median of 1.9 mm and at most 0.39 m. Inputs so made carry `_1m`; the DEM
  watershed on them is `inputs_3600_dem_outlet_1m` (282.17 km^2, intersection over union 0.9321 with
  `inputs_3600_dem_outlet`, the same outlet cell). `agate_dem_true_average.sbatch` builds them from the tiles, and
  `compare_dem_inputs.py` compares two sets. The earlier inputs averaged the mosaic's fourth overview (about 16 m
  cells); `--overview=3` rebuilds them to the byte, and sections 1 to 92 of `results.txt` ran on them.
- `make_config.sh`: the run's configuration, from `benchmark/red_lakes/config.yaml`.
  With `regions` it is a run on a list of the watershed's cells, from the `basin` inputs;
  `agate_basin.sbatch` makes the owner map and runs it. It reached equilibrium (`results.txt`, section 77).
- `results.txt`: the 30 m runs to equilibrium from both starts, the settled water table, and how the
  stall from a saturated start was traced to one saddle cell and repaired.
- `figures/`: the map of the settled water table's depth, and its script.
- For checking a change to the extended FSM (`results.txt`, sections 33 and 34): `compare_rasters.py`, every
  raster of one run against another's; `old_walk_beside.py`, which runs an older extended FSM beside the present
  one on the same inputs at every evaluation and compares them cell by cell (one rank); and
  `trial_stale_causes.patch`, the counter of why a lake's rate was made again (applies to 3508bff).
- For what the ranks wait for (`results.txt`, section 46): `trial_exchange_trace.patch` (applies to
  8320143; not in the model) has every rank record the moments of its residual and its extended FSM;
  `exchange_trace.py` reads them (waiting against traffic, what the awaited rank was doing, other orders
  of the units worked out from the measured seconds, the residual around the extended FSM);
  `exchange_stalls.py` says whether a slow run lost its time in computing or where ranks meet;
  `cells_by_rank.py` counts the land cells in each rank's rectangle; `agate_exchange_trace.sbatch` and
  `agate_owners_ab.sbatch` are the jobs.
- How many ranks, before a run: `benchmark/region_partition/suggest_ranks.py --network <hierarchy_export.x output>
  --mask <mask>` reads the land cells and the depression hierarchy and prints the rule T(K) ~ max(W/K, P/K + C): W the
  residual work of one rank, P the part a rank does before the extended FillSpillMerge can start its units, C the
  longest chain of overflow among the units. It gives K_bind = (W - P)/C, where the chain starts to set the time, and
  K_useful = 4P/C, past which doubling the ranks gains under 10 % (a proposal), with a predicted curve rank count by rank
  count. Its constants were fitted once from one run (printed with their source); with `--unitwork <one-rank run>` it
  uses that run's measured seconds by unit instead. It predicts the residual only, not the solver's own part.
  `agate_critpath.sbatch` prints it before its runs and again after its one-rank run (`SUGGEST` lines); with
  `INPUTS=inputs_3600_dem_outlet` it runs the DEM watershed. What it said against what was measured: `results.txt`,
  section 90.
- For the cut of the grid among the ranks (`results.txt`, section 47; `parallel.rank_cut`):
  `agate_rank_cut.sbatch` runs the cuts in turn with one build; `rank_cut_table.py` makes one row a run
  from its lines; `pass_by_cells.py` fits a rank's pass seconds to its land cells and its other cells.

The tiles, the boundary and the runs are in `/home/awickert/models/WTM-data/minneopa/`, outside the
repository (3.4 GB of tiles).

Not done: the 10 m and 3 m grids; culverts and bridges cut through the lidar surface; ground
properties from data.
