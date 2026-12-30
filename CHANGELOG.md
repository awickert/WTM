# Changelog

All notable changes to WTM are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

Work since v2.0.1. Two headline changes: **the lakes and the groundwater are one simultaneous solve**
(`model: fully_coupled`), and **configuration is now
nested YAML, with one set of settings for each of the three models** (`fully_coupled` and `sequentially_coupled`,
which step through time, and since 2026-12-29 `bvp`, the boundary-value problem: given known lake levels, the resting
water table between them, solved once). The two time-stepping models were named `integrated` and
`separate` until 2026-12-27 (see "Changed"); the entries below use the new names, `fully_coupled` and
`sequentially_coupled`, except where they quote. Entries written before 2026-12-24 say `routing: in_solve` for what is
now `model: fully_coupled`, and `config.yaml` for the two reference files. Entries written before 2026-12-29 say
`run.type: bvp` for what is now `model: bvp`, "the two models" for the two that step through time, and "the two
reference files" where there are now three (`config_bvp.yaml`). (This paragraph said until 2026-12-21 that
the surface-transition tapers were the default evaporation model. They have been off by default since 2026-12-10; see
"Changed".)

**The lakes and the groundwater are one solve.** Every lake of the depression hierarchy is
followed inside the groundwater solve, through each stage of a step, event by event, and each
cell's evaporation is taken along the path it follows through the stage. FillSpillMerge, which
moved surface water between solves, is not used by this model; its coupling remains
as `model: sequentially_coupled`, with `routing: continuous` or `impulse`. The single solve holds its answer at long steps where the
coupling does not (Corsica, 100 yr: about 1 cm at 10-yr steps) and costs about 1.5 times as much
per step (`benchmark/red_lakes`, 20 yr at 1-yr steps, one rank: about 8.5 s against 5.5 s). It also holds a
leaking sill cell under a lake at its ground to rounding (7.1e-15 m), where the coupling leaves it millimeters
below at a depth that depends on the time step and the surface smoothing width (see "Known limitations"). It is
built for Anderson with TR-BDF2 and the active set, and offers no other solver. With
`surface_water.routing: off` it solves the groundwater alone, without lakes: what reaches the
surface leaves the model and is booked as run off to the ocean. (Added 2026-12-25; compiled, and
not yet run.)

**The serial FillSpillMerge is out of the fully coupled model's coupling** (2026-12-25; `dev.fill_spill_merge: false`, now the
default). The paragraph above said FillSpillMerge is not used by this model; until 2026-12-25 that was not true of the
code: the coupling still ran it twice a pass on rank 0 (the step's water, then the leveling of the table of record),
handed no water, re-leveling lakes the solve had already leveled. On Minneopa at 30 m it cost about 20 s a run at every
rank count and made 463 coupling passes against 123. Without it the same equilibrium is reached to 1.3e-04 m, in about
40 % less wall time at 16 ranks (`benchmark/minneopa/results.txt`, sections 84, 86 and 88). How it outlived the plan is
in the forensic note of 2026-12-25. Since 2026-12-26 it is gone from the fully coupled model altogether, with
`dev.fill_spill_merge`, and a supplied starting table is taken up by the extended FSM itself (see "Removed").

**A step rejection for cells that cross their neighbors is now a setting, off** (`solver.time_step.crossing_rule`,
2026-12-25). It rejected a step when a land cell's water table ended below all its neighbors' heads; on Minneopa it cost
5044 evaluations against 3200 and moved the settled table by at most 3.3e-04 m (section 79).

**A lake at a flat's level has one rest** (2026-12-28, branch flat-at-level). A lake gives the ground at its level one
even sheet: a cell below its surface takes the sheet and nothing else, and a losing cell at its surface takes the sheet
up to what it lacks there, held at its surface when the sheet covers it (`wtm::lake_sheet_rate`, a water-filling, in
place of the pro-rata share). Until now a cell below its surface was also given what it lacked at its own head, so it
moved by the sheet alone whatever its head, and the fully coupled model's equilibrium on the bowl whose spill side is a
flat column at the full lake's level (`bowl_spilling_flat_sill`) was a family: four starts settled up to 0.1616424 m
apart. Now they agree to 4.968133e-10 m (no land evaporation) and 1.615769e-09 m (0.01 m/yr), Agate job 11442341.
That lake does not spill: it stands at the flat's level and gives the flat its whole surplus (4.350660 m/yr on each of
the 7 cells, none at its surface), a rest that neither holds the flat at the level nor lets it go, so the BVP's spill
and full arms stay apart from it (3.438e-01 m of water). Against the base build every raster of 46 of the 48 suite
runs of `check.sh --model fully_coupled required`, `--model sequentially_coupled required` and
`tests/bvp_equals_equilibrium` is bit-identical; `lake_in_solve` moves (its stiff transient arms k3, two 20-yr steps
onto their grounds, by up to 5.029e-01 m at 72 cells, all its assertions passing) and the settled lake cases of
`bvp_equals_equilibrium` by at most 3.229e-09 m. Checked before the merge (2026-12-28,
`benchmark/flat_at_level_checks`): the move in `lake_in_solve` is how a lake that has less than its ground's losing
cells lack shares it out, pro rata to each cell's lack before (0.054 to 0.245 m/yr on four cells of one ground in one
stage) and one sheet now (0.15855 m/yr on each). With the 40 yr taken in 2 to 320 steps each build converges on its
own table, 3.600e-01 m apart, and both settle on the same one (3.876e-11 m apart at 2000 yr; Agate jobs 11504712,
11504717). On Minneopa Creek at 30 m from saturation the settled table moves by at most 4.690e-05 m, no cell by 1 mm,
in the same 26 steps and 3757 residual evaluations against 3742 (job 11505861). The BVP given that lake's level AND
its give agrees with the time run to 1.075e-08 m of water (`bowl_spilling_flat_sill_atground_sheet`, since 2026-12-29
the case of `tests/bvp_equals_equilibrium` for that lake; its spill and full arms were retired then: see "Changed").

**A sill cell can no longer flip the solve** (2026-12-25). A losing cell on the ground at a lake's level now has what
it lacks made up whether it sits at its surface or just below it, so its water no longer jumps when the lake's rate
crosses what its cells lack. That jump had stopped a solve at the 10000-iteration cap on two Minneopa cuts (14208
evaluations against 3974). (Replaced 2026-12-28 by the sheet over the whole ground, above, which keeps the gift the
same at a cell's surface and just below it where the sheet does not cover the cell. Measured on that cut, with its
owner map and step path, 2026-12-28: no solve stops, 4638 evaluations against 4643 with the rule of 2026-12-25, the
settled tables 7.165e-07 m apart at most; Agate job 11505863.)

**A depression hierarchy for any network of cells** (`src/network_hierarchy.hpp`, issue #23): from each cell's
ground, area and neighbors, with no rows or columns. `src/network_of_cells.hpp` makes that network from
rectangular cells in a list, so that ocean and land outside the study area need not be held. Water leaves by an
exit, to the coast or over a catchment boundary, and the result says which. (Added 2026-12-25; compiled, and not
yet run.)

**The fully coupled model takes its lakes and its flow of surface water from that hierarchy**, by cell number, on a
full raster and on a list of cells alike (`src/network_of_study_area.hpp`). Between solves its surface water is moved by
`src/extended_fsm.hpp` on the same hierarchy; the raster hierarchy and FillSpillMerge are the sequentially coupled model's alone.
Two neighboring depressions with sills at the same height can be joined in another order than before. (Added
2026-12-25; compiled, and not yet run.)

**WTM is built on RichDEM 3** (2026-12-29, branch richdem3; at Andy's word). `common/richdem` moves from a RichDEM 2
(awickert/richdem `4308687`) to upstream r-barnes/richdem at `a6f0a76`, three commits past the release candidate
`v3.0.0rc1` and the newest there (at `2772692`, four commits past it, since 2026-12-30: the last item below), and
`common/dephier` moves to `5639e73`, the depression hierarchy's own port, whose
headers no longer build with RichDEM 2. **No answer changes**: the required suites of the three models and both golden
suites, run by the binary before (fork-master `886b7ec7`) and after, wrote 4865 rasters, and 4865 of 4865 are equal bit
for bit in every band, with their geotransform, projection, NoData value and tags (a snapshot's `written_by_commit`
apart); the 52 files that `hierarchy_export.x` writes on the 13 fixtures of `tests/bvp_equals_equilibrium` are equal
byte for byte (Agate jobs 11672622 and 11672623; the same counts on `v3.0.0rc1`, jobs 11672417 and 11672419). What
changed in the code:
- **The georeference has one owner.** RichDEM 3's `Array2D` holds cells and a NoData value, and no file, projection, or
  geotransform. The topography's size and georeference are in `RasterFrame` (`src/raster_frame.hpp`, `arp.frame`), and
  every file the model writes takes them from there: the rasters (`write_field`, `src/raster_fields.hpp`) and the
  snapshots (`RestartFile::write`). Files are read with `richdem::read_raster`.
- **A topography with no georeference is refused, as before**, and so is one that carries the stand-in that RichDEM 2
  gave such a file and wrote into whatever it saved from one (origin 1000, 1000; cells of 1 by 1). Measured on both
  builds: `wtm.x` exits 1 with the same message and writes nothing (Agate job 11675198). No suite tests this.
- **The mask's cells without data are the ones the file declares.** A mask whose file declares no NoData value has no
  cell outside the study area. Before, RichDEM 2 gave such a file the value GDAL returns for a band that has none, and a
  cell holding that value counted as outside; now it is taken for land, with the count printed as for any other value.
- **The rasters the model writes carry a history line that names the program** (`PROCESSING_HISTORY`: the time,
  RichDEM's version, `wtm.x`), where RichDEM 2 left the program blank.
- **The build.** RichDEM is a library that WTM links (`librichdem.so`, in the build directory; `wtm.x` takes four
  functions from it, the ones that open, describe, create, and close a raster). Its own unit tests, its apps, and its
  tiled programs are not built, and it is built without Boost.Serialization on every machine. It requires OpenMP of the
  compiler, as RichDEM 2 did, and C++20. `.gitmodules` points at upstream again: the fork carried one commit, which
  registered GDAL's drivers once, and `Array2D` no longer calls GDAL.
- **The hierarchy's pin is not on GitHub yet** (its branch there ends at `5c0c4f4`), so `git submodule update --init`
  stops at `common/dephier` until it is pushed. `README.md` gives the two commands that work meanwhile.
- The depression hierarchy's repository tests itself on `v3.0.0rc1`; WTM's RichDEM is four commits past it. Between
  the two, the files that WTM and the hierarchy's headers compile differ in `constants.hpp` alone, in names that neither
  uses.
- **The pin moved once more, to `2772692`** (2026-12-30, branch richdem-pin-master), RichDEM's master and one commit
  past `a6f0a76`: "Treat -0.0 as 0.0 in the radix heap (#111)". It changes `include/richdem/common/radix_heap.hpp`,
  RichDEM's changelog and one of its tests. Only RichDEM's own library compiles that header (`src/interface.cpp`); no
  source file of WTM, of `hierarchy_export.x` or of the hierarchy's headers includes it, and the hierarchy's own radix
  heap (`common/dephier/include/dephier/radix_heap.hpp`) already gave negative zero the key of zero.
  **No answer changes**, measured as for the port: against fork-master `c8d49bc8` built on `a6f0a76`, 4865 of 4865
  rasters of the required and golden suites equal bit for bit, with georeference, NoData and tags, and 52 of 52 files
  of `hierarchy_export.x` equal byte for byte (Agate jobs 11721807, 11721911, 11721913). The unit level 5 of 5, and
  the required sets 26 of 26 (fully coupled), 31 of 31 (sequentially coupled) and 8 of 8 (BVP) (job 11721914). This
  is also the first gate of the three branches merged on 2026-12-29 and 2026-12-30 together (RichDEM 3, the first-cell
  fix of FillSpillMerge, the unit sweep's pinned ranks).

**WTM takes the depression hierarchy as a dependency** (2026-12-29, branch dh-direct; Andy's decision): its own
repository, used directly, and no longer a copy of its headers. The
hierarchy is the git submodule `common/dephier` (MNiMORPH/Barnes2019-DepressionHierarchy, branch `network-hierarchy`,
pinned at `fe010bb2`; at `5639e73` since the move to RichDEM 3, above), taken in by CMake with `add_subdirectory` for its headers (target `dephier`) and built with WTM's
one RichDEM (`common/richdem`). `git submodule update --init` fetches it, without `--recursive` (a fresh clone on
Agate, 2026-12-29: `common/dephier` checked out at the pin, and the RichDEM that the hierarchy carries for its own
programs not fetched). The copy of its headers in `src/dephier/` is gone. What changed with it:
- **Ties are decided by the hierarchy's rules** (`common/dephier/RULES.md`): water goes to the lowest ground beside it; a
  flat is one place, and goes whole to the lowest ground beside it; an exit is ground at its own level, with no
  precedence; and last by position, the northernmost and then the westernmost. Position is cell number, so every
  surface network WTM makes must number its cells from north to south and along each row from west to east, and
  `wtm::network_of_places` refuses another numbering (`NumberedNorthThenWest`).
- **A depression's record no longer lists its cells.** The hierarchy's filling order does (`CellsInFillingOrder`: each
  leaf's cells from the lowest up, each once, with the levels of equal elevation marked), and it travels with the
  hierarchy: `wtm::NetworkHierarchy::filling_order`, and `wtm::DepressionHierarchy` is now the records and that order.
  FillSpillMerge and the extended FSM read it; the extended FSM's own sort, and its dropping of repeated entries, are
  gone.
- **Elevations are compared as numbers, with no tolerance, in the extended FSM too.** Its `tie` of 1e-9 m is gone:
  cells are one ground where their elevations are equal (`wtm::FillingRule`, the one statement of the filling order
  in WTM, which orders a merged lake's cells as well and is held to the hierarchy's levels for every leaf), and a
  ground is at a sill if its elevation is the sill's. On the suites this changed no cell of any raster (48 of 48 kept
  work directories identical in every cell, Agate job 11557539).
- **What moved, all of it from the tie rules.** On the 79 fixtures the suites make, in four networks each (the raster;
  the map with its border closed; the map with its border a catchment boundary; the mask's list of land cells with
  coasts, catchment boundaries and outlets), the hierarchy differs from the copy's on 28 (29 as rasters), and every
  difference is an exact tie: 0 cells unexplained and 0 depressions that are not a tie (`vdh_ties.py`, which reads the
  ground by brute force; Agate job 11555941). Level ground changes hands: on `golden/transient_test` 108 cells of the
  100 m plain go to the sea, the lower ground beside it, and no longer to the pond. Water tables on such fixtures move
  by meters (the largest, 38.98 m, on `golden`'s fsm_runoff). On level ground that touches both a coast and a
  catchment boundary the water now leaves by the coast, where it left over the boundary before (71 or 80 cells on
  each of ten fixtures; no other fixture's way out changes).
- **References re-made, with Andy's acceptance** (2026-12-29): ten of `tests/golden`'s eleven and five of
  `tests/golden_in_solve`'s seven, with their truths; the sizes are in the two commits. That the moves are the
  rules' and not WTM's adaptation is measured: this branch's code built on the hierarchy's headers of 114326d gives
  master's rasters in every cell of every suite (48 of 48 work directories, Agate job 11564710). Two cases are
  farther from their truths than before, on the cells whose water changed place: `tests/golden`
  continuous_eti_runoff (0.638 to 1.272 m; on `runoff_test` the pits of the two depressions moved from row 12 col 5
  and row 5 col 12 to row 11 col 4 and row 4 col 11, the northernmost and westernmost cells of their flat floors)
  and `tests/golden_in_solve` transient (3.59e-04 to 1.44e-02 m, on four cells of the plain that stood at the
  surface while the plain was the pond's and now stand 0.9 m below it). `tests/fsm_exit_path`'s
  expected failure is a check now: FillSpillMerge on symmetric ground is its own mirror image to the last bit (0 m,
  from 1.7454 m).
- The line "lakes in the solve: N leaf depressions ..." ends with a fingerprint of the network, so that two builds of it
  can be told apart (`tests/lake_in_solve_transient` told them apart by the count of repeated entries, which went).
- `hierarchy_export.x` no longer aborts ("ExtendedFsm::finish: precip has 0 cells"): its one-rank copy of the network
  had never been given the precipitation, on any input, since 2026-12-26.
- **Three fixtures no longer depend on how a tie is broken** (2026-12-29). Three suites of
  `model: sequentially_coupled` failed on the new rules. None was a defect of the adaptation: all three pass, with
  master's rasters, when this branch's code is built on the old rules (Agate job 11564708).
  - `tests/coupling_iteration` and `tests/lake_fill`'s two fixtures (which `tests/restart_continues` and
    `tests/coupling_tolerance` also run) share one terrain: a plain around a lake (floor 92 m), the sea (0 m) beside
    the plain. The plain was exactly level, 296 land cells at 100 m, so where its water went was a tie. It was the
    lake's (400 cells in its depression) and under the new rule it is the sea's, the lowest ground beside it (224
    cells), and the lake no longer filled. CAP CONVERGENCE (`coupling_iteration`) read 1.215e-04 m against 1e-06,
    because it holds only on a lake that is at its sill at the end (the caps differ at step 1 on both builds, and a
    full lake's level is its sill's); BITES (`restart_continues`) read 1.426e-13 m where it must exceed 1e-09. **The
    plain is now tilted towards the lake by 1e-4 m a cell**, in both generators, so the ground says where the water
    goes. The suites read as before the rule changed (2.842e-14 m; 2.545e-07 m), and each has a new guard for the
    quantity it rests on: FILLS (the lake stands at its sill, 4.000000000 m on its 168 cells, where CAP CONVERGENCE is
    read) and RISES (the lake is deeper than 3 m at the end of the unbroken run; 3.721116726 m). No other bound
    changed. `coupling_iteration`'s header now says that a difference between caps on a lake still rising is not
    covered by it.
  - `tests/xrank_growth` runs at fixed steps. The adaptive controller's error estimate differs between MPI rank
    counts in its seventh digit, on master too; on master's run every step sat at a round length, and on this
    branch's the fifth step was sized from the estimate (3.500301477e+07 s on 1 rank, 3.500301208e+07 s on 6), and
    the tables differed by 9.872e-08 m against 1e-09. With fixed steps: 5.773e-11 m (impulse; drift last/first 4.67
    against 10) and 9.579e-10 m (continuous, 4 % under the bound). That adaptive step lengths depend on the MPI rank
    count is a property of the model, recorded as an issue of its own; no suite tests it now.

**One depression hierarchy that breaks ties by the ground beyond the sill** (2026-12-26; a copy of its headers until
2026-12-29, see above). Every hierarchy WTM
builds now comes from a pinned, unedited copy of the depression hierarchy repository (Barnes2019-DepressionHierarchy,
branch `network-hierarchy`, commit `114326d`) in `src/dephier/` (`VENDORED.md` there; changes go upstream first). It
replaces `src/dephier.hpp`, WTM's 2022 copy of richdem's, and the body of `src/network_hierarchy.hpp`, which is now
WTM's adapter: the kinds of exit, WTM's record of a depression (`wtd_vol`, `wtd_only`, `is_full` on the network's), and
the hint about outlets and closed outlines. A full depression spills over its lowest sill and, where sills tie, toward
the lower ground beyond, then by cell number; before, the tie went to whichever link a hash table happened to read out
first, and that depended on the size of the box the ground was cut with. Cells of one elevation are taken in a stated
order (`flood_order.hpp`): exits, then cells the flood has reached, those reached from the higher ground first (as the
old queue did, and as Andy confirmed), then ocean cells, then pits it has not reached, by cell number among what is
still equal; so no depression is without depth, and land at sea level beside the sea drains to it (confirmed too).
`model: sequentially_coupled` builds its hierarchy as the network of its raster (`wtm::hierarchy_of_raster`), so the two models
share one flood and one rule. Depression labels are unsigned 32-bit numbers now (`dephier.x` writes `label.tif` as
UInt32). What changed in answers, all at exact ties:
- The Minneopa Creek DEM watershed found by `watershed_of_outlet.x` on the twelve boxes of the patch-flip census is the
  same on every box, 411856 cells, cell for cell; before, six boxes gave 411856 cells and six 411932.
- On the DEM watershed's study area (`inputs_3600_dem_outlet_1m`) every cell keeps its leaf (the leaf raster is
  byte-identical) and 87 of 9834 depressions are joined otherwise, each where a depression has two or more ways out at
  its sill's level, found by brute force on the ground (86, and 1 that follows from them); 4 more keep everything but
  their sill cell, along a level rim. The way water leaves, the level at which it first stands on a cell, and the level
  it stands at when all is full differ on no cell. On the 30 m basin, 40 of 6022 are joined otherwise, the same way.
- Its run on 8 ranks settles at the same cycle; the water table differs by at most 4.6e-06 m in the depressions joined
  otherwise and by at most 0.41 mm elsewhere (median 1.8e-07 m), the solve having taken another path (3004
  evaluations against 3144) (`benchmark/minneopa/patch_flip/dh_dump.cpp` writes a hierarchy out to hold two builds
  against each other).
- Of the suites' 87 fixture rasters, the hierarchies of `boundary_analytic`'s anbcD and anbcN change by the second
  rule (land at 0 m beside the sea at 0 m, a depression of no depth before); 24 keep every leaf and sill level and change
  a sill cell along a level rim; `fsm_fullness`, `multilake`, `regions/minneopa8` and `golden/runoff_test_hi` change
  which of two claimers of one elevation takes a cell, or which merge comes first at a tied level. The way water
  leaves differs on no cell of any of them. Every suite passes and fails as on fork-master but for two references on
  `runoff_test_hi` (`tests/golden` fsm_runoff_hi, by 6.1 m; `tests/golden_in_solve` runoff_hi, by 6.9 m). Both are
  regenerated with their fixed-step truths, which moved with them (by up to 6.8 and 6.9 m); the largest distance from
  truth went from 0.919 to 0.821 m and from 1.030e-03 to 6.583e-04 m, and Andy accepted the new truths.

**Surface water that leaves over a catchment boundary is counted apart from what goes to the sea** (fully
coupled model): column 31 of the run log, `total_loss_over_boundary`, and a line at the end of the run with both amounts. Each
amount is summed where the water leaves; neither is a remainder. `budget_residual` takes both off, with the groundwater
that flows to the ocean. The sequentially coupled model still books all of it as loss to the ocean, and so does the fully coupled one
with `surface_water.routing: off`, which has no lakes and no directions of flow: column 31 is 0 there. (Added
2026-12-25; compiled, and not yet run.)

**Configuration is now nested YAML** (`yaml-cpp`), replacing the legacy `key value` `.cfg`
format. Settings are grouped into sections – `run` / `time` / `io` / `output` / `boundaries`
/ `transmissivity` / `evaporation` / `surface_water` / `solver` / `parallel` / `dev` – see the
annotated `config_fully_coupled.yaml` and `config_sequentially_coupled.yaml`. Grid geometry is derived from the input's GDAL geotransform (the
`grid` block is deprecated). Solver and numerics choices are now config keys. Seventeen
settings that were previously reachable only through a `-wtm_*` flag are now config-owned and the
flags are **removed**; the flags that remain still override the config when passed. The
regression suite is fully migrated to the new format and is **green end-to-end** (34/34 suites, all
configs built through `tests/emit_config.sh`).

### Removed

- **The halfway FillSpillMerge, from the fully coupled model** (2026-12-26; Andy: "the halfway version has no place here
  because it was never meant to be anything"). `src/fsm_on_cells.hpp` (stage 0 of `benchmark/EXTENDED_FSM_DESIGN.md`:
  FillSpillMerge's tree on a list of cells, every vertical term zero) and its unit tests `src/test_fsm_on_cells.cpp`
  are deleted. The fully coupled model called it in four places; each was measured on Agate (job 11230192: Minneopa
  Creek, `inputs_3600_dem_outlet_1m`, to equilibrium on 8 ranks, and every in-solve suite, with each call logged and
  with it skipped):
  - the coupling's serial FillSpillMerge and the leveling of the table of record, each pass, and the leveling in a
    restart's check ran only under `dev.fill_spill_merge: true`, and no default run or suite made one of them. With
    `true` Minneopa made 182 of each; it settled within 2.830e-04 m of the default run (no cell over 1 mm) in 3670
    evaluations against 3199. **`dev.fill_spill_merge` is removed** and refused by name at either value; under
    `false`, the default, a run is unchanged.
  - the leveling of a supplied starting table ran in every run. From a saturated start or a table 2 m below ground
    it changed no cell, and skipping it left every band of every Minneopa raster bit-identical. From a table with water
    standing on it, it is needed: skipped, `tests/lake_in_solve_transient` (5 m on each of its 196 cells) had its
    first step rejected down to 4.9e+03 s and stopped, the goldens of `tests/golden_in_solve` moved, and Minneopa from
    0.5 m on every cell took 408 s against 67 s (the same equilibrium within 7.953e-05 m). **The fully coupled model now
    takes a supplied table up with the extended FSM itself**: one stage of no length on the whole landscape before the
    first step, which is the first phase every call of the extended FSM makes (the standing water settled at t = 0:
    each lake gathers its cells' standing water, rises, hands on what is above its sill, and merges with a full
    neighbor). Water on a cell in no depression goes down to the ground and leaves by the cell's way out, as the
    solve sheds it. `model: sequentially_coupled` still levels with FillSpillMerge. Measured against fork-master (Agate job
    11233029): Minneopa from 0.5 m on every cell takes the same 2754 evaluations and settles within 6.585e-09 m of
    the FillSpillMerge leveling (the take-up sends 82458753.9 m3 over the catchment boundary, and its stored water
    before, less after, less what left is 0.0 m3); from a saturated start and from 2 m below ground every band of
    every raster is bit-identical; `tests/lake_in_solve_transient` passes every assertion, and every in-solve and
    old-coupling suite fails the same checks it fails on fork-master.
  The report's time line under the fully coupled model now gives the GW time alone, without an FSM time or a fullness
  census, since it runs no FillSpillMerge.

### Known limitations

- **The BVP (`model: bvp`; `run.type: bvp` when this was measured) puts each lake's edge at a cell edge, so its water table is too low around a shore cell that the
  time-stepping model wets from a lake stopped at that cell's ground** (measured 2026-12-29 on Minneopa at 30 m, master
  30094f78's model source; Agate jobs 11555929, 11557606, 11558050, 11558572, 11555930, 11557605, 11556836;
  `benchmark/BVP_DESIGN.md`, section 10; `benchmark/bvp_lakeshore_limit`). The BVP solves the water table between lakes whose levels are given: a
  cell is held at the lake's level or is left with its rain alone. The time-stepping model can also rest with a lake
  stopped at the ground of a shore cell, that cell below its surface and recharged from above by the extended FSM at
  the rate the lake's water budget sets (its give). Andy's decision (2026-12-29): the BVP gets no recharge term for
  this, and is accepted as an approximation with the limit stated and measured. THE SIZE: given a settled run's own
  lakes (every cell at or above its ground held), the BVP's table is more than 1 mm from that run's at 13929 of the
  241664 cells it does not hold (5.76 %) on the landmark's case and at 17857 of 296968 (6.01 %) on the DEM watershed,
  more than 1 cm at 1246 and 2131, and lower by up to 2.058e-01 and 1.653e-01 m, all within 26 cells of a lake (on
  2026-12-26, a build of that day: 16,608 of 290,841, up to 0.343 m). The BVP is the LOWER one: the 1875 cells of the
  landmark's case at which it stood higher (by at most 2.716e-03 m) were the time run still moving towards it, and
  with that run settled 100 times tighter 12071 cells (4.99 %) differ, the BVP lower at all. THE CAUSE, MEASURED: the BVP's own cell equation
  evaluated at the settled table (an instrument, `WTM_BVP_CELL_EQUATION`) is out at 51 and 76 cells, each the one
  shore cell that a lake gives to, by that lake's give (to within 2.312e-04 and 4.197e-05 m/yr; the gives are
  0.124378 to 18.220110 m/yr where a cell's own rain less evaporation is 0.2503), and at no other cell below its
  ground by more than 2.944254e-04 m/yr. With those gives added to the cells' precipitation no cell stands more than 1
  mm lower in the BVP in either case (the largest 1.599e-05 and 3.374e-05 m). THE LAKES at rest: 998 and 1295 at their
  sill, 39 and 61 stopped at a shore cell's ground and giving to it, 29 and 47 resting on a full ground, 234 and 363
  free; every give is to one cell, none to a strip of several. On the fixture `bowl_spilling_flat_sill`, whose lake
  gives to a strip of 7 cells, the BVP is 2.581e-01 m of stored water low with the strip free, 3.438e-01 m high with it
  held at the lake's level, and within 1.075e-08 m when given the give. FOR THE LAKE RASTER: every cell whose ground
  the lake's level reaches must count as lake. On the DEM watershed 136 such cells rest up to 1.472e-08 m below their
  ground; held (a width of 1e-6 m) the numbers are those above, left free (1e-9 m) 35202 cells (11.75 %) stand more
  than 1 mm low. NOT MEASURED: which rule of the extended FSM keeps those 136 cells at their ground (it is not a give
  in its trace).

- **`model: sequentially_coupled` counts a lake-edge cell's water by two laws; `model: fully_coupled` does not**
  (measured 2026-12-29 on `tests/sequential_outlet`'s sopond, master 30094f78, Agate jobs 11553155, 11553282 to
  11553284, 11553546, 11553709; `WTM-data/handoffs/2026-12-29_sopond_sill_trace.md`). FillSpillMerge refills a leaking
  sill cell to its ground every step and counts the water it placed with a sharp corner at the surface; the solve
  counts stored water with its smoothed corner, which holds 0.5 s (1 - phi) = 3.75e-03 m at the ground. The solve
  therefore rests 7.4559e-03 m below the ground, and the two models differ by 5.371262e-03 m of stored water at that
  cell. The difference scales with the smoothing width (5.39e-04 to 4.85e-02 m at widths from 0.001 to 0.1 m), does
  not move with 100 times tighter tolerances, and shrinks as the step shortens. The fully coupled model holds the cell
  at its ground to 7.1e-15 m at 1 to 200 steps a year, at every width, at both tolerances and from three starts. The
  suite carries the difference as an expected failure. The repair, not built: one law of stored water shared by
  FillSpillMerge and the solve, which would move the sequentially coupled references at lake margins by millimeters.

- **The references the deficit ramp moves, ACCEPTED by Andy and regenerated 2026-12-26** (branch deficit-ramp; arid and
  split remade by golden_in_solve's own path, Agate job 11319377, after which the suite passes on 1 and 4 ranks with
  PROMISE; distance from the new truths: arid 2.999e-04 m, split 1.631e-10 m). What moved, as measured before. `tests/check.sh et budget coupling solver golden` on Agate, fork-master (job 11273278) against
  deficit-ramp (job 11273279): 39 of 54 suites pass on both, and the same 15 fail on both, every in-solve suite among
  them, at fork-master for a reason of its own (DECLARED: the configs do not state `dev.lake_clocks_from`, the
  efsm-clocks merge's key; lake_in_solve_settings: the key is missing from the model's table). Past that, three
  checks fail on deficit-ramp alone, all the rule's own effect; after the merge of f4c8afaf (clocks-declared) the
  in-solve suites pass, and `check.sh -j 2 coupling fsm et golden` gives 41 of 44 (job 11314394): golden and
  golden_in_solve as said here, and lint_norms on the new suite, since fixed (job 11316156) (traced cell by cell, Agate job 11274997): (1)
  `golden_in_solve` arid, n=1 and 4: with the met part from (1 - r) P (the rule as decided; job 11316156), new minus
  reference on its 484 land cells median -1.741e-01 m, largest 1.060e+00 m at row 12, col 17 (-14.252346 m to
  -15.312543 m), 258 cells over 1e-6 m (with the met part from all of P it was median -2.537e-01 m, largest
  1.527e+00 m); the cells that move are exactly those whose old table stood below ground with rain on them (0 moved
  elsewhere), 242 of them arid, where the rule adds the met part times (1 - A); (2) `golden_in_solve` split, n=1 and 4: largest 2.195e-06 m, against a
  tolerance of 1.0e-06, all on the fixture's rim (P = L = 0.3 m/yr), which now drains to the ocean at the lateral
  rate with nothing to balance it; (3) and so its PROMISE check, which holds each case to the same references. The
  sequentially coupled model's `golden` gives the same cases on both trees. `lake_in_solve_evaporation` STILL failed on the same
  rim (2.5e-07 to 3.5e-07 of the recharge against 1e-07; the rim corners lose 4.3e-06 m of water every 4 yr, steadily
  to 400 yr, the catchments 1e-14 m); its storage measure now reads the catchments only, as its first measure already
  did, and passes (2.8e-15 at most on deficit-ramp, 0 on fork-master; read at report 2, while the lakes fill, it
  fails at 8.4e-02 to 1.7e-01; job 11275726).

- **Standing water handed across a rank link by a lake unit above the first level can be lost.** A lake
  that stands above its sill at the start of a stage hands the surplus on as a lump at once, before any
  unit is walked. Where that lump goes to a unit on another rank, it is sent at the first exchange
  (level 0) and not at its own unit's level, and the exchange drops it when no link of level 0 runs
  from that rank to the receiving one. Found by the new count of the water across rank links (above):
  on Minneopa at 30 m, 16 ranks, 49 steps to equilibrium, 0.61 m3 of 2.5e+10 m3 handed across was lost
  under cells owners and 0.19 m3 of 1.1e+10 m3 under catchment owners, in 48 of the 49 steps; the
  lumps are mostly 1e-8 to 2e-5 m3 each. Sending each record at its own level (a trial, not in the
  tree) closes the links to 7.6e-06 m3 and moves the water table over land by at most 6.6e-08 m.
- **While a lake fills, the moment it reaches a new cell is placed to within one to three percent
  of a time step.** That cell then fills at the right rate, and the offset ends when it is full,
  so settled states are not affected (Corsica and Esquibel agree to millimeters across step
  sizes). During the filling the offset shows as a constant difference at that cell, which can be
  large where the fill is fast: 0.23 m at a quarter-year step for a cell filling at 35 m of water
  table per year. The step controller does not shorten steps for it. A transient run in which
  lakes grow or shrink quickly should use a step short enough for the timing it needs.
  Measurements: `benchmark/step_control/`.

- **A long fixed step from a wet start can leave a steep cell's water table below every neighbor,
  and the model says so.** The first stage of TR-BDF2 takes half of its flux at the start of the
  step; at a steep saturated cell that flux, held for the stage, takes out more water than the cell
  can lose. Minneopa at 30 m, 1-yr fixed steps from saturated: one cell 49.7 m from the reference
  after two steps, 349 cells more than a meter off, healing over more than a decade. Adaptive steps
  (the production default) refuse such a step and take a shorter one (see "A step in which a cell crosses
  its neighbors", below); a fixed step cannot be shortened. There, steps of a quarter year and shorter
  did not do it. The scheme is not changed: taking that stage's
  flux at its end removes the hole but makes the stage first order in every run. A step that leaves
  such cells is reported when it happens (`WARNING step N: ... stand under the head of every
  neighbor`) and counted at the end of the run. A transient run at fixed steps that prints this
  line should be made again with adaptive or shorter steps; a run to equilibrium reaches the same
  settled state. Measurements: `benchmark/minneopa/results.txt`, sections 29 and 30.

Four limits measured during this work. All are properties of the model as it stands rather than
defects to be worked around, and the second and third can invalidate a naive dt-refinement argument.

- **Where lakes drain to the sea, the answer depends on an arbitrary choice when two outlets are level.**
  FillSpillMerge fills a depression and sends the surplus out through the depression's lowest outlet.
  When two or more outlets sit at the same elevation, one is picked arbitrarily. That is a deliberate
  choice in the depression hierarchy, and its own source says so: *"If a depression has more than one
  outlet at the same level one of them is arbitrarily chosen; hopefully this happens only rarely in
  natural environments."*

  On real terrain exact ties are rare, which is the assumption the method is built on. On FLAT terrain
  they are universal, and then the arbitrary choice decides the whole answer. Measured on a test island
  with a perfectly flat plateau and a pit in the exact center, a case symmetric to machine precision in
  every input on both axes:

  | | left-right | up-down |
  |---|---|---|
  | groundwater only | **0.000 m** | **0.000 m** |
  | with lake routing on | 8.43 m | 9.04 m |

  The groundwater solve is exactly symmetric. The lake routing is not, because every cell around the
  plateau's rim is a tied outlet and one of them wins. Give the same terrain a slope of 1 cm per cell so
  that exactly one outlet is lowest, and the preference disappears completely: two mirror-image runs
  then agree to **1.8e-08 m**.

  **What this means in practice.** Two consequences, and neither is a reason to distrust a normal run:

  1. On terrain with real relief, outlets rarely tie and this does not arise.
  2. Where it does arise (a flat plateau, a plain, a synthetic test surface) the water still balances
     exactly and the total is right. What moves is WHICH way it leaves, and therefore which cells near
     the outlet end up wet. Refining the time step does not help, because the choice is not a
     time-stepping error: the finest run made it slightly worse, not better.

  The choice is ARBITRARY BUT CONSISTENT: arbitrary in that the terrain does not motivate it,
  consistent in that the tie-break is a stated rule (`src/dephier.hpp:449`, "the one added last")
  and reproduces exactly -- run to run, and bit-identically between 1 and 4 ranks. If you need an
  outlet the TERRAIN determines rather than the tie-break, add a small gradient to the surface. `tests/fsm_exit_path`
  demonstrates the whole thing, including the tilted case that removes it.

- **With FillSpillMerge on, first-order operator splitting caps the whole scheme at order 1**,
  regardless of integrator. Measured by solution convergence at fixed model time: TR-BDF2 gives
  ~2.0 with FSM off and **1.04 / 1.00** with it on. Refining `deltat` therefore buys first-order
  accuracy in any production configuration, whatever the integrator claims.

- **The adaptive controller's error estimate is invalid on non-TR integrators when FSM is on.** A
  history-based estimate must difference two states, and in an operator-split step every such pair
  straddles the FSM handoff, so the jump – which does not shrink with `dt` – lands in the estimate.
  Measured order of the estimate itself, over a 64× refinement: **0.80, −0.37, 0.49** – no order at all,
  and one rung negative, so the estimate does not even move monotonically with `dt`. (This entry
  previously read "0.00, constant in `dt`". That number had never been taken: the test's probe read the
  first traced step, which for a three-level scheme carries no history, so it differenced 0/0 and
  asserted an empty result. Corrected 2026-09-06 along with the test.) TR-BDF2 is immune structurally,
  its estimate being embedded within a single step, and measures 2.00. Pinned as an expected failure in
  `tests/estimator_order`, now as a bound on |p| rather than a target, so it fails loudly the day the
  estimator acquires an order.
  **Practical consequence: prefer `solver.time_integration: tr-bdf2` when using `solver.adaptive_dt`.**

- **The default surface-water enforcement is validated only at small scale.** Every result supporting
  `collection.method: active_set` as the default comes from fixtures of 8775 cells or fewer.

### Changed

- **"At its ground" is one width, 1e-6 m, when a lake map is made from a settled run** (2026-12-29; accepted by
  Andy). `AT_GROUND` of `tests/bvp_equals_equilibrium/compare.py` was 1e-9 m and
  `benchmark/bvp_lakeshore_limit/lakeshore.py` wrote 1e-6 out on its own; now it is one definition, 1e-6 m, which
  `lakeshore.py` imports. It must exceed the solver's scatter at a full cell, measured up to 1.472e-08 m
  (`benchmark/BVP_DESIGN.md`, section 10). MEASURED on the suite (Agate, 102e1337 with 1e-9 against bc4428da with
  1e-6; jobs 11564730, 11564731, 11564733): no verdict and no printed difference changes. All 21 cases pass at
  both, the 21 printed lines are the same character for character (wall times aside), and all 161 rasters of the three BVP suites are
  equal as bytes of the arrays (the lake maps the suite makes included), so on these fixtures no settled cell rests
  between 1e-9 and 1e-6 m below its ground. Where it matters is Minneopa (section 10: 479 and 2685 such cells in
  two of the three runs).

- **The BVP is its own model in the configuration: `model: bvp`** (2026-12-29; Andy's decision). It was
  `run.type: bvp` under `model: fully_coupled`. The first line of a config now takes one of three values, and
  `model: bvp` is the boundary-value problem: given known lake levels, the resting water table between them, solved
  once. WHAT A FILE CHANGES: `model: bvp`; no `run.type` (its `run` section holds `initial_water_table` alone, the same
  key the time-stepping models read); no `output.trace` and no `output.extra_rasters`. `run.type: bvp` is REFUSED by
  name under every model, with a message that says to write `model: bvp`; there is no alias, WTM being pre-release
  with no outside users. THE PARSER: the BVP's keys are a table of their own (`bvp_schema()`, `src/parameters.cpp`),
  stated on their own and not as the fully coupled model's with keys taken out, and what it refuses by name, each
  with a reason, is `bvp_refusals()`: `run.type`, `time`, `run.equilibrium_stop`, `surface_water.coupling`, `dev`,
  every `solver` key but `solver.smoothing`, `output.trace` and `output.extra_rasters`. The last two were taken when
  every channel was `false` and refused otherwise; a key that may only be `false` is not a setting, so they are not
  the BVP's keys now, and its `full_config.yaml` writes neither (a proposal, as is the shape of the `run` section).
  The `bvp` section is refused under the two time-stepping models. THE PHYSICS IS NOT FORKED: no statement of the cell
  equation, the residual or the solve changed, and the code asks one question,
  `Parameters::fully_coupled_equations()` (true for `fully_coupled` and `bvp`), where it compared the model's name.
  THE TESTS: `tests/check.sh --model bvp` (the BVP's suites and the ones that run no model; `tests/AREAS.tsv` files
  `bvp_analytic` under `bvp`, and `bvp_equals_equilibrium` and `bvp_start` under `bvp,fully_coupled`, since each runs
  the BVP and a time run and holds them to each other). The three join the required set through their `ASSUMES`
  lines (`solver-invariance`, and a new tag, `model-equivalence`), so `check.sh --model bvp required` runs them, and
  `--model fully_coupled required` gains the two shared ones (26 suites and 374 s listed, against 24 and 313 s; a
  proposal). `tests/config_schema` holds `config_bvp.yaml` to the BVP's table and checks 15 refusals key by key;
  `tests/lake_in_solve_settings` holds the `bvp` section's owner and the refusal of `run.type: bvp`.
  The reference files: `config_bvp.yaml` is the BVP's; `config_fully_coupled.yaml` no longer shows a `bvp` section.
  `benchmark/BVP_DESIGN.md`, section 7, has the configuration.
  MEASURED (Agate, 2026-12-29). The same answers, to the last bit: the three BVP suites on the build before the change
  (923fec81, job 11560799) and on 102e1337 (job 11564730), every raster as an array with no mask (job 11564733):
  rasters in both 161, equal as bytes of the arrays 161, not equal 0; of the BVP 96, equal 96; and
  `bvp_equals_equilibrium`'s 21 printed lines are the same, wall times aside. On Minneopa at 30 m, `bvp_arms.sbatch` in its new form
  (job 11564747) against job 11557606: the five arms' water tables are the same files byte for byte. The refusal
  bites: this change's `lake_in_solve_settings` and `config_schema` on the binary of 923fec81 fail (job 11564732:
  `0 of 2 refused by name`, `0 of 15 keys ... refused by name`), and pass on the change's build (2 of 2, 15 of 15).
  On the head (bc4428da, job 11564731): `check.sh unit` `5 of 5 passed in 191 s wall`; `--model fully_coupled
  required` `26 of 26 passed in 785 s wall`; `--model sequentially_coupled required` `31 of 31 passed in 656 s wall`;
  `--model bvp required` `8 of 8 passed in 269 s wall`; `config_defaults` exit 0.

- **tests/bvp_equals_equilibrium: the two expected failures at a flat sill are retired, and the case that gives the
  BVP the lake's give stands** (2026-12-29; Andy's decision). `bowl_spilling_flat_sill_spill` and
  `bowl_spilling_flat_sill_full` asked the BVP to hold a column of 7 cells at the lake's level, a state the time
  model's lake cannot supply: the two stood 3.438e-01 m of water apart at every tolerance, and started from the BVP's
  spill answer the time run returns to its own rest (1.950040e-09 m from the run from saturation, Agate job 11504651),
  its lake having 4.996602e+05 m3/yr where the held cells need 5.768383e+05. `bowl_spilling_flat_sill_atground_sheet`,
  a proposal since 2026-12-28, is now the suite's case for that lake: the BVP given the lake's level and its give
  equals the time run to 1.075e-08 m of water. The suite carries no expected failure: 21 cases, each run both ways,
  all pass (job 11553278). `benchmark/BVP_DESIGN.md` has the record, and what was not built.

- **The two models are named by how they solve** (2026-12-27; Andy's decision). The values of the `model:` line and
  the reference files are renamed:
  ```
  model: integrated       -> model: fully_coupled
  model: separate         -> model: sequentially_coupled
  config_integrated.yaml  -> config_fully_coupled.yaml
  config_separate.yaml    -> config_sequentially_coupled.yaml
  ```
  Andy: "fully coupled" is the field's term for one simultaneous solve of the lakes and the groundwater, and
  "iteratively coupled" would be wrong for the other model, which with `routing: impulse` or `off`, or with
  `surface_water.coupling.iterations: 1`, hands off without iterating; "sequentially coupled" (the groundwater, then the
  surface water by FillSpillMerge, in turn) covers every mode. A file that states `model: integrated` or
  `model: separate` stops the run, naming the new value (`tests/lake_in_solve_settings`, OLD NAMES); nothing else in a
  file changes, and the runs are the same. `tests/to_model.py` takes the new values, and the array of settings in
  `tests/lib.sh` is `SEQUENTIALLY_COUPLED_FOR_LAKES` (was `SEPARATE_FOR_LAKES`). The test selections follow
  (2026-12-28): `tests/check.sh --model new | old` is `--model fully_coupled | sequentially_coupled`, the model
  column of `tests/AREAS.tsv` says `fully_coupled` and `sequentially_coupled` where it said `in-solve` and
  `old-coupling`, and the old words are refused by name; the suite `tests/separate_outlet` is
  `tests/sequential_outlet`.

- **The sequentially coupled model's evaporation is three keys, one per question** (2026-12-27, branch et-config-tidy; task
  approved by Andy; `implicit_sink` named by Andy, as `in_solve` already names the fully coupled model's evaporation along
  each cell's path). `evaporation.method` says WHERE phreatic ET is taken (`iterated`, the
  default, ET_eff in the coupling's recharge grid; `implicit_sink`, the legacy implicit sink; `netted`, ET netted from
  precipitation where the recharge is built), `evaporation.extinction` HOW it tapers to `extinction_depth` (`shape`:
  line | curve; `acts_on`: all | deficit | none), and `evaporation.surface_transition` the land-to-open-water blend
  at the surface (implicit_sink only). The old keys mixed the blend with the taper and are refused by name, with the
  translation:
  ```
  et_iterated: true,  tapers.surface_transition: false → method: iterated
  et_iterated: false, tapers.surface_transition: true  → method: implicit_sink
  et_iterated: false, tapers.surface_transition: false → method: netted
  depth_ramp → extinction.shape
  taper (under et_iterated) → extinction.acts_on (all | deficit)
  tapers.depth_extinction (under surface_transition) → extinction.acts_on (true: deficit, false: none)
  et_sigmoid.wtd_center → surface_transition.wtd_center
  et_sigmoid.logistic_width → surface_transition.logistic_width
  ```
  Every config that ran selects the same code path and the same values: the switches inside the model are
  unchanged, and `acts_on` defaults to what each old key defaulted to (all under iterated, deficit under implicit_sink).
  `shape` defaults to the shape each method requires (Andy: "have it default to the required shape"): `line` under
  iterated, as before, and `curve` under implicit_sink, where the old default, the line, was refused. So an
  implicit_sink config that leaves the shape out now runs on the curve where it used to be refused: among the
  repository's files, benchmark/picard/config.yaml, benchmark/scheme_bench/config.yaml and the 17 configs under
  examples/island_equilibrium/analysis/configs/, all refused since the line became the default on 2026-12-21.
  The refusals keep their meaning (a stated line under implicit_sink; deficit under iterated needs the line; implicit_sink with
  `remove_after_step: true` or `runoff_ratio_of: surplus`); et_iterated with surface_transition can no longer be
  written. New refusals, each a combination never built or a key nothing reads: `acts_on: all` under implicit_sink,
  `acts_on: none` under iterated, any extinction or surface_transition key under netted, surface_transition under
  iterated. The #130 rule (a stated `tapers.surface_transition: false` needed an explicit
  `surface_water.remove_after_step`) now travels in the old key's refusal message: no value of `method` was ever
  written to mean the deletion. `full_config.yaml` records `method` on every run of the sequentially coupled model, `extinction` under
  iterated and implicit_sink (`acts_on` always, since its default depends on the method), and `surface_transition` under
  implicit_sink only.

- **tests/bvp_equals_equilibrium: fixtures and lake cases get plain descriptive names** (2026-12-27, branch
  plain-fixture-names; Andy: "svspill: rename to plain descriptive names"). The fixtures' "sv" prefix said nothing.
  Each fixture is its region, so its input files (`<region>_t0_*.tif`) follow it:
  ```
  svdeep → plane_deep_table
  svseep → plane_seepage_face
  svet → plane_land_et
  svhet → plane_ksat_step
  svll → plane_unequal_cells
  svout → plane_outlet
  svbowl → bowl_open_water_et
  svspill → bowl_land_et
  svspill_noet → bowl_spilling_flat_sill
  svspilltilt → bowl_spilling_tilted
  svflat → bowl_shelf
  svtwo → two_bowls
  svllake → bowl_unequal_cells
  svseep_owner4.tif → plane_seepage_face_owner4.tif
  ```
  Before 2026-12-26 svspill had no evaporation; that spilling bowl is now bowl_spilling_flat_sill. A lake case is
  named `<fixture>_<arm>`:
  ```
  bowl_wet → bowl_open_water_et_wet
  bowl_atground → bowl_open_water_et_atground
  spill_wet → bowl_land_et_wet
  spill_noet_spill → bowl_spilling_flat_sill_spill
  spill_noet_full → bowl_spilling_flat_sill_full
  spilltilt_atground → bowl_spilling_tilted_atground
  spilltilt_spill → bowl_spilling_tilted_spill
  flat_atground → bowl_shelf_atground
  flat_full → bowl_shelf_full
  two_wet → two_bowls_wet
  latlon_lake_wet → bowl_unequal_cells_wet
  ```
  The groundwater cases keep their names. The Agate jobs cited in the suite and in benchmark/BVP_DESIGN.md ran under
  the old names. make_inputs.py writes the same 118 rasters, byte for byte, under the new names.

- **Names decided by Andy on 2026-12-27** (branch taper-names). Evaporation's decrease with water-table depth is a
  taper, as it has always been called, in the code, its messages and these notes; the sequentially coupled model's setting for it
  is `evaporation.taper` (all | deficit). Run log column 32 is renamed:
  ```
  total_unmet_et → total_et_not_applied_in_local_water_deficit (the column and its accumulator)
  ```
  `evaporation.taper` is not `evaporation.tapers`, the surface_transition model's switches, which keeps its name. A
  script that reads column 32 by its old name must read `total_et_not_applied_in_local_water_deficit`.

- **A negative land evapotranspiration raster is refused at the input** (2026-12-27, branch refuse-negative-et; Andy: a
  negative value "would be an error in the input, I think, unless it somehow represents condensation"). Both models,
  every run type; a transient run checks its start and end rasters. The message names the file, the number of
  negative land cells and the first one (row, column, value); off the land a raster may hold anything. The likeliest
  source is a sign convention (a product storing evaporation as a negative, upward flux). Until now such a raster ran
  without a word, and `wtm::land_rate` (and the BVP) and the line ramp disagreed about it. No input in use is
  affected: Minneopa's land ET is 0.6407 m/yr, Australia's 0.1277 to 1.5291 m/yr, and no fixture has a negative
  cell. Test `tests/negative_et`, which fails with the check removed (Agate jobs 11361889, 11361890).

- **The sequentially coupled model can take Andy's July evaporation rule: `evaporation.taper: deficit`** (2026-12-26, branch
  separate-july; Andy: "The separate model can have the July rule as an option."; the key named `taper` by Andy on 2026-12-27). Under
  et_iterated, ET_eff below ground is then the fully coupled model's rate, min(L, P_met) + (L - P_met)_+ x A, through the
  same `wtm::land_rate`, P_met being `wtm::split_rain`'s met share ((1 - r) P under `runoff_ratio_of: precipitation`,
  all of P under `surplus`, all of P without a ratio), and the line ramp. Standing water keeps the sequentially coupled model's
  open-water ET. `taper: all`, the default, is ET_eff = L x A as before: every run of the sequentially coupled model is unchanged. `deficit`
  needs `et_iterated: true` and `depth_ramp: line`; the fully coupled model refuses the key (it always tapers the deficit).
  One change of behavior beside it: until now et_iterated with `runoff_ratio_of: precipitation` took the July rule
  implicitly (no existing config did); the met share is now chosen by `taper` alone.

- **How the runoff ratio splits the rain is a setting, `surface_water.runoff_ratio_of`, required with any runoff ratio**
  (2026-12-26; Andy: "Include in the yaml a setting for how runoff ratio operates." and, on its having no default,
  "Making it required is safer. Yes."; the name is a proposal). A run that sets `runoff_ratio` (above 0, or `raster`)
  without it stops at startup, and one that sets it with no ratio is refused. One function, `wtm::split_rain`
  (src/runoff_split.hpp), gives a cell's runoff, what reaches the ground, and the precipitation its land evaporation is
  met from, for both models:
  `precipitation`: r P runs off first, and evaporation is met from the (1 - r) P that reaches the ground;
  `surplus`: v2.0.1's rule (irf.cpp 361-374 at the tag), r max(0, P - E), and evaporation met from all of P, so a
  runoff-ratio raster made for v2.0.1 means the same here. In the fully coupled model E is the land rate L on every land
  cell, wet or dry, with no step-start wet/dry decision (option a1, CONFIRMED by Andy 2026-12-26). Measured against
  v2.0.1's alternative, the open-water rate on cells wet at the step's start (a2, a scratch build never merged), on
  golden_in_solve's split and lakes cases at r = 0.3 for 40 yr (Agate job 11318895): the same state to 1.9e-13 m of
  water at every cell, shoreline included, lake volumes within 2.5e-04 m3, although the water routed as runoff
  differed by about a quarter (split 2.732e10 against 1.942e10 m3). A ratio of 0 counts as no ratio, so
  `runoff_ratio_of` is refused with it (confirmed by Andy, 2026-12-26). In the sequentially
  coupled model `surplus` is what it has always done (r of P - ET_eff under et_iterated, with ET_eff the tapered ET; v2.0.1
  exactly with the tapers off), and `precipitation` splits r P first and takes ET_eff from the rest (how ET_eff tapers,
  evaporation.taper says, since 2026-12-26: see that entry); `surplus` is refused with tapers.surface_transition, whose split has always been r P. Every config and
  suite template that sets a ratio now states the mode that reproduces its results: `precipitation` for the fully
  coupled model and the surface_transition taper, `surplus` for the sequentially coupled model otherwise.

- **Below ground, the extinction depth tapers only the evaporation that precipitation cannot meet** (2026-12-26, branch
  deficit-ramp). This restores the July rule (896ab5cb, issue #4) with the December line shape. Andy: "my extinction
  was just to make sure that we didn't have evaporation or like net evaporation drawing the water table all the way
  down, but rather that it be capped at some reasonable maximum possible rooting depth." Below ground a land cell
  of the fully coupled model now evaporates
  `min(L, P) + (L - P)_+ x A`,
  with L the land rate (the `evaporation` raster, a rate in the precipitation's units), P the precipitation that
  reaches the ground, (1 - r) P after the runoff ratio's share (`wtm::precip_reaching_ground`; Andy, 2026-12-26: "This
  is a good question because our old runoff ratio was applied to recharge = P - ET. The new one makes more sense. ET
  should apply only to what infiltrates."), and A the depth ramp, the straight line in stored water from
  1 at the surface to 0 at `evaporation.extinction_depth` (the shape since 2026-12-21, 0ac19f4b). WHAT IT WAS: from
  2026-12-19 (4cd8e72c; the default since 2026-12-21) the in-solve evaporation path ramped ALL of L, `L x A`, so a humid
  cell with its table deeper than the extinction depth lost no evaporation and recharged all of P. Andy, 2026-12-26:
  "The 19th December version was never my intention." Standing water and the surface are unchanged (the rate is L at
  A = 1 under either rule). One definition, `wtm::land_rate` beside `wtm::LineRamp` (src/evaporation_path.hpp), serves
  the cell's path in both TR-BDF2 stages, the extended FSM (each lake cell's own path and every cell it follows again;
  `ExtendedFsm::precip`, sent with the parts), the frozen copy for the identity check (margin_frozen_check.py:
  "yes"), and `steady_evaporation` with `run.type: bvp`. The path stays exact: one exponential a piece, with
  T = span / (L - min(L, P)) and the balance level V_x + span (q - min(L, P)) / (L - min(L, P)), and a straight line at
  q - min(L, P) below the extinction depth and wherever P >= L. A PROPOSAL: the met part is max(0, min(L, P)), so a
  negative P meets nothing and a negative L is all ramped, as before. THE RUNOFF RATIO AND ET: the old model (v2.0.1,
  and the sequentially coupled model's netting today) applied the runoff ratio to recharge = P - ET; here the runoff ratio takes
  its share r P first, and ET is limited by the infiltrating share (1 - r) P. July's `evapRemoval` met ET from all of
  P; with a runoff ratio that left a cell below the extinction depth losing r min(L, P) at any depth, so the extinction
  depth no longer capped its drawdown (golden_in_solve arid, r = 0.3, 300 yr: (12,17) at -40.528 m with all of P,
  -35.920 m with (1 - r) P, -35.655 m at r = 0; Agate jobs 11275334, 11275726). The sequentially coupled model is not changed: its
  `tapers.depth_extinction` has always tapered only the deficit, and its default `et_iterated` tapers all of ET
  (ET_eff = ET_input x A). MEASURED on the Minneopa DEM watershed (inputs_3600_dem_outlet_1m, 411856 land cells,
  uniform P 0.891 and L 0.6407 m/yr, so every cell is humid and the ramp now does nothing there), to equilibrium from a
  saturated start at make_config.sh's settings, 8 ranks pinned, Agate job 11272094 (one shared node, load about 55):
  deficit-ramp minus fork-master, settled table on land, median -7.36e-02 m, largest -7.08 m, 21001 cells more than
  1 m apart (186642 more than 0.1 m); it falls more the deeper the table stood:

      fork-master's depth   cells    median change   largest fall   cells over 1 m
      standing water        118126   -1.1e-07 m      3.84 m       226
      0-1 m                 155890   -0.060 m        4.72 m      1796
      1-2 m                  74731   -0.241 m        4.97 m      4193
      2-4 m                  53133   -0.506 m        5.45 m      8827
      4-8 m                   9502   -1.154 m        6.80 m      5495
      8-16 m                   474   -3.506 m        7.08 m       464

  Cells with the table deeper than 8 m: 474 before, 2509 after. Evaporation over the last 50-yr report, 0.652 against
  0.722 m/yr over the land (the lakes evaporate at the open-water rate, above L), so the water leaving through the
  outlet fell from 0.239 to 0.169 m/yr; precipitation in, the same in both. Evaluations 3517 against 4094, wall 109 against
  115 s. References that move with the rule are listed under "Known limitations" until Andy decides on them.

- **A flat shared by several lakes runs on one clock and takes water as an even sheet** (2026-12-26, branch
  even-sheet). Where lakes give to a flat and come to rest on it, the flat's cells were shed one write at a time; the
  flat now keeps one shared clock and a lump handed to it spreads as an even sheet, the rule `relevel` already used.
  A clocked unit is held by the identity check to one tolerance, 1e-9 relative with a floor scaled to the unit (its
  water, level range, area, and stage length), and its events, spills and stays are counted, not held exactly; a unit
  run by turns still holds every count. MEASURED on the Minneopa DEM watershed from 2 m below ground, 1 yr, 8 ranks
  (job 11274831, node shared, load 66 to 98): the dominant flat 340.7 -> 10.7 s and 1.69e9 -> 1.17e6 shedding
  writes, wall 485 -> 308 s at 3857 and 3856 evaluations; settled table at 150 yr within 7.7e-06 m (from below) and
  5.1e-05 m (from saturated). Identity check 0 calls differ (job 11283758).
- **The extended FSM runs its big lake units with per-lake clocks** (2026-12-26, branch efsm-clocks; the clocks from
  the branch lake-clocks of 2026-12-25; Andy: "Agree. Try it."). By turns, every lake of a unit is moved to every
  event of the unit and the rules are gone over for every lake at every turn, so a turn costs more the more lakes the
  unit has. With per-lake clocks each lake keeps its own clock: it is brought to the unit's moment only when it is
  read or its rate is about to change, its next event waits in a queue, and an event touches only the lakes it
  concerns. A unit of `dev.lake_clocks_from` nodes of the depression hierarchy or more runs with clocks, a smaller one
  by turns, unchanged: 58 by default, A PROPOSAL (the best single threshold on the Minneopa DEM watershed and HUC-10,
  Agate jobs 11228470 and 11207246, where clocks ran the largest unit, 483 nodes, at 0.447 of its time by turns, were
  no faster in units of under about 58, and over all units 3 % slower). A number above every unit's size runs every
  unit by turns, as before. The run prints how many units run each way; EFSMTIME gains `clock_units`, `turn_units` and
  the clocks' own counts, EFSMUNIT `clocks`. MEASURED on the DEM watershed at 1 m to equilibrium (job 11255477, one
  node shared, load 47 to 106, ranks pinned, two rounds in turned order; its largest unit has 575 nodes, and at 58 13
  of its 3405 units run with clocks, at 250 2), round 1 / round 2:
                 evaluations   wall s      slowest rank's residual s   the chain, ms an evaluation   largest unit, ms
    1 rank  off      3182      (*) / 462    388.327 / 402.845           17.594 / 18.392               10.454 / 10.766
            58       3318      457 / 437    393.517 / 376.232            9.747 /  9.157                3.450 /  3.164
            250      2991      398 / 398    342.163 / 342.739           10.593 / 10.593                3.244 /  3.240
    16      off      3134       95 /  93     79.136 /  79.324           17.877 / 18.183               10.785 / 10.555
            58       3127       64 /  71     50.030 /  53.431            8.921 /  9.309                3.311 /  3.472
            250      3171       69 /  70     54.869 /  56.668           10.456 / 10.472                3.418 /  3.177
    32      off      3199      110 / 127     77.284 /  78.328           17.712 / 17.454               10.423 / 10.217
            58       3058       84 /  68     43.575 /  45.846            8.839 /  9.491                3.226 /  3.208
            250      3139      228 /  73     75.526 /  51.156           10.479 / 11.002                3.216 /  3.444
  ((*) not printed. The chain: the 156 units of the longest chain of the first one-rank run by turns, chain_sum.py.)
  At 16 and 32 ranks the clocks at 58 take a quarter to a third off the wall, a third or more off the slowest rank's
  residual and half off the chain; on one rank, where the chain is a small part of the work, the residual per
  evaluation falls by 3 to 10 %. 250 is near 58 on one rank and at 16, behind it at 32. The answers differ from the
  turns' by rounding, so the solver takes another path (2991 to 3318 evaluations on one rank); the settled tables
  against the turns' at the same rank count and round, on 411856 land cells (median, max, cells over 1 mm): at 58,
  2.946e-07, 4.918e-03 m, 7 (1 rank), 1.493e-08, 3.872e-04 m, 0 (16), 1.462e-08, 6.878e-04 m, 0 (32); at 250,
  3.042e-07, 2.664e-03 m, 4; 3.466e-08, 1.687e-04 m, 0; 2.596e-07, 8.612e-04 m, 0. The same size as the turns' own
  spread: the turns on 16 and on 1 rank are 3.012e-07, 2.131e-03 m, 2 cells apart, and a run repeated is the same to
  the bit (job 11266450). THE IDENTITY CHECK (`WTM_EFSM_BESIDE`) holds a unit with clocks, and every unit of its part
  that it sends to, to 1e-9 of each number (or 1e-9 below 1; A PROPOSAL), every other unit to the last bit, as before
  (`ExtendedFsmResult::near`). On the DEM watershed at 58 every cell, lake and send of every call held, and the
  merges, splits and stays, but not the events and the spills (lakes filling to their sill): on one rank the events
  differed in 406 of 3319 calls, 1472 more over a run of 22.9 million (jobs 11258496 and 11266440); on 8 ranks the
  events in 68 to 277 calls a rank with clocked units and the spills in 130 calls on one rank, 191 more (job
  11266440). So in a call with such a unit those two counts are logged and counted (`events_apart`), not held; why the
  clocks count them otherwise is not measured. After the merge of fork-master, which carries the beside-241 fix: by
  turns on one rank 0 of 3183 calls differ, at 58 on one rank 0 of 3319 (job 11266440), and on 8 ranks 0 but the 130
  calls of the spills, which the rule now takes as it takes the events (from that run's log; not run again; the unit cases at c012bd81 pass, job 11270776). THE UNIT
  CASES run every unit with clocks unless a case says so (`WTM_TEST_CLOCKS_FROM` sets the file's threshold), and a new
  case mixes the modes in one network; all 195 pass at 1 to 8 ranks both ways after the merge (jobs 11266438 and
  11266439; before it, the one failure was "Cell list: its surface network drains as the map's does", which failed the
  same on fork-master's tree, job 11254732). Shown to bite, the lake cases on one rank: held to the last bit, 22 of 53
  fail (job 11255157); the threshold ignored, 4 (11255158); the units fed by a unit with clocks not marked, 1
  (11255159); a lake not brought to now before what it is sent changes, 18, caught by the tolerance (11255578). A
  bring left out where a ground goes under changes nothing (11255160): every caller has brought the lake by then (read
  from the code). NOW HISTORY, for units of 58 nodes or more: the unit seconds that `suggest_ranks.py`'s constants
  were fitted on (C_LAKE, C_LAKE2, C_FLUX: units run by turns, jobs 11217093, 11245494, 11245495, 11227061) and its
  chain figures; `benchmark/minneopa/results.txt` section 84(b) (the costliest unit and the longest chain of unit
  seconds, HUC-10), section 90 (the DEM watershed's chain C 8.047 ms with its 483-node unit at 3.573 ms, and the
  tool's K_bind, K_useful and knee from them) and section 91 (C of the short runs).

- **A lake that gives to a flat shares out faster, with the same answer to the last bit** (2026-12-26). A lake whose
  level stands at a ground with room (cells below their surface) gives to that ground cell by cell, and shares out
  again over every cell of it whenever its rate changes, as at each cell that reaches its surface. On the flats of a
  DEM, a ground holds thousands of cells: the Minneopa DEM watershed started 2 m below ground spent 480 of its 626 s in
  one unit, 535 sharings a call over 3,519 cells on average (`benchmark/minneopa/results.txt`, section 94). Two costs of
  each sharing are gone: a cell planned again moves its one entry among the cells waiting to arrive, where it left
  the old entry behind; and the sharing's writes of what the cells shed are held, with the sums above them made once
  a sweep and the lake's rate read once, where each write made them and read it. The unit's year from 2 m below ground,
  one node, 8 ranks: 533 s before, 309 s after; from saturated, where the grounds shared out hold 1 to 3 cells, no
  change. Every band of every output raster is identical to the build before, below ground and saturated. What is
  left is the sharings themselves, which the rule defines (each cell with room takes its share by area of what the
  lake has left, so each arrival changes the others' shares).

- **An equilibrium run with `solver.time_step.error_tol` left out takes 0.5 m, not `run.equilibrium_stop.tol`**
  (2026-12-26). The step's error target had tracked the stop's tolerance (0.001 m by default), on the reasoning that
  a time-marching scheme cannot settle below its own per-step error. Measured, it does: on Minneopa (grow 1.5, a
  20-day first step) 0.5 took 3199 evaluations against 4826 on the DEM watershed and 2778 against 4248 on the HUC-10,
  each table within 0.36 and 0.12 mm of a reference run with `run.equilibrium_stop.tol` 1e-5, no cell over 1 mm
  (Agate jobs 11231508, 11231985, 11231993, 11235719; `benchmark/minneopa/results.txt`, section 95). The solves' and
  the coupling's tolerances are shares of the tighter of the two (`requested_accuracy`), so they still follow the
  stop. A transient run's default, 0.1 m, is unchanged (job 11238768). The start-up WARNING that a target looser than
  the stop's tolerance "will not reach equilibrium" is now a plain line saying the two are different tolerances.
  Checked by `tests/config_defaults` (ERROR_TOL), which fails on the old build ("start-up line says 0.001", job
  11246664). `tests/golden_in_solve` keeps its stated 0.001 and names it among its own settings.
- **For an equilibrium run, grow 2 and a 60-day first step are recommended** (2026-12-26), in the comments of
  `config_integrated.yaml` and `config_separate.yaml`, and set in `benchmark/minneopa/make_config.sh` (which also
  leaves `error_tol` out now) and `benchmark/australia/make_config.sh`. Not as defaults: `grow` is shared with
  transient runs, which were not measured, and the first step has no default by design. With error_tol 0.5:
  3092 evaluations on the DEM watershed and 2471 on the HUC-10, against 3199 and 2778 at grow 1.5 and 20 days, no
  cell over 1 mm (section 95); the new Minneopa config, on this build: 3144 evaluations, largest difference from a
  1e-5 reference 2.702e-04 m (job 11246664). BENCHMARK COMPARISONS AFTER THIS COMMIT RUN THE NEW PATH: the Agate
  jobs' edits of make_config.sh's output for a 20-day first step and error_tol 1.0 no longer match it.

- **Three passes of the extended FSM made only where they change something, with the same answers to the last bit**
  (2026-12-26, branch efsm-exact3; from the profile of the DEM watershed on one rank, job 11227006: a residual of
  438.898 s). (1) THE UNITS' ORDER: the units ready to be run are kept in a heap, fed at the two events that make a
  unit ready (the units of its part that send to it have run; the records other parts send to its leaves have come,
  told by the new `LakePipe::arrived`), in place of a scan of every unit, asking each what it lacked, at every turn
  (O(units^2) a call). Same rule (highest priority, lowest index among equals), same units, same order. (2) WHAT THE
  LAKE CELLS EVAPORATED AND SHED is read only after a solve, so the end of a call keeps what it is made from
  (`LakeEndPending`) and a finish makes it once, after every SNESSolve and every evaluation outside one
  (`lake_end_finish`, `extended_fsm_finish`, `finish_lake_fields`), on the cell states the last call left, in the
  same order; the residual no longer makes the per-cell adds, the two scatters, or the lake cells' writes of the
  evaporation and exfiltration fields. An evaluation marks those fields as left to finish and every reader asks
  first (`wtm::LeftToFinish`): a read before the finish throws. (3) THE SOLVE'S MARK: `AppCtx::solve_mark` moves at
  every SNESSolve; the lake cells' starting water is gathered once a mark (`wtm::GatheredOnce`), and the standing
  lakes kept between calls fit by the mark (`LakeStandingMemo::mark`, never set by the model until now) instead of
  comparing the starting water cell by cell at every evaluation. The identity check (`WTM_EFSM_BESIDE`) holds each:
  the old scan beside the heap (`units_differ`), each caller's finish against its last call finished at once
  (`finish_differ`), and the starting water kept against it gathered again (`starts_differ`), and each was shown to
  fire with its change undone or turned round. RANKTIME gains `lake_finish=`, `lake_finishes=` and `s0_gathers=`.
  Measured on the DEM watershed at 1 m, one rank, one node, one job (11241159; node shared, load 57 to 91): residual
  403.742 s before, 337.306 with (1), 340.613 with (1) and (2), 327.182 with all three (BASE run again at the end:
  418.398, the node's drift); the extended FSM's exchange part 51.136 -> 7.106 s with (1); its end 38.364 -> 33.241
  and the answers taken back 6.790 -> 2.796 s with (2), against 0.672 s of finishes; the lake fields brought in
  19.462 -> 14.273 s with (3). Every band of every raster bit-identical to before on 1 and 8 ranks; the unit cases and
  the lake_in_solve suites give what they gave before.

- **"Walk" is FillSpillMerge's word alone; the extended FSM's calls and events take its name** (2026-12-26). In
  FillSpillMerge the walk is the traversal of the depression hierarchy (children, then the node; overflow along
  geolink, odep, parent), and it keeps the word. The in-solve code had used "walk" for one call of the extended FSM,
  which follows every lake through a stage event by event (fill, spill, merge, split, drain); it now says "the
  extended FSM", "a call" and "its events". Identifiers: `LakeWalkTiming` → `ExtendedFsmTiming`, `LakeWalkSpace` →
  `ExtendedFsmSpace`, `LakeWalkCheck` → `ExtendedFsmCheck`, `LakeWalkBeside` → `ExtendedFsmBeside`,
  `lake_walk_beside` → `extended_fsm_beside`, `extended_fsm_walk` → `extended_fsm_events`, `lake_walk_follows` →
  `extended_fsm_follows`, and the members and locals of that meaning (`ExtendedFsmTiming::calls`, `rank_time_efsm`,
  and so on). Output of `output.trace.timing`: RANKTIME's `walk=` → `efsm=`, LAKEREACH's `walks=` → `calls=`. The lake
  report: "N lake walks" → "N extended FSM calls", "walks that ran out of their event guard" → "calls that ...",
  "LAKE WALK" → "EXTENDED FSM" in the messages. Environment switches and their tags: `WTM_WALK_BESIDE` →
  `WTM_EFSM_BESIDE`, `WTM_TRACE_WALK_LEDGER` → `WTM_TRACE_EFSM_LEDGER`, `WALKLEDGER` → `EFSMLEDGER`, `WALKHELD` →
  `EFSMHELD`. Every reader of the printed fields (`partition.py` and the tools on it, `solvetime_summary.py`,
  `basincheck.py`, `rank_cut_table.py`, the job scripts) takes the old forms and the new, because runs on disk carry
  the old; the suites that read the lake report read the new words. The chain tools, which read only the tags
  before the first rename (`WALKTIME`, `UNITWORK`), now read both. Config keys are unchanged, and so is every
  answer (Agate job 11232984: Minneopa on 8 ranks, every band of all 4 rasters bit-identical to fork-master's
  build; the unit cases and the lake_in_solve suites fail and pass alike on both). The one-lake file's `lake_path` stem (`LakePathCell`, `LakePathResult`, `lake_path()`) is outside this
  change. Dated notes and results files keep their words, with one more line in their note at the top.
- **Runs launch with each rank held on its own core** (2026-12-26): `scripts/run_wtm.sbatch` and the Minneopa jobs use
  `srun --mpi=pmi2 --cpu-bind=cores`; README and BUILD_HPC.md say so for `mpiexec` (`-bind-to core`) too. On a shared
  Agate node, 16 ranks of the Minneopa DEM watershed took 62 s pinned against 99 s with srun's default, with the same
  evaluations and iterations; 8 ranks took 78 s either way (`benchmark/minneopa/results.txt`, section 92). No change
  to the model or its answers.

- **"The lake walk" is the extended FSM, in names as in Andy's design** (2026-12-26). What follows the lakes through a
  stage inside the solve, routing separated from the moving of the water and rates through time, is the extended
  FillSpillMerge of `benchmark/EXTENDED_FSM_DESIGN.md`, and it now carries that name. Files:
  `src/extended_fsm.hpp` → `src/fsm_on_cells.hpp` (the per-step FillSpillMerge on cells, `xfsm::extended_fill_spill_merge`,
  which freed the name), `src/lake_network.hpp` → `src/extended_fsm.hpp`, `src/lake_path.hpp` →
  `src/extended_fsm_one_lake.hpp`, `src/lake_parts.hpp` → `src/extended_fsm_parts.hpp`, and with them
  `lake_network_from_hierarchy.hpp` → `extended_fsm_from_hierarchy.hpp`, `lake_network_all_cells.hpp` →
  `extended_fsm_all_cells.hpp` and the unit-test files. Identifiers: `LakeNetwork` → `ExtendedFsm`,
  `LakeNetworkResult` → `ExtendedFsmResult`, `lake_network_path` → `extended_fsm_stage`, `LakeParts` →
  `ExtendedFsmParts`, `LakePartsPipe` → `ExtendedFsmPartsPipe`, and the other names of those stems. Output tags of
  `output.trace.timing`: `WALKTIME` → `EFSMTIME`, `UNITWORK` → `EFSMUNIT`, their fields unchanged; every reader
  (`partition.py` and the tools on it, `basincheck.py`, the sbatch drivers) takes both, because run outputs on disk
  carry the old ones. Config keys are unchanged (`dev.lake_path` and the rest), and so is every answer. Comments, test
  headers and script headers say "the extended FSM"; dated notes and results files keep their words, with a note
  at the top.

- **The lake walk makes a cell only when a lake reaches it (the margin walk, stage one).** Under `model:
  fully_coupled` the walk of the lakes, at every evaluation of the residual, made every cell of its network on the way in
  and went over every cell again on the way out. A cell's state is now one object made in one place, `open()`, the
  first time a lake acts on the cell; the way in (`lake_hand`) takes from every cell only what the lakes need of it
  from the start (what it sheds, and its ground's inflow) and its own answer; the end answers for the cells made
  and each lake's cells under water, and every other cell keeps its own answer. The cells under the standing water
  kept from one evaluation to the next are kept by a flag. No number changes: every walk is held, to the last bit,
  against the walk as it was (`src/lake_network_all_cells.hpp`, frozen), in every lake unit case and, with
  `WTM_WALK_BESIDE` set, in the model (on Minneopa 1 and 16 ranks, every walk of the run to equilibrium: 0
  differences). The model's side (its pass writing each cell's own answer, and the walk's answers sent back as a
  list) is stage two, not built. `src/lake_network.hpp`; `benchmark/minneopa/margin_walk_design.md`, section 8;
  `benchmark/minneopa/results.txt`, section 63.
- **The default `surface_water.coupling.tolerance_share` is 0.1; it was 0.01.** The coupling passes of a step stop
  when the water exchanged changes by less than a tenth of the accuracy the run asks for: 1e-4 m of water at one
  cell on a run asking for 0.001 m. On Minneopa, against 0.01, this takes 6.5 % fewer residual evaluations over the
  first 10 years and 5.8 % fewer to equilibrium, and the water table moves by at most 1.433e-04 m
  (`benchmark/minneopa/results.txt`, section 74). Entries below that give 0.01 as the default were written before.
- **Every configuration file states its model: `model: fully_coupled` or `model: sequentially_coupled`.** (Named `integrated` and
  `separate` until 2026-12-27.) `fully_coupled` is the lakes and the groundwater in one solve; `sequentially_coupled`
  is FillSpillMerge between groundwater solves, as in v2.0.1. A file
  without the line is refused, with the two choices named. Each model accepts only its own settings and the shared
  ones, and refuses a setting of the other by name, so no setting is read and then ignored. Nothing is renamed.
  - Only `fully_coupled`: `surface_water.coupling.tolerance_share`, `dev.scaled_residual`, `dev.lake_owners`.
  - Only `sequentially_coupled`: `surface_water.routing`, `remove_after_step`, `infiltration_during_flow`, `collection.method`
    and `coupling.tolerance`; `evaporation.et_iterated`, `depth_ramp`, `et_sigmoid` and `tapers`; `solver.method`,
    `solver.time_integration` and `solver.newton.dt0`; `dev.storage_form`; `solver.time_step.mode: ramp`
    and `solver.time_step.grow_if_niter_leq`, which only the ramp reads.
  - `surface_water.routing` is required under `sequentially_coupled` (`continuous`, `impulse` or `off`) and its value `in_solve`
    is gone. `surface_water.coupling.loose_passes` is now `dev.loose_passes`.
  - `config_fully_coupled.yaml` and `config_sequentially_coupled.yaml` replace `config.yaml`, one for each model.
  - To carry an old file over: add the line, and remove what the run names. `tests/to_model.py` does it as text.
  A run gives the same answer as before the change.
- **A step in which a cell crosses its neighbors is refused under adaptive steps, and retried shorter.**
  Groundwater flow can bring a cell's head down to its lowest neighbor's and no further. A step is refused
  when a land cell goes from above all four neighbors to more than 1 mm below all of them, or from between
  them to below all and deeper than evaporation reaches. The step's error estimate is a mean over the grid
  and need not see such a cell. (Where no depth ramp acts on
  evaporation, which only the FillSpillMerge routings allow, evaporation has no depth limit and only the first
  kind is refused.) Corsica from saturation, a first step of 4 yr, `error_tol` 100 m: 167 cells
  ended below their neighbors, by up to 136 m; now two steps are refused and none is left. At the default
  `error_tol` the 200-yr Corsica run takes the same steps as before. Each refusal prints `STEP REJECTED` and
  is counted at the end; at `dt_min` the run stops and says why. Both kinds of routing. New check:
  `tests/neighbor_crossing`.
- **Under `routing: in_solve`, a cell's yield no longer jumps at the land surface.** Over the top
  `solver.smoothing.storativity_surface` (0.01 m, unchanged) of ground it rises in a straight line from the
  porosity to 1, which it reaches at the surface; standing water is exactly its depth, as before. Until now it
  rose to (1 + porosity) / 2 there and jumped to 1, and rounding decided which side a cell at the surface fell
  on. On a field of filling pits at `error_tol` 0.01, the water handed between coupling passes differed by up
  to 1.22e-02 m between 1 and 4 ranks and now agrees to 2.56e-13 m, in 71 passes for 122. Settled Corsica moves
  by at most 2.3e-04 m. The other routings keep their smooth curve. New check: SURFACE in
  `tests/lake_in_solve_adaptive`; `benchmark/minneopa/results.txt`, section 72.
- **A saturated start runs under the shipped default; adaptive step sequences move.** The adaptive error estimate
  drew its line through the start of the step and TR-BDF2's first stage in head and measured the deviation in
  stored water. The stored water bends at the surface, so every table leaving the surface was charged
  (1/gamma - 1)(1 - p) eps / 2 of water whatever the step length (2.652e-03 m at porosity 0.25 and
  `solver.smoothing.storativity_surface` 0.01), and at the default `error_tol` of an equilibrium run, 1e-03, the
  first step from a saturated table was rejected until the retries ran out ("adaptive dt: step failed after max
  retries": tests/ghost_cell's strip, Corsica). The line is now drawn in stored water (`est_line_volume`,
  `src/update_effective_storativity.hpp`), for TR-BDF2 and for the history predictor of the other integrators,
  with no switch back. Every adaptive run whose table crosses the surface takes other steps than before, under
  every routing. Measured under a trial switch: Corsica from saturation runs to equilibrium (5420 evaluations),
  its start 20 m below ground in 7569 evaluations for 12157, Minneopa takes the same steps. New check:
  `tests/saturated_start`. `benchmark/minneopa/results.txt`, section 61.
- **A solve that ends without converging says so, and every run closes with the count.** Under adaptive steps a
  TR-BDF2 first stage that ran to the iteration cap rejected its step without printing anything (on Esquibel's first
  step from saturation, 182 of 307 s). Now each such solve prints `SOLVE NOT CONVERGED: <which stage>, step of
  <dt>: reached the iteration cap of <n> ... residual <r>; the step is rejected and retried at <dt'> s`, a `DTFAIL`
  line under `output.trace: dt`, and the run ends with `solves not converged: N (C at the iteration cap ...)`, 0
  included. What a step does at the cap is unchanged. New check: `tests/solve_stops`.
- **The snapshot's format: version 3, written and read through one table of what a step hands to the next; a
  snapshot of an older version, or one lacking any carried item, is refused by name.** The pass rule below added a
  carried value (`first_pass_change`) that no older snapshot has, so the version mark is 3 and a version-1 or
  version-2 snapshot stops the run at load, naming what it lacks (Andy, 2026-12-25: no snapshot from before need
  stay readable). `write_snapshot` and the restart reader no longer write and read item by item: they iterate the
  carried-state table (`src/carried_state.hpp`; the rows in `carried_table`, `src/WTM.cpp`), 31 items, each with
  where it lives, whether it holds water the budget counts, and its writer and reader. A carried value is never
  defaulted any more: a snapshot lacking an item, or holding one the build has no row for, is refused by the
  item's name, and an item the writing run did not hold is listed in the new scalar `not_held`. The model's stored
  water (`ModelStoredVolume`) is the sum of named terms, each the budget column of exactly one row, checked at
  every snapshot written and read. The bands and every other scalar of a snapshot are as before.
  `benchmark/minneopa/results.txt`, section 68.
- **The snapshot's format: version 2, and a snapshot of version 1 is refused.** Every snapshot now carries the
  water in transit (`water_in_transit`, the part of the water owed to the next step that the leveling of the table
  of record sent over a sill), beside the owed water it is part of, and, for the reader, the stored volume it was
  written at (`stored_volume_of_that_run`). Its version mark (`version` in the `WTM_RESTART` metadata) is 2. A run
  given a snapshot of version 1 as its starting table stops at load, saying that the file predates the change and
  lacks the water in transit; there is no path that reads it. Band 1 is still the water table, so anything that
  reads a water table from a snapshot is unaffected. Under `output.trace: [budget]` a continued run checks the file
  (`RESTARTCHECK`, one FillSpillMerge call): its solve table and owed water, leveled with the coupling's own
  functions, must give its water table and its water in transit bit for bit; the line says where the check is not
  defined (`remove_after_step`, routings without the leveling). `src/restart.hpp`; `benchmark/minneopa/results.txt`,
  section 60.

- **Under `routing: in_solve` a step's first coupling pass is measured, and a step whose first pass settles is
  accepted at one pass.** Until 2026-12-25 whether a step iterated was decided before it, by whether the step
  before had left any water at all owed to it, tested against exact zero. A step whose predecessor owed nothing
  took one pass however much its own exchange moved, and a decision taken on 1.4e-14 m of water gave 1 rank and 4
  ranks different passes on the moving-pit fixture (16 against 18). Now the first pass is measured like every later
  one, as the largest change of the recharge grid at one cell against the grid the step was built with, by the
  same test that stops the passes (`surface_water.coupling.tolerance`, m of water). A first pass solved in full and
  under the tolerance is accepted; above it the step iterates. What a user sees: fewer passes where the exchange
  has settled (on the suites' fixtures, 88 passes to 52 on one, 221 to 161 on another; the moving-pit fixture 16
  and 18 to 9 on both rank counts), more where the old rule skipped a step whose own exchange was large (28 to 31
  on one fixture, where a step changed the grid by 9.6e-02 m at one cell at its first pass and was given one pass
  before), and, per step under `output.trace.budget`, `COUPLINGACCEPT step= passes= accepted_change=`, and at the
  end of the run one line, `coupling, first pass: N step(s) accepted at one pass and M iterated; the largest
  exchange accepted without iterating was X m of water at one cell`. Answers move by the solver's tolerance on the
  fixtures (largest 1.6e-05 m on one, 3.9e-08 m on the moving pit) and Minneopa is in
  `benchmark/minneopa/results.txt`, section 56. The other routings are unchanged, step trace for step trace. The
  restart file carries the last first pass's change (`first_pass_change`), which forecasts whether the next
  step's first pass is solved in full.

- **The default coupling tolerance under `routing: in_solve` is no longer a fixed 0.01 m of water: it is
  `surface_water.coupling.tolerance_share: 0.01` of the accuracy the run asks for** (Andy, 2026-12-25: "Tolerance
  decision: 0.01, and as a default for a parameter a user can set"). On a run asking for 0.001 m (Minneopa to
  equilibrium) that is 1e-5 m of water at one cell; on the test fixtures, which ask for 0.1 m, 1e-3 m. One rule,
  in `src/resolve_defaults.cpp`: under `in_solve` the share is in force, 0.01 unless stated; a stated `tolerance`
  (m of water) overrides it and no share is applied; both stated is refused. The FillSpillMerge coupling
  (`continuous`, `impulse`) keeps `tolerance` at 0.01 m and refuses the share. `full_config.yaml` records the one
  key the run used, and an `in_solve` run prints the meters the share resolved to. What a user sees: more coupling
  passes on runs asking for tight accuracy, about 13 % more residual evaluations on Minneopa's first 10 years by
  the pass rule's measurement (`benchmark/minneopa/results.txt`, section 56: 5256 against 4656), and a worst cell
  there 9.5e-07 m from the tightest run where it was 1.4e-04 m; the measurement of this branch's build is in
  section 68. `config.yaml` states the share; a config for the old couplings states `tolerance` instead.

- **`surface_water.coupling.tolerance_share` (new, `routing: in_solve` only): the coupling tolerance as a share
  of the accuracy the run asks for**, the same number `solver.convergence.residual_water_share` is a share of (the
  step's error tolerance, or the equilibrium stop's where tighter; m of water). Stated in place of `tolerance`; a
  config with both is refused, and so is the share under the other routings. It had no default when it was added (it has one now: the entry above): omitted,
  `tolerance` stands at 0.01 m. The share that gives 0.01 m differs from run to run (0.1 on the fixed-step
  fixtures, 0.02 on the moving pit, 10 on Minneopa from a saturated start), so no one default reproduces today's
  tolerance; what each share costs and moves is measured in results.txt, section 56, for a choice of default.

- **A config that leaves `surface_water.routing` out beside a setting the lakes in the solve cannot take is
  refused, naming the setting** (proposal, branch `default-coherence-refuse`, 2026-12-24). The settings: a solver
  other than Anderson with TR-BDF2, a collector other than `active_set`, the surface-transition taper,
  `infiltration_during_flow: true`, `remove_after_step: true`, and `et_iterated: true` stated. From 2026-12-21
  such a config ran the FillSpillMerge coupling with a NOTE on stdout, so a run could become the other model
  with one line to say so; with the implicit collector it never finished its first step. The message offers the
  two ways out: state the coupling's routing, or remove the setting. A stated `routing: in_solve` now refuses
  `remove_after_step: true` too, which it used to run while deleting its lakes every step without a word, and
  refuses `infiltration_during_flow: true` in its own words rather than the coupling's. `tests/combination_sweep`
  and `benchmark/mass_balance_config.yaml` state the `routing: continuous` they ran with.

- **`config.yaml` describes the default model, the lakes in the solve.** Its header now says that the values it
  writes are the defaults of `routing: in_solve`, names the three exceptions, and calls the FillSpillMerge
  coupling the alternative, kept and tested. Every comment was checked against the code path that reads its key
  (`docs/DEFAULTS_AUDIT_2026-12.md`, one row per key). Corrected: `solver.tolerance` is written 1e-8, the default
  since 2026-07-31 (the file said 1e-6); `solver.time_step.dt_max` has no cap under adaptive steps (the file said
  1000 x dt, which is the Newton ramp's); `grow_if_niter_leq` is read by the Newton ramp only; `grow` and `shrink`
  say what they bound under adaptive steps; the evaporation section leads with how in_solve takes ET, and of its
  keys only `extinction_depth` and `depth_ramp` act there; `routing` lists the six settings that send an absent
  key to `continuous`, and no longer says a stated in_solve refuses everything else (it runs with
  `remove_after_step: true`, deleting its lakes every step); `coupling.iterations` needs `continuous` or
  `in_solve`; the solver-dependent defaults table has a row for the routing and the combinations table has the
  in_solve rows, the default first. Documented for the first time: `solver.convergence.residual_gate`,
  `dev.scaled_residual`, `dev.lake_owners`, and a comment on `infiltration_during_flow`. The `grid:` block, removed
  on 2026-09-07, is no longer shown as an override.

- **The grid is now cut among the MPI ranks by what its cells cost: `parallel.rank_cut` defaults to `work`.**
  Until 2026-12-24 the default was `equal`, PETSc's own cut into columns of equal width and rows of equal
  height. On a domain that is not a rectangle of land (a watershed inside a rectangle of cells outside the
  mask), a run now places its column and row cuts so that the rank with the most work in the residual's pass
  has as little as straight cuts allow, counting a land cell as 30 and any other cell as 1 (the measured
  ratio of their costs, 24 to 32 to one), and takes the shape (columns by rows) whose heaviest rectangle is
  lightest, which on a watershed is strips. Every rank waits for the slowest pass. Minneopa to equilibrium,
  medians of three rounds: the slowest rank's pass 9.559 s against 19.843 s under `equal` on 16 ranks, and
  2.540 s against 5.297 s on 64. The cut changes which rank computes a cell and not what is computed, so
  answers move by rounding (Minneopa against `equal`: 5.8e-8 m at most in any land cell, 1.7e-7 over every
  band of every raster); with adaptive steps a cut can change the step controller's path on a small grid, and with it a
  field by millimeters (results.txt, 47g). A run may continue a snapshot written under another cut. To cut
  as before, state `parallel.rank_cut: equal`. The suites of the old coupling and of the groundwater alone
  state `equal`, and those of the lakes in the solve the default (`tests/CONFIG_BASELINE.md`). What was
  measured: `benchmark/minneopa/results.txt`, section 52.

- **The residual's pass goes over lists of cells and a table of faces, not over rows and columns.** The layout
  (`src/layout.hpp`) lists the cells a rank computes, and the table says of each face of each of them which cell
  or which edge of the map lies across it, how far the ground rises to that edge, and the face's conductance
  factor. The table is made when the ground is filled, at the start and at each report of a transient run. The
  cells computed are the rank's land cells and no others, so the pass asks nothing of the mask, and the answer is the
  same to the last bit. RANKTIME's `stretch_cells` (the entry below) is gone: it would repeat `land_cells`.
  Two rules that were written twice are one since: an ocean neighbor stands at head 0 in the residual and in Newton's
  Jacobian as it did in the explicit half of TR-BDF2's first stage, and the solver divides by the cell area the books
  multiply by (`cell_area`), where it had its own form of it. The second moves answers by rounding.
  The recharge, the coupling, the budget's sums and the traces of src/WTM.cpp go over the same list of cells, and
  the lakes ask it which rank holds a cell; the answer is the same to the last bit.

- **The residual's pass over a rank's cells computes each row from its first land cell to its last, and no
  cell outside that.** Until 2026-12-24 it worked out the transmissivity at every cell of the rank's rectangle
  and asked the mask at every cell. A cell outside its row's stretch is outside the mask: its residual is a
  copy of its head, and its transmissivity was read by nobody (cells outside the mask between land cells of a
  row were still visited, until the entry above). The answer is the same
  to the last bit. Minneopa to equilibrium, by the fit of a rank's pass to its cells: a cell outside the
  mask costs 12.62 s per million where it cost 44.35 (16 ranks; a land cell 402.13 where 425.11), about a
  thirtieth of a land cell where it was a tenth. Under `parallel.rank_cut: land` on 16 ranks the slowest
  rank's pass is 9.546 s where it was 13.653 s, as even as under `work`; on 64 ranks it is 3.345 s where it
  was 5.465 s and still 1.5 times the mean rank's, so `work` and its weight stay. `RANKTIME` gained
  `stretch_cells`. `benchmark/minneopa/results.txt`, section 50.

- **A solve stops when the run's own accuracy has been met.** `solver.convergence.residual_water_share`
  (default 0.001; 0 = off): a solve also ends once the residual, as a depth of water in its worst cell,
  is below that share of the accuracy the run asks for (the step's error tolerance, or the equilibrium
  stop's where that is tighter). Until 2026-12-23 every solve was held to fixed targets whatever the
  step could use. Minneopa Creek at 30 m to equilibrium: 3119 residual evaluations in place of 7688,
  the water table within 0.2 mm; a 12-yr adaptive run kept its whole error against a fine-step run for
  29 to 48 % of the evaluations. A test on the step in its place called stalled solves converged (#104)
  and was not adopted. Record: `benchmark/minneopa/results.txt`, sections 23 to 28. **Answers change by
  up to that share of the tolerance; the configs of the tests and benchmarks state `0` and stand on the
  solves as they were, so their references have not been made again.**

- **No default cap on the coupling passes.** `surface_water.coupling.iterations` defaults to
  `unlimited` (it was 12 from 2026-12-19, and 4 before): the passes of a step end when the exchange
  between the surface and the ground stops changing, and otherwise the run waits. A number is still a
  cap, and a step that reaches it is counted and reported. A step still iterating says so at pass 25,
  50, 100, 200 and so on.

- **The default routing is `in_solve`: the lakes followed inside the groundwater solve (Andy,
  2026-12-21).** It was an experiment behind two switches, `dev.evaporation_path` and
  `dev.lake_path`; it is now one value of `surface_water.routing`, and what an absent key resolves
  to. The two dev keys are refused by name, with the key to write instead. A config that states no
  `routing` and has a setting `in_solve` cannot take runs `continuous`, the FillSpillMerge coupling
  that was the default until now, and prints one line naming the setting: a solver other than
  Anderson with TR-BDF2, a collector other than `active_set`, `tapers.surface_transition: true`,
  `infiltration_during_flow: true`, `remove_after_step: true`, or a stated `et_iterated: true`. A
  STATED `in_solve` with the first three is refused by name. Under `in_solve`, `et_iterated` does
  nothing and is switched off (a NOTE when it is only the default, a WARNING when the config asked
  for it), and `depth_ramp` is `line`. Every test config states its routing, so no test changed
  what it runs; `tests/lake_in_solve` DEFAULT holds the resolution in both directions.
  **What a config that stated no routing must do to keep its answers: state `routing: continuous`.**

- **A run started from a water table alone now starts gently.** Two things changed. A supplied
  starting table is leveled once, before the first step: FillSpillMerge is run on it with nothing
  offered, so surface water standing where it cannot stand runs to where it belongs and to the
  ocean at time zero. And the first step takes coupling passes like every other step. Until now
  the first two steps took a single pass each, which fills every lake in one instant, and the
  first step also had to dispose of the starting table's misplaced water. On a settled Corsica
  table, which a right start leaves where it is, the largest movement in the first ten years
  goes from 0.152 m to 2.8e-03 m at 1-yr steps and from 8.06 m to 4.7e-02 m at 5-yr steps
  (`benchmark/first_steps`). A run started from a snapshot that carries the model's state is
  not affected: it continues exactly, as before. Seven of the eleven golden cases moved, six of
  them towards a run at 1/64 of the step (`benchmark/first_steps/golden_moves.txt`); the
  seventh, `default_arid`, carries a step-length error of 0.2 to 0.4 m either way that halves
  with the step.
  **What this changes for plain Newton:** a supplied table holding a great deal of misplaced
  surface water (tests/newton_solver's fixture: 5 m over 196 of 256 cells) is, once leveled, a
  table saturated to the surface, which is a cold start. Plain Newton at a fixed step does not
  converge from a cold start, as its own warning says; it did converge from that table while
  the misplaced water was held in place through the first step. The ramp (the default for
  `solver.method: newton`), adaptive stepping, or a start from a state the model wrote all work.
- **A secant step between coupling passes.** Where a cell leaks most of what it is given within
  a long step, each pass added only the deficit that remained, and the passes crept: on Corsica
  at 5-yr steps one cell in a pit gained 0.93 of what it had gained the pass before, pass after
  pass. Two passes show the rate, and the next pass is now given the sum of the series at once,
  cell by cell, as far as that rate has proven itself (twice the plain step at first, doubling
  while the cell is still short). It changes only what the next pass is given to work with; a
  step is still accepted only on FillSpillMerge's own answer. That cell now settles in 6 passes
  where 12 did not reach it.
  **Under the old couplings only** (`surface_water.routing: continuous` or `impulse`). Under
  `in_solve`, the default, the solve levels the lakes itself and the step is not taken: rounding
  decided which cells it acted on there, so 1 and 4 ranks could part. Corsica settles to the same
  table without it (within 2e-6 m) in 390 passes where it took 431.

- **Under adaptive stepping a longer step is now kept only if it pays.** The controller's error
  estimate says how long a step may be; in a settled state it allows any length, so something
  else has to decide. Until now growth was refused after any solve of more than
  `grow_if_niter_leq` iterations (8), a number with no meaning in the problem: it held Esquibel
  at 16 to 18 days and left Corsica wherever its history put it (9.84 yr in one run, 4.35 yr in
  another). Now a longer step is put on trial for two steps and kept only if the solver work per
  unit of model time, counted over every coupling pass and both stages, is no higher than at the
  length it grew from. After a failed trial the run waits, twice as long after each failure in a
  row. A trial step is stopped once it has spent twice what the same model time costs at the old
  length. Steps grow by the full factor `grow` or not at all. Esquibel on a settled table: 62-day
  steps. Corsica, 1500 yr from a cold start: 381 solves against 736, the same table to 7.5e-03 m.
  `grow_if_niter_leq` now applies to `mode: ramp` only. Seven golden references moved, by up to
  0.80 m; those cases take about five steps over a six-year filling transient, where a changed
  step pattern shifts the moment a lake reaches a cell (`benchmark/step_control/`).

- **The coupling passes of a step are run as one iteration with the solve, and they stop on the
  largest change at any one cell.** Each pass used to restart the solve from the table at the start
  of the step and converge it in full, and the passes stopped only if the recharge grid's total
  changed by less than `water_volume_tol`, which on Esquibel never happened, not even at 8 passes.
  Now a pass starts the solver from the previous pass's answer (the starting guess only); every
  pass but the accepted one stops once its residual is 10 times below where it began; the accepted
  pass is converged in full, which keeps the water budget closing to 1e-9; and the passes stop
  when no cell's source changes by more than 1 cm of water. `surface_water.coupling.iterations`
  is still the cap. Esquibel on drainage-divide boundaries, two years at an 18-day step against a
  12-pass reference: 2.3 to 2.5 times faster than four full passes (119 s against 271 s on a table
  still adjusting, 120 s against 296 s on a settled one) with the worst cell 6.5e-03 m and
  7.4e-04 m from the reference. Four golden references moved. Measurements:
  `benchmark/esquibel/passes/`.

- **BREAKING – the default evaporation model is now `evaporation.et_iterated: true` with
  `evaporation.tapers.surface_transition: false` (#137).** This CHANGES THE ANSWER for any config that
  did not state those two keys: such a config ran taper 2, the implicit ET sink blended to the open-water
  rate across `wtd = 0`, and now runs ET_eff, `ET_input * A(wtd)` taken out of precipitation before the
  runoff split and iterated with the coupling. A config that states both keys is unaffected. One that
  states `tapers.surface_transition: true` without `et_iterated` is now REFUSED by name (the two together
  would evaporate the same water twice), and the message says to add `et_iterated: false`, which keeps the
  old model. Every test config in the tree states both (`tests/ghost_cell/ghost_cell.yaml` from `eb86f8a`),
  so no committed reference moved; new golden references pin the default. The reason is physical: taper 2 charges the full ET
  to the water table after runoff has taken its share of gross rain, which put Corsica at a net source of
  0.010 m/yr, inside the band where the model has a limit cycle (site 1 swinging 24.520 m); taking ET before
  the split gives `(P - ET)(1 - r)` = 0.060 m/yr there, and with ET_eff at four coupling passes both sites
  stay flat (span 0.000 m over 315 yr; `benchmark/ET_EFF_DESIGN.md` sec 9). Two consequences to know:
  a lake cell loses `open_water_evaporation` under ET_eff, as it did under taper 2 (it lost the LAND
  rate until the open-water switch, the next entry); and `surface_water.remove_after_step` now defaults to `false` (standing water is kept) when it is
  omitted. It is still refused when omitted from a config that WRITES `tapers.surface_transition: false`,
  because such a config may have been written for the taper-off that deleted standing water (#130); a
  config that leaves `surface_transition` to its default was not, and until this change the default
  turned that refusal on for every config that stated neither key.
- **Under `evaporation.et_iterated`, standing water evaporates at `open_water_evaporation` (Andy,
  2026-12-10).** `ET_eff` is now `open_water_evaporation * dt` where the table the build or the coupling
  pass reads is above the surface (`wtd > 0`, the test the taper-off build has always used to pick
  `P - open_water_evaporation`), and `ET_input * A(wtd) * dt` elsewhere, as before. It is a hard switch at
  the surface; no blend width was chosen. Booking (`total_evap_removed`), the exact budget and the
  runoff-ratio order are unchanged in form, because the level is still one number per cell. This changes
  the answer wherever lakes stand under the default ET model: of the four `default_*` golden references,
  `default_lakes` moved by up to 6.658940e-01 m, `default_runoff` 1.010888e+01 m, `default_transient`
  4.305774e+00 m (ponded land cells 32 -> 16) and `default_arid` 8.016392e-05 m (max |d wtd| over land
  cells); every reference that states taper 2 is unchanged.
- **BREAKING – `solver.time_step.mode: adaptive` now REQUIRES `solver.time_step.dt_min`.** A config
  that states the adaptive mode and omits the floor is refused by name, with the reason and a
  suggested value computed from its own `dt`. The key previously carried a default of `1e-5 × dt`,
  which has been **removed**.

  The change is about who owns a decision, not about a number. Every code surveyed does one of two
  things and neither is to guess on the user's behalf: **SUNDIALS and PETSc** ship no floor at all,
  letting the controller shrink without bound; **MODFLOW 6 and ParFlow** require the user to state
  one as part of opting into adaptive stepping - MODFLOW's `DTMIN` lives inside the ATS package you
  add, ParFlow's bounds inside the `TimeStep.Type` you select. WTM now follows the second.

  What settled it is that the floor is **not the safety mechanism it resembles**. An unconditional
  roundoff guard - independent of this key and impossible to switch off - already aborts any run
  whose step has collapsed to where `t + dt == t`, with Hairer's `dop853`/`radau5` and ParFlow as
  precedent; `max_retries` bounds the reject loop besides. What the floor actually decides is how
  much **accuracy a run may lose in silence**, because a step clamped at the floor runs looser than
  the `error_tol` that was requested. That is a policy, and a guessed default made the user's policy
  choice for them and then hid it.

  `dt_min: "0s"` is a first-class choice rather than an opt-out: it disables the floor - the
  SUNDIALS/PETSc behavior - so a collapsing step aborts legibly instead of being clamped and carried
  on. Prefer it if you would rather a run die than quietly return an answer at an accuracy you did
  not ask for. When a floor does bind, the run says so in ordinary output, naming the number of
  clamped steps and that they ran looser than `error_tol`.

  **The requirement attaches to the explicit key, not to the resolved mode**, and the distinction
  matters: `adaptive` is what an ordinary run resolves to when `mode` is omitted, so requiring it
  there would refuse the simplest possible config. A resolved adaptive run therefore gets the
  SUNDIALS/PETSc behavior - no floor - while writing the mode down means owning its bounds.

  **To migrate:** add `dt_min: "<seconds>s"` beside any `mode: adaptive` you have written. `1e-5 × dt`
  reproduces the old behavior exactly; `"0s"` disables the floor. The refusal message computes the
  first of these for your config and prints it.

  On the **value**, WTM cites nobody: `1e-5 × dt` is a scale-free choice, so the floor keeps the same
  margin below the step at any step size. MODFLOW 6's `dtmin` recommendation of `1e-5` is an *absolute
  length* in model time units, recommended so simulated time lands on stress-period ends - an alignment
  concern that does not arise in WTM, which lands on its report boundary by an unconditional clamp
  (`src/WTM.cpp:813-815`) that the floor cannot override. The measured justification, and the verbatim
  citation, are in `benchmark/BDF2_ADAPTIVE_DESIGN.md`. What MODFLOW and ParFlow *are* cited for is
  requiring a floor rather than shipping one.

  Everything in the tree that states the mode was migrated with it - 27 suite configs, the annotated
  `config.yaml`, `examples/island_equilibrium/demo.py` and `benchmark/scheme_bench` - all at
  `1e-5 × dt`, so **no result moved**: `tests/golden` passes all 35 runs against unchanged
  references, and `tests/estimator_order` still observes order `p = 1.99 2.00 2.00`.

  **The floor has never bound anywhere in this tree**, under this policy or the one it replaced: no
  suite, golden file or stored benchmark log contains the clamp message, and no test exercises it.

- **BREAKING – the per-solve convergence test is now judged in WATER VOLUME, not head.** New
  default `solver.convergence.metric: volume` (`head` is the off-switch). The step that ends a solve is
  measured as |S·Δwtd| -- water volume per unit area, so a depth in meters, not m³ -- rather than |Δh|, so all three "close enough" gates - this one,
  `run.equilibrium_stop`, and `solver.time_step.error_tol` - finally speak one language. It changes
  the answer, and it changes it toward the converged one.

  PETSc's `-snes_stol`, which WTM set itself at 1e-8, is a STEP-SIZE test: it stops when the iterate
  stops moving, not when the residual is small. It is a stagnation detector, and WTM was treating
  `CONVERGED_SNORM_RELATIVE` as success. Measured on `tests/budget_closure`, **259 of 294 solves -
  88 % - exited that way** at `error_tol` 0.005, and 38 of 40 - 95 % - at 0.05. The offenders are
  well-warm-started steps, where the update is already tiny at the first iteration and the step test
  trips before the residual is ever driven down. With everything else in this release in place, the
  step-test exits reduce the residual by a median 7.40e-08 and a worst 5.20e-07, against 9.46e-09 and
  9.49e-09 for the solves that exit on the residual test: looser by roughly one decade in the median
  and by 55x at worst.

  The units are the crux. A head step tolerance is a LENGTH and the water budget it has to agree with
  is a VOLUME; on this fixture `stol` 1e-8 ends the solve once the update falls below ~2.4e-06 m of
  head, and a few microns of head over cells of ~1e8 m² is a great deal of water. The exact budget is
  an algebraic consequence of the discrete equations being satisfied, so those steps left real
  unbalanced mass and the ledger reported it faithfully: the ledger was right, the solve was not.
  Measured head against water on the same fixture and binary, `error_tol` 0.05: the worst per-step
  budget residual improves from 2.88e-07 of recharge to 4.56e-08, a factor of 6.3, at **identical wall
  time** (1.11 s both ways, 20 solves both ways). It also stops a few very deep cells, where a meter of
  head is very little water, from speaking for the whole grid.

  Three golden references moved, but only ONE of them was actually stale. Measuring the previously
  committed references against a set re-derived three decades tighter: `fsm_runoff_hi` was off by
  **1.72e-01 m** and genuinely needed replacing - it is the case the controller defect below had been
  aborting - while `fsm_runoff` (1.40e-10 m) and `fsm_impulse` (5.90e-08 m) were already converged and
  their new values differ only in the last digits, well inside the 1e-6 check tolerance. The four
  unchanged references were already exact. The new default reproduces the tight reference on all seven
  cases, and so does the old head metric once the controller defect is fixed - a convergence criterion
  decides WHEN a solve stops, not WHERE it converges, which is what `tests/solver_consistency` asserts.

  One consequence worth knowing before tightening anything: `solver.time_step.error_tol: 0.005`, the
  tightest value the adaptive benchmarks used, is **not actually attainable** on the budget fixture.
  It only ever appeared to be, because the solves were stopping early and reporting a small error
  estimate. Judged honestly the controller correctly refuses and the run aborts on max retries.

- **BREAKING – FillSpillMerge's water now reaches the groundwater as a CONTINUOUS SOURCE, not an
  IMPULSE.** New key `surface_water.fsm_coupling: continuous | impulse`, defaulting to `continuous`.
  Under the old behavior (`impulse`, still selectable) FSM's post-routing water table replaced the step
  baseline, so the solver's state jumped at every step boundary. Under `continuous` the table is left
  alone and FSM's per-cell volume change feeds the next step's recharge instead.

  The reason is physical rather than numerical. FSM is instantaneous by construction, so under `impulse`
  the state always carries its fully equilibrated lake - a depression is full from the instant there is
  water to fill it, and evaporates at the open-water rate for the whole step. Refining the step does not
  soften that; it re-equilibrates more often. Real water flows in over the interval and evaporates as it
  arrives. Measured on `tests/fsm_consistency` at a fixed 8 yr, cumulative evaporation converges to
  ~8.55e09 m³ under `impulse` against ~7.65e09 under `continuous`: the old default **over-exposed surface
  water to open-water evaporation by ~11 %**, and the gap GREW under refinement rather than vanishing.

  What did *not* decide it, since both were checked: `continuous` does **not** restore second order
  (1.16/1.25/1.60 against 1.13/1.23/1.59 - the first-order splitting cap survives both couplings), and its
  flicker benefit is already spent by `collection.method: active_set`, which is the default collector.
  Both couplings reach the same equilibrium (20.08 % apart at 8 yr, 0.30 % at 400 yr), so this matters for
  **transients** far more than for equilibrium runs.

  Two consequences to know about. `continuous` with `collection.method: explicit` is **refused** - that
  pair does not converge (observed order goes negative under refinement; the post-solve clamp and the
  source term fight). And cross-rank drift now **compounds** rather than being reset each step: the
  `impulse` path overwrote every rank's state from rank 0 every step, which silently wiped accumulated
  divergence. That means the old default's tight cross-rank agreement was partly an artifact of a
  broadcast rather than evidence the parallel solve agrees. `tests/xrank_growth` measures the regime
  directly, and `tests/golden`'s `fsm_runoff` arm carries a documented 1e-5 tolerance as a result.

  Every FSM-on golden reference moved. A `fsm_impulse` golden arm keeps the non-default coupling covered.


- **BREAKING – an unrecognised YAML key now ABORTS the run.** Previously a key nobody read was simply
  never seen: a typo, a key retired by the schema migration, and a setting a user believed was in force
  all behaved identically to not writing it, and the run reported success. The abort names every
  offending key with its full dotted path, lists the valid keys for that section, and suggests the
  nearest match:

      config file 'x.yaml' has 1 unrecognised key:
        unknown key 'time.detlat'  -- did you mean 'time.deltat'?
            known keys in 'time': deltat, report_interval, save_every_n_reports, total

  **If you have an existing config with a stale or misspelled key, it will now stop rather than quietly
  ignore it.** That is the point: the cost of the old behavior was not a lost setting but a lost
  NEGATIVE RESULT – a parameter sweep over a key nothing reads returns "no effect" for a reason that has
  nothing to do with the model, and reads exactly like a finding.

- **BREAKING – a `-wtm_*` flag that nothing consumed now ABORTS the run.** PETSc's options database
  accepts any string, so a misspelled flag, a retired flag, or a flag whose parse site sits on a code
  path the run did not take had no effect and said nothing. Checked once, after the first cycle
  (`update()` re-reads options every cycle, so at init many legitimately-passed flags have not been
  queried yet). PETSc's own options (`-snes_`, `-ksp_`, `-pc_`, `-mat_`) are deliberately not policed –
  they are legitimately unused depending on the solver path.


- **DEFAULT surface-water enforcement is now `active_set`** (`surface_water.collection.method`),
  replacing `implicit`. The semismooth exfiltration constraint is solved *inside* the residual rather
  than approximated by an in-residual siphon. Why:
  - **`implicit` is dt-DEPENDENT.** Its removal rate is `max(0,wtd)/dt`, so the retained head is
    ~linear in `dt` – measured with FSM off, isolating the face: **1.97 / 0.68 / 0.34 m** at
    `dt` = 1, 1/3, 1/6 week. With FSM on, that dt-dependent excess is what FillSpillMerge routes, so
    **lake depth inherits it** (5.38 / 2.50 / 2.02 m), and on a multi-lake fixture the lake *count*
    itself moves with `dt` (6 → 5). Under `active_set` the same lakes hold **5.6986 m at every `dt`**.
  - **It eliminates the between-step FSM shock.** FSM was undoing essentially the whole groundwater
    step every cycle: shock ratio **0.985 → 3.6e-13**. The solve now arrives at a state FSM agrees with.
  - **It is cheaper**, 2–100× across solvers (island, cold start, matched precision): Anderson
    2869 → 1364 SNES iterations, TR-BDF2 1771 → 957, TR-BDF2+adaptive 3769 → 957 (adaptive stops
    subdividing and becomes identical to fixed-`dt`), Newton+continuation 261203/412.5 s → 2478/5.3 s.
  - **All eight schemes now agree exactly** on the resulting water table, where previously they did not.
- **The default is solver-dependent – and only Picard falls back.** The active-set pin lives in the
  matrix-free residual, which is the Anderson path *and* Newton's, since Newton differentiates that
  same function and now carries the matching semismooth tangent. Only the **Picard** operator and RHS
  are a separate formulation with no pin, and selecting active-set there also disables every collector
  removal, so the constraint would be silently unenforced. With the key unset the default therefore
  resolves to `active_set` on **Anderson and Newton**, and to `explicit` on **Picard**, with a NOTE.
  (An earlier draft of this entry said Picard *and Newton* downgrade; the downgrade is conditioned on
  `use_picard` alone. `tests/budget_closure` now asserts which collector each solver resolves to, from
  the log rather than by inference.) An explicit choice is always honored, with a warning on the
  solver that cannot enforce it consistently.
- `runoff_collector` accepts a new `active_set` value, and it is the DEFAULT. Both flag spellings
  (`-wtm_active_set`, `-wtm_dev_active_set`) were retired before release and now abort by name.
- **Golden references regenerated** for the surface-water cases. `below_ground` (no surface water) is
  unchanged, as it must be. Changes are ≤1 m except the `transient` case, where 52 cells move >1 m
  (max 21.7 m) at cells previously held near the surface by the siphon and now free to drain – the
  known collector divergence at rim cells, now resolved to one enforcement-independent answer. The
  `transient` golden tolerance is loosened 1e-6 → 1e-5 m: under active-set that case reproduces across
  rank counts only to ~2e-6 m (micrometer round-off from the active set differing in its last bits
  between decompositions), where `implicit` reproduced below 1e-6.

### Fixed

- **With `infiltration_during_flow: true`, a cell that flows into the grid's first cell is no longer taken for a pit**
  (2026-12-30, branch fsm-first-cell). FillSpillMerge's `MoveWaterIntoPits` (`src/fill_spill_merge.hpp`) kept the
  receiving cell's address in a variable that started at `NO_FLOW`, and asked the address whether the cell was a pit.
  `NO_FLOW` is 0, and so is the address of the first (north-west) cell. A cell that flows into the first cell
  therefore handed its water to its own depression, or to the ocean, without the infiltration of its last leg; and the
  first cell was never taken from the queue, so the water in its own runoff stayed there and the model then set it to
  zero. The pit test now asks the flow direction, and the receiver's address exists only where there is a receiver.
  RichDEM 3 lists the same fault as fixed in its own Fill-Spill-Merge. WHO IS AFFECTED: `model: sequentially_coupled`
  with `routing: impulse` and `infiltration_during_flow: true` (the only routing that accepts it), on a map whose
  first cell receives water: it is a pit of the land, or it is ocean, without data, or an outlet, and a land cell
  beside it has it as its lowest neighbor. A first cell that drains onward never receives, because its receiver also
  touches each of its neighbors. Without infiltration during flow the code reads labels only and nothing changes, and
  `model: fully_coupled` and `model: bvp` do not use FillSpillMerge. MEASURED on Agate, the code before the fix
  against after. (1) Unit case (`src/test_fsm_water_ledger.cpp`: one landscape in its four mirrorings, which must
  give the same water): with the corner a pit at address 0, 2.0e6 m3 of 9.0e6 m3 stayed in the runoff and the corner's
  table stood at -12.0 m against -4.0 m in the three other mirrorings; after, 0 m3 and -4.0 m in all four. With the
  corner the ocean, 1.0e6 m3 of 8.0e6 m3 stayed. 16 of 612 assertions fail before, none after (jobs 11706081,
  11706084). (2) In the model, 8 by 6 cells for 10 yr, the corner in the north-west against the same landscape
  mirrored east-west: with a pit corner FillSpillMerge left 3.797e8 m3 of 1.240e9 m3 in the runoff and the final
  table differed by 2.765 m at the corner (a lake 1.458 m deep against 4.223 m); after, 0 m3 and 6.8e-13 m. With an
  ocean corner the tables differed by 0.382 m at the cell beside it; after, 7.5e-14 m (jobs 11706082, 11706086).
  (3) Existing answers: of the 4865 output rasters of the required and golden suites, 4857 are equal bit for bit to
  fork-master's and 8 moved, all of `tests/serial_recharge`, whose fixture has land cell (1, 1) beside the ocean
  corner (jobs 11706088, 11706089). The largest change there is 2.528 m, at cell (1, 1), which now receives the
  infiltration of the water that crosses it, falling off to 0.327 m and 0.171 m at the two cells beside it. With one
  more ocean column on the west of that fixture, so that no land touches the first cell, the two binaries agree bit
  for bit (job 11711605). The suite passes before and after; it stores no raster. The numbers its comments and
  `results.txt` record were measured before this fix and are not re-measured.

- **The shared flat clock evaporates by the July rule** (2026-12-26, branch clock-july). `LakeSheetClock`
  (`src/extended_fsm.hpp`), which carries the even sheet a lake gives to a flat, kept its own copy of the rule of
  2026-12-19: the land rate L times the depth ramp, and nothing below the extinction depth. Every other path of the
  fully coupled model has taken Andy's July rule since 2026-12-26 (`min(L, P_met) + (L - P_met)_+ A`), so wherever the
  clock ran with precipitation it was not the path's. It now takes the met part M and the deficit D from
  `wtm::land_rate` with the network's precipitation (`wtm::split_rain`'s met): below the extinction depth
  `x' = (Q - M) + s`, on the ramp `T = span / D`, and where precipitation meets the whole land rate (D = 0) a straight
  line to the surface, as the path takes it. Without precipitation it is the same arithmetic as before. A unit case
  with precipitation (`src/test_extended_fsm.cpp`) holds met + unmet = L, the met part below the extinction depth, and
  every call against the frozen extended FSM; it fails on the old clock (the identity check throws: 40 cells differ)
  and passes after. MEASURED, Agate job 11332104: every in-solve suite passes before and after; the clock ran in 158
  model runs (now counted in the run's "lakes in the solve" lines), and the rasters moved in lake_in_solve (largest
  1.947e-03 m), lake_in_solve_ranks, _restart, _adaptive and secant_not_in_solve (4.687e-02 m), lake_in_solve_budget
  (1.337e-03 m), regions (1.877e-01 m, minneopa16) and bvp_equals_equilibrium (lake extents of 2 to 15 cells). The
  references of golden_in_solve did not move. Every fixture whose rasters moved has P_met >= L on every land cell.
  Minneopa DEM watershed, below2, 1 yr (job 11332105; P 0.891 > L 0.641 everywhere): 92 steps (10 rejected, 7 solves
  at the 10000-iteration cap) and 72892 evaluations in 1177 s before, 10 steps and 1106 evaluations in 39 s after;
  unit 430 21.2 s against 7.7 s; the table at 1 yr moved by a median 7.977e-05 m, largest 1.098e-01 m.

- **`benchmark/minneopa/make_inputs.py` puts the ground where its rasters say at every grid** (2026-12-26). Its box
  (0.36 by 0.16 degree) is not whole cells at 360 or 120 cells per degree; it warped round(0.36 cpd) by
  round(0.16 cpd) cells over the box and wrote them as 1/cpd-degree cells from the box's southwest corner, so the
  ground stood up to about 21 m from where the rasters placed it (job 11229951). The box and its grid now have one
  definition, `minneopa_box.grid` (also read by `dem_watershed_widen.py`): the grid hangs from the box's northwest
  corner and takes the next whole cell east and south, so every grid shares that corner and nests in a finer one.
  Where the box is whole cells the edges are unchanged, and the 3600, 1800, 1200 and 600 inputs are made again to the
  byte (Agate job 11253390: every warp and input file the same). New check: `test_make_inputs_grid.py` (a synthetic
  tile whose ground is a plane; each written cell must be the plane at its own center), which fails on the old
  script at 360 and 120 (largest 1.21 and 1.79 m off) and passes at 600 (`--bites`).

- **The Agate jobs still in use say which step path they run** (2026-12-26). Since the 60-day, grow-2 path went into
  `make_config.sh`, their edits for a 20-day first step and error_tol 1.0 matched nothing, so they ran the new path
  while their comments said the old. `benchmark/minneopa/step_path.sh` now sets either, `STEP=new` (the default: 60
  days, grow 2, error_tol 0.5 stated, so that a tree from before the default changed runs it too) or `STEP=old` (20
  days, grow 1.5, error_tol 1.0, for comparisons with sections before 95), stops the job if the config does not then
  hold it, and the header line says which (agate_critpath, agate_list_scaling, agate_combined, agate_outlet,
  agate_short_estimate, agate_solver_comm, agate_evals). The 34 scripts kept as records of past runs carry one line
  saying their edits no longer apply.

- **The identity check's frozen extended FSM carries the two fixes of the water's books of 2026-12-24, and a call
  that made the standing lakes again because the solve's mark moved is held as any other** (2026-12-26, branch
  beside-241). (1) The one call that differed from the frozen extended FSM on the Minneopa DEM watershed (call 241 of
  jobs 11247438 and 11249065, 242 since retire-stage0: 2175 cells, one lake) was the frozen copy's error, not the
  present one's. The frozen copy (`src/extended_fsm_all_cells.hpp`) was born at 7457dbcf from 122d9855's text, and
  two fixes made to the present extended FSM that evening never reached it: a67ca570 (a held cell is brought to now
  by `settle`, its clock only; `relevel` counted the ground's inflow over the rest a second time) and 53e23a75
  (`relevel` sets a lake moving only where it goes over a ground). At that call the frozen copy made 4.889 m^3 of
  water (EFSMLEDGER's sum: miss -4.889381e+00 against -1.680758e-05 for the present one, the same with and without
  the standing lakes; job 11255152), all of it at one gaining cell held at the lake's level; with a67ca570 left out
  of the frozen copy the call still differs (job 11256210). `margin_frozen_check.py` puts both in as text
  (RULE_BOOKS) and writes the file again. The two lake-at-rest unit cases, which switched the identity check off and
  asserted the frozen copy's defect, now hold its balance at zero with the check on; each fails with its fix left
  out of the frozen copy (job 11256825). (2) Under the solve's mark the extended FSM makes the standing lakes again
  at a new solve, where the frozen copy, which compares the water, took its own up if the water was the same
  (calls 3073 and 3217 of job 11247438: every cell the same, the counts and the taking up not). There the frozen
  copy now makes them again too, so every answer and count is still held; such calls are counted
  (`remade_by_mark`). Making them again with the mark standing is still a difference (the new unit case's bite), and
  so is any answer that differs at such a call (an answer spoiled there fails the case). On the DEM watershed at 1
  m the identity check now finds no call that differs: 8 ranks, every process 3194 or 3195 calls, one remade by
  the mark; 1 rank, 3245 calls, one remade (job 11256766; with the rule but the old frozen copy, call 242 alone
  differed, job 11255222).
- **The growth trial's in-solve stop passes over a step cut to the end of a report** (2026-12-26), as its design
  comment says. A cut step's length is the report's remainder; a short remainder's budget is under one iteration, so
  the stop rejected such steps after 1 to 5 iterations on Minneopa (jobs 11231985, 11231993) and they were retried.
  `AppCtx::dtc_step_cut` carries the cut into the stop. Under `output.trace: dt`, DTFAIL gains `cut=0|1` and an
  accepted cut step prints DTCUT with the trial's state. The trial itself stays: with it off, a solve at a long step
  ran to the 10000-iteration cap in three of six arms (section 95). The cost of runs does not change measurably
  (3194 against 3199 evaluations). New check: `tests/trial_cut_step`, which fails without the check (3 cut steps
  stopped, job 11246664).

- **`FSM time (report)` counts every serial FillSpillMerge, and the line is printed once** (2026-12-26). It was printed
  by every rank, though serial FillSpillMerge runs on rank 0 alone, and it timed only the coupling's own call of it,
  not the leveling of the table of record that follows in the same call (`level_table_of_record`), nor the leveling
  of a supplied table or a restart's check. The seconds are now counted inside `move_surface_water`, the one door to
  serial FillSpillMerge, and rank 0 prints the line. `GW time` on it is rank 0's own. No number of the answer changes.

- **A cell no depression holds has no lake** (2026-12-25, `model: fully_coupled`). FillSpillMerge can leave a rounding of
  its volumes standing on a slope that drains straight to the ocean. The solve took that for a lake and evaporated the
  cell as open water for the step. On `tests/landscapes/chain`, whose one such cell held 9.8e-14 m on 4 ranks and
  nothing on 1, it moved 2.3e-4 of the run's evaporation to and from the ocean (in a later build 7.0e-4, rectangles
  against 1 rank as well), with the same water table. Now only a
  cell of a depression that the solve follows may hold a lake. `tests/regions`, BOOKS, `chain.owner_4`.

- **The lake walk counts the inflow of the ground a lake rests on once** (2026-12-24, `model: fully_coupled`). A lake that
  stood level on a ground and was handed water by another lake part way through a step was given that ground's inflow
  over the whole rest a second time; one handed too little to rise could lose the ground's inflow instead. On Minneopa
  the first made 18.38 m^3 at one step of one earlier run (`benchmark/minneopa/results.txt`, section 75); the present
  settings never meet either event there, and that run is unchanged. Two unit cases, `src/test_lake_network.cpp`.

- **Fixed steps refuse a report interval they do not divide** (2026-12-24). A `time.report_interval` given as a time was
  rounded to whole steps, and the run ended after `total / report_interval` such reports: short of its total time, or
  past it. It is refused by name; `mode: adaptive` lands on the end of every report. `tests/config_schema`, INTERVAL.

- **`solver.time_step.dt_max` holds the first step too** (2026-12-24). A run's first adaptive step was
  `solver.time_step.dt`, or the size a restart carried, whatever `dt_max` said. `tests/report_boundary_dt`, CAP.

- **An adaptive report runs to its end however many steps it takes** (2026-12-24). The loop stopped at 1,000,000 steps
  without a word, and the report was then written as if the time had been covered. The limit is gone: a step too
  small to advance the clock already ends the run by name, and so do too many rejections in a row.

- **With the routing off, `runoff_ratio`'s share is booked step by step** (2026-12-24, `model: sequentially_coupled`). The share
  leaves the model, and was booked once a report as the last step's share times the steps of the report. Where it
  depends on the water table, `ocean_loss` and `runoff_to_surface` were wrong by the difference; the water
  table was right. `tests/runoff_split`, ROUTING OFF, holds it.

- **Water a snapshot hands to the next step is delivered once, whatever the routing of the run that continues it**
  (2026-12-24, `model: sequentially_coupled`). A snapshot of a run under `routing: continuous` can hold water still owed to the
  next step. Continued under `routing: off` or `impulse`, that water was added again at every step, because only the
  continuous path replaced it; with `infiltration_during_flow: true` it was never delivered at all. Under `impulse`
  the first step also added the snapshot's whole routed placement, as if the routing were `continuous`: the step
  read the routing from a flag that only the first solve set. The routing is now read from the settled parameters
  everywhere, and the owed water is delivered by the first step on every path and then spent.
  `tests/restart_continues`, HAND-OFF, holds it. A run that starts from anything but such a snapshot is unchanged.

- **`infiltration_during_flow: true` no longer loses the water routed inside a report** (2026-12-24,
  `model: sequentially_coupled`, `routing: impulse`). With more than one step per report, the solve received the table
  FillSpillMerge had routed only at the start of each report, so what was routed at every other step was lost. It
  now receives it at every step, as it does without infiltration during flow. Results at one step per report are
  unchanged. `tests/et_eff`, SAME TABLE at four steps per report, holds it.

- **With `infiltration_during_flow: true`, a full lake's overflow into the lake that contains it is kept, and water
  that reaches the ocean is counted** (2026-12-24, `model: sequentially_coupled`). FillSpillMerge moved overflow downslope where it
  came over an outlet; where two full lakes merged into the larger one around them and there was dry ground to fill, the
  water was neither moved nor stored, and was lost. In the unit case, 10 of 30 units. Water that flowed into the
  ocean left the land properly and was missing from `total_loss_to_ocean`, so `budget_residual` grew by it.
  Lakes can now stand higher under this setting; `infiltration_during_flow: false` is unchanged. Two cases,
  `src/test_fsm_water_ledger.cpp`.

- **`budget_residual` counts the groundwater that crosses the grid edge** (2026-12-24). Where land reaches the edge
  of the grid, groundwater flows across it with the slope of the land (`boundaries.land: neumann_toposlope`). The
  solve's ledger (`exact_budget_residual`) has counted that water since #105; the model's own books
  (`ocean_loss_closing`, `budget_residual`) did not, and reported it as water unaccounted for: on Esquibel, 1.75e-03
  of the recharge. Only these two reported columns change; no water table does. `tests/ghost_boundary`, 4b, holds it.

- **`tests/storage_equivalence` runs on fixed steps, and now tests the storage term.** It had gone red at 1.659e-05 m
  of water against 2.5e-07: under adaptive steps each arm chose its own, and the flickering table of the `explicit`
  collector amplified the difference. On fixed steps the `secant` and `volume` forms agree to 3.343e-09 m over all three
  cycles, with 56 of 88 cells at the surface. Shown to bite: with S taken as the slope of V at the end of the step
  instead of its secant, the arms differ by 6.528e-04 m. The model's messages and comments that called the identity
  unverified across the surface (#102) are corrected.

- **The budget closes under `surface_water.remove_after_step: true`, and under `routing: off`.** The water the
  deletion took out of the model was booked in `total_surface_removed`, the counter for the water the solve hands
  to the routing, which the books rightly count as an internal transfer; it was also booked as depth × area of the
  table of record rather than as stored water, and it took owed water the next step still delivered. So
  `budget_residual` grew by all the deleted water: on `tests/lake_in_solve`'s shipped fixture 4.89e-01 of each
  4-yr report's recharge (`continuous`, fixed steps; 4.28e-01 to 4.84e-01 adaptive), 5.68e-01 under `impulse`, and
  5.19e-01 under a stated `in_solve`. The deletion is now booked where the solve's table is cut, as stored water,
  in a new column, `total_removed_after_step` (30), a loss in `ocean_loss_closing`; the owed water the cut of
  the table of record takes goes to `water_in_transit` (29). Under `routing: off` nothing receives the water the
  solve hands to the surface, with or without the key, and it too was booked only in `total_surface_removed`
  (6.81e-01); it is now booked as run off to the ocean, in `total_loss_to_ocean` (10). After: 1.02e-09 of a report's
  recharge or less on every arm (without the key: 9.8e-11 to 2.7e-09), every step's ledger under 2.4e-09, and
  the deletion moves the stored water by what it books to 8e-13. COLUMNS THAT CHANGE where the key is true or the routing is off: 12
  (`total_surface_removed` no longer holds the deletion), 10 (`routing: off`), 14 and 29 (the owed water in
  transit), 15, 16 and 17, and the new 30; BUDGETTRACE's `d_surf` and `d_resid` (and it gains `d_inflow`, the
  off-map inflow its `d_resid` had left out), REPORTTRACE gains `removed` and `transit`, and REMOVEDTRACE is new.
  The water tables do not change: every band of every snapshot of twelve arms is the same to 0 m. No column
  changes where the key is false and the routing is not off. `tests/restart_continues`, REMOVED BOOKS;
  `benchmark/minneopa/results.txt`, section 64.

- **The budget of a run continued from a snapshot.** The water continued exactly, but the continued run's
  budget baseline was taken from the snapshot's water table alone, before its state was read, so it missed the
  water in transit; the first step then shed that water to the ocean, booked as leaving, and the continued run's
  budget residual was off by it at every report to the end of the run: 6253.55 m³ on `tests/lake_in_solve_ranks`'
  chains split at 8 yr, 6.62e+04 m³ on `tests/lake_in_solve`'s shipped fixture (`continuous`) split at 12 yr. The
  snapshot now carries the water in transit, and the baseline is taken after the state is read, with the one
  function the run log's stored volume uses (`ModelStoredVolume`). The continued run's printed baseline is now the
  stored volume the first half ended with, exactly, and its residual follows the unbroken run's to 3e-13 of a
  report's recharge or better, at fixed and adaptive steps, from 1 rank to 4 and across rank cuts
  (`tests/lake_in_solve_restart` and `tests/restart_continues`, BASELINE and BOOKS). The water does not change.
  The coupling rollback needed nothing: the water in transit is written before it is read (a poison test).
  `benchmark/minneopa/results.txt`, section 60.

- **The runoff split is taken on land only.** With a runoff ratio, the split was taken on every cell, the ocean
  ring included, while the solve never reads an ocean cell's source and the input booking counts land only. The
  ocean cells' share was debited, handed over, booked as runoff (`runoff_to_surface`, and so as input in
  `total_recharge_added`) and then as water leaving for the ocean, the same amount on both sides, so the budget
  closed and the water was right. On `tests/lake_in_solve_budget` (76 ocean cells of 400) at a ratio of 0.3 the
  input read 7.04e-02 of the rain on the land too much, the runoff channel 1.2346 times its share and the
  ocean's share 1.47e-01 too much; 0.3 times the rain on the ocean cells is 7.036680e-02 of the rain on the land.
  After: -1.2e-12, +3.5e-13 and +2.4e-12. Both recharge paths take the split in one function (`build_cell`), so
  the old coupling's three columns change too wherever ocean cells have rain and a runoff ratio;
  `tests/et_eff`'s AREA and ORDER had pinned the ocean share as expected and now expect land only.
  `benchmark/minneopa/results.txt`, section 54.

  **What this changes in a run log, for comparing old output with new.** Under every routing (`in_solve`,
  `continuous`, `impulse` and `off`), a run with a runoff ratio wrote five columns too high, each by the same
  volume: the runoff ratio times the rain on the ocean cells, summed over the run (rain less evaporation on a
  path that nets evaporation into the source). The five are `total_recharge_added` (column 9),
  `total_loss_to_ocean` (10), `ocean_loss_closing` (15), `runoff_to_surface` (20) and
  `infiltration_excess_debited` (27). The excess stood on both sides of the books, so `budget_residual` and
  `exact_budget_residual` did not change, and the water tables did not change: the ocean cells' share left from
  the ocean cell it fell on (`in_solve` books it as shed to the ocean, FillSpillMerge sends it from the ocean
  cell, and `off` books it as leaving) and never reached land. The four `tests/golden` references with a runoff
  ratio and rain on the ocean ring (`fsm_runoff`, `fsm_runoff_hi`, `continuous_eti_runoff`,
  `continuous_eti_arid`) were made before the repair and still pass at 1e-6 m after it. A run without a runoff
  ratio is identical.

- **The run log's stored volume counts the water owed to the next step that the table of record sends over a
  sill.** Under `continuous` and `in_solve` the table of record (the snapshots, and the run log's stored volume)
  is the solve's table with the water owed to the next step laid on it, leveled by FillSpillMerge. Where owed
  water stood on a lake at its sill, the leveling sent it to the ocean unbooked, while the next step's solve still
  received it and shed it, booked. So the budget opened at one report and closed at the next:
  `tests/lake_in_solve_ranks`, +6253.50 m³ at the 8-yr report (8.8e-08 of its recharge) on every arm, the water
  owed 6253.49 m³ and the leveling's spill 6253.55 m³. Under `continuous` the same water stood out at every report
  (`tests/lake_in_solve`'s `shipped` arm: about 7e+04 m³, 1.64e-06 of a report's recharge at worst). The leveling's
  spill is now kept with the table (`ArrayPack::water_in_transit`) and added to the stored volume; it is reported
  as a new run-log column, `water_in_transit` (column 29). The worst report now closes to 3.2e-12. The water and the
  written tables do not change. Under `continuous` the stored volume now differs from `impulse`'s by that water;
  `tests/coupling_convergence`, which compares where the two couplings put water on the table, reads the table's
  water (`stored_volume` less `water_in_transit`). Two traces under `output.trace: [budget]` take a report apart term by term:
  `REPORTTRACE` (every report) and `OWEDTRACE` (every coupling call). `benchmark/minneopa/results.txt`, section 54.

- **`routing: in_solve`: the water handed across rank links is composed from the two stages as a plain sum.**
  Since the split-lake repair a lake cell carries into stage 2 only its own inflow less what it shed to the ocean,
  so what one lake moves to another is not carried, and each stage's walk moves it at the plain rate. The step's
  moves are then stage 1 plus stage 2, while the shed to the ocean keeps C1 times stage 1 plus stage 2. The tally
  kept the shed's weights, so a steady overflow q read 1.1213 q dt. One definition now
  (`trbdf2::lake_moved_step`), pinned by a unit case against `lake_stage2_carried`. A report only: nothing the
  model computes reads it.

- **`routing: in_solve` with adaptive steps: the step's error estimate is the same on every rank count, and a
  transient run whose pit moves no longer stops at the controller's floor.** The estimate splits the land cells
  into a part that may reject a step and a part that may only withhold growth. Under `in_solve` that split was
  made by the coupling's running total over the step's passes, loose passes included, against a bound of 1e-9 m;
  at the pass a step ended on, the placement the grid carried was 2.8e-10 m at most at any cell, and the cells
  were sorted by what earlier, loosely solved passes had left. On `tests/lake_in_solve_adaptive`'s fixture a
  loose pass put 7.06e-09 m at 56 lake cells on 1 rank and 2.26e-10 m on 4, and the estimate differed by up to
  1.1e-01 between them with the solution the same to 2e-10. The cells the lake walk answers for now form the
  second part: the walk sets their water itself, event by event, so the line the estimate draws through the
  stage measures how the walk's path bends, not an error of the two stages. On that fixture the estimate of
  every full solve is now the same on 1, 2, 4 and 6 ranks and under the equal cut (to 6.3e-16 of the
  tolerance), and the run takes 63 passes and 69 solver iterations where it took 54 and 89 to 90. The same
  split ended the stop in `tests/lake_in_solve_transient`: the table carried across a move of the pit holds
  the old ground's water, the walk levels the joined lake in the first instant of the next step (32 cells
  jump about 2.5 m at any step length), and the estimate had charged that to the part that rejects (0.71429
  against `error_tol` 0.5 at every dt down to the floor); the step across the move is now accepted at 4.7e+07
  s with growth withheld. Minneopa to equilibrium on 16 ranks is unchanged to the bit (3180 evaluations both,
  every raster equal), and takes the same steps on 1, 4 and 16 ranks before and after; its estimate on 4 and
  16 ranks now differs from the 1-rank one by 8.8e-04 and 3.1e-04 (relative) where it differed by 3.9e-02 and
  6.7e-02. The FillSpillMerge coupling walks no cell and is unchanged (its step trace on
  `tests/xrank_adaptive`'s configuration is the same line for line). `tests/lake_in_solve_adaptive` ESTIMATE
  and SPLIT, `tests/lake_in_solve_transient` ACROSS; record: `benchmark/minneopa/results.txt`, 55.

- **`routing: in_solve`: standing water a lake unit sends to a unit on another rank is no longer lost.** The
  walk's first phase writes, at the start of the stage, the water that stands above a full lake's sill; for a
  unit whose lake spills into another rank's, that water went to the first call of the exchange, at level 0,
  where only the links of level-0 units are, and a unit of a higher level has none there. The exchange skipped
  such a record as one that "cannot happen". The water across the links (the line at the end of every run)
  showed it: Minneopa to equilibrium on 16 ranks, 0.149 m³ under the default owners and 0.043 m³ under
  `dev.lake_owners: catchment` of the water sent at accepted steps never arrived, and over every evaluation
  of the run 1.1e+06 and 1.9e+06 m³. Each record now goes out at the call of its own unit's level, and the
  links close (difference 0.000e+00 and -3.8e-06 m³ of 8.0e+10 and 1.2e+10 m³). A record the exchange has no
  link for is now refused and counted (`LakeParts::place_of`), and a run that has any says so at the end with
  "<-- A DEFECT". The answer under the default owners is the same to the bit; under catchment owners the water
  table over land moved by at most 5.4e-08 m. A unit case holds three parts with standing water crossing two
  links. `benchmark/minneopa/results.txt`, section 53.

- **`routing: in_solve`: a lake that splits within a step gives each part its own water.** Stage 2 of
  TR-BDF2 carried over, at every cell, C2 times stage 1's change of stored water with its evaporation added
  back. At a cell a lake answers for, that change also holds what the lake moved into the cell to keep one
  level; over one lake those moves add up to nothing, but when the lake split, the moves stage 1's merged
  lake had made between its parts reached stage 2 as each part's own inflow. On
  `tests/lake_in_solve_evaporation` the merged lake moved 7.8 m³/s into bowl A, and in the stage 2 after the
  split A was handed 146.68 m³/s where its supply is 144.40: the bowls ended 1.05e-03 m high and 1.72e-03 m
  low at 0.25-yr steps, 2.7e-02 m off at 4-yr steps, the error set by where the split fell within its step
  (2.1e-04 m at 1/16 yr, the same 1.7e-03 m at 0.5 and 0.25 yr). Such a cell now carries its own stage-1
  inflow, less what it sent to the ocean (`trbdf2::lake_stage2_carried`), and each stage's lakes make their
  own moves; with a runoff split, BDF2's carry of stage 1's runoff is handed to stage 2's walk as runoff, so
  stage 2 now takes the runoff at its plain rate (C3 + C2 gamma = 1 - gamma). The split arms are now on the exact line
  to 1.5e-07 m at every step size, and the suite's
  expected failure is a plain check; a unit case holds a two-stage step with a split to one walk over the
  step. Over a lake that stays one lake, and that takes in no other lake's overflow and sends no
  lake its own, nothing changes but rounding. (Said until 2026-12-24 of every lake that stays one lake. What one
  lake sends another is not carried into stage 2, and what a lake sheds to the ocean is: a full lake is short by
  up to 1.5e-02 of one step's supply, in the case measured, when an evaporating lake above it stops overflowing within the step. A
  repair did not measure better in the model and is not adopted; section 76.) On the Minneopa watershed run to
  equilibrium the water table over land moved by a median of 2.2e-10 m and at most 1.9e-05 m
  (`benchmark/minneopa/results.txt`, section 51).

- **`output.trace.timing`: `RANKTIME`'s `cells` is the pass over a rank's cells and nothing else.** It was
  the evaluation less the four lake parts, so on a rank that holds no lake it also held that rank's wait,
  inside the sum over all ranks that `dev.scaled_residual` makes at the first evaluation of a solve, for
  the rank with the longest lake walk: on the Minneopa run at 16 ranks, 8.6 s of the 10.3 s such a rank
  spent in the residual, beside a pass of 1.2 s. Every part is now read by its own clock, three parts are
  new (`lake_resid`, `damping_wait`, `rest`), and they add up to `residual`; each line also gives the
  rank's grid cells and land cells. Trace only: no value the model computes is touched.

- **The count of cells left below every neighbor no longer depends on a key that does nothing.** The
  count (`WARNING step N: ... stand under the head of every neighbor`, "Known limitations") was skipped
  when `evaporation.tapers.depth_extinction` was false. That key switches the depth ramp only for the
  `surface_transition` taper; under `routing: in_solve` (the default) and under `et_iterated`
  evaporation stops at `evaporation.extinction_depth` whatever the key says, so there `false` changed
  no physics and only silenced the count. The count is now made wherever evaporation in the run as
  resolved stops at that depth. A config that states `depth_extinction: false` under `routing: in_solve`
  is told at startup that it does nothing there (`WARNING [evaporation.tapers.depth_extinction +
  surface_water.routing: in_solve]`), as one under `et_iterated` already was.

- **A run under `routing: in_solve` is no longer told at startup that its evaporation is taken out of
  precipitation.** Every such run printed, on stderr, the warning written for `surface_transition` and
  `et_iterated` both off ("Evaporation is then taken out of precipitation when each step's recharge is
  built ... evaporation.extinction_depth is not used"), because `in_solve` switches `et_iterated` off.
  None of it describes `in_solve`, which evaporates inside the solve along the depth ramp. The warning
  is now printed only for the configuration it describes.

- **`evaporation.extinction_depth` that does nothing is said on a line of its own.** With the
  FillSpillMerge routings (or none) and neither `et_iterated` nor the `surface_transition` taper, no
  evaporation is taken from the water table below ground, and `extinction_depth` is inert: under
  `routing: continuous`, 8 m and 1000 m give the same water table to the last bit
  (`benchmark/minneopa/results.txt`, 48). That was a clause inside the long startup warning for this
  configuration. It is now its own line, `WARNING [evaporation.extinction_depth]`, which names what to
  state to get the ramp. No physics changes.

- **`output.trace.budget`: the BUDGETTRACE lines describe the whole grid on more than one rank.** They
  printed rank 0's share of every term: on `tests/serial_recharge`, step 1, `d_rech` was 1.216124808e+09
  on 1 rank and 3.058372930e+08 on 4. The terms are now summed over the ranks, and 1 rank against 2, 4
  and 8 agrees in every printed figure. Trace only: with it off the run log and the rasters are
  byte-identical to before.

- **A merged lake that cannot hold its saddle is two lakes (`routing: in_solve`).** A lake made of two
  depressions comes down as one lake to the saddle between them and may rest on the saddle ground. When
  it could not hold that ground, the walk went on treating it as one lake that pooled the two sides'
  balances and gave the saddle what was left, as long as anything was left, and split it only when
  nothing was: the saddle cell got a trickle when the pooled rate was a hair above zero and all it
  needed when it was a hair below. On the Minneopa Creek watershed at 30 m, from a saturated start, one
  such cell ended a stage at its surface or 3.4 cm of stored water below it on alternate solver
  iterations, and the solve never converged. Now the saddle ground is let go and the lake becomes its
  two parts at that moment; the gaining part holds its own sill ground first and sends on what is left.
  `benchmark/red_lakes` and Corsica are unchanged to the last bit. **With it, the Minneopa watershed
  reaches the same equilibrium from a saturated start and from a water table 2 m below ground, to
  1.2e-09 m at every one of 321,763 cells** (`benchmark/minneopa/results.txt`).

- **Under `routing: in_solve` with adaptive steps, the runoff split fed the lakes at the wrong
  rate.** The runoff reaches each cell's lake as a rate, the step's runoff depth over a step
  length. The depth is built for the step actually taken, and the rate divided it by the
  configured length: at fixed steps the same number, under adaptive steps not. With a runoff ratio
  of 0.3 the budget was out by 34 % of the recharge from a saturated start and 8 % from a dry one
  (`tests/lake_in_solve`, ADAPTIVE; 1.8e-14 and 1.4e-11 now). Found by trying adaptive steps under
  this routing before making it the default: no test had run the two together.

- **The one-stage step-error estimate chose its cells by a test that depended on the rank count.**
  Both estimates set aside the cells where the routing moved water. The TR-BDF2 one had been
  changed from an exact `!= 0.0` to a 1e-9 m bar after the exact test made the set of cells, and
  with it the step sizes, differ between rank counts; the backward-Euler and BDF2 one still had
  the exact test, under a comment saying it was the same. Both now call one function. Measured on
  `tests/xrank_adaptive`'s fixture under backward Euler: the step trace differed between 1 rank
  and 2 on 15 of 32 lines and between 1 and 4 on 13; now on none. (That run still stops at
  "step failed after max retries" on this fixture, before and after; that is a separate matter.)

- **A step accepted at the coupling pass cap was accepted in silence.** When the passes of a step
  reach `surface_water.coupling.iterations` with the exchange still changing by more than
  `surface_water.coupling.tolerance`, the step is accepted as it stands, and nothing said so: the
  run log's pass total cannot tell "settled on the last pass" from "stopped by the cap". The run
  now counts those steps and says at its end how many there were, out of how many, and the
  largest last change at one cell; `output.trace: [budget]` prints a `COUPLINGCAP` line for each.
  Measured: none on transient Corsica's drying leg at 1-yr and 5-yr steps, 1 of 60 under adaptive
  stepping (1.198e-02 m); 4 of 4 on `tests/skim_return`'s 4-yr arm (1.483 m), which that suite now
  asserts is reported instead of asserting a shortfall that depended on the cap being even.

- **The skim was debited at an even rate over the step, whatever rate the solve had shed it at.**
  A step is solved in two stages (TR-BDF2) and a cell held at its ceiling sheds water in each.
  The next coupling pass took the step's one total off the recharge, which the stages then took
  in recharge's own shares. That is what the solve shed only where the seep was steady (there the
  two stage rates agree to 10 digits and the next pass left the cell at the surface to 1e-13 m).
  Where it changed within the step it was not: on transient Corsica at 5-yr steps a cell that
  shed at 4.690 and then 4.575 m per step was debited too little in stage 1 and too much in
  stage 2, ended the next pass 0.038 m below the surface, and its downhill neighbor followed
  (`benchmark/first_steps/results_skim_cause_stages.txt`). This, and not the loose solves, is how
  a seepage cell came to be "skimmed too much". The debit is now kept as each stage shed it
  (`trbdf2::SkimDebit`, beside the stage weights in `src/tr_bdf2_coefficients.hpp`), the residual
  gets each stage's source from two functions there and nowhere else, and the shift between the
  stages cannot change the step's recharge. The give-back below follows: stage 2's debit answers
  to the end of the step, and stage 1's comes back only to a cell short at both times. A cell
  that sheds early and dries up within the step is owed nothing; a lake cell below a ceiling that
  the lake reaches by the end of the step is owed nothing either.
  Checked by `tests/skim_stage`, an identity: with nothing placed by the routing and no
  evaporation, the second pass of a step sheds 5.1e-11 to 3.3e-10 m more than the first; with the
  shift switched off, 4.0e-02 to 2.1e-01 m. Transient Corsica against 1-yr steps, drying leg at
  300 yr: 5-yr steps 3.137e-02 -> 1.734e-02 m (22 -> 5 cells over 1 cm), adaptive 3.150e-02 ->
  1.827e-02 m (60 -> 4 cells), passes 335 -> 320 and 370 -> 302. The wetting leg did not improve:
  worst over all saves 4.373e-02 -> 4.828e-02 m at 5-yr steps and 5.279e-02 -> 6.231e-02 m
  adaptive. Golden: default_lakes 7.3e-04 m, default_transient 1.1e-03 m, default_arid 1.1e-02 m;
  default_runoff 0.80 m at one cell, where a step the controller used to reject is now accepted
  and the run lands where fixed 1-yr steps land (that cell is 1.44 m from the 0.05-yr answer at
  1-yr steps, before and after).

- **Skim taken in an early coupling pass could not be given back.** Each pass debits the recharge
  grid by what its solve skimmed at the surface, and that only ever went one way. A cell skimmed
  too much in an early pass (how that happens: the next entry) ended the next pass
  below its ceiling with the debit still on it, and the routing had carried the water away
  downhill. On Corsica at 8 to 9.5-yr steps two seepage cells side by side fed on each other: the
  lower one fell 0.057, 0.116, 0.202 ... 6.0 m below the surface over seven passes, conducting
  less as it fell, while the upper one's skim grew from 0.025 to 2.2 m; a cell beside them stood
  0.58 m from the 1-yr answer for forty years. A cell that ends a pass more than
  `surface_water.coupling.tolerance` below its ceiling with a debit standing now gets back as
  much of the debit as fills it, and the routing is offered that much less. What the accepted
  pass gives back goes to the next step with the routing's owed water. Transient Corsica against
  1-yr steps, worst over all saves: 5-yr steps 9.293e-02 -> 4.373e-02 m; adaptive 5.279e-02 m.
  Checked by `tests/skim_return`, which fails without it (a cell 4.3e-02 m and 0.34 m short at
  2-yr and 4-yr steps on a small fixture).

- **Different rank counts could take different time steps.** A coupling pass that is not the
  accepted one is solved loosely on purpose, and its error estimate is then good to a few
  percent only. Such a pass could still reject the step, and the retry's length was taken from
  that estimate: on tests/mpi_consistency the first attempt of the first step read 0.9154 on
  1 rank and 0.8997 on 4 (0.9154152893 and 0.9154153388 when solved in full), the two runs then
  took different steps, and they ended 5e-03 m apart. A loosely solved pass no longer rejects;
  it asks for the next pass to be solved in full, and that one decides. The step trace
  (`output.trace: [dt]`) now marks such passes `loose=1`.

- **A leaky lake cell lost its supply from the next step's starting guess.** Under
  `routing: continuous` each step starts from the last step's placement of surface water. A
  rearrangement of standing water, meant to keep a one-time clean-up of the starting table from
  being repeated, was subtracted from that guess on every step; it included the refilling of the
  hole a leaky lake cell leaves, so such a cell began every step without its supply and the
  coupling passes had to find it again. The subtraction is now made on a run's first step only.
  Esquibel, settled table: the worst cell was corrected by 0.28 m of water after the second pass
  of every step, and by 2.3e-03 m after ten steps with the fix. `tests/multilake`: a single pass
  now lands 6.59e-04 m from the iterated answer (3.45e-02 m before), and its bounds were tightened
  so that it fails on the old code. Five golden references moved.

- **A lake whose size is set by evaporation now comes to rest, at the same size at every step.**
  A cell evaporates at `open_water_evaporation` while it holds standing water and at the land rate
  otherwise. That choice was made cell by cell and charged for the whole step, so the shallow edge
  of a lake was charged far more open-water evaporation than it had water: it dried within the
  step, was called land, stayed wet, and was called open water again. On GitHub issue 6's bowl
  (open-water evaporation 2.0 m/yr against a supply of 0.4) the lake level saw-toothed by 0.4 m at
  a 1-yr step and never settled, and the lake's volume depended on the step (58.8, 55.5, 54.6 at
  1, 0.25 and 5 yr). Each lake is now solved as one unknown, its level, from its own water budget
  for the step: open-water rate on the cells below the level, land rate above, and a partial rate
  on the cells the level sits on (`src/lake_evaporation.hpp`). A lake whose level falls below a
  sill inside it is solved as separate lakes. The bowl now gives 54.7 at all three steps and
  evaporates the same amount every step. Applies under `evaporation.et_iterated` with
  `routing: continuous` and more than one coupling pass. Corsica is unchanged (its lakes stand at
  their sills); one golden reference moved by 1.7e-05 m. New suite `tests/marginal_lake`.

- **The settled water table no longer depends on the time step (`routing: continuous`).**
  FillSpillMerge settled, in one instant per step, how much water each depression keeps, from the
  room it had at that instant, and sent the rest on. A lake leaks through the whole step, so a
  leaky lake could never be given more than one instant's room per step: on Corsica under the
  shipped defaults the settled table at a 1-yr step differed from the one at 0.25 yr by up to
  4.7 m (827 of 14064 land cells above 1 cm), at a 5-yr step by 17.3 m, and adaptive and fixed
  stepping ended 0.90 m apart, all with the water budget closing. Each coupling pass now asks
  FillSpillMerge for the whole step's placement: it is offered all the surface water the step has
  produced, on the table as it would stand without this step's placements, and the solve receives
  the change. The graph directs flow, not a step (`benchmark/FLOW_DIRECTED_ROUTING_DESIGN.md`).
  Corsica now: 5-yr against 1-yr step 1.3 mm; adaptive against fixed over 2000 yr 1.4 mm; the
  adaptive run takes 624 steps where it took 1863; 1 rank against 4 ranks 0.003 mm where it was
  7.3 cm; budget residual at most 8e-09 at any report. The reported table is the solve's, leveled
  by FillSpillMerge. Nine `tests/golden` references were regenerated (largest movement 0.80 m,
  medians below 0.1 mm). `routing: impulse` is unchanged. The instant fill is in v2.0.1.

- **`routing: impulse` no longer makes water.** FillSpillMerge counts stored water with a sharp
  corner at the land surface, as the whole model did in v2.0.1. Since the BDF2-on-V work the solve
  counts it with that corner rounded over `solver.smoothing.storativity_surface`, up to 3.75 mm
  more near the surface at the defaults. Under `impulse` FillSpillMerge writes the water table
  directly, so every cell it left near the surface gained that difference in the solve's eyes, every
  step: 0.8 % of recharge over 20 steps with a runoff ratio of 0.3 on `tests/dt_invariance`, and
  more with more steps. The table is now written through the solve's count and the budget closes to
  2e-09. `continuous`, the default, has not had this since the filling-lake fixes. The `fsm_impulse`
  golden reference was regenerated (5.6 cm at the worst cell). Not in v2.0.1, whose solve used the
  sharp corner.

- **Adaptive stepping keeps its step size across the end of a report.** The last step of a report
  is cut to the time remaining, and the controller proposed the next step from that short step, so
  every report restarted small and grew back. A run's cost and answer depended on how often it
  reported, and runs on different MPI rank counts drifted apart in step size at each report
  boundary. The size the controller asked for before the cut is now restored after the cut step,
  unless the controller asked to shrink after it. On `tests/xrank_adaptive` (four 8 yr reports) the
  run takes 18 steps where it took 30, and 1, 2, 4 and 6 ranks agree on the final water table to
  1.8e-08 m where they agreed to 4.4e-06 m. Every adaptive answer moves through its step pattern:
  ten `tests/golden` references were regenerated (largest movement 0.56 m on `fsm_runoff`, median
  below 1.1e-05 m in every case). New trace line `DTCARRY` under `output.trace.dt`; new suite
  `tests/report_boundary_dt`.

- **Transient runs keep their ocean cells at sea level.** Startup sets the elevation of every ocean
  cell to 0, but a transient run re-interpolated the topography from its start and end rasters on
  every report and put the ocean cells back at their raster elevation. A transient run therefore
  solved a different problem from an equilibrium run on the same inputs. On `tests/golden`'s
  transient fixture, whose ocean ring sits at 100 m in the raster, 17 % of the recharge went
  missing from the budget and the final water table differed from the equilibrium run's by up to
  20.2 m; the two now agree exactly and the budget closes to 5e-08 of recharge. The size on a real
  domain depends on what the input rasters hold in ocean cells. A cell undefined at either end time
  is now treated as undefined throughout. New suite `tests/transient_fixed_inputs`; the `transient`
  and `default_transient` golden references were regenerated (3.9 m and 19.6 m). In v2.0.1.

- **`runoff_ratio` water is routed once per step, not once per coupling pass.** With more than one
  coupling pass, the share of recharge sent straight to FillSpillMerge was handed over again on
  every pass, and each copy was placed in the lakes. Where a lake was still filling this made water:
  on `tests/lake_fill` with `runoff_ratio: 0.3`, the lake stood at 3.21 m after half a year at one
  pass and at its 4.00 m sill at two, four or eight, with 79 % of the recharge appearing from
  nowhere in the budget; it now stands at 3.21 m at every pass count and the budget closes to
  2e-10. A lake at its sill spilled the surplus to the ocean, so equilibrium water tables were
  little affected. `runoff_to_surface` now sums a step's passes. One consequence under
  `et_iterated`: within a step the routed share can rise between passes but not fall, because
  routed water cannot be recalled. This is correct and intended (decided 2026-12-18): water is
  conserved, and the held share comes out of the same cell's infiltration. The defect was a
  consequence of the 2026-10-01 change (`3374ad7`); the default
  of four passes made it live in any run with a runoff ratio. Not in v2.0.1.

- **Extra coupling passes now let a rising lake hold its water inside the solve.** The lake's
  ceiling in the solve was reset to the previous step's level before every pass, so each re-solve
  skimmed off the water the previous pass had just delivered and the one-step lag the passes exist
  to remove stayed whole on a rising lake. The ceiling written by the previous pass is now kept.
  On `tests/lake_fill` at four passes the accepted solve skimmed 76 % of the recharge before and
  12 % now. A consequence of the same 2026-10-01 change (`3374ad7`). Not in v2.0.1.

- **`total_loss_to_ocean` counts every coupling pass's spill.** With more than one coupling pass the
  column kept only the last pass's FillSpillMerge spill, which is next to nothing once the passes
  have converged, so water that left the model was missing from the run log: 14 % of the recharge
  on `tests/lake_fill` at four passes, 1e-07 now. The water table was not affected. The sum was
  rolled back with the other per-step accumulators between passes, which was right until the passes
  became incremental on 2026-10-01 (`3374ad7`). Not in v2.0.1.

- **`routing: continuous` no longer loses a filling lake's water.** While a lake was rising, 44 to
  52 % of the recharge went unaccounted and the lake rose at about half the rate it should
  (`tests/lake_fill`, one coupling pass: lake at 1.60 m after half a year, 3.21 m with the fix,
  3.19 m under `routing: impulse`). The correction handed from one step to the next was
  "FillSpillMerge's placement minus the skim". That expression is right between coupling passes
  inside a step, where the water table is rolled back; across the step boundary the table is kept
  and the solve has already removed the skimmed water, so it was removed twice. The handoff is now
  FillSpillMerge's placement alone. A lake at its sill hid the loss, because the surplus spills
  there whatever the path; every earlier check of the handoff was made at the sill. Runs with more
  than one pass still under-report ocean loss until the next entry's fix. Introduced 2026-10-02
  (`a039257`); not in v2.0.1.

- **`routing: continuous` hands the solve exactly the water FillSpillMerge placed.** The per-cell
  change FillSpillMerge makes is given to the solve as a source. It was measured with the solver's
  stored volume, which smooths the corner at the land surface and sits 3.75 mm above FillSpillMerge's
  own measure there (default smoothing width, porosity 0.25). Every cell FillSpillMerge filled from
  the surface, or emptied to it, therefore gained or lost that much water. The change is now measured
  in FillSpillMerge's own volume (standing water at slope 1, pore space at slope porosity).
  `output.trace: [fsm]` prints a new `FSMLEDGER` line per call (surface water in, ocean spill, water
  placed, and the difference), and `tests/lake_fill` asserts the difference is round-off: 4.5e-13 of
  the water handed in, against 1.5e-02 before.

- **Adaptive dt no longer aborts on runs that iterate the surface-water coupling (#139).** Three
  defects, each of which could reject a step at every dt down to the floor ("step failed after max
  retries", "step REJECTED at the floor"). (1) With no previous error to damp against, the PI
  controller fell back to the combined estimate, coupling part included, which could set the shrink
  factor to 1 on a reject, so the retry repeated the same step. (2) The per-pass coupling snapshot
  did not restore the step-size history an accepted solve overwrites (`bdf2_prev_dt`,
  `bdf2_have_history`, `dt_prev_est`), so from the second pass on BDF2-on-V used a step ratio of 1
  whatever the true ratio was. (3) The estimator read FillSpillMerge's delta after the per-pass
  rollback had restored the previous step's, so cells the coupling had just filled were held to the
  integrator's tolerance, which their error cannot meet at any dt. `tests/xrank_adaptive` and
  `tests/budget_closure` pass again. The `default_runoff` golden reference moved (up to 19.6 m at
  6 yr: a step that was wrongly rejected is now accepted, and that spin-up's answer follows the step
  pattern). Still open: `coupling.iterations: 1` with adaptive dt, where the lagged correction is
  sized for the previous step (`HANDOFF_FRAME.md`).

- **Every raster row was given its mirror row's latitude geometry. Answers change everywhere off the
  equator.** Input rasters are north-up and GDAL reads them top down, so array row 0 is the raster's
  NORTH row, but `cell_size_area` gave row `j` the latitude band `j` cells up from the SOUTHERN edge.
  Every row therefore carried the cell area, E-W width and N-S face lengths of row `ny-1-j`: the model
  was the exact, conservative discretization of the domain reflected about its middle latitude, so
  every budget and identity test still closed. Present since `2af9ecc` (2021-02-19, GeoTIFF input
  through GDAL); v2.0.1 carries it for north-up rasters. Row `j` now gets its own band, counted down
  from the north edge, and the N-S face factors are defined and named by index direction
  (`geom_jp1` / `geom_jm1`, were `geom_n` / `geom_s`); no stencil changed. Size, |d wtd| over land
  between the old and the fixed model: Corsica (41.2-43.2 N) max 1.18 m, median 0.043 m; a synthetic
  25-50 N domain max 82.7 m, median 2.06 m; lakes at their spill levels do not move. Proven against
  the old binary given the same arrays georeferenced in the opposite hemisphere, where it computes the
  true geometry: identical at every snapshot on both domains. New `tests/row_geometry` (in the required
  set) and unit tests through a real north-up geotransform; every `tests/golden` reference regolded.
  `benchmark/GRID_ROW_ORIENTATION.md`.
- **A rejected step no longer leaves bookings behind.** Under adaptive dt (and dt-continuation) a
  rejected step is retried, and the retry rebuilds the recharge grid, which books the infiltration-excess
  debit (column 27) and, under `evaporation.et_iterated`, ET_eff (column 18) before the solve can reject.
  Only two of the eleven budget accumulators were rolled back on a reject, so both were booked twice.
  All eleven now are, through the same enumeration the coupling rollback uses. Rasters are unchanged;
  on the required set, column 27 moved on the 10 run logs that reject, in each case to equal column 20.
  On the `tests/et_eff` fixture under adaptive dt with 8 rejects, the exact budget residual fell from
  `2.9261e-02` to `2.3330e-09` of the input.
- **The serial recharge path booked no infiltration-excess debit, and could deposit a share twice.**
  On the serial rank-0 path (routing on with `infiltration_during_flow: true`) column 27 read 0 while
  column 20 booked the deposit (`tests/serial_recharge`: 0 against `6.807411027550e+09`); it now books the
  debit. The held share was also written only where the cell's recharge was positive, so a cell whose
  recharge went non-positive kept an earlier step's share and deposited it again; it is now assigned on
  every cell. Both recharge paths now build each cell with one shared function.
- **The default land boundary leaked mass: its off-map flux was never booked.** Under
  `boundaries.land: neumann_toposlope` the ghost head is set to `h_ghost = h_edge + (topo_edge −
  topo_inland)`, which is zero flux relative to the *land surface*, not zero Darcy flux. Wherever the
  terrain rises away from the domain edge, that ghost sits above the edge head and drives water **in**.
  The solve used this flux, correctly, and the water budget then ignored it, so the arriving water
  appeared from nowhere. On `tests/ghost_boundary`'s coastal fixture the unaccounted inflow ran to
  **44.5 times the recharge**, and the exact budget residual fell from `4.4521e+01` to `8.3964e-10`
  once the term was accounted.

  The flux is now accumulated per step, with the TR-BDF2 stage weights, and enters the exact budget as
  a **source** rather than as part of the ocean outflow: water arriving from off-map upslope is not
  ocean outflow, and folding the two together would close the ledger while describing the wrong
  physics. Both controls are bit-unchanged - `dirichlet_sea_level` and flat terrain each book exactly
  zero - so no existing answer moves.

  This hid for the whole life of the test suite for one reason: **every other fixture is
  ocean-ringed**. With no land edge there is no off-map flux, the term is a structural zero, and every
  budget check was true and empty. `tests/edge_composition.py` now reports, for each fixture, which
  boundary condition its mask actually exercises, so a blind spot of this shape is visible rather than
  inferred.

- **New run-log column, `boundary_inflow_gw`** (column 26, appended), reporting that off-map ghost
  flux, signed `+` for inflow. It had existed only inside `exact_budget_residual`, a sum it shares
  with five other terms, where two errors can cancel and read as a closed budget - and where the
  term's null cases cannot be asserted at all, since a test cannot say "this must be exactly zero on
  flat ground" about a quantity the model never prints. Reporting it also recomputes the fix by a
  second, independent route: the budget *gap* before the fix and the term the model now *books* agree
  to five significant figures (`4.4521e+01` both ways).

- **The adaptive step controller could shrink `dt` without bound, and abort, chasing an error that
  `dt` cannot reduce.** The embedded estimate is split into an integrator part and an FSM-coupling
  part, and these were combined by taking the larger. Only one of them answers to `dt`: the
  integrator error is O(dt²), while the coupling deviation comes from FillSpillMerge's delta, which
  is delivered whole regardless of step size and is therefore O(1) in `dt`. Measured on
  `tests/golden` `fsm_runoff_hi`, the estimate sat at 0.6043593790 while `dt` was driven from
  4.4e+07 s down to 4.1e-02 s - **nine orders of magnitude** - moving only in the ninth significant
  figure. Handing that to the reject test asks the controller to fix by shrinking something shrinking
  cannot fix, so `dt` collapses to `max_retries` and the run aborts. Not a conservative choice, an
  unsatisfiable one.

  A controller may only steer on error it can control, so the accept/reject decision and the PI
  shrink now read the integrator part alone. The coupling part may **withhold growth** - all it can
  honestly say is "FillSpillMerge is moving a lot of water here, do not get greedy" - but it can no
  longer force a shrink. `output.trace: [dt]` now reports both parts (`eint=`, `ecpl=`) so the split
  is visible rather than inferred. This was aborting three suites outright, all now passing: the
  `fsm_runoff_hi` golden at every rank count, `budget_closure`'s TR-BDF2 adaptive arm, and
  `xrank_growth`'s continuous arm.

- **The adaptive-restart phase declared convergence on a head step.** `AdaptiveRestartTest` compared
  PETSc's head `snorm` against `ar_stol`, and that path was also the one place the volume-weighted
  test was deliberately not registered, so nothing about `-wtm_adaptive_restart` was judged in water.
  It could call a phase converged once the iterate stopped moving in head, which on a warm start
  happens well before the water it still owes has been driven out. The water-step computation is now
  shared between the two convergence tests. The tolerance is unchanged; only the metric moved.

- **The water budget's baseline was one cycle late, which on a cold start was most of the reported
  residual.** `stored_volume_initial` was captured on the first `PrintValues` call, and `PrintValues`
  runs at the *end* of a cycle, so the baseline was the state after cycle 0 had already stepped. Every
  flux accumulator - recharge, evaporation, Darcy ocean outflow, FSM spill - starts *at* cycle 0. The
  closure therefore differenced a storage change over cycles 1..N against fluxes over cycles 0..N, and
  the first cycle's storage change was absent from the books. Measured on `tests/fsm_consistency`,
  120 yr, `active_set` with FillSpillMerge: the whole-run gap was 34.84 % of recharge, and the same run
  stopped after one cycle - where `d_stored` is zero by construction - reproduced it almost exactly
  (−7.261e10 against −7.264e10). The supplied initial table drains and FSM spills 6.69e10 m³ to the
  ocean in year one; none of the storage drop feeding it was counted. The baseline is now taken at the
  end of `initialise()`, before any stepping, and both it and every later report call one
  `ComputeStoredVolume`, so the two cannot drift apart. `PrintValues` aborts if the baseline was never
  captured rather than falling back to zero, which would silently turn `d_stored` into the absolute
  volume. Result: **34.841 % → 0.040 %** for the overwrite coupling and **2.739 % → 0.014 %** for
  `fsm_delta_source`, the former being precisely the "≈0.04 % once spun up" `WATER_BUDGET.md` had
  always predicted. Water tables are untouched: `stored_volume` and the exact residual (column 17) are
  identical to every printed digit, so this moves the diagnostic and not the physics.

- **Columns 9 and 19 counted internal water as external input under `fsm_delta_source`.** `rech_dist`
  served two roles at once: the solve's source term, and the quantity booked as
  `total_recharge_direct`, which `WATER_BUDGET.md` defines as the water entering the domain. Folding
  FillSpillMerge's per-cell delta into it therefore booked redistribution as input. Cumulative column 9
  ran to −6.34e10 by cycle 1 - a negative cumulative external input - and `ocean_loss_closing` and
  column 16 are built on top of it. The delta now has its own carrier, so the solve reads
  `rech_dist + fsm_delta_dist` while the booking reads `rech_dist` alone. Conservation is untouched by
  construction: the exact budget reads `rech_vec`, the full source term, which is the definition the
  scheme's own conservation law requires once FillSpillMerge's water arrives *during* a step. Column 19
  now agrees between the two couplings to all twelve printed digits. This also supersedes the
  "≈18 % is a definitional mismatch" note in `WATER_BUDGET.md`: most of that was this defect, and what
  remains on a fixture that ships is 2.7e-02.

- **BREAKING – an invalid config ENUM VALUE now aborts.** The schema check validated config KEYS; it did
  not validate their VALUES, which left the same defect one level down. `solver.method: pickard` fell
  through the bridge's `if/else` chain to the DEFAULT and the run reported success – so a sweep over a
  misspelled solver silently compared Anderson with Anderson, and `solver.method: newtno` silently lost
  the dt-continuation the correct spelling now implies. Five keys behaved this way: `solver.method`,
  `solver.time_integration`, `solver.storage`, `boundaries.land` and `run.equilibrium_stop.metric`. Five
  others (`run.type`, `surface_water.mode`, `collection.method`, `output.verbosity`, `output.if_exists`)
  already validated, so the message form follows theirs:

      config: solver.method must be anderson | picard | newton, got 'pickard'

  `solver.storage` gains an explicit name for its second value, `secant` – the codebase's own term for
  the S·Δh form – which was previously reachable only by writing something the model did not recognize.
  The three retired `eq_metric` spellings (`water`, `water-max`, `water-rms`) remain accepted and keep
  self-announcing. Covered by ENUM-BAD and ENUM-OK arms in `tests/config_schema`; both were shown to
  fail, ENUM-BAD by removing a validator and ENUM-OK by dropping a legal value from one.

- **`solver.method: newton` was a documented config value that crashed.** Newton does not converge from
  a cold start without dt-continuation, and at the time `-wtm_dt_continuation` had no config expression – so
  selecting Newton from YAML alone aborted with `DIVERGED_LINE_SEARCH` after 4 iterations. The config
  value now means the *working recipe*: `solver.method: newton` implies
  `solver.dt_continuation: true` and is byte-identical to it (the flag has since been retired too).
  `solver.dt_continuation: false` opts
  out – legitimate for a warm finish, where continuation is wasted – and warns that a cold start will
  diverge. The bare `-wtm_newton` flag is **unchanged** and still means plain Newton: `tests/newton_solver`
  pins a contract that it does not converge, `benchmark/scheme_bench` measures it, and
  `EQUILIBRIUM_ROBUSTNESS.md` documents it as the thing that needs the recipe. The flags remain the
  primitive layer and the config key is the abstraction over them, as `collection.method: legacy`
  already is for the `-wtm_` surface flags.

- **A stray NUL byte made `src/CreateSNES.cpp` invisible to every text search.** A scripted edit had
  written a raw NUL where the source should read `'\0'`, so the file was `data` rather than text: `grep`,
  `file` and every code-search tool skipped it silently. It compiled and ran correctly, which is why it
  survived – but the file holds **16 of the model's 32 option-parse sites** (exactly half), including the whole adaptive
  step-size controller (`dtc_*`, `dt_norm_*`) and the Anderson restart/handoff machinery, so an audit of
  "which flags does the model read?" came back missing 26 of 48 flags with no indication anything had been
  skipped. One byte; the fix is `'\0'`.

- **BREAKING – `dev.active_set` is removed; it silently overrode an explicit
  `surface_water.collection.method`.** The active-set exfiltration enforcement was reachable from two
  YAML keys at once, and the developer key won without saying so: a config asking for
  `collection.method: explicit` while also setting `dev: {active_set: true}` ran **active_set**. Measured
  on `tests/fsm_consistency` (256 cells, 5 yr, Anderson + TR-BDF2), the two configs differ on **54 of 256
  cells, max 0.127 m, rms 0.0106 m** – with no NOTE, no WARNING, and nothing in the log to distinguish
  them. This is the same dual-channel hazard as the flag-versus-config ambiguity the nested-YAML
  migration set out to remove, but living entirely inside the config. One setting, one key: select the
  enforcement with `surface_water.collection.method: active_set`, which is the documented route and
  already the default. An existing config carrying the old key now aborts and names it, rather than
  drifting. Pinned by the `RETIRED` arm of `tests/config_schema`.

- **Every run now states which surface-water enforcement it used.** The resolved
  `collection.method` – the single most consequential surface-water choice, since it moves the
  equilibrium head and through FSM the lake count – was written only to the coverage file, so an
  ordinary run's output could not say which boundary condition produced it. It is now announced once per
  run, with its source named, because `active_set [default]` and `active_set [config]` are different runs
  to anyone auditing a result later:

      surface-water exfiltration enforcement: explicit  [surface_water.collection.method]

- **`config.yaml` shipped the wrong collector and an incomplete list.** The reference config a new user
  copies carried `method: implicit` – the *former* default, and the one enforcement measured to leave a
  spurious dt-dependence – while the actual default, `active_set`, appeared neither as the value nor in
  the commented enumeration (nor did `extended_soil`). Distinct from a merely undocumented key: the
  reference was present and steering users to the wrong value. Now ships `active_set` with all six modes
  described.

- **`-wtm_extended_soil` was defeated by a second mechanism wired to the same flag.** A post-solve
  surface-truncation experiment added later keyed off `g_extended_soil` and clamped the above-surface
  mound back to the surface every GW step – reinstating exactly the `wtd = 0` free boundary that
  extended soil exists to remove. The flag therefore printed its mode banner while doing the opposite of
  what it claimed. Measured on the design note's own harness (`benchmark/picard/recharge_free_boundary.py`,
  arm E), order in dt: **1.22 / 1.08 / 1.02** with the collision, **2.07 / 2.01 / 2.00** without, against
  the recorded 2.07/2.07/2.00. Extended soil is now a member of `surface_water.collection.method`, so
  "extended soil AND a collector" – the contradictory request underneath this – is unrepresentable
  rather than merely detected. It remains `[WIP]` and nonphysical: its production half (truncating the
  mound at the FSM handoff rather than per step) is still unimplemented.

- **The step-size controller's own knobs were unreachable on the adaptive path.** `-wtm_dtc_grow`,
  `-wtm_dtc_shrink`, `-wtm_dtc_dt_max` and `-wtm_dtc_easy_iters` were parsed only inside
  `if (use_newton_continuation)`, yet the adaptive controller reads all four on every step. On a plain
  `-wtm_dt_adaptive` run PETSc accepted them and nothing consumed them, so the controller silently ran
  on compiled-in defaults. Effect once live, same fixture: `-wtm_dtc_easy_iters` 0 / 4 / 8 / 100000
  gives 229506 (still running) / 2464 / 57 / 57 steps, where all four previously gave 57.

- **`benchmark/picard/recharge_free_boundary.py` had not run since two migrations.**
  `BDF2_RECHARGE_ORDER.md` §15 tells the reader to reproduce its result with that script; the script had
  been broken for weeks by the nested-YAML config change and by #124 making the GDAL geotransform
  authoritative (its fixture wrote a pixel-space transform, giving latitudes past 90° and negative cell
  areas). Neither failed loudly, because the harness swallowed the model's exit status. Repaired, and it
  now reproduces §15 to within **0.002031 mm** against the recorded **0.0019 mm**. Roughly 25 other
  scripts under `benchmark/` share this breakage and are **not** yet repaired.


- **The runoff-ratio share was routed by solve count, not by elapsed time.** It was handed to
  FillSpillMerge at full *nominal* step size on every accepted sub-step and never scaled, so under
  adaptive `dt` or Newton continuation the model routed the wrong amount of water – a **mass** error,
  not a reporting one. Measured at `runoff_ratio 0.3`: 1.36148e10 over 20 solves (fixed `dt`) against
  9.53038e09 over 14 (adaptive), a ratio of 0.700 against a solve-count ratio of 0.700, producing a
  **6.6 % divergence in stored volume** against 0.16 % with the channel off. Fixed by making the routed
  channel *lazy* like the direct one: the nominal depth is held, and both delivery and booking happen
  at the handoff scaled by the accepted step's `dt`. Column 20 is now exactly invariant to solve count
  (0.000e+00) and the stored-volume spread falls to 7.293e-04. Fixed-`dt` runs are unaffected (the
  scale is exactly 1; goldens unchanged).
- **Neither post-solve collector closed the exact budget.** `explicit` and `legacy` reported residuals
  of 8 to 9.3 *times* recharge, on every solver, because `accumulate_budget_terms` read the storage
  from the **pre-clamp** `w^{n+1}` while the commit loop stored the post-clamp value – so the budget
  described a state the model does not carry forward, and the residual came out at exactly
  `−total_surface_removed`. No water was ever lost; this was a defect in the conservation *check*. It
  mattered because `explicit` is what **Picard** resolves to when the collection method is unset.
  Correcting the storage term to the committed state closes all four:
  explicit −9.165e+00 → −1.670e-07 (Anderson), −9.331e+00 → −3.328e-10 (Picard); legacy −7.998e+00 →
  −8.461e-08 and −8.865e+00 → −3.289e-10. Every collector that already closed is unchanged.
- **The water budget's "water in" term counted only one of the two input channels.**
  Precipitation-less-evaporation is split by the runoff ratio the moment it is computed
  (`runoff = rratio*rech_dist; rech_dist -= runoff`), and `total_recharge_added` summed only what was
  left. The routed share was therefore never counted as an input, while the lakes FillSpillMerge
  builds from it *did* appear in `stored_volume`, so `ocean_loss_closing` and `budget_residual` could
  not close whenever `runoff_ratio > 0`. Measured: column 9 scaled as exactly `(1 − runoff_ratio)`.
  The same accumulator also booked the **unscaled** `rech_dist` while the solver integrates
  `rech_dist * rech_dt_scale`, so under sub-stepping it tracked the *solve count* rather than elapsed
  time (2.55× inflation under adaptive `dt`). Both are fixed by reporting the channels for what they
  are: new **column 19 `recharge_direct`** and **column 20 `runoff_to_surface`**, with column 9 now
  their sum – which is what its name always promised. Columns are **appended**, so every existing
  index is unchanged. Verified: column 9 is now identical at 20 solves (fixed `dt`) and 15 (adaptive),
  and at `runoff_ratio = 1.0` the direct channel is exactly zero.
- **Adaptive `dt` sized the next step before the current one had been accounted.** The controller
  wrote its newly-sized `dt` straight into `user_context.deltat`, but five consumers downstream are
  still accounting the step just *taken* and read it as that step's: the BDF2 history ratio
  `ω = Δt/Δt_{n-1}`, the taper-1 sink and taper-2/3 evaporation removal depths, the land→ocean flux
  accumulation, and TR-BDF2's step-flux quadrature. Exact residual as a fraction of recharge:
  **−1.603 → −2.100e-07** for TR-BDF2 + adaptive and **−0.417 → −8.139e-08** for BDF2-on-V +
  adaptive, the former now identical to its fixed-`dt` value to the last digit. Sizing is now the
  last thing `update()` does; the reject path is unchanged, since it returns before any accounting
  runs. This is not only a diagnostic fix – `bdf2_prev_dt` feeds the BDF2 time ratio, so
  adaptive + BDF2 *results* move. Nothing had ever checked the water budget under adaptive `dt`,
  which is how it survived; `tests/budget_closure` now carries an adaptive arm per integrator.
- **TR-BDF2 was losing water through the active-set exfiltration transfer.** The multiplier the
  constraint hands to FillSpillMerge was read off whichever residual evaluation ran last, which under
  a two-stage scheme is stage 2. Stage 2 carries only `C3 = 29.29%` of the step and knows nothing of
  what stage 1 shed, so the step's exfiltration was understated by `1/C3 = 3.4142` and that water was
  neither delivered nor accounted. Measured on `tests/multilake` (`active_set`, `dt = 0.25 yr`):
  **5.97e11 m³ delivered against backward Euler's 2.00e12 m³**, and a physical budget residual of
  **9.5% of recharge** where BDF2-on-V – also multi-level, also second order – closes at 0.2%. The
  step multiplier is `E = C1·E1 + E2`; both stage multipliers are now captured by an explicit
  post-solve residual evaluation at the *accepted* state, which for stage 1 is required rather than
  merely tidy.
- **TR-BDF2's flux and removal budget terms were accumulated with backward-Euler weighting.** The
  land→ocean Darcy flux, the taper-2/3 evaporation, and the taper-1 sink were each evaluated once at
  `w^{n+1}` over the full step. Under TR-BDF2 every such term is a three-point quadrature over
  `(w^n, Y_γ, w^{n+1})` with weights `(C1γ/2, C1γ/2, C3)`. Evaporation dominated in practice – it
  carries 91% of the water leaving the domain on `tests/multilake` – and the taper-1 sink drove the
  exact residual to **191% of recharge** under the `implicit` collector, against backward Euler's
  6.5e-09 on the same arm. The sink's quadrature depth is also what is now handed to FSM, so the
  aquifer and the surface agree on the amount transferred.

### Added

- **`model: sequentially_coupled` takes an outlet in the mask** (2026-12-27, branch separate-outlet; Andy: "If it keeps the old
  functionality and adds new comparison capacity, it grows in its usefulness"). The groundwater meets an outlet as in
  the fully coupled model already: the face table reads no model. The surface water now does too: where the mask has an
  outlet, the sequentially coupled model's depression hierarchy is the fully coupled model's network of the study area (an exit at
  each outlet at the outlet's own ground, the rest of the outline closed, water standing against it until it spills
  towards an outlet), written into the raster's arrays FillSpillMerge reads (`write_hierarchy_to_raster`). The run
  prints at startup, as the fully coupled model does, how each land cell's water leaves and the depressions that hold
  water against the closed outline. Surface water that leaves through an outlet is booked with the loss to the ocean
  (run log column 10), where this model books all surface water that leaves; column 31 stays 0 under it, and the two
  models' surface losses compare as columns 10 + 31. `surface_water.routing: off` still refuses a mask with an outlet,
  in either model, by name. A mask without an outlet runs as before: its hierarchy is the raster's, as it was
  (`hierarchy_of_raster`, the cells outside the study area with the sea).
  FillSpillMerge needed one change for it, in `FillDepressions`. Where an outlet stands above the land beside it,
  that land cell is the sill of its depression and lies below the sill. The flood skipped it as a rim cell, and when
  the depression's cells were used up it fell back to it at its own ground, not at the sill: on a nearly full pond the
  volume fell back (seen on `tests/sequential_outlet`'s outlet pond: 52565.6 m3 counted to 10.591 m against 55229.9 m3
  of water, then -50030.7 m3 at the sill cell's 10.102 m) and the loop went on until the memory ran out (Agate jobs
  11425341, 11426249, 11427059). Now each entry of the flood is visited at the level it was queued at, the sill at
  max(its ground, the sill's level), the sill cell is counted as a cell of the depression when visited below the
  sill, and the sill is queued again only after a cell has been counted, so the flood ends, or stops with an error
  that says what it could not place. At every sill of the raster's own hierarchy the two levels are one, and every
  run without an outlet is unchanged: budget_closure, golden (1 and 4 ranks), fsm_cascade, fsm_fullness,
  fsm_conservation, fsm_exit_path, multilake and lake_fill against fork-master cbfd6b49, every raster value and every
  run-log number identical (Agate jobs 11427281, 11427282). A unit case (`src/test_fsm_water_ledger.cpp`) fills such
  a pond nearly full and over its sill; with the change reverted it ran out of 4 GB in 46 s (job 11427283), and
  `tests/run_unit_tests.sh` now fails a rank count that does not return in `UNIT_TIMEOUT` (300 s).
  New suite `tests/sequential_outlet` (named `separate_outlet` until 2026-12-28; 19 s, job 11427879): the ways out, water standing against the closed outline, a
  pond at an outlet above its land filling level, the outlet holding its starting level in a transient run, the
  books, where each model books outlet water, and the two models held to each other: on a valley with no closed
  depression they agree to 8.74e-11 m of stored water. On the valley with three depressions they do NOT agree, and the
  suite carries it as a measured expected failure: 5.371e-03 m at a bowl's sill cell, which the fully coupled model holds
  at its ground and the sequentially coupled one 7.46e-03 m below it, and the full outlet pond 7.7e-06 m below the outlet's level
  in the sequentially coupled model, with 1.19 m3/yr of groundwater coming in through the outlet. Whether the sill difference
  appears without an outlet is not measured.

- **Unmet ET, reported beside the evaporation: run log column 32, `total_et_not_applied_in_local_water_deficit`** (2026-12-26, branch unmet-et;
  Andy: "yes record it"; the column named by Andy on 2026-12-27). Below ground a land cell evaporates `min(L, P_met) + (L - P_met)_+ A`;
  the unmet ET is the rest of its land rate, `(L - P_met)_+ (1 - A)`, the potential evaporation the extinction depth
  turned off. **It is not water and is in no balance**: no residual reads it. It is made where the evaporation is
  made, from the same pieces (`wtm::EvapPath::unmet` along each cell's path; each lake cell's `U` beside its `E` in the
  extended FSM), and booked in the same line as `total_evap_removed`, the two TR-BDF2 stages summed the same way, so
  that the two cannot disagree: below ground, cell by cell, met + unmet = L. `run.type: bvp` prints it on its budget
  line beside the evaporation. The sequentially coupled model books its evaporation another way, and the column reads 0 there.
  `benchmark/WATER_BUDGET.md`, section 2a.

- **The groundwater between known lakes, as one boundary-value problem: `run.type: bvp`** (2026-12-26;
  `config_bvp.yaml`, `benchmark/BVP_DESIGN.md`). Andy: "if I know where all the lakes are, infer what [the]
  groundwater table is doing between them." Named BVP, not "steady", because "'Steady' could also be the equilibrium
  solution, and in fact, more likely could be this" (Andy, 2026-12-26). The lake levels are given (`bvp.lakes: raster:<path>`, a raster of
  mapped or lidar water surfaces; or `ground`, `spill`, `full` from the depression hierarchy), and the water table is
  solved once with no storage and no step: precipitation less the runoff ratio's share in, evaporation by the depth
  ramp out (the fully coupled model's own rate where the stored water stands still, `wtm::steady_evaporation`, held to
  the evaporation path by an identity test), the table capped at the ground with what it sheds seeping out, each lake
  cell held at its level, and the faces, transmissivity and boundaries of every other run. One residual for three
  solvers (`bvp.solver`: newton, the default since Andy chose it on 2026-12-26 after it solved Minneopa in 10 to 12 iterations against Anderson's 282 to 474 and Picard's divergence; anderson; picard). It writes the water table as the ordinary output raster (any
  run starts from it with `run.initial_water_table: <path>`), the seepage (`bvp_seepage.tif`, m/yr), each lake
  cell's net exchange with the groundwater (`bvp_lake_exchange.tif`, m3/yr) and a table of the lakes
  (`bvp_lakes.csv`), and prints its budget. tests/bvp_analytic holds it to closed forms (a parabola, a seepage
  face, a held lake and that lake's exchange) by all three solvers; with the cap at the ground taken out the seepage
  arm fails by 1.372 m. On Minneopa (the DEM watershed, 8 ranks): Newton converged in 10 to 12 iterations (1.3 to 3.5
  s), Anderson in 282 to 474 (1.2 to 58.5 s, a shared node), and Picard with a full step failed its linear solve in
  every case. Given a settled run's own lakes, the BVP answer matches that run's table within 1 mm at 94 % of the
  cells that are not lakes; 16,608 cells near lakes stand lower, by up to 0.34 m, a source the time-stepping model
  has there that the BVP equations do not (traced on a small fixture by tests/bvp_equals_equilibrium, below; measured on
  Minneopa itself on 2026-12-29: the first entry of "Known limitations"). As a START for an equilibrium run, `lakes: full` cut Minneopa's
  evaluations from 3144 to 2031 (Anderson's answer) and 2059 (Newton's), 35 %, the settled tables within 0.27 mm of the
  saturated start's; `spill` and `ground` cut 12 to 18 % (every start still settles at the third 50-yr report); on
  tests/bvp_start's 110-m fixture, 43 % (spill) and 87 % (ground). `tolerance_share: 1e-3` and `max_iterations: 10000` are proposals.

- **tests/bvp_equals_equilibrium: the time-stepping model at equilibrium against the BVP** (2026-12-26). Andy: "special
  cases in which our time variable solution should go to equilibrium and therefore equal our boundary value problem
  solution." With the same physics and the same lakes the two are one mathematical object, so the suite stores no
  reference: 22 small landscapes, each run both ways, the tables held to each other in water volume (GAP_TOL 1e-7 m,
  a proposal) and, with no lake, the books (BOOK_TOL 1e-6 of the recharge). 19 agree, to between 2.9e-14 and 8.1e-09 m
  of water at the tight tolerances (Agate job 11269139): planes to a coast with a seepage face, evaporation and a
  runoff ratio, a step in ksat and fdepth, cells of unequal area at 60 N, an outlet, 4 ranks and `layout: regions`;
  lakes below their sills, two lakes, a lake on unequal cells, a lake on a shelf at its own level, and a spilling
  lake with one sill cell at its level. Every agreeing gap falls as the tolerances tighten (`--ladder`). Four one-line
  breaks of the BVP path (no evaporation, no runoff share, an arithmetic face mean, one cell's area) each fail it.
  Carried as expected failures, the gap the same at every tolerance: a spilling lake whose spill side is a row of
  cells at the lake's own level, which the time model feeds while their table stands below the ground (0.23 to 0.33
  m of water, 0.91 to 1.30 m of head). (Retired 2026-12-29: see "Changed".)

- **An outlet in the mask: a fixed water level at a nonzero elevation** (2026-12-25). A mask cell of 2 is an outlet:
  outside the study area, just beyond the watershed, its own ground a fixed water level for the groundwater and the
  surface water of the land beside it, as the sea is at 0. A mask may hold several, at different elevations. Where it
  holds one, the rest of the outline (cells without data, and the raster's own border under
  `boundaries.land: catchment_boundary`) is closed to surface water as it is to groundwater: water stands against it
  until it spills towards an outlet or the coast, and the run prints at startup how many depressions hold a cell beside
  the closed outline, their volume, and how deep the water stands at the outline when they are full. Groundwater that
  leaves through an outlet is booked with the groundwater that leaves to the ocean (`total_ocean_outflow_gw`); surface
  water with the loss over a catchment boundary. In a transient run the outlets keep the levels of the starting
  topography. `model: fully_coupled` takes outlets on a rectangle and on a list of cells (`parallel.layout: regions`);
  `model: sequentially_coupled` takes them too since 2026-12-27 (the entry above); `surface_water.routing: off` refuses a mask with
  one. A mask without an outlet runs as before. A mask cell of 2 was land until now. (Compiled; one short run on
  Minneopa Creek, 30 m.)

- **A mask cell without data is outside the study area.** The mask says 1 for land, 0 for the ocean, and no data (the
  value the file declares, or NaN) for a cell that is none of the model's. No groundwater crosses the boundary between
  land and such a cell; surface water that reaches it leaves the model and is counted as loss over a catchment boundary
  (by `model: sequentially_coupled`, with the loss to the ocean). Before,
  a cell without data was taken for land. A file that declares 0 or 1 as its no-data value keeps those two meanings.
  Land at the edge of the raster itself follows `boundaries.land`, as before. (Compiled, not yet run.)

- **A list of cells as a supply of the model's grid** (`src/cell_list.hpp`): only the study area's cells, each with its
  column and row, and any number of faces to a cell. (Compiled, not yet run.)

- **A run holds the study area's cells and nothing else, with `model: fully_coupled` and `parallel.layout: regions`.** The
  box around an irregular study area need not be filled, on rank 0 either: the mask is read, its land cells are listed,
  and each input is read onto the list, one raster in memory at a time. Inputs, outputs and snapshots stay rasters, with
  -9999 where the run has no cell, and a snapshot is read by a run of either layout. On one rank no `parallel.owner_map`
  is needed. `model: sequentially_coupled` and `layout: rectangles` hold the whole raster, as before. (Compiled, not yet run.)

- **`boundaries.land: catchment_boundary`: no groundwater crosses land at the raster's own edge.** It is the default, and
  the only value taken, where a run holds a list of cells: every edge of a study area is a coast or a catchment boundary.
  Another value stated there stops the run. With `model: fully_coupled`, surface water that reaches such an edge leaves the
  model, as it does at any catchment boundary; `model: sequentially_coupled` keeps it. (The name is not settled. Compiled, not yet run.)

- **`parallel.layout: rectangles | regions`: a rank may hold a region of any shape.** Under `regions` the raster named
  by `parallel.owner_map` (written by `benchmark/region_partition/partition.py`) says which rank holds each land cell,
  and no rank holds a cell outside the mask. `rectangles`, the default, is what every run had before. `rank_cut` is not
  used under `regions`. Refused on every rank: regions without a map on more than one rank, a map with rectangles, a map that cannot be read
  or is not of the inputs' size, a land cell without an owner or with one that is not among the run's ranks, a cell
  outside the mask with an owner, and `-da_processors_x` and `-da_processors_y`, which are about rectangles. (The two
  names are not settled.)

- **How many ranks, before a run: `benchmark/region_partition/suggest_ranks.py`** (2026-12-25). From the land cells and
  the depression hierarchy that `hierarchy_export.x` writes, it gives T(K) ~ max(W/K, P/K + C), with W the residual
  work of one rank, P the part a rank does before the extended FillSpillMerge can start its units, and C the longest
  chain of overflow among the units; the rank count at which the chain starts to set the time, K_bind = (W - P)/C; the
  one past which doubling gains under 10 % (a proposal), K_useful = 4P/C; and a predicted curve. Without a run it
  guesses a unit's seconds from its lakes, its lakes squared and the water that passes through it (P - ET summed over
  the land upstream; `--climate PRECIP_TIF EVAP_TIF`, else the fitted runs' value), with constants fitted on four
  one-rank runs (`fit_unit_cost.py`): both Minneopa landscapes, and the DEM watershed with P - ET halved and doubled.
  Each run left out of the fit is predicted within 15 % on the chain and the curve at 8, 16 and 32 ranks, against what
  the same tool gives from the measured seconds; with the land upstream in place of the water, the run at double
  P - ET came out at 0.66 of its chain (the first guess, lakes alone on one landscape, put the DEM watershed's chain at
  0.35 of it). `--unitwork <one-rank run>` uses a run's measured seconds by unit instead. A short run does not stand in: its
  first steps from a saturated start carry a chain 5.7 to 8.7 times the full run's (`unitwork_difference.py` takes
  them out). It predicts the residual, not the solver's own part. On the DEM watershed its measured-unit curve matched the slowest rank's residual to within 1 % at 8 ranks and
  13 % at 16 (`benchmark/minneopa/results.txt`, section 90). `agate_critpath.sbatch` prints it before and after its runs.

- **`tests/regions`: small landscapes with known lakes, each cut among ranks and judged against the uncut run.**
  Rectangles, and regions from owner maps, among them hard ones made on purpose (`parallel.layout: regions`).

- **`tests/config_defaults`: `config.yaml` is held to what the model resolves.** `config.yaml` as shipped, with
  only its case changed, must resolve key by key to what a config stating only the required keys resolves to
  (the one allowed difference is `dt_min`, which a config writing `mode: adaptive` must state); and each cell of
  its solver-dependent defaults table must be what that solver resolves to, or a refusal naming the key where
  the cell says REFUSED. A CONTROL arm shows each check reporting a value made wrong on purpose. Against
  master's `config.yaml` of 2026-12-24 it fails, on its `solver.tolerance` (1e-6 where the default is 1e-8)
  and on a table with no row for the routing. Seven one-step runs, 3.5 s on Agate.

- **`docs/DEFAULTS_AUDIT_2026-12.md`: every configuration key under the default model.** For each of the 83 keys
  the model parses: its default and where it is set, what it does under `routing: in_solve` and under the
  FillSpillMerge coupling (read from the code, and for the keys reading could not settle, two short runs on
  Agate differing in that key alone), whether its default was chosen for the old coupling, and whether
  `config.yaml` said so truly. 57 were fine, 16 had a comment that was wrong, 5 did nothing under in_solve without
  saying so, 3 belong to the coupling alone, and 2 have defaults chosen for the coupling
  (`evaporation.et_iterated`, `surface_water.coupling.tolerance`). It also records what an absent `routing`
  does beside each of the six settings that send it to `continuous`, measured case by case, and the options for
  that fallback.

- **Pinned fields for the default model: `tests/golden_in_solve`.** None of `tests/golden`'s eleven references
  was made under `routing: in_solve`, the default since 2026-12-21. The new suite runs five of its fixtures (a pit
  lake, two runoff basins, a moving pit, arid ground, many small basins) with every method setting at the model's
  default but the per-solve gates, and checks each final water table against a committed reference at 1e-6 m on
  1 and 4 ranks, with `tests/golden`'s machinery (`tests/golden/golden_lib.sh`, shared now) and its one comparison
  (`golden.py`). The gates are `tests/golden`'s 1e-10: at the defaults (1e-8, `residual_water_share` 0.001) the
  table is solved only to about 1.4e-05 m and differs by up to 2.4e-06 m between 1 and 4 ranks. At 1e-10 no case
  spreads by more than 1.03e-08 m over 1, 2, 4 and 6 ranks, two cuts and two lake owners (`--spread`, which keeps
  the measurement runnable). DEFAULTS holds its config to what a config that states nothing resolves to, so a
  default that moves fails the suite rather than leaving it pinning the old one. Shown to bite: a conductivity
  1 % higher fails all five cases, an extinction depth of 7 m fails the one case with a table in the depth ramp.
  `tests/ghost_cell`'s saturated strip is not a case, because the default model cannot take its first adaptive
  step (the error estimate stays near 1.8e-03 m against 1e-03 as the step falls from 7.6e5 to 1.7e5 s, and the
  retries run out). No fixture has a lake that splits. A reference now also records the command that wrote it.
  `tests/check.sh` runs both golden suites with every area; `--model fully_coupled` keeps this one.

- **The water the lake units hand each other across rank links, counted at both ends.** Under `routing:
  in_solve` a unit that overflows into a unit on another rank sends its water through an exchange. Each
  accepted step's water is now counted where the walk hands it to the exchange (sent) and where the exchange
  hands it back to the walk (received), each record read with one definition (`LakeSent::volume`: the rate's
  integral to the end of the stage, `LakeSeries::integral_to`, and every lump), and the two stages composed as
  the step's exfiltration is, C1 times stage 1 plus stage 2 (`src/lake_link_tally.hpp`). Every run ends with one
  line of the totals sent and received and their difference, and says so plainly if they parted by more than
  rounding at any step; `output.trace.budget` prints `LINKTRACE` after every step. The run also prints which
  links cross ranks, as one number, so that two runs can be told to hand the same water across. It changes
  nothing the model computes: on Minneopa (16 ranks, cells and catchment owners) the rasters are equal by value
  to the build before and the residual evaluations are as many. `tests/lake_in_solve_ranks` holds the two counts
  together at every step (2.1e-16 at worst) and arms with the same links to the same water (4.5e-13), and fails
  on every arm when a tenth of what crosses is lost on the way, including the arms where the water table did not
  show it. On Minneopa it found water lost on the way (see "Known limitations").
- **`tests/check.sh --model fully_coupled | sequentially_coupled`: the suites are sorted by the model they test.**
  (`--model new | old`, and the column values `in-solve` and `old-coupling`, until 2026-12-28.) Each suite has one
  of `fully_coupled`, `sequentially_coupled`, `subsurface` and `tools` in `tests/AREAS.tsv`; `fully_coupled` runs
  the first, third and fourth, `sequentially_coupled` the last three, and `all` still runs every suite (`tests/README.md`). The golden cases
  `default_lakes`, `default_runoff`, `default_transient` and `default_arid`, which pin `routing: continuous`
  with `et_iterated`, are now `continuous_eti_*`; their reference files are unchanged, and older entries
  below keep the old names.
- **`parallel.rank_cut: equal | land | work`: how the grid is cut among the MPI ranks.** `equal`, the
  default when the key was added (it is `work` since 2026-12-24; see "Changed"), is PETSc's own cut and
  changes nothing. `land` places the column and row cuts by the mask's land
  cells, and `work` by what a cell costs a rank's pass over its cells in the residual (a land cell as 14,
  any other as 1), so that the fullest rank holds as little as straight cuts allow (`src/rank_cut.hpp`, one
  function, held by `src/test_rank_cut.cpp`). Every rank waits for the slowest rank's pass, and where the
  land is a watershed inside a rectangle of ocean cells the equal cut is uneven: on the Minneopa run at 16
  ranks the fullest rank holds 2.32 times the mean rank's land cells, and under `work` the slowest rank's
  pass takes 10.3 s where it takes 21.8 s, and the mean rank's evaluation 33.4 s where it takes 57.4 s. On
  64 ranks the pass falls and nothing else is shown. Under `land` and `work` the shape (columns by rows of
  rectangles) is the one whose fullest rectangle is lightest, which on a watershed is strips;
  `-da_processors_x` / `-da_processors_y` fix it. The cut changes which rank
  computes a cell and not what is computed, so answers differ at rounding level (Minneopa: about 1e-7 m in
  the worst land cell), and a run may be continued from a snapshot written under another cut
  (`tests/restart_continues`, CUT). Every run prints one line, `rank cut:`, with its cut and how uneven its
  ranks are. What was measured, and what is not shown: `benchmark/minneopa/results.txt`, section 47.
  `tests/wtm_rank_cut.sh` runs any suite under `land` or `work`.

- **`output.trace.timing`: where the clock time of a run goes.** `STEPTIME` after every accepted step (its
  length, its coupling passes, its clock time). At the end of the run, `RANKTIME`, one line a rank (the pass
  over its cells, the lake fields in and out, its lake walk, and the exchanges in which it waits for other
  ranks), all of it inside the evaluations of the residual; `SOLVETIME`, one line a rank, for everywhere else
  (the run, its reports, their steps, the parts of a step, of the groundwater update and of a solve: the
  evaluations as the solver sees them, each rank's wait for the last rank to finish its evaluation (a barrier
  that exists only under this key), the convergence test, and the solver's own work, with the counts of
  attempts, passes, solves, iterations and evaluations; the parts nest and add up, `src/solve_timing.hpp`;
  `benchmark/minneopa/solvetime_summary.py` checks the sums and gives the mean and the busiest rank);
  and under `routing: in_solve`, `WALKTIME`, one line a rank (the walk's seconds by part, and
  how often a lake's rate from its dry cells was made again, over how many cells and in how many seconds),
  `LAKEREACH`, one line a rank (the cells of its lake network, and how many of them a lake acted on in any
  walk of the run; and per walk, summed, the cells acted on after the standing water was settled and the cells
  under water at the end), and `UNITWORK`, one line for every lake unit (its lakes, leaf depressions and cells, and the turns, events,
  seconds and rebuilt dry cells of all its walks). Off by default; with it off the walk reads no clock.

- **An experiment, off by default: the lakes of the landscape followed inside the groundwater
  solve (`surface_water.routing: in_solve`; until 2026-12-21 the two switches `dev.evaporation_path` and
  `dev.lake_path`, which are now refused by name with the key to write instead).** The shipped model moves surface
  water with FillSpillMerge between solves, in an instant per coupling pass and from the state at
  the end of the step. With the two switches on, each cell's evaporation is taken along the path
  the cell follows through a stage (standing water, at the surface, below ground), and every lake
  is followed through the stage event by event: a level reaching new ground, a lake reaching its
  sill and running into its neighbor, two full neighbors becoming one lake, a lake going over the
  last sill to the ocean. The depression hierarchy is the map; nothing is handed to FillSpillMerge.
  Ground at the sill of a full lake is wetted by the lake. On Corsica (100 yr, wet forcing) the
  experiment agrees with the shipped model to 7.5 mm at every cell at 1-yr steps, takes about one
  coupling pass per step, and holds its answer to 1.1 cm at 10-yr steps, where the shipped model
  ends every step at the pass cap and is up to 10.3 m off; it costs 13 to 21 s against 4.4 to
  5.5 s for the shipped model at 1 to 5-yr steps. A runoff split (`surface_water.runoff_ratio`)
  is taken out of precipitation alone and reaches the lakes inside the solve; the shipped model
  takes it out of P - ET_eff, so the two agree at ratio 0 and differ above it. `et_iterated` does
  nothing under the experiment and is switched off, with a warning if the config asked for it.
  Under the experiment the depth ramp of land evaporation is a straight line in stored water from
  the extinction depth to the surface (`wtm::LineRamp`), where the shipped model's is a smooth
  quintic curve: each cell's path below ground is then written down exactly, with no steps and no
  tolerance. The two shapes differ by up to a tenth of the land rate, so water tables that stand
  below ground differ between them (`benchmark/red_lakes/results_line_ramp.txt`); the shipped model
  takes the same line with `evaporation.depth_ramp: line` (below), and the two methods then agree as
  closely as they did on the curve.
  Under the experiment each cell's residual is also divided by the diagonal of its own linearization
  (`dev.scaled_residual`, on by default there; a key so that a test can turn it off). The solver
  has no matrix, and unscaled, the cells whose conductance times the step is large against their
  storage limit the whole iteration: on Corsica neither method could take a step of 20 yr. Scaled,
  the lake method runs Corsica and `benchmark/red_lakes` at every step up to 100 yr, with the same
  answers where both run (the scaling multiplies each equation by a positive number, so the root
  does not move). With it the solver takes `1 / (1 + rho)` of each correction in place of a fixed
  half, `rho` being the mean tie of a cell to its neighbors: nearly all of it at short steps, about
  half at long ones (derivation in the record's README). It is refused under any other routing: with the shipped method's coupling passes
  the scaled solve was measured to stall. Record:
  `benchmark/marginal_lake_evaporation/path_in_solve/results_long_steps_solver.txt`.
  Not supported yet: any configuration other than the active set with TR-BDF2. A run reports its
  lake walks and any that did not reach the end of their stage. Code: `src/evaporation_path.hpp`,
  `src/lake_network.hpp`; suite: `tests/lake_in_solve`; record:
  `benchmark/marginal_lake_evaporation/path_in_solve/README.md`.

- **A solve is no longer followed by a repeated evaluation of the residual when the solver's own
  last evaluation was at the accepted iterate.** With Anderson it nearly always was. The answers
  are the same to the last bit; 12 to 17 % of all residual evaluations are spared at 1-yr steps
  (5 to 6 % at 5-yr steps), for the shipped method and the lake experiment alike. A run reports
  how many evaluations it made and how many it was spared.

- **A transient run starts from the water table `run.initial_water_table` names. THIS CHANGES
  RESULTS for a transient config that says `saturated` or omits the key.** Until 2026-12-21 a
  transient run loaded the wtd raster of `io.time_start` whatever the key said, and its banner and
  resolved config still reported `saturated`. Now `saturated` starts at the surface, `supplied`
  reads that raster, and a path reads that file, as in an equilibrium run. To keep the start a
  transient config has had, state `initial_water_table: supplied`; the transient test configs and
  `benchmark/corsica_transient/config.yaml` now do, and their results are unchanged.

- **`evaporation.depth_ramp: line | curve`: the shape of the depth ramp of land evaporation, and
  the default shape is now a straight line. THIS CHANGES RESULTS.** The ramp takes land evaporation
  from its full rate with the water table at the surface to zero at `extinction_depth`. Until
  2026-12-21 it was a smooth quintic curve; that is now `depth_ramp: curve`. The default, `line`,
  is straight in stored water (straight in depth except in the last centimeter under the surface).
  Why (Andy Wickert's decision): with a straight line a cell's stored water below ground obeys an
  equation with a known solution, which the lake experiment uses to follow every cell exactly, with
  no time steps inside a stage and no tolerance; giving the shipped model the same shape lets the
  two be compared on the same physics. The two shapes differ by up to a tenth of the land rate, so
  a water table that stands below ground where evaporation is depth-limited moves: by up to 0.7 m
  on `benchmark/red_lakes` after 20 yr and 0.8 m on Corsica after 100 yr
  (`benchmark/red_lakes/results_line_ramp.txt`), with solver iterations, coupling passes and
  budgets as before. A config that sets `tapers.surface_transition: true` must now also state
  `depth_ramp: curve`: that legacy taper is built on the curve's smooth slope, and the line is
  refused with it. The ramp still lives in one place (`src/et_access_ramp.hpp`), as one function of
  the water table, the extinction depth and the porosity that returns the configured shape. Test
  configs that run the shipped evaporation take the line; the 48 that run the legacy taper state
  the curve; the four `default_*` references of `tests/golden` were regenerated for the line.

- **Every saved water table now carries the model's state, so that a run started from it continues
  the run that wrote it.** The snapshot `<outfile_prefix><n>_<T>yr.tif` holds the water table in
  band 1, as before, and in further bands and metadata everything else the model carries from one
  step to the next: the table the solve holds, the water FillSpillMerge has assigned that no solve
  has delivered yet, each lake's placement as a rate, the lake ceilings, each lake cell's
  evaporation fraction, and the memory of the step controller, the pass rule and the solver's
  stopping test. This holds for every saved report and for the final answer. A run whose starting
  water table is such a file (`run.initial_water_table: <path>`, or the `<region>_<time_start>_wtd`
  layer of a transient run) continues from the state in it. A raster with the table alone still
  works as before. The file does not hold the clock or the budget totals: a run started from it is
  a new run with its own forcing. The snapshots are now compressed (Corsica: 170 kB with the
  state, 300 kB before without it). Why it was needed: a run started from the table alone had
  none of the carried state, so its first steps filled every lake in one instant. On Corsica at
  5-yr steps the first ten years after such a start jumped by up to 9 m at leaky lakes and took
  about 80 years to come back (`benchmark/corsica_transient`). A transient run through a series
  of time slices is a chain of such starts. Checked by `tests/restart_continues`: a run split in
  two at a report ends exactly where the unbroken run ends (0 m difference in every field at
  fixed steps, on two fixtures).
  A starting water table of another size than the topography is now refused by name; it used to
  stop the run on an array-bounds assertion.
- **`surface_water.coupling.tolerance` – when the coupling passes of a step stop.** In meters of
  water, default 0.01. The passes stop when the water exchanged between the surface and the ground
  changes from one pass to the next by less than this at every cell. That exchange is the
  routing's placement, the skim, and evaporation, including evaporation taken directly from a
  shallow water table. `surface_water.coupling.iterations` is the cap, and its default rises from
  4 to 12, since the tolerance is now what stops the passes. New suite `tests/coupling_tolerance`.

- **`evaporation.et_iterated` – phreatic ET as a fourth iterated term of the coupling (#137), the
  default since 2026-12-10 (see Changed).** `ET_eff = ET_input * A(wtd)`, with `A` the extinction ramp (1 at and above the surface, 0 at
  `extinction_depth`), is taken out of the recharge grid BEFORE the runoff split, so the runoff ratio
  acts on `P - ET_eff`, and is booked in `total_evap_removed`. It is re-evaluated at the end of every
  coupling pass from the table that pass solved, at the same pace as the skim and FillSpillMerge, and
  the infiltration-excess split moves with it; at `coupling.iterations: 1` it is evaluated once per
  step. The ramp is what bounds an arid table: as a cell deepens `A -> 0` and the net source returns to
  `+P`. Measured on the arid fixture `tests/et_eff` (ET four times precipitation over half the land),
  the arid half loses `2.7269e-03` m of water per cell in the last of 40 years with the ramp, against
  `1.1460e-01` m with ET and no ramp. Where water stands above the surface (`wtd > 0`, on the table
  the build or the pass reads) a cell loses `open_water_evaporation` instead of `ET_input * A`, a hard
  switch at the surface (Andy, 2026-12-10; until then a lake lost the LAND rate and
  `open_water_evaporation` was not read). `tests/et_eff`'s OPEN_WATER reads the ponded share of column
  18 against the open-water rate. It runs on
  both recharge paths: the serial rank-0 path (routing on with `infiltration_during_flow: true`), where it
  was first refused by name, builds each cell with the same function as the distributed one, and on
  `tests/et_eff` the two give the same water table to `6.182e-12` m of water at one step per report. It is refused by name
  together with `tapers.surface_transition` (the same water twice). The exact budget
  counts the source GROSS of `ET_eff`, the footing taper 2 already had, so one identity holds for both:
  input = storage + ocean + surface + evaporation. Before that, the identity subtracted `ET_eff` twice
  (`-2.616717e+09` against `2.616717e+09` booked on a scratch arid fixture; now `-1.538e-09` of input).
- **`surface_water.coupling.iterations` – a step can now solve against its OWN surface water, not the
  previous step's.** Under `routing: continuous`, FillSpillMerge's per-cell volume change is fed into
  the *next* step's recharge source, so a step never sees its own runoff: the coupling is lagged by one
  step. Setting `iterations: k` snapshots the state, solves, runs FSM, rolls back everything **except**
  FSM's volume change, and re-solves the same step with that as its source – a fixed-point iteration on
  the coupling. **The default is `4`**; `1` selects the lagged scheme and is byte-identical to the
  pre-iteration model (`golden` 35/35 unmoved). There is no `0`, and `> 1` is refused by name under
  `impulse` and `off`, where no lagged source exists to iterate against. Each extra pass is a full groundwater re-solve, not an extra FSM
  call – FSM is 0.142% of a cycle at 384,703 cells – so `k` passes cost roughly `k` times the step.
  The lag is **definitionally transient-only**: at equilibrium `w_{n+1} = w_n`, so `FSM(w_n)` and
  `FSM(w_{n+1})` are the same array. Measured on `tests/fsm_cascade`, iterations 1 / 2 / 3 reach a
  **bit-identical** final water table (max |Δwtd| = 0.000e+00 m over 900 cells) by three different
  paths – 70, 184 and 212 solver calls over 4, 15 and 7 steps. The rollback carries a measured set of
  18 PETSc vectors plus eleven scalars, and **checks at runtime** that nothing outside that set moved,
  because the set depends on the configuration and an unmeasured one would lose water silently.
  **The first two steps of a run never iterate, and that is a correctness requirement rather than an
  optimization.** The iteration exists to retire the one-step lag, and a run does not begin with one:
  the carrier is zeroed at startup, so step 0 consumes nothing and instead performs the ONE-TIME
  disposal of the initial condition's surface water, while step 1's source *is* that disposal, handed
  over late. Neither is a lag. The coupling map's multiplier is ~-1, so it does not converge – it
  **alternates**, with amplitude equal to whatever FillSpillMerge must move. On a ponded initial
  condition (`tests/newton_solver`: 196 of 256 cells start under 5 m of water, swept into 16 lake
  cells in a single step) that amplitude is 828, against 0.09–0.38 once the run is in its lagged
  regime. Iterating there commits an arbitrary point on an 828-wide oscillation, and `solver.method:
  newton` then **aborts** on the following step with `DIVERGED_LINE_SEARCH` – the Jacobian reports a
  descent slope of -36.3 while the residual rises at a measured, constant +0.185. Anderson has no line
  search and never noticed. The guard is structural, not a tuned step count: iterate once the
  *previous* step consumed a delta. No threshold, and `iterations: 1` is untouched.

  Design and its seventeen amendments: `benchmark/FSM_COUPLING_ITERATION.md`. Which suite certifies
  which coupling scheme, and the rule that `iterations` must follow `routing` per arm:
  `tests/COUPLING_COVERAGE.md`.

- **`tests/route_equality` – a config key and the flag it abstracts must produce the same run.** All
  eight `ABSTRACTED` flags are now asserted **byte-identical** between their two routes, plus a positive
  control that `solver.method: newton` runs from YAML alone. The claim that the config expresses what a
  flag does had never been tested: the suite covered every mechanism but never the *equivalence of the
  two routes to it*, which is precisely where this repo's config defects have lived (`dev.active_set`
  overriding an explicit method; `-wtm_extended_soil` and the post-solve truncation masking each other).
  Subsumes the redundant triplicated budget-closure check across three active-set arms, which
  re-established closure three times while never asserting the property actually at stake – that the
  three routes agree.


- **`-wtm_dt_trace`** – reports `(dt, est, tol, factor, iters, accepted)` for every adaptive step,
  accepted or rejected, in a machine-readable line. The local-error estimate steers the whole
  integration and was previously computed each step and reported nowhere, so nothing could see whether
  it responded to `dt` at all. Off by default.


- **TR-BDF2 now has an exact per-step water budget** (`exact_budget_residual`, column 17), where it
  previously reported `nan` on the grounds that two stages have no single-step identity. They do:
  `C1·(stage 1) + (stage 2)` telescopes, because `C1 − C2 = 1` and `C1γ + C3 = 1` exactly. Storage
  and recharge come out as the backward-Euler forms unchanged; only the flux, removal and
  exfiltration terms differ. Column 17 now closes at **2.2e-8 of recharge** under TR-BDF2 against
  backward Euler's 3.1e-8, tolerance-limited at `-snes_stol 1e-8`. This closes the gap where second
  order and verifiable conservation were mutually exclusive – TR-BDF2 is the integrator the adaptive
  controller drives, and it had been the one scheme whose conservation nothing could check.
  - `src/tr_bdf2_coefficients.hpp` – the derivation, with the stage coefficients and the step
    quadrature weights named separately (the duplication of bare locals is how a stage weight came to
    stand in for a step weight in the first place).
  - `src/test_tr_bdf2_balance.cpp` – 7 unit cases pinning every identity the derivation rests on,
    including the second-order condition `W_YGAMMA·γ + W_NEW = 1/2` and the order barrier above it.
  - `tests/budget_closure` – plain TR-BDF2 and TR-BDF2 + active-set arms, replacing the assertion
    that TR-BDF2 reports `nan`. Shown to bite three ways: against a pre-fix binary, and against two
    weight injections that reproduce the original defects numerically.

#### Configuration (nested YAML)
- **Nested-YAML config** (`yaml-cpp`), replacing `key value` `.cfg`. Key moves from the old flat keys:
  `total_time`→`time.total`, `supplied_wt`→`run.initial_water_table` (`saturated` | a starting-WT path),
  `save_nreport_interval`→`time.save_every_n_reports`, `physics.fdepth`→`transmissivity.fdepth`,
  `physics.infiltration`→`surface_water.infiltration_during_flow`, `surface_water.fsm`→`surface_water.mode`
  (`routed` | `ponded` | `removed`), `runoff_collector`→`surface_water.collection.method`, `surfdatadir`→
  `io.source`, `outfile_prefix`/`textfilename`→`output.*`. `physics.evaporation.mode` dropped (vestigial once
  the ET sigmoid – the default – is on). `grid` deprecated (geometry from the GDAL geotransform).
- **Solver / numerics as config keys**, bridged to the existing `-wtm_*`/`-snes_*` options (an explicit CLI
  flag still overrides): `solver.{method, tolerance, max_iterations, time_integration, adaptive_dt, dt_max,
  wtd_step_error_tol, t_bar, storage}`, `run.equilibrium_stop.{tol, metric, frac}`, `boundaries.land`,
  `transmissivity.additive_background_transmissivity`, `evaporation.{et_sigmoid, extinction_depth}`,
  `parallel.threads_per_rank`, `dev.*`. The resolved SNES tolerances are logged at start-up.
- **`surface_water.runoff_ratio`** accepts a uniform number in `[0, 1]`, the string `raster`, or omission (off).
- **`output` run directories** – each run writes to `output.directory/run<NNN>_<timestamp>/` (never
  clobbered; `output.if_exists`: `increment` | `overwrite` | `error`), with a `latest` symlink and an
  auto-written `provenance.yaml` (git commit/state, PETSc version, command line, host / time / MPI ranks).
- **`output.verbosity`** – `quiet` | `normal` | `verbose` (`verbose` adds the PETSc per-solve monitors).

#### Time stepping and surface–subsurface coupling
- **`report_interval` / `save_nreport_interval` config knobs.** `report_interval` sets the cadence of the
  equilibrium check + log line + raster output – as a step count (`report_interval 100`) or a simulated time
  (`report_interval 50yr` / `1000s`, resolved via `deltat`). `save_nreport_interval` saves a raster every K
  reports. Both **default with a loud warning** if omitted (100 steps / 1). They replace `maxiter` /
  `cycles_to_save` (deprecated), which are no longer coupling intervals now that FillSpillMerge runs every
  timestep (see *Changed*). Per-report `t GW time / FSM time` lines are summed from timers around each GW and
  each FSM step.
- **`surface_water.collection.method: active_set`** – semismooth active-set exfiltration constraint: enforces
  `wtd ≤ 0` as a min-NCP constraint *inside* the matrix-free Anderson solve (`f = max(w_c, f)`), pinning the
  free surface every iteration rather than via a post-solve clamp (`explicit`) or in-residual siphon
  (`implicit`). dt-independent to machine precision, mass-conserving (captured exfiltration → FillSpillMerge), and
  collector-independent with FSM on. Auto-enables `-wtm_volume_storage` (it needs a `b = 0` residual path) and
  supersedes the `runoff_collector` removals. Picard/Newton tangents and a full default decision are future
  work. See `benchmark/FSM_EVERY_STEP_DESIGN.md`.

#### Surface-water routing
- **`runoff_collector` config-file selector** (`implicit` | `explicit` | `off` | `legacy`) unifies how the
  `wtd = 0` exfiltration constraint – where above-surface water is routed to runoff / Fill-Spill-Merge – is enforced.
  `implicit` is the in-residual exfiltration: exact, dt-independent, pins `wtd = 0`, wired into the Anderson
  residual **and** the Picard operator (a frozen active-set diagonal); Newton still warns (its Jacobian needs a
  semismooth/active-set treatment of the discontinuous kink). `explicit` is the post-solve clamp: robust on
  every solver *and* under adaptive-dt, within ~1 cm of `implicit` and converging as `dt → 0`. `off` collects
  nothing (above-surface water piles up – nonphysical, warns; supersedes
  `-wtm_dev_allow_aboveground_water_columns`). `legacy` keeps the old `-wtm_surface_sink` band-sink defaults.
  The modes are mutually exclusive (no hidden clamp backstop under `implicit`, so its misbehaviour stays
  visible). **Default is `implicit`.** Adaptive-dt (`-wtm_dt_adaptive`) handles `implicit` by clamping the
  error-estimate predictor to the feasible set (`wtd ≤ 0`), so its discontinuous exfiltration kink no longer
  spikes the step-size controller (verified: implicit-adaptive == implicit-fixed-cc to ~1 cm). See
  `benchmark/SURFACE_WATER_ROUTING.md`.

#### Boundary conditions
- **Selectable land-edge boundary condition** (`boundaries.land: neumann_toposlope | dirichlet_sea_level`): ocean edges
  are always Dirichlet `h = 0`; land edges default to terrain-following no-flow (`neumann_toposlope`) but can be
  set to sea-level Dirichlet (`dirichlet`), where a land edge behaves exactly as an ocean neighbor (head 0 and
  surface transmissivity via ghost nodes). Wired into all solver paths – the matrix-free residual, the Newton
  analytic Jacobian (FD-verified), and the Picard operator+RHS – and the water budget. The `dirichlet` mode
  reproduces the legacy sea-level padding to machine precision (7e-12 m). Not compatible with `-wtm_kirchhoff`.
  Regression: `tests/boundary_consistency/`. See `benchmark/BOUNDARY_CONDITIONS.md`.

#### Solvers and time integration
- **Semi-implicit Picard groundwater solver** (`-wtm_picard`): builds an SPD operator solved
  with CG + GAMG, as an alternative to the matrix-free default. See `benchmark/picard/PICARD_MATH.md`.
- **Analytic-Jacobian Newton solver** (`-wtm_newton`): a true Newton–Krylov path (GMRES + GAMG) driven
  by an exact, finite-difference-verified Jacobian of the conservative-FV residual – including the
  surface-sink and evaporation / accessibility taper tangents. Paired with **dt-continuation**
  (`-wtm_dt_continuation`): a pseudo-transient ramp that starts `deltat` small, so a far / cold initial
  water table stays inside the Newton basin, and grows it after each converged step until the table
  settles. On this dt-continuation path the convergence-based early stop (`-wtm_eq_tol`) only engages once
  `deltat` has ramped up, so it cannot trip early. The convenience bundle **`-wtm_stiff`** turns on all three
  at once (equivalent to `-wtm_newton -wtm_dt_continuation -wtm_eq_tol 0.01`) for hard equilibrium cold-starts
  on stiff terrain. See `benchmark/EQUILIBRIUM_ROBUSTNESS.md`. (`-wtm_eq_tol` is now a general, all-paths
  equilibrium stop that is on by default – see "Automatic equilibrium stop" below.)
- **Second-order transient time integration.** Fixed-step BDF2 (`-wtm_bdf2`), a volume-form
  variant that is genuinely 2nd order under recharge (`-wtm_bdf2_on_V`), variable-step BDF2, and
  **adaptive time stepping** (`-wtm_dt_adaptive`). See `benchmark/BDF2_ADAPTIVE_DESIGN.md`.
  The **adaptive controller is detached from the integrator**: `-wtm_dt_adaptive` composes with any of
  them – `-wtm_anderson` → 1st-order backward-Euler (ring-proof), `-wtm_tr_bdf2` → TR-BDF2,
  `-wtm_bdf2_on_V` → BDF2-on-V – the error *estimate* being the only method-specific piece (TR-BDF2's
  embedded two-stage estimate, else the generic linear-history predictor) feeding one shared
  grow/shrink/reject controller. Its error norm **includes the free surface** (where stability is set),
  which is what lets it settle a cold start rather than growing Δt into a surface limit cycle. A **PI
  step-size controller** damps the Δt "hunting" that otherwise locks into resonance dead-bands, so on an
  equilibrium/spin-up run the step tolerance is **derived from the convergence target** – `dt_tol =
  min(50·eq_tol, 0.5 m)` unless `-wtm_dt_tol` is set – making **`eq_tol` the single knob**, with no toxic
  `dt_tol`/`eq_tol` combination and no fixed dt that can ring on unfamiliar terrain.
  Time-order is decoupled from the solver: **`-wtm_bdf2_on_V` composes with `-wtm_anderson`** to give
  the matrix-free Anderson solver a genuine 2nd-order-in-time residual (no operator/preconditioner),
  so a run can be both fast (Anderson's cheap matrix-free iterations) and 2nd-order in time. It shares
  the Picard BDF2-on-V fixed point exactly, and leaves Anderson's stable time step unchanged (measured).
- **TR-BDF2 for matrix-free Anderson** (`-wtm_tr_bdf2`): an L-stable, strongly (monotonically) damped
  2nd-order-in-time alternative to plain BDF2-on-V (whose stiff-mode damping is oscillatory). One step is
  two staged implicit solves (trapezoidal to `t + γΔt`, then BDF2 to `t + Δt`; γ = 2−√2, self-starting).
  Measured on a warm 2× perturbation it takes **2× the stable step (8 vs 4 weeks)** of BE / BDF2-on-V and
  needs ~6× fewer iterations near the ceiling (no ringing), for ~11 % more work per step at small `deltat`.
  See `benchmark/TBAR_TIME_AVERAGING.md`.
- **Time-averaged interblock transmissivity** (`-wtm_Tbar`, _experimental_): uses each cell's
  step-time-averaged transmissivity `T̄ = (Φ(wᵗ⁺¹) − Φ(wᵗ)) / (wᵗ⁺¹ − wᵗ)` (the Kirchhoff-potential
  difference – the log-mean of the exponential deep T, the arithmetic mean of the affine soil T, and the
  constant surface T, continuously) as the per-cell value feeding the unchanged harmonic interblock mean,
  instead of the instantaneous start-of-step T. This addresses the exponential T's frozen-coefficient lag
  that makes the outer iteration oscillate on stiff steps. Same physics and same equilibrium (`T̄ → T` at
  steady state); it composes with every solver (Anderson residual, Picard operator, exact Newton
  Jacobian). Requires the piecewise Fan T (refused with ksat smoothing, extended soil, or Kirchhoff).
  See `benchmark/TBAR_TIME_AVERAGING.md`.
- **Predictor-seeded initial guess** (`-wtm_predict_guess`, _experimental_): seeds the solve's initial
  guess (and hence the iteration-1 `T̄` coefficient) with a guarded 2nd-order history extrapolation
  `wᵗ⁺¹ ≈ wᵗ + ω(wᵗ − wᵗ⁻¹)` (forward-Euler `wᵗ + Δt·f(wᵗ)` on the first step, which has no history),
  instead of `wᵗ`. Without it the iteration-1 `T̄` collapses to the instantaneous `T(wᵗ)`, so `T̄`'s
  before-and-after advantage is unrealized on the first residual evaluation. Measured with `-wtm_Tbar` it
  cuts nonlinear iterations (~11 % on a 2-week warm transient; ~48 % at 8-week steps; ~34 % on the first
  step) – a **speed** win only: it does **not** change the equilibrium and does **not** raise the stable
  step ceiling (that is set by the operator, not the guess). Off by default.
- **Adaptive time stepping for TR-BDF2** (`-wtm_tr_bdf2 -wtm_dt_adaptive`, _experimental_): a self-tuning
  step that stays as large as accuracy and convergence allow – "long enough to be efficient but not so long
  it fails" on terrain / conditions whose stable-step ceiling varies. Two coupled mechanisms: a
  **reject/retry feasibility floor** – a non-converged stage or step shrinks `deltat` and retries from the
  uncommitted state (accumulators rolled back), so a step too large for the local conditions cannot crash
  the run – and an **embedded error estimator** from TR-BDF2's two stages, `h_pred = [Y_γ − (1−γ)hⁿ]/γ`
  (exact for linear-in-time, `O(Δt²)` for curvature; needs no history, valid on the first step): `est >
  -wtm_dt_tol` shrinks and retries, otherwise `deltat` grows toward the tolerance, capped by the step's
  convergence headroom (`-wtm_dtc_easy_iters`) and `-wtm_dtc_dt_max`. The error norm **excludes surface
  cells** (`wtd ≥ −band`) so the non-smooth free-surface clamp cannot spike the estimate and force `deltat`
  tiny (the failure that shelved the earlier history-extrapolation estimator). Measured on Esquibel
  (dry −20 %): `-wtm_dt_tol 1/5/20 m` → 33/12/8 steps (6/3/1 rejected), all converged – monotone in the
  tolerance. Off by default. See `benchmark/BDF2_ADAPTIVE_DESIGN.md`.
- **Robust equilibrium auto-stop** (`-wtm_eq_metric`, `-wtm_eq_frac`). The `-wtm_eq_tol` per-cycle early
  stop now applies on **every** spin-up pathway (fixed-dt, Newton-continuation, and the adaptive-dt
  controller – previously skipped). Its aggregation of the per-cycle water-table change is selectable:
  `frac` (**default**: converged when < `-wtm_eq_frac` = 0.1 % of land cells still exceed `eq_tol`), `max`
  (the old strict worst-cell criterion), or `rms`. The default changed from `max` to `frac` because `max`
  is worst-cell-hostage – one slow deep lowland cell filling to the surface can keep it from ever firing
  even though the bulk has converged (diagnosed as a metric artifact, not a physical oscillation). Measured
  trade at `eq_tol` 0.05 m: `max` never stops, `rms` stops early but loose (14.6 m worst-cell residual),
  `frac` stops with a 4.3 m worst-cell residual – the robust middle. See `benchmark/adaptive_dt/`.
- **Extended-soil option** (`collection.method: extended_soil`, _experimental_): continues the aquifer above the
  land surface to remove the water-table-depth = 0 free boundary from the groundwater step.
- **Configurable transmissivity / storativity smoothing** (`-wtm_ksat_soilbottom_smoothing_width`,
  `-wtm_ksat_surface_smoothing_width`, `-wtm_storativity_surface_smoothing_width`): optional rounding
  of the piecewise T/S boundaries, applied consistently across all solver paths.
- **Automatic equilibrium stop, on by default** (`-wtm_eq_tol`). The convergence-based early stop now works
  on **all** solver paths (it was previously silently ignored except on the Newton dt-continuation path) and
  gates on the **per-cycle** water-table change `max|wtdᴺ − wtdᴺ⁻¹|` over land – the honest steady-state
  signal, free of the cosmetic within-cycle free-boundary flicker that the per-sub-step change carries. It is
  **on by default for equilibrium runs** (0.01 m ≈ 1 cm per ~1-yr cycle; two consecutive cycles below the
  tolerance → stop) and **off for transient runs**, which must play out in full. `-wtm_eq_tol 0` disables it;
  any value overrides. Each cycle prints the per-cycle change alongside a within-cycle flicker diagnostic.
- **Sub-step under-relaxation** (`-wtm_relax a`, default 1 = off): blends each sub-step's solved water table
  with the previous one, `w ← a·w_solve + (1−a)·w_prev`, damping the period-2 flicker at pinned free
  boundaries (a FillSpillMerge lake surface, or a `-wtm_direct_to_runoff` exfiltration cell). Inert at steady
  state – the equilibrium is unchanged; only the transient march is damped.

#### Smooth surface-water transition (now the default – three tapers, per-taper off-switches)
The hard `wtd = 0` switch is replaced by three smooth, implicit, order-preserving tapers, all **on by
default** and each individually disabled by its flag (e.g. `-wtm_evap_taper 0`):
- **Taper 1 – sub-surface sink** (`-wtm_surface_sink`): a near-surface removal that holds the water
  table at/below the surface and hands the exfiltrated water to FillSpillMerge (it stays in the
  domain) – the smooth replacement for the hard "surface water → runoff" handoff, preserving 2nd-order
  accuracy across `wtd = 0`. On both the Anderson default and Picard/BDF2-on-V paths. Its width scales
  with the timestep (`width = C·qmax·dt`, C = 2) for stability at every step (tight – mm–cm – at small
  transient dt, wider only at large equilibrium dt); `qmax` default 1 m/yr, `-wtm_surface_sink_width`
  overrides.
- **Taper 2 – demand-identity evaporation** (`-wtm_evap_taper`): a single smooth, implicit transition
  from land-surface evapotranspiration (deep) to open-water evaporation (at/above the surface),
  replacing the hard ET↔open-water switch. Makes FillSpillMerge lake formation cross-rank deterministic
  at the evaporation threshold. Works in both `evap_mode 1` and `evap_mode 0` (it supersedes evap_mode
  0's remove-all).
- **Taper 3 – accessibility / extinction-depth clamp** (`-wtm_extinction`, depth `-wtm_extinction_depth`,
  default 8 m): gates taper 2's sub-surface evaporative deficit by depth, so an arid table (`ET > precip`)
  draws down only within the extinction depth (phreatic ET) rather than without bound. Depth basis:
  rooting depths (Canadell et al. 1996) / groundwater-ET extinction depths (Shah et al. 2007), see
  `benchmark/SURFACE_SINK_DESIGN.md` §14f.

Any configuration other than all-three-on emits a warning (arid-unsafe, inert, or the legacy
hard-switch model). See `benchmark/SURFACE_SINK_DESIGN.md`.

- **Direct-to-runoff exfiltration constraint** (`-wtm_direct_to_runoff`, _opt-in alternative to taper 1_): removes the
  above-surface water-table excess to runoff each sub-step at rate `max(0,wtd)/dt`, pinning the table at the
  land surface with no rate cap (so no runaway pile) and no below-surface band (so no artificial depression).
  A simpler, tuning-free surface→runoff handoff; the removed water is routed to FillSpillMerge, so it stays
  in the domain. Also modestly **faster** (~24 % per cycle on Esquibel), because pinning the exfiltration cells
  removes the above-surface churn that otherwise keeps each cycle's solve stiff. Off by default.

#### Scaling and memory
- **Distributed data model** for single-node, many-core runs. The full grid is no longer replicated
  on every MPI rank: the water table, per-cycle recharge, and the static solve fields are carried in
  distributed DMDA vectors, while FillSpillMerge and the depression hierarchy run on rank 0. This
  lifts the replicated-memory ceiling that previously bounded core counts. See
  `benchmark/DISTRIBUTED_ARP_DESIGN.md`.

#### Water budget
- **Land → ocean outflow accounting** (Darcy interface flux) and an **exact per-step discrete water
  budget that closes to machine zero** on the Picard path, with separate loss channels for the
  sub-surface sink and the evaporation taper. See `benchmark/WATER_BUDGET.md`.

#### Testing and tooling
- Regression suites: **golden** (expected-results, transient + evap-mode coverage), **MPI-consistency**
  (n = 1 vs n = N), **mass-balance**, **ghost-cell**, **taper** (surface-transition cross-rank
  determinism + smoothness – the `SURFACE_SINK_DESIGN` §14d experiment sequence), and DMDA
  gather/scatter **unit tests**; synthetic terrain generators (spectral / Fourier-mode and fractal).
- **`BUILD_HPC.md`** cluster build guide (MSI worked example), single-node scaling/memory study drivers,
  a solve profiler, publication figure and dataset generators, and design notes.

### Changed
- **Grid geometry derived from the input's GDAL geotransform** (#124). The per-cell N–S / E–W degree
  spacing, southern edge, and cos-latitude cell-size scaling are read from the topography raster's
  geotransform – the authoritative georeference – rather than the `grid:` config block, which is deprecated
  to a fallback used only for un-georeferenced inputs (a stray override alongside a real geotransform is
  ignored with a warning). Test fixtures were migrated to carry correct geotransforms via the shared
  `tests/wtm_testgrid.py` writer, and the golden suite validates the identical-results swap. Projected
  (non-lat-lon / meter-CRS) grids are not yet handled – a follow-up on #124.
- **Adaptive time-step error measured in water (volume), not head.** The TR-BDF2 / history embedded local-error
  estimate is now `|storedVolume(wtd) − storedVolume(wtd_pred)|` (= `|S·Δwtd|`, water moved), the same units as
  the equilibrium stop, so the per-step accuracy tolerance and the equilibrium tolerance are directly
  comparable. On an equilibrium run the step tolerance
  (`solver.water_volume_timestep_error_tol`, → `-wtm_dt_tol`) defaults to track `run.equilibrium_stop.tol`
  (capped at the free-surface ring bound); a transient run keeps its own accuracy default.
- **Equilibrium auto-stop judged on water moved, not head.** The per-cycle convergence metric
  (`run.equilibrium_stop.metric`: `max` | `rms` | `frac`) now measures the pure-water depth `|S·Δwtd|` (m of
  water) rather than the head change `|Δwtd|`, so deep low-storativity cells – a meter of head over ~zero water
  – can no longer hold a run "unconverged" at steady state. `run.equilibrium_stop.tol` is therefore a water
  depth (default `0.001` = 1 mm of water). The separate `water-max` / `water-rms` metric names are retired (all
  three metrics are water-based now; the old names map with a deprecation note). Raw head is still printed each
  cycle as a diagnostic.
- **`arp.runoff` (the Fill-Spill-Merge input carrier) is assembled additively.** It is zeroed once per step,
  then every contributor – the runoff-ratio channel, the exfiltration sink, and FSM's own ponded water – adds into
  it before the single FSM, replacing a fragile overwrite-vs-add scheme with an order-independent lifecycle.
  Byte-identical on the FSM tests (conservation closes to 0.0, MPI bit-identical); restores the additive
  pattern of the upstream FillSpillMerge.
- **FillSpillMerge now runs EVERY timestep (tight surface–subsurface coupling).** Previously FSM ran once per
  `maxiter` groundwater sub-steps; it now runs after every accepted step. This removes the coupling-interval
  (`maxiter` / `niter`) dependence of the marginal-lake / lakeshore equilibria – the free-surface "flicker" and
  the collector×FSM equilibrium divergence were both artifacts of *batching* FSM. `fsm_off` runs are
  byte-identical; `fsm_on` equilibria are now report-interval-independent (verified to 0.0 m), and FSM MPI
  consistency still holds. Affordable at ~4% wall single-node (FSM compute is microseconds; the driver for
  parallel FSM is memory at global scale, not compute – see `benchmark/esquibel/FSM_COST.md`). The four `fsm_on`
  golden references were regenerated to the new tight-coupled equilibria (fsm_evap0/1 +3.5 m, fsm_runoff/hi
  ~+40 m; below_ground / transient unchanged) – the N-independent answers, not a regression. This **supersedes
  the golden deltas quoted in the solver entry below**, which were the earlier Anderson+implicit intermediate.
  See `benchmark/FSM_EVERY_STEP_DESIGN.md`. The FillSpillMerge progress bar is silenced in the `wtm` library
  (`RICHDEM_NO_PROGRESS`) since it would otherwise spam once per step; the standalone `dephier.x` keeps it.
- **The default solver is now matrix-free Anderson** (was semi-implicit BDF2-on-V/Picard). Anderson is the
  robust production worker, carries the exact in-residual exfiltration constraint, and is bit-exact across MPI ranks;
  it is 1st-order-in-time (backward-Euler cc, the right choice for equilibrium). Opt into BDF2-on-V/Picard
  (large stable steps, 2nd-order) with `-wtm_bdf2_on_V`. Picard is retained as the cross-rank-deterministic
  **grounding reference** the golden tests hold Anderson against. Combined with the `runoff_collector` AUTO
  default (implicit surface exfiltration; explicit under `-wtm_dt_adaptive`), the golden references were
  regenerated. The old default is exactly reproducible with `runoff_collector legacy -wtm_bdf2_on_V` (verified
  bit-for-bit against the pre-flip goldens), so every golden delta is the intended change, not a regression:
  below_ground 4.37 m (solver order over the deliberately short 6-step run), fsm_evap0/1 10.0 m (band sink →
  implicit exfiltration constraint), fsm_runoff/hi 36.5/31.6 m max but 0.28 m mean (a few FSM routing-threshold cells
  flip), transient unchanged.
- **The mask-aware ghost boundary is now the default** (no flag needed). It applies Dirichlet `h = 0`
  (constant head) at ocean edges and land-slope Neumann (constant flux) at land edges, computed at the true
  domain edge, and replaces the legacy edge-padding (`setEdges(0)`). Behavior-neutral on ocean-ringed domains
  (where padding and the ghost BC coincide); it changes results only where real land meets a domain edge. The
  legacy sea-level-padding boundary is retained as a verification tool behind `-wtm_dev_padded_dirichlet`
  (which forces every edge to ocean `h = 0` and **fails loudly** unless the domain boundary is already all
  ocean, so it cannot silently discard edge land). See task #96 and `benchmark/BOUNDARY_CONDITIONS.md`.
- **The surface-water exfiltration clamp is now the default on every solver path**
  (`-wtm_surface_exfiltration_to_runoff`, on; disable with `-wtm_surface_exfiltration_to_runoff false`).
  It pins the water table at/below the surface and routes above-surface water to Fill-Spill-Merge (or to
  runoff when FSM is off), the physical Fan & Miguez-Macho behavior, so physical runs never leave water
  ponded above ground as a raised water table and never flicker at the free surface. Previously default-on
  only for the matrix-free Anderson path; now also on for the default Picard/Newton paths (a post-solve
  clamp there, complementing the in-residual taper-1 sink; the operator-consistent in-residual exfiltration
  `-wtm_direct_to_runoff` is task #100). Golden references were regenerated: the subsurface case is
  unchanged, and cases that generated above-surface water shifted (fsm cases up to ~9.4 m, the 4-cycle
  cold-start transient up to ~24.9 m as routing early surface water changes the trajectory).
- **Renamed the nonphysical developer switch `-wtm_allow_surface_ponding` to
  `-wtm_dev_allow_aboveground_water_columns`** (the `-wtm_dev_` prefix marks it developer/nonphysical at the
  point of use, and the new name says what it actually permits – vertical water columns standing above the land
  surface, not lakes). It still disables both runoff clamps and prints a warning; it is a
  testing/diagnostics-only regime (used by `tests/boundary_analytic` to reach the constant-transmissivity
  ponded-parabola solution), never a valid model configuration.
- **Snapshot output filenames now carry the simulated year.** Water-table rasters are written as
  `{outfile_prefix}{cycle:09}_{years}yr.tif` (was `{outfile_prefix}{cycle:09}.tif`), so each periodic
  snapshot is self-describing by simulated time – essential for transient runs, informative for spin-up
  progress. `years = cycles_done · maxiter · deltat / seconds_in_a_year` (a cycle spans a fixed
  `maxiter·deltat` even under adaptive dt). The zero-padded cycle stays the leading field, so any
  `glob(prefix + "*.tif")` + sort still orders by cycle (the golden suite is unaffected). Downstream
  analysis scripts that constructed the exact old name now glob for the final output.
- **Default surface-water / evaporation model is now the smooth transition** (surface-transition
  tapers 1–3 on). This replaces the hard `wtd = 0` ET↔open-water switch – which made FillSpillMerge
  lake formation rank-dependent (non-deterministic across MPI rank counts) and applied no phreatic ET –
  with a cross-rank-deterministic, 2nd-order-preserving transition, and it lets arid tables draw down
  physically (phreatic ET to an extinction depth). Recharge becomes the precip source with evaporation
  carried by the smooth `E_eff`, and runoff becomes `runoff_ratio · precip` (a split of the source).
  Golden references were regenerated. Disable per taper (e.g. `-wtm_evap_taper 0`) for the legacy
  behavior; see the tapers under _Added_.
- **The default solver is now the semi-implicit BDF2-on-V (Picard) path, for both run types; no PETSc
  solver flags are required on the command line.** Equilibrium reaches steady state in a handful of
  large, stable steps – Picard's Newton + GAMG solve has a nearly step-size-independent cost, so
  `deltat` can be raised by orders of magnitude (measured flat at ~28 SNES iterations from `deltat` = 1
  to 1000 yr on a real DEM). Transient gets genuine 2nd-order-in-time accuracy from the same solver.
  This **replaces the previous matrix-free Anderson default**, which – having no preconditioner – is
  stiffness-limited: it diverges once `deltat` is raised (so it cannot take the large equilibrium
  steps) and it under-converges on stiff transients. Anderson is retained as an opt-in, `-wtm_anderson`
  (faster per step at small `deltat`, bit-exact across ranks; for small-`deltat` / fast-science cases);
  explicit `-wtm_*` path flags and `-snes_*` options still take precedence. As an incidental win, the
  Picard default is cross-rank consistent to ~1e-9 even on the FSM-routing-threshold fixtures, so the
  golden tests no longer need the physical (mm–cm) tolerances the Anderson default required.
- **Conservative finite-volume flux discretization.** Corrects a longitude/latitude grid-spacing swap
  (the east–west and north–south fluxes had each been divided by the _other_ direction's spacing) and
  restores exact flux conservation across shared cell faces. This is a discretization-correctness fix;
  its numerical effect on results is quantified in `benchmark/REVIEW_NOTES_since_v2.0.1.md`.
  Golden references were regenerated. See `benchmark/GRID_CONVENTION.md`.
- **Recharge computation distributed across ranks** (previously serial on rank 0) where FillSpillMerge
  coupling permits; a warning is emitted for the configuration that must stay on the serial path
  (`infiltration_on` with FSM on).
- **CMake defaults to a Release build** when no build type is specified.

### Deprecated

- **Inputs padded with a ring of masked cells at elevation 0.** Older WTM inputs carried such a
  ring around the data. A masked cell is ocean, held at sea level, so the ring drains the land
  beside it; on Esquibel the cells along it stood up to 450 m below where a no-flow edge leaves
  them. The model now prints a deprecation warning at startup when land higher than 200 m touches
  a masked cell at elevation 0 that conducts water. Cut the domain along drainage divides and
  give the cells outside it `horizontal_ksat = 0`, which makes the edge a no-flow boundary
  (`benchmark/esquibel/divides`), or let the land reach the grid edge and choose
  `boundaries.land`. Real sea cliffs higher than 200 m also trip the warning; it changes nothing
  in the run.
- **`maxiter`** – no longer a coupling interval (FillSpillMerge runs every timestep). Superseded by
  `report_interval` (steps or a time). Still parsed and mapped to `report_interval` with a warning; removal is
  planned.
- **`cycles_to_save`** – superseded by `save_nreport_interval` (save a raster every K reports). Still parsed and
  mapped with a warning.

### Fixed
- **MPI ghost-cell bug** in the groundwater solve, with a dedicated ghost-cell validation test.
- **Integer division** that froze transient forcing at its start-time values.
- Water-budget diagnostics made **MPI-consistent** (owned-cells-only partials + scalar reduction).
- Picard post-equilibrium **false divergence** (a sensible default `-snes_atol`).
- **Anderson solver stall on steep real terrain** (`DIVERGED_MAX_IT` at the iteration cap; reported on a
  real DEM). The undamped Anderson path diverged on steep, heterogeneous topography; the Anderson
  (now opt-in, `-wtm_anderson`) path damps (`-snes_anderson_beta 0.5`), verified to converge on the
  Corsica DEM at 1–4 MPI ranks. The damping is the fix – a wider acceleration window also converges but
  adds per-iteration parallel reductions that the discontinuous FillSpillMerge routing amplifies into
  ~mm cross-rank differences, so m stays at 10.
- **Anderson near-convergence instability at large scale** (`DIVERGED_MAX_IT`; a cold ~139-million-cell
  equilibrium solve). Near convergence the Anderson residual-difference vectors go nearly linearly
  dependent, the least-squares mixing coefficients blow up, and the residual *reverses and oscillates*
  instead of settling. The fix is a **periodic history restart, now on by default for the Anderson path**
  (`-snes_anderson_restart_type periodic -snes_anderson_restart 20`): purging the history before it
  degenerates lets the solve converge (~40 iterations at 139M, robustly across periods 10–25). It is a
  **safe conditional default** – small grids converge in fewer than 20 iterations so the restart never
  fires (the full regression suite is byte-identical with it on), and only large / stiff runs engage it.
  Chosen over widening `m` (which converges but doubles the per-iteration reductions and reopens the
  cross-rank-consistency issue) and over the adaptive *difference* restart (which triggers on a residual
  rise that only occurs *at* the flail – too late). The instability is driven by high-latitude `cos(lat)`
  cell anisotropy, so it is a real property of large real-world domains, not just a test artifact.
  Disable with `-snes_anderson_restart_type none`. See `benchmark/esquibel/` sweeps.
- **Optional ρ-adaptive Anderson restart** (`-wtm_adaptive_restart`; **removed 2026-12-26, before any release:
  see "Removed"**): a *proactive* alternative to the
  fixed-period default that restarts Anderson's history when the convergence *rate* degrades
  (ρ = ‖F_k‖/‖F_{k-1}‖ → 1 – the flail precursor, which appears *before* the residual rises), restarting
  each phase from the best iterate. Because it triggers on the rate rather than a fixed count, it adapts
  to a flail arriving at an unknown iteration – robustness for scales beyond those tested (the road to
  global). Confirmed at 139M: converges, and slightly faster than the periodic default (~112 s vs ~140 s,
  by restarting only when needed). Off by default; tunable via `-wtm_ar_rho / _patience / _max_it /
  _max_restarts`. Robust finish: near equilibrium the Anderson step floors just above the relative step
  tolerance, so true convergence is never formally declared – the controller now returns the tracked best
  iterate (and a phase that diverges after a good iterate falls back to it, with a warning) instead of
  aborting once restarts are exhausted. Regression: `tests/adaptive_restart/`.

### Removed

- **BREAKING – the Anderson restart (`solver.anderson.restart`) is gone, and the `solver.anderson` section with
  it.** It was an optional loop around the groundwater solve, off by default, that restarted Anderson's history
  from the best iterate when the residual stopped falling fast enough (keys `enabled`, `rho`, `patience`, `max_it`,
  `max_restarts`). PETSc's own periodic restart, which clears the history every 20 iterations, is a different
  thing: it is the default and is unchanged. What was found:

  - It accepted steps whose solves had not converged. When no restart lowered the residual, the loop returned its
    best iterate marked converged, whatever the residual. On its own fixture under backward Euler the run stopped
    at cycle 17 on a motion of exactly 0, 1.188e-03 m of water from a 500-cycle reference; plain Anderson ends
    4.293e-06 m from it.
  - The cause is the rate test. The residual can rise in the first two iterations of a healthy solve; the test then
    restarts from the best iterate, which is the starting guess, and the next phase repeats the last.
  - Repaired so that it accepts only a converged solve, it reached the reference (7.756e-06 m) at a higher cost:
    2934 residual evaluations against 2467 for plain Anderson on that fixture, and 3415 against 3340 on
    `tests/variable_porosity`. It was cheaper only for single steps of 2.5 and 4 weeks on
    `tests/tolerance_independence` (27 against 35, and 39 against 50), and at 0.5, 1, and 1.1875 weeks it failed a
    solve that plain Anderson converges in 22 to 29.
  - Under TR-BDF2, the default integrator, it never ran; asking for it only dropped the per-solve water test.

  The repair is kept, unmerged, on branch `anderson-restart-repair` (012f5ae1) as the record. A config that states
  the block, with any value, is refused by name: delete the block. Where it said `enabled: false`, the run is
  unchanged. `tests/config_schema` holds the refusal (`RESTART`). `tests/adaptive_restart` is deleted with its
  subject; its plain Anderson control arm is covered by `tests/adaptive_water` and `tests/variable_porosity`.

- **BREAKING – five more `-wtm_*` flags are retired in favor of their config keys**, continuing the move
  to a single configuration surface. **27 of the 65 flags are now gone.**

  | retired flag | config key |
  |---|---|
  | `-wtm_land_boundary` | `boundaries.land` (`dirichlet` → `dirichlet_sea_level`) |
  | `-wtm_volume_storage` | `solver.storage: volume` |
  | `-wtm_dt_continuation` | `solver.dt_continuation`, implied by `solver.method: newton` |
  | `-wtm_picard` | `solver.method: picard` |
  | `-wtm_active_set` | `surface_water.collection.method: active_set` (the default) |

  Each was proved equivalent **before** removal rather than after: the flag route and the config route
  were run and required byte-identical. Passing any of them now aborts by name.

  **`-wtm_active_set` was not a synonym for its mode**, and that matters to anyone porting a script. As a
  flag it was an *orthogonal switch* that superseded whatever collector was configured; as a member of the
  `collection.method` enumeration it is one mode among six, mutually exclusive with the rest. "Active set
  AND a collector" is now unrepresentable rather than resolved by precedence – the intended end state, but
  a retired behavior rather than a renamed one. Two regression arms that tested the supersession were
  replaced rather than deleted: `tests/active_set` now asserts active_set *differs* from both plain
  collectors, and `tests/dt_sensitivity`'s positive control moved from the retired band sink to `implicit`.

- **BREAKING – the two alias flags are retired: `-wtm_extended_soil` and `-wtm_dev_active_set`.** Both
  were older spellings for something the config names directly, and both now abort by name rather than
  being honored with a deprecation notice – a deprecation warning is only useful while something still
  reads it. Use `surface_water.collection.method: extended_soil` and `: active_set` (the latter is the
  default). `-wtm_extended_soil` did more than alias: it *selected* the mode when no method was
  configured, and a configured method superseded it with a warning; both halves go with the flag, so the
  mode is now set only where it is resolved. Two error messages that told you to "remove
  `-wtm_extended_soil`" – the `-wtm_Tbar` and `-wtm_kirchhoff` guards – now name the config key instead.
  With this, the ALIAS category is empty and **22 of the 65 originally classified flags are retired**.

- **BREAKING – the taper-1 sub-surface band sink is retired**, together with
  `surface_water.collection.method: legacy`, the flags `-wtm_surface_sink`, `-wtm_direct_to_runoff` and
  `-wtm_surface_exfiltration_to_runoff`, the `-wtm_fringe_*` capillary-fringe knobs, and the whole
  `surface_water.collection.sink` config section. Fork issue #7, now closed.

  The sink held the water table in a band *below* the land surface so that no cell ever crossed
  `wtd = 0`, buying 2nd-order time accuracy by **dodging** the free boundary rather than solving it. Its
  band width is `2·qmax·dt` and that dt-scaling is intrinsic – a fixed width overshoots for a rate-capped
  smooth sink – so its equilibrium water table moved with the time step: a plateau interior at **−1.56 m**
  at `dt` = 1 yr against **−0.79 m** at `dt` = 0.25 yr, while the pure groundwater solve is dt-independent
  to six decimals. That also disqualified it as an accuracy diagnostic, since second-order convergence
  toward a dt-dependent target measures nothing.

  Its niche – a differentiable tangent letting Picard and Newton cross the surface – is filled by
  `collection.method: active_set`, the primal-dual active-set / semismooth treatment of
  `wtd ≤ 0 ⊥ seepage ≥ 0` that issue #7 itself prescribed as the way to "let the taper go for good". That
  is the default, and the pin is in the analytic Newton Jacobian.

  **Two things went differently from the plan in that issue**, and both are recorded there. The
  replacement is `active_set`, **not** `implicit`: #7 called `implicit` the dt-independent exact face, but
  its retained head is itself ~linear in `dt` (**1.97 / 0.68 / 0.34 m** at `dt` = 1, 1/3, 1/6 week, FSM
  off), and with FSM on the *lake count* moves with `dt` – so that swap would have traded one
  dt-dependence for another. And it was **not** the golden regold the issue and the source comment both
  predicted: golden configs select no collector, so they already resolved to the default and the selector
  had been forcing the sink off for them.

  `legacy` was removed only after it was shown to have no content left: with the sink off it collapsed
  **exactly** onto the modes it wrapped (`legacy` + flag == `explicit` / `implicit`, `max|Δ| = 0.000e+00`,
  zero cells differing), and `budget_closure`'s two `legacy` arms had become bit-identical duplicates of
  their `explicit` counterparts, so they were deleted rather than kept as coverage.

  **Upgrading:** replace `collection.method: legacy` with `explicit` or `implicit` – or leave the key out
  and take the `active_set` default, which is the recommended choice. All the removed keys and flags now
  abort by name rather than being silently ignored.

  `tests/taper` studies A and B, written to validate the sink, were **re-pointed at `active_set`** rather
  than deleted: they assert properties rather than values – cross-rank determinism swept through
  `owe = precip`, monotonicity, and a pond forming with a cross-rank-identical shoreline – and those
  invariants matter more under an enforcement that sits *on* the crossing than under a taper that never
  engaged it. `benchmark/SURFACE_SINK_DESIGN.md` is kept as the record of the mechanism and its
  mathematics.


- **`evap_mode` is no longer a config key.** The member is frozen at 0 and is consulted only with the
  evaporation taper switched off, so the key could not express what it named. `tests/emit_config.sh`
  drops it. Note for anyone comparing against older runs: two benchmark arms that differed only by
  `evap_mode` were emitting byte-identical configs, so any "these agree" conclusion drawn from that pair
  was reading one measurement twice.


- **Seventeen `-wtm_*` flags, replaced by config keys.** Each setting is now parsed from the config,
  schema-checked, and read directly by its consumer. Passing a removed flag aborts by name (see the
  unconsumed-flag check above), so a stale script fails loudly rather than silently taking a default:

  | removed flag | config key |
  |---|---|
  | `-wtm_eq_tol` | `run.equilibrium_stop.tol` |
  | `-wtm_eq_metric` | `run.equilibrium_stop.metric` |
  | `-wtm_eq_frac` | `run.equilibrium_stop.frac` |
  | `-wtm_dt_adaptive` | `solver.adaptive_dt` |
  | `-wtm_dt_tol` | `solver.water_volume_timestep_error_tol` |
  | `-wtm_dtc_dt_max` | `solver.dt_max` |
  | `-wtm_Tbar` | `solver.t_bar` |
  | `-wtm_T_bedrock` | `transmissivity.additive_background_transmissivity` |
  | `-wtm_evap_taper_wtdc` | `evaporation.et_sigmoid.wtd_center` |
  | `-wtm_evap_taper_s` | `evaporation.et_sigmoid.logistic_width` |
  | `-wtm_extinction_depth` | `evaporation.extinction_depth` |
  | `-wtm_surface_sink_qmax` | `surface_water.collection.sink.qmax` |
  | `-wtm_surface_sink_width` | `surface_water.collection.sink.width` |
  | `-wtm_fringe_source` | `surface_water.collection.sink.fringe_source` |
  | `-wtm_fringe_cap` | `surface_water.collection.sink.fringe_cap` |
  | `-wtm_fringe_ksat_coef` | `surface_water.collection.sink.fringe_ksat_coef` |
  | `-wtm_fringe_length` | `surface_water.collection.sink.fringe_length` |

  Motivation beyond tidiness: while a setting lived only in PETSc's options database it was in no
  `Parameters` field and no resolved-configuration line, so a CLI flag that discarded a configured value
  left no trace anywhere. `benchmark/CONFIG_FLAG_COVERAGE.md` classifies all 65 `-wtm_*` flags and
  records which remain and why.

- The `-wtm_const_storativity` diagnostic path.

[Unreleased]: https://github.com/KCallaghan/WTM/compare/v2.0.1...HEAD
