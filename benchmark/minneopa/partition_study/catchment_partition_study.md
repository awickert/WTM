(2026-12-26: 'the lake walk' / 'the walk' here is the extended FSM; files renamed: lake_network.hpp
-> extended_fsm.hpp, lake_path.hpp -> extended_fsm_one_lake.hpp, lake_parts.hpp ->
extended_fsm_parts.hpp, extended_fsm.hpp -> fsm_on_cells.hpp; tags WALKTIME -> EFSMTIME, UNITWORK ->
EFSMUNIT.)
(and later on 2026-12-26, 'walk' being FillSpillMerge's alone: LakeWalkTiming, LakeWalkSpace,
LakeWalkCheck, LakeWalkBeside -> ExtendedFsmTiming, ExtendedFsmSpace, ExtendedFsmCheck,
ExtendedFsmBeside; extended_fsm_walk -> extended_fsm_events; lake_walk_follows ->
extended_fsm_follows; RANKTIME walk= -> efsm=; LAKEREACH walks= -> calls=; 'N lake walks' ->
'N extended FSM calls'; 'LAKE WALK' -> 'EXTENDED FSM'; WTM_WALK_BESIDE -> WTM_EFSM_BESIDE;
WTM_TRACE_WALK_LEDGER -> WTM_TRACE_EFSM_LEDGER; WALKLEDGER, WALKHELD -> EFSMLEDGER, EFSMHELD.)

STATUS: COMPLETE (2026-12-24)

Reading order: Part 5 (verdict) can be read alone. Part 1 is the code, Part 2 PETSc, Part 3 other models, Part 4 the reasoning from WTM's own measurements (Part 4 was written before 2 and 3 and stands before them in the file).

# Could WTM split groundwater and lakes together by catchment instead of by rectangle? A feasibility study

Read-only study. Nothing in the repository was edited, built, or run.

## Log of sources checked (appended as I go)

Code read (repository at branch bdf2-adaptive-dt, HEAD 81700d5; nothing changed):
- src/CreateSNES.cpp:1-60 (DMDA creation, SNES type)
- src/dmda_gather.hpp:1-131 (whole file: the gather between the grid and rank 0)
- src/DMDA_array_pack.hpp:1-81, src/DMDA_array_pack.cpp (grep)
- src/lake_parts.hpp:1-359 (whole file)
- src/transient_groundwater.cpp: function list; FormFunctionLocal 3391-3935 (skimmed by grep on loops, array access, lake and MPI calls); greps over the whole file
- src/WTM.cpp, src/restart.hpp, src/lake_network.hpp, src/ArrayPack.hpp, src/dephier.hpp: greps only (not read in full)
- benchmark/minneopa/results.txt: header 1-30; section 40 (1460-1515); section 46 (1986-2110, 2190-2240, 2300-2524)
- benchmark/minneopa/cells_by_rank.py:1-25 (docstring)
- benchmark/DISTRIBUTED_ARP_DESIGN.md:1-40
- BUILD_HPC.md, CMakeLists.txt (PETSc version lines)
- git branch list; `git log land-balanced-ranks` (the branch exists; its tip is the same commit as this branch, so no lx/ly code was there to read)
Dead ends in the code search: no file other than those above creates or reshapes the DMDA; no use of DMPlex, PetscSF, DMShell or ISLocalToGlobalMapping anywhere in src/.
Web sources: collected by two research passes into the sibling files petsc_options_sources.md and other_models_sources.md in this directory (each lists every source checked, dead ends included); the URLs used are repeated in Parts 2 and 3 below.

---

## Part 1. What the code assumes today (READ, with file:line)

**How the grid is made.** One call: `DMDACreate2d(..., DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DMDA_STENCIL_STAR, ncells_x, ncells_y, PETSC_DECIDE, PETSC_DECIDE, 1, 1, nullptr, nullptr, &da)` at src/CreateSNES.cpp:13-26. In words: a 2D regular grid, a star (5-point) stencil one cell wide, one unknown per cell, PETSc chooses the number of columns and rows of rectangles, and the two `nullptr` are the widths of those columns and rows (lx, ly), left to PETSc. The solver is attached to the grid with `SNESSetDM` (CreateSNES.cpp:35) and its type is set to Anderson mixing (CreateSNES.cpp:40).

**The whole bounding box is in the vectors.** Cells outside the watershed (mask == 0) are unknowns like any other; their residual is the identity (a fixed head), src/transient_groundwater.cpp:3522 onward ("if (my_mask[j][i] == 0)"). So option (e) of the question, "DMDA plus inactive cells", is what runs now. On Minneopa 321,763 of 1296 x 576 = 746,496 cells are land (results.txt:2 and 2417): 43 %.

**How much code speaks (i, j).** Counts by grep over src/ (tests left out where said):

| What | Count | Where |
|---|---|---|
| `DMDAVecGetArray` / `...Read` calls | 190 + 13 | almost all in transient_groundwater.cpp and WTM.cpp |
| lines with a `[j][i]`-style access | 251 in transient_groundwater.cpp, 74 in WTM.cpp, 4 in DMDA_array_pack.cpp, 1 in coupling_snapshot.hpp | |
| loops over a rank's rectangle (xs, ys, gxs, gys) | 68 in transient_groundwater.cpp, 34 in WTM.cpp, 2 in DMDA_array_pack.cpp | |
| lines naming a DMDA or DM call | 346 in transient_groundwater.cpp, 88 in WTM.cpp, 29 + 21 in DMDA_array_pack, 15 in dmda_gather.hpp, 10 + 5 in CreateSNES, 3 in lake_parts.hpp | |
| ghost updates (`DMGlobalToLocalBegin`) | 8 | DMDA_array_pack.cpp:65-69, WTM.cpp:2139 and 4372, transient_groundwater.cpp:671, 2049, 4353 |
| matrix entries by grid stencil (`MatSetValuesStencil`, `MatZeroRowsColumnsStencil`) | 10 + 3 | transient_groundwater.cpp:3997-4129 (Newton Jacobian), 4421-4510 (Picard operator); not on the default Anderson path |

The two files that hold nearly all of it are 4,535 and 4,413 lines of the 27,016 in src/ (tests and vendored code included in that total).

**The residual** (`FormFunctionLocal`, transient_groundwater.cpp:3391-3900) is registered through `DMDASNESSetFunctionLocal` (2071), which hands it a rectangle (`DMDALocalInfo`) and 2D arrays. It (1) fills 1/T over the rectangle plus its ghost ring (3499-3500), (2) loops over the owned rectangle (3518-3519) reading the four neighbors as `[j±1][i]`, `[j][i±1]`, and testing the map edge with the global sizes `info->mx/my` (3545), (3) then, for lakes, restores the arrays, calls `LakeParts::to_local` five times, walks the lakes, calls `from_local` three times, and loops over the rectangle once more to write the lake cells' residuals (3774-3840). Geometry that varies with latitude is held per cell in vectors (`geom_ew_vec`, `geom_jp1_vec`, `geom_jm1_vec`, 3411-3413), not computed from j inside the loop: that part does not depend on the rectangle.

**Rasters in and out, and restart.** These do not touch the rectangles directly. Everything passes through one small class, `DMDAFullGridGather` (src/dmda_gather.hpp, 131 lines): a field goes between the distributed vector and a full row-major array on rank 0 (`index = j*Mx + i`) using the DMDA's "natural ordering" (`DMDAGlobalToNatural`, `DMDANaturalToGlobal`, dmda_gather.hpp:93-109). It has 15 `scatterFromZero` and 8 `gatherToZero` call sites outside itself and the tests (grep). GDAL reading and writing, the restart file (src/restart.hpp: a multi-band GeoTIFF written from full arrays), and the serial depression hierarchy all work on those rank-0 arrays. INFERENCE: any layout that can say "natural cell number c lives at global number g" can supply the same class; I/O and restart would not need to change beyond it.

**The lake code is already nearly free of the rectangles.** `LakeParts` (src/lake_parts.hpp) names lake cells by natural grid index (`needed`, line 48), and moves fields with one general `VecScatter` built from an index list (lines 273-282). It uses the DMDA in exactly two places: `rank_of(c)`, which finds a cell's rank from the rectangles' widths (lines 83-94), and `DMDAGetAO` (line 274), which turns natural numbers into PETSc's global numbers. `cells_at_home` (line 55, counted at 269-270) is how many of a rank's lake cells are also its own grid cells. The walk itself (src/lake_network.hpp, 2,596 lines) has no PETSc or grid call that my grep found; ranks talk through `LakeParts::exchange` (lines 306-354), plain MPI along overflow links. INFERENCE: with an arbitrary owner per grid cell, `LakeParts` needs a new `rank_of` and a new natural-to-global map and nothing else.

**What is serial whatever the partition.** The depression hierarchy is built on rank 0 from full-grid arrays (lake_parts.hpp:16-17, 32; DISTRIBUTED_ARP_DESIGN.md section 2). The full-grid arrays of `ArrayPack` are the memory limit that note describes (34 arrays; about 26 GB a rank at 141 million cells when replicated). A partition by catchment does not touch either.

**Summary of Part 1.** The tie to the DMDA is wide but shallow in kind: it is the same three idioms (get a 2D array, loop a rectangle, read `[j±1][i±1]`) repeated a few hundred times in two files, plus one gather class and two calls in the lake code. Nothing in the numerical method needs a rectangle. What needs it is the way the loops are written.


---

## Part 4. The physics and the algorithm, reasoned from this code and its measurements

(Written before Parts 2 and 3 because it rests only on the repository. Every number is copied from benchmark/minneopa/results.txt with its line; everything marked INFERENCE is mine and unmeasured.)

### 4.1 What an evaluation of the residual costs today, and what a rank waits for (READ)

The traced Minneopa case (30 m, 1296 x 576 cells, 321,763 land; 16 ranks as 4 x 4 rectangles; catchment owners for the lakes; results.txt:2306-2384):

- The pass over a rank's cells costs in proportion to its LAND cells: 438.8 s per million land cells over the run, plus 1.55 s for a rectangle with no land (line 2383; correlation 0.9987, line 2364).
- The fullest rectangle holds 2.32 times the mean number of land cells (line 2384). Every rank waits for it: "THE UNEVEN PASS COSTS 12 s OF THE 46 s" of an evaluation summed over the run (line 2357), the slowest pass being 22.3 s against a mean of 10.4 s.
- The lake walk then takes 14.2 s, and bringing the lake fields in and back 6.2 s and 2.4 s (lines 2355-2356). Under catchment owners most lake cells are on other ranks' rectangles, and that movement is the price: 6.2 + 2.4 s against 2.9 + 1.1 s under the default owners (lines 2505-2506).
- The walk is bounded below by one chain of lake units that must be walked one after another whatever rank holds them: 9.6 to 9.7 s of the units' 48 to 50 s (lines 2208-2212). "no order and no other spreading of the units takes more than 1.9 s of it" under catchment owners.
- The exchange between ranks in the walk is waiting, not traffic: 94.6 % to 98.9 % of it; packing, sending, receiving and unpacking are 0.95 and 1.37 s summed over all 16 ranks (lines 2086-2087).
- On a shared node the same binary and input ran in 41.9 s and in 409.2 s (lines 2461-2462), and the lost time sits where ranks meet (the solver's reductions as much as the lakes), "while each rank computes as fast as ever" (lines 2495-2500). Why is not known (line 2500).

### 4.2 What a joint catchment partition would change, item by item (INFERENCE unless a line is cited)

**(a) Load balance of the pass over the cells: gain, but most of it is available without leaving rectangles.** A partition with a free owner per cell can give every rank the same number of land cells exactly, so the 2.32 becomes 1.0. But the count already in results.txt (lines 2386-2431) shows what rectangles with chosen widths reach: on 16 ranks 1.20 (2 columns by 8 rows) or 1.02 to 1.04 (16 strips); on 64 ranks 1.06 to 1.17 as strips, 1.27 to 1.40 as 2 by 32, and no better than about 1.9 for any squarer arrangement. So of the 12 s lost to the uneven pass on 16 ranks, rectangles by land would recover roughly 10 to 11 s (my arithmetic: a slowest pass of 1.20 x 10.4 = 12.5 s or 1.04 x 10.4 = 10.8 s in place of 22.3 s; not measured, and line 2512 says so too), leaving 0.4 to 2 s for a free partition to add. The reason squarer arrangements fail on 64 ranks is not the rectangle. It is that DMDA's rectangles must form a grid of columns and rows (every cut runs across the whole domain), which a mask like a watershed defeats. Rectangles cut one inside another (recursive bisection, each rank still one rectangle) would not have that limit; DMDA cannot make them (Part 2).

**(b) Dead cells in the vectors: a real, bounded gain.** Today 57 % of Minneopa's unknowns are outside the watershed. They cost little in the residual (the 1.55 s intercept a rank, against 439 s per million land cells), but Anderson mixing does its vector arithmetic (10 stored pairs of vectors, dot products, sums) over every entry, land or not. A layout that numbers only land cells shrinks that work by the land fraction. This gain belongs to "number only the land cells", not to "catchment shapes": any land-only layout has it. Its size in seconds is NOT in results.txt as a separate line that I found ("solver" in section 40 is 5.8 to 7.3 s a rank of about 110 s on 16 ranks, lines 1484-1487, and it holds waiting as well as arithmetic).

**(c) Lake cells at home: gain.** If the rank that walks a lake unit also owns its grid cells, the five fields in and three back stop crossing ranks. Upper bound from the measurements: the difference between the two owner rules, (6.2 + 2.4) - (2.9 + 1.1) = 4.6 s of a 90 s run (lines 2505-2506), and at most the whole 8.6 s. A caution from lines 2353-2355: the per-rank timer called `lake_in` is mostly not movement at all but ranks that finished their cells early waiting for the slowest rank; that part belongs to (a). The 6.2 s above is counted after the last rank's pass has ended, so it does not hold that wait.

**(d) The groundwater's rank boundaries get longer: a loss, probably a small one.** The water table does not respect surface divides, so every cell on a divide has a neighbor on another rank and the divide becomes a ghost boundary. Divides are long and crooked, so a catchment-shaped region has more boundary cells for its area than a rectangle, and it touches more neighbor ranks (a rectangle in a grid touches at most 4 for a star stencil). What that costs in this model is bounded by what ghost traffic costs now, and the trace says traffic is small beside waiting (4.1: about 1 s of packing and sending over all ranks in the walk). For a 4 x 4 cut of this grid a rectangle is 324 x 144 cells with a ghost ring of 936 cells, 2 % of its 46,656 (my arithmetic). Even a boundary five times longer would be 10 % of a rank's cells in the ghost ring. So I expect the longer boundary to matter less than (a) to (c), with one exception: each extra neighbor rank is one more point where a rank can be made to wait, and on a shared node waiting, not traffic, is where runs lost their time (4.1, last item). This is the item the offline count in Part 5 is for. I have no measurement of it.

**(e) Indirect addressing: a loss in the pass over the cells.** With rectangles the four neighbors of a cell are found by adding or subtracting one from an index. With a free owner per cell they are found through a stored list (four integers a cell), and the cells of a rank are no longer in grid order unless care is taken. The pass is the largest single item (10.4 s mean a rank of about 45 s of residual). What indirect addressing costs for a stencil this small is a question for Part 2; if it were 20 to 50 % of the pass it would cancel (b) and (c).

**(f) The chain of lake units: no change.** 9.6 s whatever rank holds what (lines 2208-2212). A joint partition does not shorten a chain; only cheaper units do (lines 2516-2518).

**(g) One owner map must now balance two different loads: a loss of freedom.** The pass follows land cells. The walk follows lake events, and it is very uneven: the busiest rank's units take 7 times the mean rank's on 16 ranks and 13 times on 64 under catchment owners (lines 1510-1513), while "the units could be spread to within one unit of even". Today the two can be balanced separately, because a lake unit's owner is independent of where its cells lie; the price is the field movement of (c). A joint partition ties them: giving a rank a heavy lake unit also gives it that unit's land cells. Graph partitioners can balance two weights at once (Part 2), but always at some cost to both and to the boundary. And lake work changes during a run (dry start against saturated start), while a grid partition is fixed once.

**(h) The convergence of the solve: no change on the default path.** Anderson mixing sees only vectors and residuals (Part 2), so the partition shape cannot change its iteration count except through the order of floating-point sums. That order already matters to this model's reproducibility across rank counts (the note at CreateSNES.cpp:43-49 on why m = 10 was chosen), so a new partition means re-baselining the golden tests, and "same answer at any rank count" would be to tolerance, as now. On the optional Newton path a preconditioner built per rank (block Jacobi, additive Schwarz) WOULD see the shape.

**(i) What it does not touch.** The serial depression hierarchy on rank 0, and the full-grid arrays behind it (Part 1). For continental grids those limits come first.

### 4.3 The middle paths

1. **Rectangles by land for the groundwater, lake units by catchment or by measured work: nearly what exists.** The first half is the lx/ly work now being built; the second is `dev.lake_owners` plus the "by measured work" step named at results.txt:1513-1514. It takes (a) almost whole, keeps (g)'s freedom, gives up (b) and (c).
2. **Number only the land cells, keep rectangles as the shape.** Each rank owns one rectangle (from recursive bisection by land cells, so not tied to a grid of columns and rows) and stores only its land cells. Takes (a) whole and (b) whole; keeps boundaries short and neighbors few; pays (e) unless the rank keeps a dense local rectangle to index (then no (e), and only Anderson's vectors are compressed). Needs the same new plumbing as a free partition (Part 2, option d), so it is the same size of work with a safer shape.
3. **Coarse blocks given to ranks by a graph partitioner.** Cut the grid into blocks of, say, 32 x 32 cells; drop blocks with no land; make a small graph of blocks (weights: land cells, and lake work; edges: shared sides and overflow links); partition it. A rank's region is a union of blocks that approximates catchments, with staircase boundaries much shorter than divides, and structured indexing inside each block. PETSc has no ready-made object for a union of blocks (Part 2); it would again sit on the plumbing of option d. This is the shape to test first in the offline count, because it brackets the other two: block size 1 is the free partition, one block a rank is the rectangle.


---

## Part 3. What other models do (READ from papers and manuals; collected by a research pass)

Every claim here has its URL and a verbatim quote in `other_models_sources.md` beside this file (240 lines, with dead ends), and the papers are in `other_models_dl/`. I checked the quotes marked CHECKED myself against the downloaded PDFs (pdftotext and grep); the others are relayed and marked RELAYED.

**The one measured comparison for a groundwater solve says: catchment partitions are equal or slower, and the reason is load balance.**

- **GLOBGM** (Verkaik et al. 2024, a parallel MODFLOW groundwater model at 30 arcsec, global; https://gmd.copernicus.org/articles/17/275/2024/gmd-17-275-2024.pdf). Inside each continental model they compared a graph partition of the cells (METIS) with a graph partition of HydroBASINS catchments. CHECKED: "In general, area-based partitioning with catchments results in an insurmountable load imbalance, depending on several factors." CHECKED: with small catchments (Pfafstetter level 8) the target performance was reached, level 6 "slightly below", and level 5 gave "about three-quarters of the target performance". RELAYED: the cell partition's imbalance was at most 1.0001. CHECKED: their reason for trying catchments was not groundwater speed: "choosing catchment boundaries simplifies a future parallel coupling to surface water routing modules". That coupling was not run.
- **Netherlands Hydrological Instrument** (Verkaik et al. 2021; https://repository.tudelft.nl/file/File_cdf15dd7-0788-4ac2-a5be-15492bce4360). Rectangles cut by weights (recursive bisection). RELAYED: on their irregular example the imbalance is 1.68 with uniform rectangles and 1.00 with weighted bisection. CHECKED, and the closest thing in print to Part 4 item (g): groundwater and the unsaturated-zone model were made to share one partition, and "~45% of the run time is spent on waiting when using 64 cores"; "we assumed that the groundwater and SVAT/UZST model components share the same partitions resulting in insoluble load imbalance when using many processor cores." Their proposed improvement is to DEcouple the partitions of the components.

**Structured-grid subsurface codes keep rectangles and carry the dead cells.**

- **ParFlow**: equal boxes (Process.Topology P, Q, R). RELAYED: inactive cells "are stored in the solution vector but not included in the solution" (Kuffour et al. 2020, https://gmd.copernicus.org/articles/13/1373/2020/gmd-13-1373-2020.pdf); the mask is handled in the preconditioner ("PFMGOctree can be more efficient for problems with large numbers of inactive cells", ParFlow manual). The p4est version (Burstedde et al. 2018, https://arxiv.org/pdf/1702.06898) reorders equal subgrids along a space-filling curve; RELAYED: it reports nothing on masked or empty regions. Kollet et al. 2010: full text not found.
- **PFLOTRAN**: PETSc DMDA for structured grids (https://www.osti.gov/servlets/purl/936538). RELAYED: a 2008 developer talk lists "Inactive cells at river boundary and above ground surface (10-15%)" among the reasons a Hanford run scaled poorly; no measured cost or fix. Its unstructured path with ParMETIS: not sourced.
- **SERGHEI** (shallow water on a raster, https://gmd.copernicus.org/articles/16/977/2023/gmd-16-977-2023.pdf): equal rectangles; RELAYED: an oblique valley makes decompositions "inefficient, as many regions have no computational load". The same complaint as results.txt section 46(f).
- **Amanzi-ATS**: unstructured meshes made to fit the watershed, so no mask; default partitioner is Zoltan's coordinate bisection in map view, which keeps columns together; graph partitioners are options. No scaling comparison of partitions found.
- **HydroGeoSphere**: threads (OpenMP), not MPI regions. Not a comparison for this question.

**Routing codes do partition by catchment, and balance is their recurring trouble too.**

- **RAPID** (David et al. 2015, https://escholarship.org/content/qt8q8918w6/qt8q8918w6.pdf). CHECKED: "an attempt at using a classic domain decomposition based on topographic divides failed to provide balanced subbasins". They sort reaches by path length and cut equal counts instead.
- **mizuRoute**: tributary basins spread over tasks, the main stem waits for all of them on one task (RELAYED from its technical note). The same shape as WTM's chain of lake units.
- **A basin-per-rank flood model** (Villa Real et al. 2014, https://lucasvr.gobolinux.org/publications/2014-HiPC-IFM.pdf): RELAYED: speedup flattened at 8 processors because four large basins dominate; inside a basin they cut rectangles, CHECKED: "The tiles are constructed so as to have nearly equal number of valid grid points."
- **tRIBS** (https://www.osti.gov/servlets/purl/1258382): the one case found where subsurface exchange entered the partition: sub-basins as units, a graph partitioner with several constraints at once ("node count, stream reach network connectivity and subsurface flux network connectivity is shown to increase scalability", RELAYED). It exchanges boundary fluxes between sub-basins; it is not one implicit solve over the whole grid.
- **von Ramm et al. 2019** (https://www.iccs-meeting.org/archive/iccs2019/papers/115360197.pdf), routing on a masked regular grid: CHECKED: graph-based methods "can distribute the computational load of the application almost as efficiently as coordinatebased methods, while ... significantly reduce communication overhead." A cost model, not timed runs, and routing only.
- WRF-Hydro: rectangles with halos. CaMa-Flood, LISFLOOD, LISFLOOD-FP, DHSVM, SUMMA, HydroBlocks, TRITON, HiPIMS: not found.

**Ocean models on a land-masked regular grid are the closest relatives of a watershed in a bounding box, and they settled on small blocks, not on free shapes.**

- **POP** (Dennis 2007, https://www.cecs.uci.edu/~papers/ipdps07/pdfs/IPDPS-1569010963-paper-2.pdf): cut the grid into small blocks, drop the all-land blocks, string the rest on a space-filling curve, cut the curve into equal work. CHECKED: "the computational load imbalance ... is, as expected, significantly reduced from 48% to ∼5%". RELAYED: a general graph partitioner was tried and rejected for imbalance when there are few blocks a processor.
- **NEMO**: equal rectangles with the land-only ones removed.
- **MPAS-Ocean** (unstructured, METIS; Sarje et al. 2015, https://www.osti.gov/servlets/purl/1407282). CHECKED: with a plain graph partition "the computation and communication times vary by 75% and 42%, respectively, showing a high imbalance", because irregular parts have halos of different sizes. A warning for Part 4 item (d): equal cells is not equal work once the parts are irregular.

**Answer to "do catchment-shaped partitions help the subsurface solve, or only the routing?"** No source found shows them helping an implicit, laterally coupled groundwater solve. The measured case (GLOBGM) found them equal at best. They are used for routing, where flow is one-way and a divide really is a boundary nothing crosses, and for convenience of coupling.


---

## Part 2. What PETSc offers for a non-rectangular partition of a regular grid

Sources: every statement marked READ has its URL and verbatim quote in `petsc_options_sources.md` beside this file (258 lines; mailing-list copies in `ml_pages/`, manual pages in `petsc_pages/`). That file was written by a research pass; I read all of it and relay it here. I did not re-open the web pages myself, so treat quotes as RELAYED from that file.

**Version.** The cluster builds against PETSc 3.24.5 (BUILD_HPC.md:23, 54); CMake asks for 3.17.1 or later (CMakeLists.txt:43). petsc.org/release now documents 3.26.2, so each feature below was checked in the 3.24.0 source headers and, for the main pages, in the 3.24 manual pages at web.cels.anl.gov/projects/petsc/vault/petsc-3.24/docs/. All features named below exist in 3.24 unless said otherwise. Two things do NOT: `DMPlexReorderCellListByCurve` (added in 3.26), and the extra communicator argument of `DMPlexFilter` (added in 3.25).

**One fact that frames everything (READ, PetscLayout manual page):** a PETSc vector always gives each rank one unbroken run of global numbers ("The first MPI process ... owns the first n0 entries of the vector, the second MPI process the next n1 entries"). So "an arbitrary owner per cell" never means a special kind of vector. It means RENUMBERING the cells so that each rank's cells are consecutive, and keeping a map between the grid's own numbering and that one. The PETSc manual describes exactly this recipe for user-managed grids (owner per node, `ISPartitioningToNumbering`, an `AO` map, then ghost scatters; manual chapter on matrices, "Partitioning").

**Does the Anderson solver care? No (READ).** `SNESANDERSON` and `SNESNGMRES` store past solutions and residuals as vectors and ignore any Jacobian; in the 3.24.0 source the only DM call is a fallback that creates the solution vector when none was given. `SNESSetFunction` takes a plain vector and a callback; `SNESSetDM` sets a DM that "may be used". A tested PETSc tutorial (src/snes/tutorials/ex10d/ex10.c) runs SNES on a self-managed unstructured grid with no DM. Not found: any PETSc statement about Anderson and parallel layout specifically. INFERENCE: the iteration is the same up to the order of floating-point sums.

### (a) DMDA with chosen column and row widths (the baseline, being built)
- READ: `DMDACreate2d` takes `m`, `n`, `lx[]`, `ly[]` and nothing else about ownership; "each process stores a non-overlapping rectangular ... portion of the grid points". No owner per cell.
- The rectangles form a grid of columns and rows: every cut runs across the whole domain. That, not the rectangle, is what leaves 64 ranks unbalanced on Minneopa (Part 4, item a).
- READ, the PETSc developers on exactly this complaint (a structured finite-volume code whose rank 2 was all solid; petsc-users, October 2015, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg26848.html and replies): does DMDA support several blocks? Barry Smith: "No". Is there a simple way to switch to DMPlex without changing the loops? "No", and "DMDA is for simple structured grids."

### (e) DMDA plus inactive cells (what WTM does now)
- READ: the developers' standing advice for masked cells: "just put the identity into the rows you do not use on the full cube. It will not hurt scalability or convergence" (Knepley, 2013, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg19265.html). A "PetscSection on top of DMDA" that would have dropped the masked cells was started and, by 2015, "not maintained or consistent" (msg25081). So there is no supported way to remove dead cells from a DMDA.
- What is lost: balance (a rank whose rectangle is mostly mask has little to do) and the vector arithmetic over dead entries. What is kept: everything else.

### (b) DMPlex (PETSc's unstructured mesh)
- Arbitrary owner per cell: YES (READ). Two routes: each rank hands PETSc the cells it owns (`DMPlexCreateFromCellListParallelPetsc`), or a "shell" partitioner is given the list of cells for each rank (`PetscPartitionerShellSetPartition`, with a tested example in src/dm/impls/plex/tests/ex12.c). Knepley confirmed the explicit route on the list in December 2025 (msg49690). Graph partitioners are available as types `parmetis`, `ptscotch`, `chaco`, `simple`, `gather`, and `multistage` (new in 3.24); cell weights go in through a section, with the option `-petscpartitioner_use_vertex_weights`. Balancing two weights at once (land cells and lake work) through this interface: not found.
- A masked regular grid: YES (READ): a box mesh of quadrilaterals (`DMPlexCreateBoxMesh`), a label on the land cells, `DMPlexFilter`. In 3.24 `DMPlexFilter` has the older argument list.
- Finite volumes and ghosts (READ): the parallel ghost layer is the `overlap` argument of `DMPlexDistribute`; adjacency "FVM" couples cells only across faces, which is the 5-point stencil. PETSc's own finite-volume example (src/ts/tutorials/ex11.c) is a different kind of problem (hyperbolic, with TS); WTM's residual would be hand-written over each cell's faces.
- What is lost (READ where quoted): "you have to work harder to get structured variable access, which DMDA has automatically" (Knepley, March 2026, msg49837); "The largest potential advantage of DMDA is likely the possibility of easily using geometric multigrid ... the simplicity of your code" (Smith, 2023, msg46551); for matrix-free work, which WTM's Anderson path is in effect, "Right now, Plex is slow there" (Knepley, 2023, msg46561; he was speaking of finite-element operators, not of a hand-written loop). On a 2015 request like this one: "I think it will be slower than DMDA" (msg26866). Memory: a groundwater code's DMPlex version held a serial copy of the mesh in a scaling test (2019, msg37711), and "the halo sizes can overwhelm the basic storage"; creating the mesh in parallel avoids the serial copy. INFERENCE: Plex stores cells, faces and corners and the links among them (about four mesh points a cell on a quadrilateral grid, each with integer lists), where the DMDA stores none of that; at 141 million cells this is a real memory cost that I could not source a number for.
- Performance against DMDA for a 5-point problem: NOT FOUND as a measurement, in the documentation, the list, or the abstracts of the three DMPlex scaling papers (full texts not read). Only the qualitative statements above, and the manual's general one: "almost all PETSc operations are limited by the rate at which data can be loaded or stored ... rather than by the rate of floating point operations" (manual, performance chapter). INFERENCE: a loop that reaches neighbors through stored lists reads more memory a cell than a loop on a 2D array, so it is slower by some factor that nobody has published for this case.

### (c) DMStag, and DMForest with p4est
- DMStag (READ): the same `m`, `n`, `lx`, `ly` as DMDA. Rectangles in columns and rows only.
- DMForest/p4est (READ): the domain may be any union of coarse blocks ("trees"), so a non-rectangular domain is allowed, and cells are owned in runs along a space-filling curve. A rank's region is then a stretch of the curve: compact, but not a catchment, and the user cannot name an owner per cell (p4est's partition is "one cut point per process"). Weights along the curve are documented (`DMForestSetCellWeights`) but in PETSc 3.24 and 3.26 the p4est implementation stops with "Non-uniform partition cases not implemented yet" (pforest.h, line 1116 at v3.24.0). So in the installed PETSc this path gives equal cell counts only. The forest also does its discretization work through a DMPlex it builds inside, so it inherits (b)'s costs. This is the route ParFlow took, with p4est directly and not through PETSc (Part 3).

### (d) Keep the grid's own indexing; give PETSc a plain vector layout
- This is PETSc's third documented way of working (READ, FAQ): "Manage the grid data structure yourself and use PETSc PetscSF, IS, and VecScatter to communicate the required ghost point communication. See src/snes/tutorials/ex10d/ex10.c."
- The pieces, all in 3.24 (READ): `VecCreateGhost` ("a parallel vector with ghost padding on each processor"; the caller lists the global numbers of its ghost cells, and `VecGhostUpdateBegin/End` fills them); `AO` for the map between grid numbering and PETSc numbering; `ISLocalToGlobalMapping`; `PetscSF` or `VecScatter` for anything else. `DMSliced` wraps the same thing as a DM ("used to manage data for a general graph. Uses VecCreateGhost() ghosted vectors"), still present, level "advanced". `DMShell` lets a code supply the DM operations itself. `MatPartitioning` (ParMETIS, PT-Scotch, Chaco) returns "for each local node ... the MPI rank that that node is assigned to" if a graph partitioner is wanted; the owner map can equally come from WTM's own catchment logic.
- Arbitrary owner per cell: YES, by construction. Rectangles cut one inside another, unions of blocks, and catchments are all just different owner maps to this layout.
- What is lost: everything the DMDA did silently. 2D array access (`DMDAVecGetArray`), the ghost ring as a rectangle, natural ordering for I/O, matrix preallocation and `MatSetValuesStencil` for the Newton and Picard paths, geometric multigrid on the DMDA. Each becomes WTM's own code. What is kept: the solver, the vectors, the lake code, and the freedom to keep neighbor access cheap (see Part 5, path 2).
- Performance: the same NOT FOUND as (b). INFERENCE: this route can be made cheaper than DMPlex for this stencil, because it stores only what a 5-point cell-centered scheme needs (four neighbor numbers a cell, or none at all if each rank keeps dense local blocks), where DMPlex stores a full mesh.

### The same five questions for each option, side by side

| | owner per cell | rank boundary and neighbor ranks for a catchment-shaped region | Anderson cares | neighbor access |
|---|---|---|---|---|
| (a) DMDA, chosen widths | no; columns and rows | n/a: at most 4 side neighbors, straight sides | no | by index arithmetic |
| (e) DMDA + mask (now) | no | as (a) | no | as (a); dead cells stay in the vectors |
| (b) DMPlex | yes | whatever the owner map gives; PETSc builds the ghost layer | no | through stored mesh links |
| (c) DMStag | no | as (a) | no | as (a) |
| (c) DMForest/p4est | no; runs along a curve, equal counts only in 3.24 | compact pieces of the curve | no | through an inner DMPlex |
| (d) own layout on Vec | yes | whatever the owner map gives; WTM lists the ghosts | no | WTM's choice: lists, or dense local blocks |

Nothing in PETSc makes a crooked boundary cheap: for (b) and (d) the ghost traffic and the number of neighbor ranks are simply those of the owner map. That is why they can be counted offline before any code is written (Part 5).

---

## Part 5. Verdict

### Is it feasible with PETSc?
Yes. PETSc supports an arbitrary owner per cell in two documented ways (DMPlex, or a self-managed layout on plain vectors), both present in 3.24.5, and the Anderson solver does not care which. The DMDA cannot do it and never will ("DMDA is for simple structured grids"). So the question is not whether PETSc allows it but whether it would pay, and the evidence available says: for the groundwater solve, mostly not.

### Why I do not expect it to pay, in order of weight
1. **The measured loss it would remove is load imbalance, and rectangles by land remove most of that already.** 12 s of 46 s on 16 ranks (results.txt:2357); the count at results.txt:2386-2431 puts chosen widths at 1.02 to 1.20 times the mean on 16 ranks and 1.06 to 1.40 on 64 (as one or two columns or rows), against 2.32 now.
2. **The one published comparison for a groundwater solve found catchment partitions equal at best** (GLOBGM, Part 3), and for the reason item (g) of Part 4 predicts: catchments are lumps that do not balance.
3. **The one published case of two components forced onto one partition lost 45 % of run time to waiting** (Netherlands model, Part 3), and its authors recommend separating them. WTM already has them separate. Joining them gives up a freedom that the walk's 7-fold to 13-fold imbalance (results.txt:1510-1513) says is needed.
4. **The lake walk's floor is the chain, which no partition moves** (9.6 s, results.txt:2208-2212).
5. **What is left for a joint partition to win** is the lake fields' travel (at most 4.6 to 8.6 s of a 90 s run, results.txt:2505-2506) and the dead cells in the solver's vectors (not separately measured). Against that stand slower neighbor access in the largest single item, the pass over the cells (size unknown, not published), and longer boundaries with more neighbor ranks (not measured; countable offline).
6. **For continental runs the limits that come first are elsewhere:** the serial depression hierarchy and the full-grid arrays on rank 0 (Part 1).

### The realistic paths, ranked
1. **Finish what is in hand: rectangles by land (lx, ly) for the groundwater; lake units to ranks by measured work, independent of the grid.** Small. Recovers by the count about 10 of the 12 s on 16 ranks. Its known limit: at 64 ranks and more it balances only as strips or near-strips.
2. **If path 1's limit is reached: number only the land cells, on a self-managed layout (option d), with each rank still owning ONE rectangle, cut by recursive bisection on land cells.** This removes the columns-and-rows limit and the dead cells, keeps boundaries straight and neighbors few, and, because each rank's region is still a rectangle, each rank can keep dense local 2D arrays over its rectangle plus one ring, so the `[j][i]` loops of Part 1 survive almost as written. The new code is the layout itself: the owner map, the renumbering, the ghost lists and their update, a replacement for `DMDAFullGridGather`, the two DMDA calls in `LakeParts`, and matrix preallocation for the Newton and Picard paths. This is the same plumbing a catchment partition would need, so it is also the cheap way to find out what the plumbing costs.
3. **On that same layout, unions of coarse blocks assigned by a graph partitioner** (Part 4.3, item 3), if the offline count shows a gain over path 2. Regions approximate catchments; dense arrays are kept block by block. This is what ocean models on masked grids converged on (POP, Part 3). More bookkeeping than path 2 (several blocks a rank, more neighbor ranks), same PETSc calls.
4. **True catchment shapes, cell by cell, on the same layout.** Only if the count shows blocks losing something that matters. I expect it will not.
5. **DMPlex.** Capable, and it would bring graph partitioners and parallel mesh handling for free, but it replaces every loop in Part 1's table, stores a full mesh for a problem that needs four neighbors a cell, and the developers themselves expect it to be slower than DMDA here. I would choose it only if WTM were also going to leave the regular raster (refinement along rivers, for example).
6. **DMForest/p4est.** Not now: weights are not implemented in the installed PETSc, the owner cannot be chosen, and it works through DMPlex inside.

### Size of the work for path 2 (the best one beyond what is in hand)
JUDGMENT, not measurement. Parts that change: CreateSNES.cpp (grid and vector creation); a new layout class of perhaps a few hundred lines in place of the DMDA and dmda_gather.hpp; DMDA_array_pack (the 13 array handles); the 8 ghost updates; lake_parts.hpp lines 83-94 and 273-276; the residual's registration and its map-edge tests; `MatSetValuesStencil` in the two matrix paths; and the tests that fix answers at given rank counts (all re-baselined, because sums change order). Parts that do not: lake_network.hpp, the physics inside the loops, GDAL I/O, restart, the hierarchy. With dense local rectangles the few hundred `[j][i]` lines stay. I would call it weeks, not days and not a season; paths 3 and 4 add to it, path 5 is a season. The risk is not PETSc. It is the long tail of the 100 or so loops in WTM.cpp and transient_groundwater.cpp that each assume `xs, ys, xm, ym` come from a DMDA.

### Expected gain, and what must be measured first
Nothing here justifies a number for the gain; these are the measurements that would:
1. After lx/ly lands: the slowest rank's pass against the mean on 16, 64 and 128 ranks, on a quiet node. If strips hold it near 1.1, the balance argument for anything further is gone at these sizes.
2. The share of a solve spent in Anderson's vector arithmetic, apart from waiting. That is the whole value of dropping dead cells. (A run on the same land in a tight bounding box against a loose one would show it without new code.)
3. Why runs on shared nodes lose 4 to 14 times their wall where ranks meet (results.txt:2519). Until that is known, any partition with more neighbor ranks is a risk that cannot be priced.
4. The offline count below.

### A cheap experiment that answers most of it without the rewrite (described, NOT run)
A script in the manner of benchmark/minneopa/cells_by_rank.py, reading only rasters and the lake network's unit list, no model run:

- **Inputs.** The land mask (minneopa_t0_mask.tif); the per-cell depression label that the hierarchy already produces (`ArrayPack::label`, src/ArrayPack.hpp:81), written once as a raster; the units, their cells, and where each spills (the exchange trace already "writes its units and where each spills", results.txt:1996-1997); the per-unit seconds from UNITWORK (results.txt:1493-1509) as lake weights.
- **Owner maps to compare, at 16, 64, 256 ranks.** (1) DMDA equal widths; (2) DMDA widths by land; (3) one rectangle a rank by recursive bisection on land cells; (4) blocks of 16, 32, 64 cells given to ranks by a graph partitioner (METIS through Python) with land cells as weight, and again with land cells and lake seconds as two weights; (5) catchments, as `LakeParts::build` cuts the tree of units now (lake_parts.hpp:120-170), each non-lake cell going with the depression it drains to; (6) a graph partition of the land cells themselves, as the lower bound on boundary length at perfect balance.
- **What to count for each.** Land cells, most over mean (the pass). Lake seconds, most over mean (the walk). Cut edges: pairs of neighboring land cells with different owners. Ghost cells a rank, most and mean, as a share of its own cells. Neighbor ranks a rank, most and mean. Lake cells at home (the `cells_at_home` of lake_parts.hpp:55). Overflow links that cross ranks, and the levels they make (lake_parts.hpp:174-185). For path 2 and 3, the dense storage a rank would hold over its own cells.
- **How to read it.** If (3) or (4) reaches balance within a few percent with ghost shares and neighbor counts near (2)'s, and (5) is worse on balance, as GLOBGM found, then catchment shapes for the groundwater are answered: no, and the lake side stays as it is. If (5) keeps balance AND brings lake cells home AND its ghost share stays under, say, a tenth of a rank's cells, the idea deserves path 3 as a trial. The threshold of a tenth is mine and is a proposal, not a finding.
- **What it cannot tell.** Seconds. It counts cells and edges; the cost of indirect addressing and of waiting at more neighbors needs a run. For the first, a serial toy (the same 5-point residual on a 2D array and through a neighbor list, one core, on the cluster, not the laptop) would give the factor in an afternoon.

### In one paragraph
PETSc can do it, but not with the DMDA, and the Anderson solver is indifferent. The code's tie to the DMDA is a few hundred repetitions of three idioms in two files plus one gather class; the lake code is already nearly independent of it. The measurements in hand say the time lost today is load imbalance among rectangles (which chosen widths mostly cure), a chain of lake units (which no partition cures), and waiting where ranks meet (cause unknown). The published experience says catchment-shaped partitions serve routing, and that for a groundwater solve they were equal at best and lumpy to balance; a model that tied two components to one partition lost 45 % of its time to waiting. The path worth keeping in view is not catchments but a land-only numbering with simple shapes (one rectangle a rank by bisection, then perhaps unions of blocks), and an offline count on the Minneopa mask and hierarchy can say whether even that is worth building.

