# Regions of any shape: the design of the layout layer (stages 1 and 3)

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

Status (2026-12-25): a design to bring back to Andy, written against `master` at 52bedf8e and the branches in
flight. No source file was changed. It answers stage 1 (the layout as one object) and stage 3 (regions) of
`benchmark/REGION_LAYOUT_PLAN.md`, with two additions Andy made on 2026-12-25: grids that are not rasters
("Icosahedral and cubed sphere are on my mind"), and "stepping out of the grid and just looking at more
generalized adjacency". The second is now the leading candidate, and the document is built around it.

Every claim about the code carries file:line at 52bedf8e (TG is `src/transient_groundwater.cpp`). Numbers are
pasted from the output they name, or marked as my arithmetic, or marked UNVERIFIED. Every parameter, threshold
and name I chose is a PROPOSAL. Sources for other models and grids are in
`benchmark/minneopa/partition_study/grid_sources.md` (a research pass collected them with verbatim quotes; I
relay them here and did not open every page myself).

## 0. In short

**The proposal.** Write the model's loops once against CELLS AND CONNECTIONS: a cell has an area, a surface
elevation and its fields; a connection between two cells has a conductance geometry (face length over the
distance between centers); the groundwater flux out of a cell is a sum over its connections; a boundary is a
kind of connection (to the ocean, off the map). A raster is one supplier of cells and connections, not the thing
the code is written against. Stage 1 becomes "the loops written against cells and connections, with a raster
supplier that reproduces today's answer to the last bit"; regions and land-only vectors (stage 3) are then a
choice of which cells a rank holds; other grids (a cubed sphere, an icosahedral grid) are a new supplier.

**Why now.** Stage 1 of the plan touches every loop that reads a field anyway: 206 calls that ask PETSc for a
row-and-column view of a vector and 373 lines that index one as `[j][i]` (section 2). Written against `[j][i]`
again, a later grid that is not a raster would rewrite the same lines a second time. Written against cells and
connections, it does not.

**What Part A of this work changes in the plan.** The plan held a region in the padded bounding rectangle of its
cells, so that neighbors stay at fixed offsets. The partition tool (benchmark/region_partition/results.txt, (6e))
measured that a region by drainage fills 0.156 to 0.275 of its bounding rectangle on Minneopa: every local array
would carry 3.6 to 6.4 times the region's own cells. That choice is dominated by a land-only numbering with
connection lists, which carries no padding at all.

**What is open, and decides one thing only:** whether the raster keeps a second, fixed-offset implementation
behind the same interface. That turns on what reaching a neighbor through a list costs in the pass over the
cells, which branch `cell-pass-profile` is measuring now (job 11080915, running at this writing; no result yet).
The call sites are the same either way, so the choice can wait for the measurement without any work done twice.

## 1. The model in adjacency form

### 1.1 The groundwater residual of one cell, today and as a sum over connections

Today (TG:3670-3692), for a land cell at row j, column i, with head `x` (the unknown) and `1/T` held per cell:

    face_out(nj, ni, G) = 2 / (1/T[j][i] + 1/T[nj][ni]) * G * (x[j][i] - x[nj][ni])          TG:3685
    net_outflow = face_out(j, i+1, geom_ew[j]) + face_out(j, i-1, geom_ew[j])
                + face_out(j+1, i, geom_jp1[j]) + face_out(j-1, i, geom_jm1[j])                 TG:3687-3688
    A = cellsize_NS^2 / geom_ew[j]                                                               TG:3690

and the residual is the storage change plus `dt * net_outflow / A` plus the sinks, divided by the specific yield
(TG:3701-3800, by integrator). The face transmissivity is the harmonic mean of the two cells' (the `2 / (a + b)`
of reciprocals), and `G` is the face's length divided by the distance between the two centers.

As a sum over connections, with no reference to rows:

    net_outflow(c) = sum over connections k of c:  2 / (tau[c] + tau[n_k]) * G_k * (x[c] - x[n_k])
    residual(c)    = storage(c) + dt * net_outflow(c) / A[c] + sinks(c)            (each divided by Sy, as today)

where `tau = 1/T`, `n_k` is the cell at the far end of connection k, and `G_k` its geometry. Nothing else in the
residual looks at a neighbor: the storage terms, the sinks, the active-set pin (TG:3862-3879), the evaporation
path (TG:3713-3733) are all of the cell alone.

**What the sum needs, and where it comes from today (the latitude-longitude raster).**

| quantity | per | today | where |
|---|---|---|---|
| `G` for an east or west face | connection | `cellsize_n_s / cellsize_e_w[j]`, the same for both | src/grid_geometry.cpp:140 |
| `G` for the face toward j+1 (south) | connection | `cellsize_e_w at the southern edge / cellsize_n_s` | src/grid_geometry.cpp:141 (`geom_jp1`) |
| `G` for the face toward j-1 (north) | connection | `cellsize_e_w at the northern edge / cellsize_n_s` | src/grid_geometry.cpp:142 (`geom_jm1`) |
| face lengths | connection | E-W length `meters_per_degree * ew_deg * cos(latitude of the edge)` | src/grid_geometry.cpp:120-122 |
| area | cell | `cellsize_n_s * (mean of the two edge lengths)`; the residual uses `cellsize_NS^2 / geom_ew` (the same number) | src/grid_geometry.cpp:124, 128; TG:3690 |
| `tau = 1/T` | cell | `1 / interblockTransmissivity(x - topo, ..., fdepth, ksat)`, recomputed every evaluation | TG:3619-3626 |

The shared-face identity (`geom_jp1[j] == geom_jm1[j+1]`, so a face's flux is equal and opposite on its two
sides) is tested in src/test_geometry.cpp (src/grid_geometry.hpp:15-16 says so). In connection form it becomes:
a face is one object, its `G` is stored once, and both cells read the same number, so equal and opposite holds by
construction rather than by a test of two arrays.

### 1.2 Two adjacencies, not one

- **Through the ground: four faces.** The DMDA is made with a star stencil of width 1 (src/CreateSNES.cpp:19-31,
  `DMDA_STENCIL_STAR`, `kStencilWidth = 1` at src/CreateSNES.hpp:597). Every groundwater stencil reads the four
  edge neighbors and never a diagonal (section 2 lists them).
- **Over the surface: eight neighbors.** The depression hierarchy is built with `rd::Topology::D8`
  (src/WTM.cpp:2583, 3677), and FillSpillMerge follows its D8 flow directions on rank 0 (src/WTM.cpp:1754).

So a raster supplies two adjacencies: the FACES (groundwater; each with a `G`) and the DRAINAGE NEIGHBORS (surface;
no geometry beyond elevation, used only where the hierarchy and FillSpillMerge are built, on rank 0). On a
hexagonal grid the two coincide (six); on a cubed sphere they differ as on a raster (four faces, eight drainage
neighbors). The layout carries the faces; the drainage neighbors belong to whatever builds the hierarchy.

### 1.3 Boundaries as kinds of connection

| today | where | in connection form |
|---|---|---|
| A cell outside the mask is a row of the system with `f = x` (its head held at 0) | TG:3643, 3651-3652 | Not a cell at all in a land-only layout. A land cell's face toward it is an OCEAN connection: neighbor head 0, neighbor `tau` the ocean cell's, which is constant in a run if the iterate there is exactly 0 (topography 0 outside the mask, src/irf.cpp:417; fixed `fdepth`, `ksat`; whether the iterate is exactly 0 is open, 7.2), so it can be computed once. In stage 1 (rectangles, bit-identical) the ocean cell stays a cell and nothing changes. |
| An off-map face of a land cell, `boundaries.land: neumann_toposlope` (default): ghost head `x_c + (topo_c - topo_inland)`, ghost `tau = tau_c`, where `inland` is the cell opposite, `(2j - nj, 2i - ni)` | TG:3676-3680 | An EDGE connection that carries one number, the terrain rise `topo_c - topo_opposite`, computed once by the raster supplier (it is the only place "the cell opposite" means anything). |
| Off-map face under `dirichlet_sea_level`: head 0, `tau` of the cell's own column at the surface | TG:3673-3675 | An EDGE connection of the second kind; its `tau` is computed from the cell's own fields, as today. |
| A face of a land cell in a list of cells, with the sea across it (COAST): head 0, `tau` of the cell's own column at the surface | src/across.hpp, src/face_flux.hpp | As an edge under `dirichlet_sea_level`. A raster's OCEAN face takes the ocean cell's own `tau` instead, so the two differ a little at the shore. |
| A face with the outline of the study area across it (CATCHMENT_BOUNDARY; the mask has no data there) | src/study_area.hpp, src/face_flux.hpp | No groundwater crosses. Surface water that reaches it leaves the model, booked as loss over a catchment boundary (by `model: sequentially_coupled`, with the loss to the ocean). |
| The same three rules again, to book what crosses them | accumulate_ocean_outflow, TG:708-740 | The same connection kinds, read by the same function. |

### 1.4 The face rule is written out eight times today

The four-face sum, with its three boundary rules, appears as its own lambda or block in:
compute_tr_explicit TG:1006-1028; FormFunctionLocal TG:3670-3688; the conductance sum for `dev.scaled_residual`
TG:3814-3823; FormJacobianLocal TG:4243-4266; FormPicardRHS TG:4460-4471; FormPicardOperator TG:4652-4663;
accumulate_ocean_outflow TG:708-740; and, reading the four neighbors without the flux, cells_below_all_neighbors
src/WTM.cpp:2400-2403. A comment at TG:723-724 records that a booking which differed from the solve's flux was a defect of this kind.
In connection form there is one function, `face_flux(cell, connection)`, and these sites call it. This step is
worth taking even on rasters alone, and it is the first commit of the build order (section 7).

### 1.5 Every other place that does row-and-column arithmetic, and what it becomes

| site | today | becomes |
|---|---|---|
| 1/T at every cell a computed cell reads | TG:3617-3626, over `PassRows::transmissivity(j)` row stretches of the ghosted rectangle | over the rank's own land cells and their ghost cells: one list |
| the pass's row stretches, `wtm::PassRows` | src/pass_rows.hpp:43-120; built where the mask is filled; both loops of the pass ask it | a row stretch is a raster idea; its graph form is "the cells this rank computes", which in a land-only layout is simply the rank's cells. PassRows goes; its check (`output.trace.pass_check`, src/pass_rows.hpp:122-233) is the model for the new layout check (section 6) |
| off-map tests `nj < 0 \|\| nj >= info->my ...` | TG:1008, 3672, 3815, 4243, 4461, 4652; TG:708-738 | the connection's kind |
| the active set and the pin | TG:3862-3879 | per cell; unchanged |
| the step controller's norms, the estimate, the damping sums, the budget sums | TG:1068-1135 (waterStep), 1136-1175 (residualWater), 2526-2594 (the adaptive estimate), 4023-4044 (dev.scaled_residual), WTM.cpp:2330-2481 | loops over the rank's land cells; the same sums (section 5.3 says when they stay bit-identical) |
| cells below all their neighbors | src/WTM.cpp:2377-2420 | a loop over connections |
| files: GeoTIFF in, GeoTIFF out, the restart file | src/dmda_gather.hpp (natural order `j * nx + i`, :93-109); src/restart.hpp:57 ("in band order; row-major") | one reader and writer per kind of grid; the model hands it a field in natural cell order (section 4.4) |
| the lake code's map from grid cells to lake cells | src/lake_parts.hpp:93-98 (`rank_of` from the rectangles' widths) and :283 (`DMDAGetAO`) | `layout.owner_of(cell)` and `layout.global_of(cell)` (section 4) |
| the lake walk | src/lake_network.hpp | NOTHING: see 1.6 |
| the grid lake solver of the older path | src/lake_evaporation.hpp:150-221 (`solve_lakes_on_grid`, eight neighbors on `nx`, `ny`), called from src/WTM.cpp:839 | drainage neighbors (rank 0) |
| the padded-input warning | src/WTM.cpp:680-690 | raster supplier only |
| cell geometry | src/grid_geometry.cpp:63-144, per row | the raster supplier's job: it writes each face's `G` and each cell's area |

### 1.6 The lakes are already cells, leaves, sills and links

- **The lake walk.** `lake_network_path` (src/lake_network.hpp:948 on) and everything it calls work on a
  `LakeNetwork`: nodes with parent, children, neighbor, spill leaf, sill and cell lists (:58-96), and per-cell
  arrays of elevation, area, porosity and rates indexed by a cell number (:100). A grep of src/lake_network.hpp
  for `nx`, `ny`, `% M`, neighbor offsets finds none; the one piece of grid arithmetic in the lake code is
  `rank_of` in src/lake_parts.hpp:94 (`c % M`, `c / M`). The cells are keys, never positions.
- **The grounds.** A lake's "grounds" are runs of its cells of equal elevation (src/lake_network.hpp:143-150,
  `z[cl[c]] - z[cl[c - 1]] > tie`): an elevation sort, not a spatial idea. They need no adjacency.
- **What the network takes from the hierarchy** (build_lake_set, src/WTM.cpp:716-778): for every depression its
  sill (`out_elev`), children, `ocean_parent`, parent, overflow depression (`odep`) and geolink, and each leaf's
  cells (`my_cells`); and the label array, which it checks against its own (:765-772). Volumes as a function of
  level are NOT taken from the hierarchy: the network makes its own from the cells' areas and elevations
  (src/lake_network.hpp:77-83, the running sums `up_area`, `up_area_z`).

So the lake network can be IMPORTED as a graph unchanged: a raster keeps RichDEM, and `build_lake_set` is the one
conversion, which needs only that a "cell" be a layout cell number. This is what the partition tool already does
offline (benchmark/region_partition/hierarchy_export.cpp).

### 1.7 The depression hierarchy on a graph

- RichDEM's hierarchy works only on rasters: `enum class Topology { D8, D4 }` with fixed (dx, dy) offsets, and
  `GetDepressionHierarchy` templated on it and taking `Array2D` (grid_sources.md 5d, CHECKED by the research
  pass against richdem's source). The vendored copy is src/dephier.hpp (933 lines; `Array2D` and `inGrid`
  throughout).
- Priority-Flood, on which the hierarchy is built, is not raster-bound: "The algorithm can work on irregular
  meshes as well as 4-, 6-, 8-, and n-connected grids" (Barnes, Lehman and Mulla 2014; grid_sources.md 5a).
  The hierarchy and Fill-Spill-Merge papers define flow on D8 arrays and say nothing on other grids
  (grid_sources.md 5b, 5c: NOT FOUND).
- Precedents on graphs: Landlab's LakeMapperBarnes runs Priority-Flood on a node-adjacency array on any Landlab
  grid (grid_sources.md 5e); HexWatershed's depression removal is "mesh-independent" (Liao et al. 2023, 4d).
- What a graph hierarchy would have to redo in src/dephier.hpp: the neighbor loops (D8 offsets and `inGrid`), the
  `Array2D` label and flow-direction arrays (flow directions become "index of the receiving neighbor"), the
  outlet search between labels, and the cell areas by row (`cell_area[y]`, :850-851), and `inGrid` at :376, 428, 553. And FillSpillMerge
  (src/fill_spill_merge.hpp, 1803 lines) follows D8 flow directions on rank 0. This is the largest single piece of
  a non-raster grid and is outside the layout (section 3.5).
- WRITTEN 2026-12-25, compiled and not yet run: `hierarchy_of_network` (src/network_hierarchy.hpp) makes the same
  records from a list of neighbors, and `network_of_cells` (src/network_of_cells.hpp) makes that list for
  rectangular cells of which only some exist. Water leaves by exits of two kinds, coast and catchment boundary.
  The fully coupled model takes its lakes from it (`network_of_study_area`, `build_lake_set`), and moves its surface
  water between solves with `src/extended_fsm.hpp` on it. FillSpillMerge and the raster hierarchy are the sequentially coupled model's.

## 2. The inventory: every place the code uses the DMDA or assumes rectangles

Counted at 52bedf8e by two small scripts (`scratchpad/region/count_dmda.py`, `by_function2.py`; regular
expressions over lines, so a count is of LINES that match). The study's "about 200 and about 330" hold: 206 calls
and 373 lines.

### 2.1 Totals by file

| file | lines | `DMDAVecGetArray` | `...Read` | lines with `[j][i]` | rectangle loops | ghost updates | gathers | natural order / AO | ownership ranges | SNES-on-DM | stencil matrices |
|---|---|---|---|---|---|---|---|---|---|---|---|
| src/transient_groundwater.cpp | 4715 | 147 | 9 | 266 | 68 | 6 | 4 | 0 | 0 | 13 | 20 |
| src/WTM.cpp | 4893 | 21 | 8 | 87 | 42 | 4 | 11 | 0 | 3 | 0 | 0 |
| src/DMDA_array_pack.cpp / .hpp | 87 / 82 | 5 / 13 | 1 / 0 | 5 | 2 | 6 | 11 | 0 | 0 | 0 | 0 |
| src/pass_rows.hpp | 234 | 0 | 0 | 4 | 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| src/dmda_gather.hpp | 132 | 0 | 0 | 0 | 0 | 0 | 9 | 5 | 1 | 0 | 0 |
| src/lake_parts.hpp | 384 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 0 | 0 |
| src/coupling_snapshot.hpp | 508 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| src/CreateSNES.cpp / .hpp | 579 / 600 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| tests in src/ (test_dmda_gather.cpp, test_pass_rows.cpp) | | 2 | 0 | 10 | 17 | 0 | 9 | 0 | 0 | 0 | 0 |
| **total** | | **188** | **18** | **373** | **142** | **16** | **44** | **6** | **6** | **14** | **21** |

("ghost updates" counts lines with `DMGlobalToLocal`, Begin and End each; the sites are 8.)

### 2.2 By what each place wants

**A local array with ghosts, read at neighbors (the stencils).** The eight copies of the face rule in 1.4, and:
the 1/T fill over the ghosted rectangle TG:3617-3626; FormJacobianLocal TG:4114-4349 (15 views, 18 indexed
lines); FormPicardRHS TG:4350-4522 (17, 28); FormPicardOperator TG:4523-4715 (16, 15).

**A local array, own cells only (pointwise loops).** Most of the rest. By function, views / indexed lines /
loops:

- TG: first_stage_from_line :74-150 (4/5/2); set_starting_values :546-611 (0/5/2); accumulate_ocean_outflow
  :667-768 (10/19/4, stencil); accumulate_tr_bdf2_step_fluxes :769-852 (7/8/4); accumulate_budget_terms :884-964
  (3/10/2); compute_tr_explicit :965-1067 (13/13/4, stencil); waterStep :1068-1135 (5/5/2); residualWater
  :1136-1175 (5/4/2); update :1477-3017 (15/50/10); gather_wtd_to_all :3018-3054 (1/1/2);
  gather_infiltration_excess_to_zero :3055-3126 (1/1/2); gather_saturation_excess_to_zero :3300-3331 (1/1/2);
  FormInitialGuess :3332-3370 (5/1/2); FormRHS :3371-3452 (3/3/2); evaluated_at_accepted :3453-3471 (1/1/2);
  FormFunctionLocal :3472-4113 (34/77/12).
- src/WTM.cpp: distributed_recharge :476-674 (4/10/2); solve_lake_rates :800-856 (1/1/2);
  apply_carried_lake_rates :857-1028 (10/27/4); scatter_into_owned :1029-1041 (1/1/2); accumulate_into_owned
  :1042-1063 (1/1/2); coupling_carrier_is_nonzero :1064-1090 (0/3/4); gather_owned_to_zero :1091-1133 (1/1/2);
  build_step_recharge :1427-1583 (0/3/0, through the array pack); couple_surface_and_recharge :1627-2232 (0/5/2);
  recharge_grid_residual :2330-2376 (0/1/2); cells_below_all_neighbors :2377-2420 (4/6/4, stencil); report_trace
  :2421-2457 (0/3/2); budget_trace_before :2458-2481 (0/2/2); update :2534-3658 (5/21/2); run :3659-4074 (2/2/0).
- src/DMDA_array_pack.cpp: populate_DMDA_array_pack :11-59 (5/5/2).

**Views held for the whole run.** `DMDA_Array_Pack` (src/DMDA_array_pack.hpp) checks out 13 `[j][i]` views in
its constructor and gives them back only in `release()`: `x`, `cellsize_EW_squared`, `mask`, `rech_vec`,
`rech_dist`, `infiltration_excess_dist`, `et_eff_dist`, `saturation_excess_dist`, `porosity_vec`,
`starting_wtd`, `lake_stage`, `fsm_delta_dist`, `coupling_handoff`. Code all over WTM.cpp reads them as
`dmdapack.starting_wtd[j][i]` (e.g. src/WTM.cpp:563, 985). The project's notes record a defect of exactly this
kind (a view checked out while the vector is written another way). The layout type must make such a view a
typed object with a lifetime, not a raw pointer. (Done: row 12 of 7.2. The files are now src/fill_vectors.cpp / .hpp.)

**Ghost exchange (which fields, how often).**

| field | when | site |
|---|---|---|
| the iterate `x` | every evaluation, by PETSc, before FormFunctionLocal | DMDASNESSetFunctionLocal, TG:2071 (and TG:1446 says so) |
| `topo`, `fdepth`, `ksat` | when the static fields are scattered (once, and each report of a transient) | src/DMDA_array_pack.cpp:80-85 |
| `starting_wtd` (w at the start of the step) | once a step, under TR-BDF2 or `-wtm_Tbar` | TG:2049-2050 |
| the head, for the ocean flux | at each booking | TG:670-672 |
| the head, for the Picard operator | every Picard iteration (not the default path) | TG:4531-4533 |
| the table, for cells below all neighbors | once a report | src/WTM.cpp:2389-2390 |
| the mask | once | src/WTM.cpp:4850-4851 |

**The owner of a cell, the ownership ranges.** src/lake_parts.hpp:86-98 (`rank_of`), src/WTM.cpp:205-207
(report_rank_cut), src/rank_cut.hpp (the cut), src/CreateSNES.cpp:13-31 (handed to DMDACreate2d).

**The order of cells in a file.** One class, `DMDAFullGridGather` (src/dmda_gather.hpp): natural order
`j * Mx + i` through `DMDAGlobalToNatural` (:93-109); 26 lines of the model call `gatherToZero` or
`scatterFromZero` (WTM.cpp 11, TG 4, DMDA_array_pack.cpp 11).
Input (GDAL rasters, read on rank 0 into `ArrayPack`), output (`saveGDAL` of rank-0 arrays, src/WTM.cpp:2618,
4086) and the restart file (src/restart.hpp, "one band per field ... row-major", :20, :57) all pass through
rank-0 full arrays in that order.

**Reductions.** Hand loops over the owned rectangle that test the mask and then `MPI_Allreduce` (TG:1068-1175,
2526-2594, 4023-4033; src/WTM.cpp:1064-1090, 2330-2481), three OpenMP reductions (src/WTM.cpp:509, 972, 1451),
and the solver's own norms and dot products, which run over EVERY entry of the vectors, cells outside the mask
included (section 5.3).

**The SNES function's signature.** `FormFunctionLocal(DMDALocalInfo*, PetscScalar**, PetscScalar**, AppCtx*)`
(TG:3472), registered by `DMDASNESSetFunctionLocal` (TG:2071); its clock is a wrapper put in front of PETSc's
DM function (`DMSNESGetFunction`, `DMSNESSetFunction`, TG:2081-2082); the Jacobian by
`DMDASNESSetJacobianLocal` (TG:2101); the Picard path by `SNESSetPicard` with a matrix from `DMCreateMatrix`
(src/CreateSNES.cpp:470) filled by `MatSetValuesStencil` (TG:4176-4308, 4600-4689). Everything that reads
`info->xs .. xs + xm` is in the function lists above.

**The lake code's maps.** `LakeParts::build` (src/lake_parts.hpp:81-292): `needed` (a rank's lake cells by
natural index, :48), one `VecScatter` built through `DMDAGetAO` (:282-291), `to_local` and `from_local`
(:294-311), `cells_at_home` (:278-279). Called in the residual: five `to_local` and three `from_local` an
evaluation (TG:3924-3928, 3989-3991).

**PassRows and rank_cut.** src/pass_rows.hpp (both loops of the pass), src/rank_cut.hpp (the cut, handed to the
DMDA). Both are raster ideas and both go in a land-only layout.

**Tests and tools that parse rank rectangles.** tests/wtm_rank_cut.sh; tests/restart_continues and
tests/lake_in_solve_restart (their CUT arms check that two runs' rectangles differ: benchmark/minneopa/results.txt,
section 52b); tests/pass_rows; src/test_rank_cut.cpp, src/test_pass_rows.cpp, src/test_dmda_gather.cpp;
benchmark/minneopa/cells_by_rank.py, rank_cut_table.py, pass_by_cells.py (they read RANKTIME's rectangle lines).

## 3. Grids that are not rasters: what this design does and does not do for them

Andy's long-term goal is "working on non-Cartesian grids", and the two named are the cubed sphere and the
icosahedral grid. The model already runs on a latitude-longitude raster whose cells change size with latitude
(1.1), so non-Cartesian GEOMETRY on a structured raster is done. The open goal is a grid without row-and-column
STRUCTURE. Statements about other models below are relayed from grid_sources.md, by its item numbers.

### 3.1 What assumes a raster today

1. **The groundwater stencil**: fixed offsets `[j +/- 1][i +/- 1]`, exactly four neighbors, geometry by row
   (1.1, 1.4). Eight sites.
2. **The pass's row stretches** (`PassRows`) and the rank cut (`rank_cut`): rows and columns by definition.
3. **Files**: GeoTIFF, natural order `j * nx + i` (2.2).
4. **The depression hierarchy and FillSpillMerge**: RichDEM on `Array2D` with D8 (1.7), on rank 0.
5. **The older grid lake solver** (src/lake_evaporation.hpp:150-221) and the padded-input check
   (src/WTM.cpp:680-690): eight neighbors on `nx`, `ny`.
6. **The lake walk does not.** It works on lists of cells, levels and links (1.6).

### 3.2 What the region layout gives toward it, and what the plan as written did not

The plan's stage 3 (land-only vectors, an owner per cell, ghost exchange by index sets, files in an application
ordering) is exactly the machinery an unstructured grid needs: a vector that holds an arbitrary set of cells, a
ghost layer given as a list, and a map from the grid's own cell numbers to PETSc's. What the plan as written did
NOT give is the loops: by keeping `[j][i]` inside a padded bounding rectangle, it baked the raster into every
stencil loop, and a grid with five, six or eight neighbors, or with seams, could not use those loops at all.

### 3.3 The cubed sphere

- **Its structure.** Six logically rectangular panels. FV3 stores each panel ("tile") as a 2-D array and
  references neighbors "through direct indexing, avoiding the overhead of indirection" inside a tile (3a). The
  panels meet along twelve edges described as "contact regions" with an anchor and an orientation, where "a
  'north' edge on one grid tile may be in contact with a 'west' edge of another" (3f), and FMS's halo update
  detects the 90-degree rotation from the edges' alignment (3h). At the eight corners three panels meet; FV3
  fills the corner ghost blocks by copying rotated halo values, per sweep direction (3e: found in code only, not
  in prose).
- **What the layout needs.** Either (a) a structured back end per panel (fixed offsets inside) plus a SEAM list
  of connections for the cells along panel edges and corners, or (b) connection lists throughout. Shape (a) is
  the same as a rank's region held as several rectangles. Part A's regions are not that shape: on Minneopa a
  region by drainage is in 6.1 four-connected pieces on average at 16 ranks (most 31) and 5.2 at 64 (most 26),
  with 0.897 and 0.793 of its cells in its largest piece (scipy's `ndimage.label` on the owner rasters the tool
  wrote; my count, not in results.txt). So "several rectangles" would mean dozens of blocks a rank.
- **The flux.** The model's flux is a two-point flux: conductance times the head difference across a face, with
  `G` = face length over center distance (1.1). That is consistent only when the line between the two centers
  crosses the face at a right angle: "a line drawn between the centers of any two connected cells should
  intersect the shared face at a right angle" (MODFLOW 6, 6a); "the TPFA scheme is only convergent for
  K-orthogonal grids" (Lie, MRST, 6c). Latitude-longitude cells are orthogonal, so today's flux is consistent. The
  gnomonic cubed sphere is not: "highly non-orthogonal" (Putman and Lin 2007, 3i), its face fluxes carry the
  metric factor sin(alpha) (3c), and the conformal variant "is only orthogonal in the interior, with coordinate
  lines still intersecting at the 8 corners at a 120-degree angle" (3i). So on a cubed sphere the model would
  need either an orthogonal (conformal) cubed sphere, accepting error at the corners, or a correction of the
  multipoint kind (MODFLOW's Ghost-Node Correction or XT3D, a 25-point stencil in 3-D against the standard
  7-point: 6b). A multipoint flux reads more than the face's two cells: in connection form that is a connection
  with a short list of extra cells and weights. INFERENCE (mine): the connection interface should not promise
  "exactly two cells a face".
- **Surface adjacency.** Four faces or eight drainage neighbors, with seams. RichDEM cannot (1.7).
- **Files.** Per-tile arrays and a mosaic file of contacts (FMS's `contacts` and `contact_index`, 3g).

### 3.4 The icosahedral grid

- **Its structure.** Hexagonal cells with twelve pentagons: six neighbors, five at the pentagons. MPAS stores its
  Voronoi mesh fully unstructured: `nEdgesOnCell`, `cellsOnCell(maxEdges, nCells)`, `dcEdge` (distance between
  the cells on either side of an edge), `dvEdge`, `areaCell` (1c); "the horizontal dimension is collapsed into a
  single array dimension" (1f); missing neighbors (land removed from an ocean mesh) are entries of 0 (1e). ICON
  stores triangles with `neighbor_cell_index`, `edge_length`, `dual_edge_length` and `cell_area`, with a
  hexagonal dual (2a, 2d). Some icosahedral codes keep rhombic patches that are logically rectangular inside (six
  neighbors at fixed offsets within a patch); I found no source for which, so that is NOT SOURCED here.
- **The flux.** Voronoi cells are orthogonal by construction: the MPAS specification assumes the center-to-center
  segment and the face "are orthogonal" (1a), and Voronoi grids "permit two-point flux approximation if the
  permeability field is isotropic" (Manzoor et al. 2018, 6e). Transmissivity here is a scalar a cell (TG:3624),
  so isotropic. Today's flux therefore carries over unchanged, summed over five or six connections with
  `G = dvEdge / dcEdge` and the area `areaCell`.
- **What the layout needs.** Connection lists (or MPAS's padded neighbor table, which is the same thing with a
  fixed width). A structured back end would apply only inside rhombic patches, with seams like the cubed sphere.
- **Surface adjacency.** The same six neighbors. RichDEM cannot; Priority-Flood can (1.7).
- **Files.** MPAS-style NetCDF with the variables above.
- **Partitioning.** MPAS partitions by graph: "a graph partitioning problem ... We use the Metis package"
  (1h; 1k: `gpmetis ... graph.info N`). The partition tool here is graph-generic in its method (units, their
  overflow links, an adjacency between pieces) and raster-bound in three conveniences only: the four-neighbor
  adjacency it builds from the raster, the Hilbert key of a cell's (i, j), and the bounding-rectangle and
  row-stretch counts. A graph supplier would replace the first two.

### 3.5 What a non-raster grid needs that is outside the layout

1. A depression hierarchy on a graph (1.7), and FillSpillMerge's leveling on rank 0 with it.
2. A face geometry supplier (lengths, distances, areas) for the new grid, and, for a non-orthogonal grid, a flux
   correction (3.3).
3. Readers and writers for its files, and the forcing data on it (every input raster today).
4. PETSc: `DMPlexCreateSphereMesh` builds an icosahedral (simplex) or cubed (tensor-cell) sphere (7a, 7b), and
   DMPlex distributes with graph partitioners (7d); the layout in this design does not need DMPlex, but could take
   its cells and adjacency as a supplier. DMDA cannot represent either grid (my inference from 7c, a DMDA being
   one Cartesian block; NOT FOUND as a PETSc statement).
5. NOT FOUND: any global groundwater model on an icosahedral, cubed-sphere or MPAS mesh (4g). GLOBGM is the
   nearest: a 30-arc-second raster made into an unstructured land-only grid (MODFLOW's DISU) of 278 million cells,
   partitioned by METIS per cell or by HydroBASINS catchment (4f), which is the region layout of this design on a
   raster. MOSART, E3SM's river model, has been extended to Voronoi meshes, with results "often less than 10%"
   from the structured ones (4e).

## 4. The layout type, and one implementation or two

### 4.1 What a call site writes

A PROPOSAL for the interface, in the model's style (every name is a proposal). It is the ONE place that knows how
cells are laid out; nothing else asks PETSc for a DMDA view, a ghost update, an ownership range or a natural
ordering.

```cpp
namespace wtm {
// A cell this rank holds: 0 .. own() - 1 are its own cells; own() .. local() - 1 its ghosts (cells of other ranks
// that its own cells read). A NaturalCell is the grid's own number (j * nx + i on a raster; MPAS's cell index on a
// Voronoi mesh); a LocalCell is a position in this rank's arrays. Distinct types, so one cannot be passed for the
// other.
struct LocalCell   { int32_t v; };
struct NaturalCell { int64_t v; };

// A face of a cell: the cell across it (or a boundary), and the face's geometry. The kinds are section 1.3's.
enum class Across : uint8_t { CELL, OCEAN, COAST, CATCHMENT_BOUNDARY, EDGE_TOPOSLOPE };
struct Face { LocalCell other; double G; Across kind; double rise; };   // rise: topo_c - topo_opposite (EDGE_TOPOSLOPE)

class Layout {
 public:
  int own() const;                       // this rank's cells (land only from stage 3 on)
  int local() const;                     // with its ghosts
  double area(LocalCell c) const;        // m^2
  template <class F> void faces(LocalCell c, F&& f) const;   // f(const Face&), in a FIXED order (E, W, j+1, j-1 on rasters)

  // A field is a PETSc vector in the layout's numbering; a VIEW of it is a typed object with a lifetime (it gives
  // the array back when it goes out of scope), read-only or read-write.
  OwnView<const double>   read_own(const Field&) const;        // own cells only: reading a ghost does not compile
  OwnView<double>         write_own(Field&) const;
  LocalView<const double> read_local(const LocalField&) const; // own cells and ghosts, for stencils
  void ghosts_begin(const Field&, LocalField&) const;          // the ghost update, split so work can overlap it
  void ghosts_end(const Field&, LocalField&) const;

  int         owner_of(NaturalCell) const;     // which rank holds a cell
  PetscInt    global_of(NaturalCell) const;    // its number in PETSc's vectors
  NaturalCell natural_of(LocalCell) const;
  void to_zero(const Field&, std::vector<double>& natural_order) const;    // files: rank 0 gets the whole grid
  void from_zero(const double* natural_order, Field&) const;
  // reductions over own cells, in the layout's fixed order, then over the ranks
};
}
```

A stencil site then reads, with no row or column anywhere:

```cpp
auto x = layout.read_local(x_local); auto tau = layout.read_local(tau_local);
for (LocalCell c{0}; c.v < layout.own(); ++c.v) {
  double out = 0.0;
  layout.faces(c, [&](const Face& k) { out += face_flux(k, x, tau, c); });   // the ONE face rule (1.4)
  ...
}
```

and a pointwise site (most of section 2's list) is the same loop without `faces`. "The wrong use should not
compile": a ghost cannot be read through an `OwnView`; a `NaturalCell` cannot index a view; a view cannot outlive
its scope, so the long-held views of `DMDA_Array_Pack` (2.2) become views made where they are used.

### 4.2 Stage 1 under it: rectangles underneath, to the last bit

The first layout is the DMDA itself: own cells are the rank's rectangle in row order (every cell, land or not, as
today), ghosts are the DMDA's ghost ring, `Field` is the DMDA vector, `faces` gives `(j, i+1), (j, i-1), (j+1, i),
(j-1, i)` in that order with `G` from `geom_ew`, `geom_jp1`, `geom_jm1` and the off-map kinds at the grid's edge.
Each converted loop then does the same arithmetic on the same numbers in the same order, so the answer does not
move by a bit. Two places need care:
- the 1/T fill (TG:3617-3626) runs today over the row stretches of the ghosted rectangle and leaves `T_local`
  elsewhere as its last writer left it (benchmark/minneopa/results.txt, section 50b); the converted fill must
  write at least the cells a land cell reads, and the layout check (section 6) compares only where a land cell
  reads, as `pass_check` does (src/pass_rows.hpp:150-160);
- the OpenMP loops over rows (`#pragma omp parallel for` at TG:3617, 3632) become loops over cells; a sum inside
  one cell is unchanged; the three OpenMP reductions (src/WTM.cpp:509, 972, 1451) are already in no fixed order
  across threads and stay so.

### 4.3 One implementation or two

**The two.** (1) ONE: connection lists everywhere, a raster being a graph whose cells are numbered in row order.
(2) TWO behind one interface: `faces()` compiled for a raster as fixed offsets (`c +/- 1`, `c +/- row length`,
`G` from per-row tables) and for anything else as lists. Both keep the call sites of 4.1 unchanged; (2) is a
template parameter on the handful of stencil functions or on `Layout`.

**What lists cost in this code (UNMEASURED; a range from the loop's structure).**
- The pass is about 140 ns a land cell an evaluation (439 s per million land cells over 3,121 evaluations,
  benchmark/minneopa/results.txt, section 46f; my arithmetic).
- The owned loop is not vectorized today: the compiler's report on branch `cell-pass-profile` says "not
  vectorized: control flow in loop" for the 1/T loop (TG:3621), the owned loop (TG:3648) and the lake-residual
  loop (TG:4001) (that branch's notes, VEC REPORT). So lists lose no vectorization the code has.
- Bytes: on the default path the owned loop reads and writes some 20 to 25 numbers of the cell itself (the fields
  of the `shared` clause at TG:3632-3638) and the head and 1/T of four neighbors; the 1/T fill four more. That is
  roughly 200 to 240 bytes a cell (my count, UNVERIFIED). Four 32-bit neighbor indices add 16 bytes, about 7 %;
  a per-face `G` replaces today's three per-cell geometry numbers (`gew`, `gjp1`, `gjm1`) with four, or two if
  stored once a face.
- Locality: with a region's cells numbered in row order, a cell's east and west neighbors are the next and
  previous entries and its north and south neighbors one row of land away, as with `[j +/- 1]` today. A
  Hilbert-curve numbering is the alternative if rows are long.
- At 240 bytes in 140 ns a core moves about 1.7 GB/s in the pass (my arithmetic), well under what a core can draw,
  so the pass is probably bound by its arithmetic (the transmissivity, the evaporation path, `expm1`; the profile
  lists `evaporation_path` 3.10 % and `expm1` 2.17 % self time, job 11079274) more than by memory. If so, an index
  load a neighbor costs little. NOT MEASURED.
- The measurement in flight: commit 73cf9e3d on `cell-pass-profile` builds the owned loop with its four neighbors
  reached through a list of indices into the same ghosted arrays (`-DWTM_NEIGHBOR_LIST`, the answer required to be
  the same to the bit), timed against the plain build in alternating rounds (job 11080915, running at this
  writing). It measures the indirection alone, not land-only storage. When it lands, its ratio is the number this
  choice needs.

**What a compile-time back end costs in code.** About eight stencil functions (1.4) become templates on the face
supplier or call a templated kernel; two instantiations to build and test; and an identity test that the two give
the same bits on a raster (they must, the arithmetic being the same). Perhaps 150 to 300 lines beyond the
one-implementation design (my estimate).

**What fixed offsets cannot do.** Land-only storage of an irregular region: fixed offsets need dense storage
around the region, which Part A prices at 3.6 to 6.4 times the region's cells on Minneopa (results.txt (6e)), or
the region cut into blocks, of which Part A's regions would need dozens a rank (3.3). So under regions a raster
back end would hold PADDED arrays while the solver's vectors are land-only: one more copy between the two at
every evaluation.

**RECOMMENDATION (a proposal for Andy).** One interface now, ONE implementation (lists over land cells, numbered
in row order), and a second back end only if the neighbor-list measurement shows the indirection costing more
than a share of the pass that Andy names; I would propose 5 % of the pass as that share. What must be decided now,
because deciding it later means the same 373 lines twice, is that call sites speak cells and faces and not rows
and columns. What can wait without paying twice is which back end sits behind `faces()`.

## 5. The vectors (stage 3)

### 5.1 Land-only vectors with ghosts

PETSc gives every rank one unbroken run of global numbers (the study, Part 2, relaying the PetscLayout page). So
an owner per cell means NUMBERING: rank r's land cells get global numbers `start_r .. start_r + n_r - 1`, in the
layout's order (row order inside the region). Then:
- `VecCreateGhost(comm, n_r, PETSC_DECIDE, nghost, ghost_global_numbers, &v)`: a vector whose local form is the
  rank's own entries followed by its ghosts, filled by `VecGhostUpdateBegin/End`. This is the `LocalField` of 4.1
  and matches its numbering (own `0 .. own()-1`, ghosts after).
- An `AO` (application ordering, `AOCreateBasic`) between natural cell numbers and global numbers, for files and
  for the lake code (it replaces `DMDAGetAO`, src/lake_parts.hpp:283).
- `PetscSF` (a "star forest": PETSc's general pattern for moving entries between ranks) for anything else that
  moves, such as the lake fields of away cells while they exist (section 8, margin-walk).

These exist in the laptop's PETSc 3.19.6 headers (`VecCreateGhost`, `VecGhostGetLocalForm`,
`VecGhostUpdateBegin`: petscvec.h:712, 716, 719; `PetscSFSetGraph`: petscsf.h:136; `AOCreateBasic`,
`AOApplicationToPetsc`: petscao.h:44, 63; `SNESSetFunction`: petscsnes.h:410; `ISLocalToGlobalMappingCreate`:
petscis.h:189; `MatSetValuesLocal`: petscmat.h:883) and in 3.24.5 on the cluster. The minimum therefore stays at
CMake's 3.17.1 (CMakeLists.txt:43); not compiled against 3.17 itself (UNVERIFIED there).

### 5.2 The solver without the DMDA

Today the DMDA brings the iterate's ghosts before every evaluation (`DMDASNESSetFunctionLocal`, TG:2071; TG:1446)
and the solver holds the DM (`SNESSetDM`, src/CreateSNES.cpp:41). Under regions the function is set with
`SNESSetFunction(snes, f, FormFunction, ctx)`, and `FormFunction` does the ghost update itself (4.1's
`ghosts_begin/end`) and then the same loops. Three things move with it: the clock wrapper that sits in front of
PETSc's DM function (TG:2081-2082) wraps the plain function instead; `FormInitialGuess` and `FormRHS` take the
layout, not the DM (TG:3332, 3371); and `DMSetApplicationContext` (src/CreateSNES.cpp:40) goes. A DMShell (a DM
whose operations the code supplies) would keep `SNESSetDM`; I see nothing on the default path that needs it and
propose not to use one.

What reaches into the vectors or the DM, checked:
- **Anderson mixing** keeps past iterates and residuals as vectors and takes dot products of them (the study,
  Part 2, relayed: its only DM call makes the solution vector when none is given). It is set at
  src/CreateSNES.cpp:46.
- **The coupling snapshot** saves and restores the context's vectors by `VecDuplicate` and `VecCopy`
  (src/coupling_snapshot.hpp:173-224): layout-agnostic, global and local vectors alike.
- **The estimate's reductions** (TG:2526-2594), **`dev.scaled_residual`'s sums** (TG:4023-4033), **waterStep**
  (TG:1068-1135) and **residualWater** (TG:1136-1175): hand loops over own cells testing the mask, then
  `MPI_Allreduce`. They become loops over the layout's own cells.
- **The Newton and Picard paths**: `DMCreateMatrix` (src/CreateSNES.cpp:470) and `MatSetValuesStencil` /
  `MatZeroRowsColumnsStencil` (TG:4176-4308, 4600-4689). Under regions: `MatCreateAIJ` with the nonzeros of each
  row from the layout's faces (one plus the faces to own cells in the diagonal block, the faces to ghosts off it),
  and `MatSetValuesLocal` through an `ISLocalToGlobalMapping` made from the layout. The ocean rows that
  `MatZeroRowsColumnsStencil` pins today do not exist in a land-only matrix.

### 5.3 When the answer moves

- Stage 1 (DMDA underneath): every vector, every sum and every solver norm is the same: bit-identical.
- Stage 3 with an owner map that reproduces today's rectangles: the solver's own norms and dot products (inside
  SNES and Anderson) run over land entries only, where today they also run over the cells outside the mask. Those
  entries hold `f = x` (TG:3643); whether `x` is exactly 0 there at every iterate, which would make them add
  nothing, I did not determine. Even if they add zeros, a BLAS-style sum groups entries differently when the
  vector is shorter. So: agreement to ROUNDING, not to the bit, as the plan says.
- Stage 3 with any owner map: the order of every global sum changes; agreement as today's runs agree across cuts
  (about 1e-13 m on the fixtures with fixed steps, 1e-07 m on Minneopa: the plan's figures).

## 6. The identity tests that hold each stage

**Stage 1 (bit-identical), at every commit.**
- **The layout check** (PROPOSAL: `output.trace.layout_check`, built on the pattern of `output.trace.pass_check`,
  src/pass_rows.hpp:122-233 and TG:3586-3612, 3886-3893). While a function is being converted, the frozen old
  function stays in the build beside it. At every evaluation both run on the same inputs, the arrays they write
  are filled with NaN first (so an entry left out cannot agree by having been right last time), and every entry is
  compared by its bits: `f`, 1/T where a land cell reads it, and every array the pass writes. Any difference ends
  the run with exit 1 and names the array, rank and cell. The frozen copy goes in the commit after the last
  conversion of that function.
- **Unit identities for the layout** (in `test_dmda.x`, at 1, 2 and 4 ranks):
  `faces(c)` visits exactly the cells `[j +/- 1][i +/- 1]` reads, in the same order, with the same `G` to the bit;
  a face's `G` is the same seen from either side (the shared-face identity of src/test_geometry.cpp, now of one
  stored number); a field taken to rank 0 in natural order and back is the same field (`to_zero` then
  `from_zero`); the sum of `face_flux` over every cell of a closed fixture is the sum over its boundary faces
  (conservation: what leaves one cell enters the next). Each shown to fail on a broken copy (a face left out, a
  face visited out of order, a `G` taken from the wrong side).
- **The suites of the touched area** (tests/check.sh unit and the areas the commit touches: `mpi`, `golden`,
  `coupling`, `lake_in_solve*`, `restart*`; never the whole suite in one go, per the standing rule), and
  Minneopa to equilibrium at 1 and 16 ranks: every raster `0.000e+00` from the build before and the same number of
  evaluations, as section 50 of benchmark/minneopa/results.txt did for the row stretches.

**Stage 3 (regions).**
- **The same per-cell residual, by its bits.** The residual of one cell is a function of its own fields and its
  neighbors' head and 1/T. With the same iterate scattered to both layouts, the land-only layout and the
  rectangle layout must give every land cell the same `f` to the bit (PROPOSAL: a `layout_beside` check that
  evaluates both at every evaluation of a run). Only the solver's global norms differ (5.3).
- **An owner map that reproduces today's rectangles** against stage 1, on every suite: agreement to rounding.
- **Any owner map** (the partition tool's) against rectangles: agreement as today's runs agree across cuts
  (tests/lake_in_solve_ranks, tests/mpi_consistency; about 1e-13 m on the fixtures with fixed steps, 1e-07 m on
  Minneopa).
- **The rank-link tally** (the line at the end of every run: water handed across rank links, sent against
  received; benchmark/minneopa/results.txt, section 53): sent equal to received under every owner map, and its
  fingerprint of links (src/lake_parts.hpp:56-59) printed so that two owner maps can be told apart.
- **Restart across layouts**: a run written under rectangles and continued under regions, and the other way
  (the CUT arms of tests/restart_continues and tests/lake_in_solve_restart, with their guard that the two layouts
  differ: results.txt, section 52b). The restart file is in natural order (src/restart.hpp:57), so it does not
  change with the layout.

## 7. Build order, and the stages revised

### 7.1 The stages, revised (a PROPOSAL; benchmark/REGION_LAYOUT_PLAN.md is not edited)

1. **The model's loops written against cells and faces, with a raster supplier that reproduces today's answer
   to the last bit.** The layout type of 4.1 over the DMDA (4.2). No behavior changes.
2. **The partition, offline.** Done: benchmark/region_partition/ (Part A).
3. **A second layout: land-only regions.** The same type with a rank's cells given by an owner map; land-only
   vectors (5.1); the solver without the DM (5.2). First with an owner map that reproduces rectangles, then with
   the partition tool's.
4. **Lake units follow the regions** (as planned).
5. **Measure and choose the default** (as planned).
6. **Remove what is superseded**: the DMDA layout, `PassRows`, `rank_cut`, `DMDAFullGridGather`.
7. **(New) Other grids** are a new supplier of cells and faces, plus what section 3.5 lists outside the layout.

The plan's stage 1 kept `[j][i]` in padded bounding rectangles; this one replaces `[j][i]` at the call sites. The
cost is in 9.

### 7.2 Stage 1 as commits

Each builds, passes the layout check and the touched area, and is bit-identical; each is small enough to merge
between other work. Counts are views / indexed lines / loops from section 2.2.

| # | commit | touches | test |
|---|---|---|---|
| 1 | `face_flux`: the one face rule (1.4), called from the eight sites; still on `[j][i]` | TG:1006-1028, 3670-3688, 3814-3823, 4243-4266, 4460-4471, 4652-4663, 708-740; WTM.cpp:2400-2403 | bit-identical; one unit case per boundary kind; see the caution below |
| 2 | the raster supplier: faces (`G`, kind, rise) and areas from src/grid_geometry.cpp | new file; no call site | unit: `G` equals `geom_ew`/`geom_jp1`/`geom_jm1` to the bit; shared faces |
| 3 | the layout type over the DMDA (views, faces, ghosts, owner, natural order wrapping `DMDAFullGridGather`) | new file; no call site | the unit identities of section 6 at 1, 2, 4 ranks |
| 4 | the layout check (trace key) and the residual's pass converted | FormFunctionLocal (34 / 77 / 12) | layout check on Minneopa at 1 and 16 ranks and on the lake_in_solve fixtures |
| 5 | the explicit first-stage flux and its predictor | compute_tr_explicit (13/13/4), first_stage_from_line (4/5/2) | layout check |
| 6 | the books | accumulate_ocean_outflow (10/19/4), accumulate_tr_bdf2_step_fluxes (7/8/4), accumulate_budget_terms (3/10/2) | ledgers unchanged to the bit (tests/local_ledger, budget suites) |
| 7 | the solver's own checks and starts | waterStep (5/5/2), residualWater (5/4/2), evaluated_at_accepted (1/1/2), FormInitialGuess (5/1/2), FormRHS (3/3/2), set_starting_values (0/5/2) | iteration counts and rasters the same |
| 8-9 | the step in TG | update (15 / 50 / 10), in two commits | area suites; Minneopa |
| 10 | the recharge and coupling in WTM.cpp | distributed_recharge (4/10/2), apply_carried_lake_rates (10/27/4), solve_lake_rates (1/1/2), scatter_into_owned, accumulate_into_owned, gather_owned_to_zero (1/1/2 each), coupling_carrier_is_nonzero (0/3/4), build_step_recharge (0/3/0), couple_surface_and_recharge (0/5/2) | coupling suites |
| 11 | the diagnostics and the run in WTM.cpp | recharge_grid_residual, cells_below_all_neighbors (4/6/4), report_trace, budget_trace_before, update (5/21/2), run (2/2/0) | traces the same |
| 12 | `DMDA_Array_Pack` goes: its 13 run-long views become views made where used | 57 uses in WTM.cpp, 55 in TG (`dmdapack.<field>[`) | all of the above |
| 13 | files through the layout | 26 lines calling `gatherToZero`/`scatterFromZero` | restart suites; rasters the same |
| 14 | the lake code's two DMDA calls | src/lake_parts.hpp:86-98, 282-291 | tests/lake_in_solve_ranks; `cells_at_home` and the link fingerprint the same |
| 15 | `PassRows` replaced by the layout's list of cells the rank computes | src/pass_rows.hpp, TG:3588-3647 | the layout check replaces pass_check |
| 16 | the Newton Jacobian and the Picard paths | FormJacobianLocal (15/18/2), FormPicardRHS (17/28/2), FormPicardOperator (16/15/6) | tests/newton_solver, picard suites; may wait for newton-trial (section 8) |
| 17 | tests and tools that read rank rectangles | section 2.2's list | their own runs |

DONE (2026-12-25): 1 to 4, and 15 for the residual's pass. The pass visits the layout's `PassCells`, which are the
rank's land cells, and reads its faces from the `FaceTable`. `PassRows` is gone, and with it `output.trace.pass_check`:
the cells computed are the land cells and nothing else, so there is no second set to compare them with. The frozen pass
and `output.trace.layout_check` went after the last conversion. A cell outside the mask is on a list of its own, and the
one thing written there is its row for the solver, f = x. The face table is made again wherever the ground is filled (`scatter_static_fields`), since it
holds the ground's rise at the map's edge. Its size: four faces of 24 bytes and an area of 8 for each own cell,
104 bytes. Row 4 was checked on small fixtures, and not on Minneopa.

DONE (2026-12-25): 5 to 9, one function to a commit. Rasters, ledger lines and solver counts are the same to the last
bit, before against after, on the 17 suites and the small arms that reach these loops, at one rank and at several; not
on Minneopa. Each site kept its own rule for the ocean and its own form of the area: compute_tr_explicit divided by the
solver's (cellsize_n_s² / geom_ew), the books multiply by theirs (`area`, cellsize_n_s × cellsize_e_w). Both are one
rule now: see below. Two things no run can show. The ocean cells' loss in
set_starting_values multiplies a table that is set to 0 there before the first step (src/irf.cpp). And the cell that
moved most (`last_dh_at`) is computed at every step and read by nothing.

DONE (2026-12-25): the rest of src/transient_groundwater.cpp, and row 16. The loops no row above names go over the
layout's cells: `ledger_stage_trace`, `count_crossings`, and in FormFunctionLocal the copy of the last evaluated state,
the lake cells' residual, the damping and the ledger's copy of the residual. The three gathers (`gather_wtd_to_all` and
the two excesses to rank zero) and the scatter of the lake members go through `to_zero` and `from_zero`, straight from
the vector itself, with no copy into `wtd_global` first. FormJacobianLocal, FormPicardRHS and FormPicardOperator go over
own cells and the FaceTable's faces, and write the matrix by global numbers (`MatSetValues`, `MatZeroRowsColumns`) in
place of the DMDA's stencils: the solver counts and the rasters are the same to the last bit. No loop over a
rank's own cells is left by rows and columns. FormFunctionLocal still takes its arrays from the DMDA and hands them to
the layout's views.

DONE (2026-12-25): 10, 11 and 14. The loops of src/WTM.cpp over a rank's own cells run over the layout, and so do four
that section 2.2 did not name: the sums of `budget_trace_sample`, `shed_unrouted_surface_water`,
`spend_coupling_handoff` and `remove_standing_water`, and the land counts of PASSCHECK and RANKTIME. What is left there
by rows and columns covers the whole grid on rank 0 (the inputs' check, the lake rates, the recharge build, the
infiltration excess, FillSpillMerge's arrays and the table of record), or reads the DMDA's own cut (`report_rank_cut`).
`LakeParts::build` takes the layout. `neighbor_heads` and
`all_land_around` have a form over a cell's faces, held to the form over rows and columns by a unit case.

DONE (2026-12-25): 12. No array of the model's vectors is held through the run: each function makes its `read_own` and
`write_own` views where it uses them and gives them back before a copy, an exchange, or a solve touches the vector. No
two write views of one vector are open at once. What the struct's comments said is on the vectors in `AppCtx`, and
src/DMDA_array_pack.cpp / .hpp, which only fill the vectors now, are src/fill_vectors.cpp / .hpp. What the held arrays
had hidden:

- PETSc keeps a vector's norms until an array is given back. The held arrays never were, so the check in
  src/coupling_snapshot.hpp that reports a vector moving outside the rollback set compared a norm with itself and could
  not see any vector the pack held. It can now. The three vectors that move at every pass by design (the recharge grid,
  the ET level, the infiltration-excess level) are named there as the coupling's iterate and left out of the report.
- `wtd_global` stays as a scratch vector where the model adds into, or works on, a field that is not yet a vector's
  own. Copies through it that were there only because the target's array was held are gone: `from_zero` fills the vector.

DONE (2026-12-25): 13 outside src/transient_groundwater.cpp, and 17. Every whole field that src/WTM.cpp and
src/DMDA_array_pack.cpp move between rank 0 and the ranks, the restart file's table one step back among them, goes
through the layout's `to_zero` and `from_zero`. Rasters, the restart files' fields and metadata, and solver counts are
the same, before against after, on small fixtures at one rank and at several. Of the 19 sites, each broken in turn, 18
show in a raster. The one that does not is the skim given back (`g_flow.returned`), which the reported table alone
reads: broken, it left every raster of skim_return, marginal_lake, lake_fill and multilake as it was, and why no
fixture reports after such a pass was not determined. `gatherToAll` had no caller in the model and is gone.
`full_grid_gather` is gone too: the layout's gather is the only one. The tests and tools of section 2.2's list, read one
by one:

- Changed. The CUT arms of tests/restart_continues and tests/lake_in_solve_restart ask that some rank hold another
  number of cells, or of land cells, in one half than in the other, by the RANKTIME lines, whatever shape the cells make
  (`held` in tests/restart_books.py). src/test_dmda_gather.cpp goes through the layout.
- Need nothing. rank_cut_table.py and pass_by_cells.py read counts and seconds by rank, not rectangles as section 2.2
  has it. Where the ranks hold land alone, pass_by_cells.py has no second coefficient to find. tests/pass_rows went with
  `pass_check`.
- About rectangles by nature. src/rank_cut.hpp with src/test_rank_cut.cpp, `report_rank_cut`, and
  tests/wtm_rank_cut.sh, which sets `parallel.rank_cut` for a whole suite: replaced by the owner map (7.3, item 5) and
  its own unit cases. src/test_pass_rows.cpp: replaced by the case on `PassCells` in src/test_layout.cpp.
  cells_by_rank.py works out PETSc's rectangles to compare straight cuts: replaced by
  benchmark/region_partition/partition.py for a map not yet run, and by RANKTIME's counts for a run.

DONE (2026-12-25): one rule for an ocean neighbor. The eight copies of the face rule did not all treat it alike:
compute_tr_explicit took head 0, and the residual and Newton's Jacobian took that cell's current iterate. Commit 1 kept
each. The iterate there is 0 all the same: the ground and the water table are set to 0 outside the mask before the first
step and at every report of a transient run (src/irf.cpp), so FormInitialGuess gives 0, FormRHS gives 0, and f = x keeps
it. So `far_side` takes head 0 across an OCEAN face for every caller, which is also the rule a layout needs whose ocean
cells are nobody's.

DONE (2026-12-25): one cell area. The solver divided by cellsize_n_s² / geom_ew, which is the area with three roundings
in it, and the books, FillSpillMerge and the lakes used cellsize_n_s × cellsize_e_w, with one. The second is kept, so
that a volume leaves the solve and enters the books by the same number.

### 7.3 Stage 3 as commits

1. The land-only layout: numbering from an owner map, `VecCreateGhost`, the `AO`, the ghost lists; unit cases on
   small fixtures at 1 to 4 ranks (the ghost update brings the right neighbors; natural order round trip; an owner
   map of rectangles gives each rank the land cells the DMDA gives it).
   DONE (2026-12-25), beside the model: no model run makes one yet. `Layout` is still one type; it is made from the DMDA
   or from an owner map (src/region_cells.hpp), and a loop makes the same calls on either. Held by the unit cases of
   src/test_region_layout.cpp at 1, 2, 3, 4, 6 and 8 ranks. Four things differ from what is planned above and in 5.1:
   - THE SHORE. The loops read 1/T at the cell across an OCEAN face: the flux through a coast is made with both sides'
     1/T, and the one out there comes from that cell's own ground, e-folding depth and conductivity. The face's kind
     cannot give it. So a rank keeps a place, in its vectors with ghosts only, for each ocean cell beside its land.
     Nobody owns those cells, the solver's vectors do not have them, the ghost update leaves them alone, and
     `from_zero_held` fills them. **Item 2 must fill the ground, the e-folding depth, the conductivity and the mask with
     it.** The head and the depth to water there stay at a new vector's 0, the sea's.
   - The owner and the global number of a cell come from the runs of cells that one rank owns along the grid's order,
     which every rank has, and not from an `AO`, which keeps numbers for every cell on every rank. For a cell of the
     ocean there is no answer, and to ask throws; `stored(cell)` says beforehand.
   - The ghost update is a `VecScatter` into a separate vector with ghosts, not `VecCreateGhost`: the model pairs one
     vector with ghosts with several fields, and the shore needs its places.
   - An array that is out, which the DMDA's loops index [j][i], is one row here: `read_own_rows(&array)`.
   On rank 0 an ocean cell of a gathered field gets `Layout::not_stored`, 0. Under item 2, LakeParts must not ask
   `owner_of` or `global_of` of an ocean cell.
2. The context's vectors made by the layout (`make_global_vectors`, `make_local_vectors`, src/CreateSNES.hpp:550-591);
   the solver without the DM (5.2); the clock wrapper. Under the rectangle layout nothing changes.
3. Files through the `AO`.
4. The Newton and Picard matrices from the layout's faces (5.2).
5. A key to choose the layout (PROPOSAL: `parallel.layout: rectangles | regions`, with `parallel.owner_map: <file>`
   written by benchmark/region_partition/partition.py), and its rows in config.yaml.
6. The identities of section 6, stage 3, on the touched areas and Minneopa.

DONE (2026-12-25): 2 and 4. No model run is on a land-only layout yet. The solver is not given the DMDA:
`FormFunctionLocal` and `FormJacobianLocal` are plain SNES callbacks that bring the ghost cells themselves, and the
vectors come from the layout's `make_vector` and `make_vector_with_ghosts`. The mask, the ground, the e-folding depth
and the conductivity are filled by `from_zero_held`, so that the ocean cells beside a rank's land are there too. The
matrices are made at their first solve by `make_face_matrix` (src/face_matrix.hpp), with the same places as
`DMCreateMatrix`'s, the ocean's columns among them; over an owner map `column_across` gives an ocean cell no column.
The unit cases (src/test_solver_vectors.cpp) hold a nonlinear diffusion problem registered both ways to the same
iterates and counts, and the land alone on a layout from an owner map, one rank without a cell, to the same answer
within 1e-9. What the DMDA gave a solver that held it, and nothing replaces: geometric multigrid (`-pc_type mg`), grid
sequencing (`-snes_grid_sequence`), the coloring of a finite-difference Jacobian (`-snes_fd_color`), and
`-dm_mat_type`. The model uses none of them unless one is asked for on the command line.

DONE (2026-12-25): 3 and 5, and 6 on the small landscapes. The model runs on regions of any shape, model: sequentially_coupled and
model: fully_coupled alike: `parallel.layout: regions` with `parallel.owner_map: <file>`. The two names are a PROPOSAL and
stand in one place, src/parameters.hpp (`kLayoutKey`, `kOwnerMapKey`). src/owner_map.hpp reads the map and says what is
wrong with one; `make_layout` in src/WTM.cpp makes the layout, and after it no line of a run asks which it is. Files go
through `to_zero` and `from_zero`, which make the change to natural order, so a restart file written under one layout
is read under the other. All 20 owner maps that tests/regions runs by default agree with the run on 1 rank to within
the bounds the rectangles are held to (job 11148407, commit d648d4db; the numbers are in tests/regions/run.sh). What
the runs found: a cell that no depression holds could count as a lake for a step, on a rounding of FillSpillMerge's
(CHANGELOG, "A cell no depression holds has no lake"). NOT YET TESTED: Minneopa at its own size.

DONE (2026-12-25), compiled and not run: the cells come from a supply (`CellSupply`, src/cell_supply.hpp: how many
cells, the area of one, the faces of one and the cells across them), and a cell may have any number of faces
(`FaceTable`). There are two supplies: the raster (`RasterFaces`), which every other run uses, and a list of rectangular
cells (`CellList`, src/cell_list.hpp), which `model: fully_coupled` uses under `parallel.layout: regions`.
A cell of the list has a column and a row, which serve to find its neighbors, to look up its row's geometry and to read
and write files; what is not in the list does not exist and takes no memory. Its outline is COAST or CATCHMENT_BOUNDARY (1.3).

Rank 0 holds no rectangle either in such a run (2026-12-25, compiled and not run). `ArrayPack`'s fields are flat, one
value a cell (`CellField`, src/cell_field.hpp), and `arp.cells` is the list, or null where the cells are the whole
raster's. src/raster_fields.hpp is the one place where a file becomes a field and a field a file; the sequentially coupled model sees
its fields as rasters through views of the same memory (`RasterArrays`, src/raster_arrays.hpp), which a list refuses. The
owner map stays a raster, and the list takes its cells' owners from it. What still needs a whole raster is
FillSpillMerge and `GetDepressionHierarchy`, and only the sequentially coupled model uses them: the fully coupled model takes its
depressions from the hierarchy for a network of cells (src/network_of_study_area.hpp), on a list and on a full raster.
At the raster's own border, `catchment_boundary` lets surface water out in both. `dirichlet_sea_level`, which only a
raster takes, does not: the border has always been closed to surface water there.

Then stage 4 (lake units follow the regions): `dev.lake_owners` and LakeParts' separate assignment go.

## 8. The branches in flight, and when stage 1 should land

Read from their notes in the session's scratchpad (`agents/<name>.md`) at this writing.

| branch | what it changes | what this design means for it |
|---|---|---|
| pass-by-tolerance | the coupling's start and stop rules in WTM.cpp take_step (`coupling_handoff` read cell by cell, recharge_grid_residual) | its cell loops are in commit 10-11's functions; land it before stage 1 |
| step-growth | the step controller in WTM.cpp (growth by cost, the PI law): scalars, few cell loops | little overlap; either order |
| equilibrium-path | the equilibrium run's loop in `run()` (WTM.cpp:3659 on), its stop test over land | its loops are commit 11's; land it first |
| newton-trial | a Newton solve with an assembled groundwater Jacobian as preconditioner | a land-only layout changes the matrix's layout too (5.2). Either it lands first and is converted in commit 16, or its assembly is written against `faces()` from the start, with preallocation from the layout; I would ask it to do the second if it is merged after commit 3 |
| margin-walk | stage one: src/lake_network.hpp only (no layout); stage two (its C6): the lake fields' gathers and scatters, "home cells stored in lake order, away scatter" (benchmark/minneopa/margin_walk_design.md:186) | stage one: no overlap. Stage two should be built against this design: a lake cell is then a `LocalCell` of the layout when it is the rank's own (a permutation of own cells, an index list, no gather), and an away cell goes through one `PetscSF` that the layout makes; under stage 4 every lake cell is at home and the away exchange disappears. So stage two should come after commit 3 and use the layout's cell numbers, not `[j][i]` and not LakeParts' `VecScatter` |
| cell-pass-profile | measures the pass: flags, a profile, and the neighbor-list throwaway (73cf9e3d) | it decides 4.3's one or two back ends; whatever it recommends for how arrays are reached is to be done inside the layout's views, in stage 1, once |
| walk-reuse-study | a probe in src/lake_network.hpp and at the walk's call site | no overlap |
| restart-transit (merged at 122d9855) | the carried-state table; the restart file's bands | the file is in natural order; unchanged by any layout; its leveling function on rank 0 stays raster (FillSpillMerge) |
| default-coherence | config.yaml's documentation of every key | the new keys of 7.3 (5) go through the same audit |
| removed-water-books | the booking of removed water in take_step (rank 0) | rank-0 full arrays; little overlap |

**When.** Stage 1's commit 1 (`face_flux`), 2 (the raster supplier) and 3 (the layout type) add code and change
no call site except the eight face blocks, so they can land now, between the other work. Commits 4 to 17 rewrite
the loops and should follow the merges of pass-by-tolerance, equilibrium-path, removed-water-books and (or with)
newton-trial, which edit the same functions, and should come before margin-walk's stage two, so that it is
written once against the layout.

## 9. Cost and risk, plainly

**Size.** Stage 1: commits 1 to 3 are new code, perhaps 600 to 900 lines with their tests (my estimate);
commits 4 to 17 touch the 206 views, 373 indexed lines and 142 loops of section 2, in about 45 functions of two
files. Stage 3: a land-only layout of perhaps 400 to 700 lines, the vectors' construction, the solver's
registration, the matrices, the key. The plan's version of stage 1 (keep `[j][i]`, change where the arrays come
from) touched the same views and loops but not the indexed lines; this version also rewrites the indexed lines,
so it is the larger change now by those 373 lines, and the smaller one over the life of the model, since a grid
that is not a raster would otherwise rewrite them again.

**What is gained.** One change gives regions, land-only vectors and the way to other grids; no padded rectangles
(Part A: 3.6 to 6.4 times a region's cells saved in every local array on Minneopa); partition by any method that
gives an owner per cell (the tool here, or a graph partitioner); one face rule where there are eight.

**What is given up of the DMDA's conveniences.** `[j][i]` views; the ghost ring by rectangle and the automatic
ghost update before each evaluation; natural ordering and the `AO` for free; `DMCreateMatrix` with its
preallocation and `MatSetValuesStencil`; DMDA's geometric multigrid (not used on the default path); the
`-da_processors_x/y` options (src/WTM.cpp:154-155 reads them for the cut). Each becomes the layout's code.

**What could go wrong.**
- **Speed of the pass.** Unmeasured until job 11080915 reports (4.3). If lists cost more than the share Andy
  names, the second back end is the remedy, behind the same calls.
- **Bit-identity in stage 1** rests on keeping every loop's order of arithmetic; the layout check catches any
  slip at the evaluation where it happens.
- **Long-held views.** `DMDA_Array_Pack`'s views are held for the whole run (2.2); a view held across a write by
  another path is a defect class the project has met. Removed (row 12).
- **Neighbors on more ranks.** Part A: up to 18 neighbor ranks at 64 on Minneopa, against at most 4 for
  rectangles, and 940 land ghosts a rank at 16 against DMDA rings of 468 to 576 cells (results.txt (6d)). Where
  shared nodes made runs wait (results.txt, section 46g), more neighbors is more places to wait. The cost of this
  is not measured.
- **Rank 0 stays raster.** Input, output, the restart file, the depression hierarchy and FillSpillMerge all run
  on rank-0 full arrays; a land-only layout does not change their memory, which for a continent is the limit
  issue 20 names.

**What I could not determine by reading.** Whether the iterate is exactly 0 outside the mask at every evaluation
(7.2, caution; 5.3); the share of a run spent in the solver's vector arithmetic over cells outside the mask (the
study's open item 2); what lists cost in the pass (in flight); whether any tool outside the repository parses the
DMDA's rectangles.

## 10. Stage 4: the lakes on regions (2026-12-25)

**The lakes already follow the regions. No change of the model's arithmetic is needed.** `LakeParts::build`
(src/lake_parts.hpp) asks two things about the grid: which rank holds a cell (`owner_of`) and where the cell stands
in a field's vector (`global_of`). Nothing in the file goes by rows, columns, rectangles or the DMDA. From those two
answers it makes:

- **the rank that walks each lake unit**: the one that holds most of the unit's cells, the lowest of them if two
  hold as many (`dev.lake_owners: cells`, the default). Where the grid is cut at saddles every unit lies in one
  region, so the region's rank walks it, all its cells are at home, and only what spills over a sill travels;
- **one scatter**, which brings the values of the unit's cells to that rank and takes the answers back, wherever the
  cells lie. This is what carries a lake that is cut;
- **the links**: a record of what spilled, from the walking rank of one unit to that of the next, level by level.
  A level counts the rank crossings on a chain, whatever shape the regions have.

The layout made from an owner map (stage 3) has the same two functions, so `build` and its call in
src/transient_groundwater.cpp stay as they are; only the comments of `build`, which spoke of rectangles, are changed.
That layout throws when it is asked who owns a cell outside the mask. LakeParts asks only of the cells of lakes, and
those are land (build_lake_set, src/WTM.cpp, takes no others); the unit case would throw if it asked of another.

**What is tested** (src/test_lake_network.cpp, "lake parts: whatever cells the ranks hold ..."). Each landscape of
tests/landscapes with its own hierarchy, at 1, 2, 3, 4, 6 and 8 ranks (a map with more regions than ranks deals them
round), under both owner rules, from a wet and from a dry start. The cuts: the committed maps of 2, 4 and 16 regions;
the same with every unit whole, which puts the cuts at saddles; units dealt to the ranks one by one; through the
middle of the largest lake, either rank first; each lake group's pits dealt to three regions; cell by cell; the first
or the last rank without a cell; every cell on one rank. The ranks' cells are a `Layout` made from
the owner map. Asked of each:

- every unit is walked once, with all its cells on one rank, under `cells` the rank that holds most of them;
- each cell's value, which names the cell, reaches that rank, and what the rank gives back stands at that cell and
  no other;
- with the cuts at saddles no lake cell is away from home;
- the records sent and the records received are the same set (level, leaf, changes, lumps, water), none is refused,
  and no leaf gets more of them than there are links to it;
- stored water, evaporation and shed water at every cell are those of the walk on one rank within 1e-12 of their
  size (or 1e-12 m, if larger), and each cell is under the same lake.

It passes at 1, 2, 3, 4, 6 and 8 ranks (Agate, job 11144392). On 4 ranks: 416 cuts, 810 units cut, 2645 records over
links, 0.98 of 2.0 million values the same to the last bit as on one rank, the largest difference 7.3e-12 m. With a
unit given to rank `u % ranks` in place of the rank with most of its cells it fails, and so it does with the lumps
halved on their way. The model's own answers did not move: 199 of 199 rasters of lake_in_solve_ranks,
lake_in_solve_restart and lake_in_solve_sills are the same bytes as before (job 11144155).

**The committed owner maps cut through lakes.** partition.py splits a unit that has more land than half a mean region
(`--split 0.5`), and a small landscape of a few pits has such units: `round`, one pit, is cut in 2, in 4 and in 16. Those
are hard cuts, and a model run on them does not show what cuts at saddles give. A map of
whole units comes from a share as large as the number of regions (`--split 16` for 16), since no unit has more land than
that; `--whole` only prints a table. On the real grids the split sets in late (results.txt, section 4).

**The tool and the model name different walkers for a split unit.** The tool gives it to the region that holds the
leaf with the most land; the model to the rank with most of its cells. The model's rule leaves the fewest cells away
from home, and nothing in the model reads the tool's choice. Where units are split, the lake work by rank that the
tool prints is therefore not quite what a run will have.

**What is left for later, once regions are the default (for Andy).** `dev.lake_owners: catchment` gathers
subcatchments on a rank while the grid is cut otherwise. Regions along the drainage do that with the cells themselves,
so under them the key has nothing left to choose. Taking it out removes about 50 lines of `build` and its argument, the
argument and the message in src/transient_groundwater.cpp, the key in src/parameters.cpp, src/parameters.hpp and the
record in src/WTM.cpp, and the `catchment` arms of tests/lake_in_solve_ranks, tests/lake_in_solve_adaptive and
tests/golden_in_solve (with its reference). Under rectangles the key still acts, so it should stay as long as they do.
