# Regions of any shape: the design of the layout layer (stages 1 and 3)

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
| `G` for an east or west face | connection | `cellsize_n_s / cellsize_e_w[j]`, the same for both | src/grid_geometry.cpp:140; stored per cell in `geom_ew_vec` (CreateSNES.hpp:28) |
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
| A cell outside the mask is a row of the system with `f = x` (its head held at 0) | TG:3643, 3651-3652 | Not a cell at all in a land-only layout. A land cell's face toward it is an OCEAN connection: neighbor head 0, neighbor `tau` the ocean cell's, which is constant in a run (head 0, topography 0 outside the mask, src/irf.cpp:417; fixed `fdepth`, `ksat`), so it is computed once. In stage 1 (rectangles, bit-identical) the ocean cell stays a cell and nothing changes. |
| An off-map face of a land cell, `boundaries.land: neumann_toposlope` (default): ghost head `x_c + (topo_c - topo_inland)`, ghost `tau = tau_c`, where `inland` is the cell opposite, `(2j - nj, 2i - ni)` | TG:3676-3680 | An EDGE connection that carries one number, the terrain rise `topo_c - topo_opposite`, computed once by the raster supplier (it is the only place "the cell opposite" means anything). |
| Off-map face under `dirichlet_sea_level`: head 0, `tau` of the cell's own column at the surface | TG:3673-3675 | An EDGE connection of the second kind; its `tau` is computed from the cell's own fields, as today. |
| The same three rules again, to book what crosses them | accumulate_ocean_outflow, TG:708-740 | The same connection kinds, read by the same function. |

### 1.4 The face rule is written out eight times today

The four-face sum, with its three boundary rules, appears as its own lambda or block in:
compute_tr_explicit TG:1006-1028; FormFunctionLocal TG:3670-3688; the conductance sum for `dev.scaled_residual`
TG:3814-3823; FormJacobianLocal TG:4243-4266; FormPicardRHS TG:4460-4471; FormPicardOperator TG:4652-4663;
accumulate_ocean_outflow TG:708-740; and a fifth neighbor test in cells_below_all_neighbors src/WTM.cpp:2400-2403.
Comments at TG:724-726 record that a booking which differed from the solve's flux was a defect of this kind.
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
typed object with a lifetime, not a raw pointer.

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
`j * Mx + i` through `DMDAGlobalToNatural` (:93-109); 44 call lines of `gatherToZero` and `scatterFromZero`.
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
