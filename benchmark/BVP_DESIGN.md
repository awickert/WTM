# The boundary-value problem (BVP): `run.type: bvp`

THE GROUNDWATER SOLVED ONCE AS A BOUNDARY-VALUE PROBLEM, against lake levels that are given. Called the BVP, and not
the "steady" run it was first named: Andy, 2026-12-26, "'Steady' could also be the equilibrium solution, and in fact,
more likely could be this. Why not 'BVP'?" The equilibrium run is the model's steady state; this run is a different
way to reach a table, and tests/bvp_equals_equilibrium holds the two to each other.

Andy Wickert, 2026-12-26: a spin-up that "know[s] where the water level is in the lakes, and then solve[s]
Laplace's equation with a precipitation minus evapotranspiration source term everywhere, and so solve[s]
everything as a boundary value problem"; "a different kind of run, with its own [config] and everything set up
for the boundary value problem"; on the solver, "perhaps start out with the Anderson iteration and move from
there."

This file is the design, written before the code. The BVP is defined by its boundaries: the lake levels are
PRESCRIBED, and the groundwater is solved once, with no storage, against them. A BVP has known boundaries (Andy,
2026-12-26), so solving the lake levels from their budgets is not part of it: the time-stepping equilibrium run finds
the lake levels. (A separate tool that would, a "direct equilibrium solver (lake levels unknown)", was not adopted;
its design notes are on branch direct-equilibrium (benchmark/DIRECT_EQUILIBRIUM_DESIGN.md).)

TWO USES, AND THE FIRST IS FIRST-CLASS (Andy, through the coordinator, 2026-12-26: "I also would love for there to be
a completely separate runnable boundary value problem solver. Something I'd like to do is, if I know where all the
lakes are, infer what [the] groundwater table is doing between them."):

1. KNOWN LAKES. `bvp.lakes: raster:<path>`, a raster of mapped or lidar lake water surfaces, is the primary
   use. The run stands on its own, from its own reference config (`config_bvp.yaml`), with no transient machinery,
   and writes the inferred water table between the lakes, the seepage cells, and each lake's net exchange with the
   groundwater (section 6).
2. A START for an equilibrium run (`lakes: ground | spill | full`), whose answer any run takes with
   `run.initial_water_table: <path>`.

A RASTER OF LEVELS, NOT A MASK AND ONE LEVEL A LAKE. A raster of levels says everything the mask-and-levels form says
(one value repeated over a lake's cells), needs no rule for what counts as one lake or how a level is matched to its
extent, carries a lake that is not flat where the mapping says so, and is what a lidar water surface already is.
The lakes are recovered for the outputs (cells held, joined through their 8 neighbors).

ONE BINARY. The BVP run is `run.type: bvp` of `wtm.x`, not a separate executable: the residual calls the same
face flux, transmissivity, boundary faces and evaporation as the time-stepping solve, which is what makes "the
model's equilibrium for those lakes" true by construction, and a separate executable would have to link all of that
anyway (the layout, the face table, the inputs and the restart file). No structural reason for a second executable
was found: what a BVP run does not need is refused in its config, not compiled out.

## 1. What the BVP run solves

For every land cell c that is not a held lake cell (section 3), with h the head and w = h - z the depth of the
water table (z the ground):

    F_c(h) = (1 / A_c) * sum over the faces of c of q_face(h)  +  E_c(w_c)  -  R_c  =  0      (free cell)
    w_c <= 0,   seepage s_c = -F_c >= 0,   w_c * s_c = 0                                      (the ground)

and on a held lake cell, h_c = level_c. Here

* `q_face` is the model's own face flux, outward, m3/s: `wtm::face_flux` with the harmonic mean of the two
  sides' 1/T, through the face table (`src/face_flux.hpp`, `src/layout.hpp`). The same function the transient
  residual, Newton's Jacobian and Picard's operator call, so every boundary is the one an equilibrium run has:
  a coast at head 0 with the surface 1/T beyond it, an outlet at its own ground, a catchment boundary that
  nothing crosses, and the raster's land edge by `boundaries.land` (terrain-following no-flow by default).
* `T` is the instantaneous transmissivity, `interblockTransmissivity(w, ., fdepth, ksat, smooth)`, the piecewise
  Fan form unless a `solver.smoothing.ksat_*` width is set. `solver.t_bar` is refused (it averages T over a
  step, and there is no step).
* `R_c`: precipitation less the runoff ratio's share, m/s, as `surface_water.runoff_ratio_of` splits it (`wtm::split_rain`,
  since 2026-12-26): `(1 - r_c) P_c` under `precipitation`, `P_c - r_c max(0, P_c - L_c)` under `surplus`. Where the
  text below meets evaporation from R_c, read `surplus`'s met share, all of P_c.
* `E_c(w) = min(L_c, R_c) + (L_c - R_c)_+ * a(V(w))` (`wtm::land_rate`, since 2026-12-26; until then `L_c * a`):
  the land evaporation rate L_c (`evaporation` raster) that the rain reaching the ground, R_c above (Andy,
  2026-12-26: "ET should apply only to what infiltrates"; `wtm::precip_reaching_ground`), meets, at any depth, and the deficit times the depth ramp, a straight line in stored water V from 1
  at the surface to 0 at `evaporation.extinction_depth`,
  a = clamp((V - V_x) / (V_s - V_x), 0, 1), V_s = storedVolume(0), V_x = storedVolume(-d_ext).
  This is Andy's rule of July 2026 (issue #4, 896ab5cb): the extinction depth bounds what a cell's deficit draws
  from its table, not what its rain supplies.
* The seepage is the active set's: a cell whose table would rise above the ground is held there, and what its
  equation then asks to remove (s_c) leaves the ground as surface water.

Storage is dropped: no storedVolume difference, no step length, no TR-BDF2 stage.

## 2. Is this the model's own equilibrium? The recharge term by term

The BVP answer is meant to be the fully coupled model's equilibrium for the given lake levels. What the
fully coupled model adds to and takes from a land cell's ground water, and whether any of it depends on time or on
the step (read from `src/WTM.cpp` `build_cell`, `distributed_recharge`, `build_step_recharge`; and
`src/transient_groundwater.cpp` `FormFunctionLocal`, `tr_stage` 1 and 2):

| term | in the transient model | depends on the step? | in the BVP run |
|---|---|---|---|
| precipitation P | `precip / yr * dt`, rasters constant in an equilibrium run | the depth scales with dt; the RATE does not | the rate P |
| runoff ratio r | `ie = r * rech` taken off on land where rech > 0 (`build_cell`); `et_applied_elsewhere` is true in the fully coupled model, so rech = P dt and ie = r P dt; ie goes to the lakes (`lake_direct_full`) | no (a share) | R = (1 - r) P |
| land evaporation | along the cell's path through a stage of length tau (`evaporation_path`, `LineRamp`): dV/dt = inflow - E(V) below ground, E = min(L, R) + (L - R)_+ a(V) (`land_rate`, since 2026-12-26; L a(V) before); L at and above the surface on a cell no lake stands on | the stage's integral depends on tau, but only because V moves during it; with V stationary the rate is E(V) for any tau | E(V(w)), the path's own rate. A unit test holds them to each other: a path started at the V where the inflow equals E(V) stays there and evaporates inflow x tau, with and without precipitation |
| open-water evaporation | only on a cell a lake may stand on (`pondable`) | no | lake cells are held (section 3), so it does not enter the groundwater equations |
| skim / seepage | the active set: max(w - ceiling, R), what is discarded is shed | no | the same complementarity, ceiling = ground |
| coupling hand-off, FillSpillMerge | not used by the fully coupled model since 2026-12-25 (CHANGELOG, Unreleased); the extended FSM moves surface water to depressions, i.e. to lake cells | - | none on non-lake land. INFERENCE from the code and the CHANGELOG: water routed over the surface ends where water stands, which is a lake cell, and those are held |
| storage | (V(w) - V(w^n)) and the stage weights | yes | dropped |
| transmissivity | instantaneous, or T-bar under `solver.t_bar` | T-bar only | instantaneous; t_bar refused |

No term the BVP run keeps depends on the step. So the BVP can be made consistent with the model's
equilibrium, and the build goes ahead.

What the BVP does NOT reproduce is the lake budget: a held lake supplies or takes whatever the ground asks, and
its evaporation and runoff are not balanced against that. The time-stepping equilibrium run finds the lake levels
from their budgets. The BVP answer is therefore the
model's equilibrium for the ground water AROUND the lakes, given lakes at the stated levels, and a start for an
equilibrium run, which then finds the lake levels.

## 3. The lakes: `bvp.lakes`

    raster:<path>   a level per cell from a raster on the inputs' grid; a cell whose level is at or above its
                    ground is held there, and every other cell is capped at its ground
    ground          no cell is held: every land cell, a closed depression's included, is capped at its ground
    spill           every cell under its leaf depression's spill level is held at that level: the lake full
                    to the sill over which it spills
    full            every depression full: a cell is held at the sill of the largest depression it lies in that does
                    not spill to the sea or an outlet (label[c] and its parents, up to the one with ocean_parent)

HELD means a Dirichlet head (f = h - level): the lake is the boundary the ground water is solved against, which
is Andy's "know where the water level is in the lakes ... and solve everything as a boundary value problem". A
held lake can therefore feed the ground around it, as a real lake at that level would.

THE SPILL LEVEL, exactly: the fully coupled model's depression hierarchy (`g_drainage.hierarchy`, from
`wtm::hierarchy_of_network` on rank 0, the one the extended FSM is read from) gives each cell its leaf
depression, `label[c]`, and each depression its spill elevation, `deps[label].out_elev`. A land cell c is held
at `out_elev(label[c])` when `label[c]` is not the ocean, that level is finite, and it is at or above z_c.

AT OR ABOVE, not above (changed after the first Minneopa measurements, 2026-12-26): a lake can stand ON a ground at its
own level at no depth (the extended FSM's "stays on that ground"; the DEM's flats), and such a cell is the lake's.
Given the levels of a settled run's lakes taken as the cells with water above their ground, a cell whose ground is its
neighbor lake's level stood at its ground in the settled run and 0.33 m below it in the BVP answer (Agate jobs
11253908, 11254693).

A cell of a leaf's catchment below the leaf's spill level is a cell the leaf's lake covers when full, because the
leaf's region is flooded from its pit in order of elevation up to that sill.

`full` WAS A PROPOSAL AND IS BUILT (2026-12-26), on the evidence: `spill` uses the LEAF's sill, and on Minneopa it held
48,931 cells where the settled run stands water on 117,204; the Python prototype's start with every depression full
(117,445 cells, benchmark/minneopa/poisson_obstacle.py and the depression_laplace report) was its cheapest start.
Where two full leaves merge, the merged lake stands at the parent's higher sill; `full` follows the parents up to the
depression that spills to the sea or an outlet and takes its sill.

`raster:` reads the raster with the model's own reader (`wtm::read_field<double>`), on the inputs' grid, like
`run.initial_water_table: <path>`.

`surface_water.routing: off` (no lakes in the model) takes `lakes: ground` only: a BVP answer with lakes would
start a run that has none. `spill` and `raster:` are refused there.

## 4. The solvers: `bvp.solver`

One residual serves all three, so the three are measured on the same function.

The cell's equation in head units, scaled by Jacobi's number (the diagonal of its own linearization without the
evaporation and T' terms), D_c = (1 / A_c) * sum over faces of face_T * G (1/s), the sum the transient residual
already forms under `dev.scaled_residual` (its `face_cond`):

    f_c = max(w_c - 0, F_c / D_c)          free cell, capped at the ground (the semismooth NCP, as the transient
                                           active set writes it)
    f_c = h_c - level_c                    held lake cell
    f_c = h_c                              ocean (as now)

F_c / D_c is in meters: it is the move of a Jacobi sweep. Every cell's equation is multiplied by a positive
number, so the root is the same; only the path to it changes. A cell with D_c <= 0 (no face that conducts) takes
D_c = 1/yr instead; that is a guard, and it is counted and printed.

* `anderson` (the first default, Andy; newton since 2026-12-26, section 9): PETSc's SNESANDERSON on f, with the model's own settings (m = 10, beta = 0.5, the
  history cleared every 20 iterations; `src/CreateSNES.cpp`). Damped Jacobi accelerated by Anderson mixing.
* `newton`: `newtonls` with a backtracking line search, GMRES + GAMG (unsmoothed aggregation), the analytic
  Jacobian of f with D_c held at its value at the iterate (an inexact Newton: the dropped term is
  (dD/dh) F / D^2, which vanishes at the root). The rows of pinned and held cells are the identity, as the
  transient Newton Jacobian writes them (semismooth Newton). The 2026-08 record (CHANGELOG, "Analytic-Jacobian
  Newton solver"; `benchmark/EQUILIBRIUM_ROBUSTNESS.md`) says plain Newton DIVERGED from cold starts on the
  transient residual and dt-continuation fixed it. The BVP residual has no step to continue in, so the
  measurement will say whether the line search alone is enough; if it is not, that is reported, not hidden.
* `picard`: the same Jacobian without the transmissivity's derivative (T frozen at the iterate), with a full
  step (`basic` line search): A(h_k) h_{k+1} = b(h_k), the evaporation and the active set as in Newton.

Each solver's PETSc options can still be overridden on the command line (`-snes_*`, `-ksp_*`, `-pc_*`).

## 5. When the solve is done: `bvp.tolerance_share`, `bvp.max_iterations`

THE TEST is on water, per cell: e_c = |f_c| * D_c, in m of water per year. On a free cell this is exactly
|F_c|, the cell's imbalance; on a cell pinned at its ground or held at its level it is the imbalance its own
conductance would turn the head error into. The solve stops when

    max over land cells of e_c  <=  tolerance_share  x  (area-weighted mean of R over the land, m/yr)

that is, no cell's equation asks for more than that share of the mean recharge, the way
`solver.convergence.residual_water_share` and `surface_water.coupling.tolerance_share` are shares of an accuracy.
A domain whose mean R is not positive is refused (the share would be of nothing).

PROPOSALS, mine, for Andy to decide: `tolerance_share: 1.0e-3` and `max_iterations: 10000` (PETSc's Anderson
cap). A solve that reaches the cap says so and the run fails; it does not write an answer it did not reach.

Every iteration prints one `BVPITER` line: the iteration, the largest e_c (m/yr) and its share of mean R,
the cells over the tolerance, the cells pinned at their ground. The end of the run prints the reason, the
iterations, the residual evaluations, the wall time, and the guards that acted.

## 6. What it writes

The solved table, w = h - z on every land cell (a held lake cell's w is the depth of its lake), written as the
ordinary output raster `<outfile_prefix>000000000_0yr.tif` through `write_snapshot` with no step taken, which
is the table-alone file (not a restart file: it carries no state, because there is none). Any normal run
starts from it with `run.initial_water_table: <that path>`; the fully coupled model then takes the standing water
up with the extended FSM before its first step (`take_up_supplied_table`), so held lakes become lakes.

It also prints the BVP budget, m3/yr: recharge in, evaporation, seepage at pinned cells, the net flow into
held lakes, and the flow out through coasts, outlets and edges, with their sum. The sum is the solve's own
residual summed, so it is a check the solve was not fitted to.

FOR THE KNOWN-LAKES USE, beside the table:

    <outfile_prefix>bvp_seepage.tif        what each cell held at its ground sheds, m/yr (0 elsewhere on land)
    <outfile_prefix>bvp_lake_exchange.tif  each held cell's net groundwater outflow, m3/yr (> 0: the lake gives
                                              water to the ground), no data off the lakes
    <outfile_prefix>bvp_lakes.csv          one line a lake (held cells joined through their 8 neighbors): cells,
                                              area, lowest and highest level, net exchange (m3/yr), first row/column

A lake's net exchange is the sum of its cells' net groundwater outflows; flow between two of its own cells cancels in
the sum. tests/bvp_analytic holds it to the closed form for a lake in a strip.

## 7. Configuration

`run.type: bvp` under `model: fully_coupled`. Its own section:

    bvp:
      lakes: ground             # raster:<path> | ground | spill | full   (config_bvp.yaml documents each)
      solver: anderson          # anderson | picard | newton
      tolerance_share: 1.0e-3   # proposal
      max_iterations: 10000     # proposal

Refused under `run.type: bvp`, by name, because nothing in a BVP run reads them: the `time` section,
`run.equilibrium_stop`, `solver.*` other than `solver.smoothing` (and `solver.t_bar: true`),
`surface_water.coupling`, `dev`, and the trace channels and extra rasters that are made per step. The `bvp`
section is refused under any other run type. `solver.time_step.dt` is not required: a BVP run has no step.
The `bvp` keys belong to `model: fully_coupled` (`model_keys`), because its evaporation is the fully
coupled model's.

## 8. Cost and blast radius

Files: `src/transient_groundwater.cpp` (the BVP residual, Jacobian, convergence test and driver, beside the
transient ones, so that T, the faces and the boundary rules have one definition), `src/transient_groundwater.hpp`,
`src/evaporation_path.hpp` (the path's stationary rate as a function, and its identity test in
`src/test_evaporation_path.cpp`), `src/WTM.cpp` (the dispatch in `run()`, the run-type check in `initialise()`,
the lake levels on rank 0, the output), `src/parameters.{hpp,cpp}` (the keys, the refusals, the defaults),
`config_fully_coupled.yaml` (the section, commented, with every option and default), `CHANGELOG.md`, and two new
suites: `tests/bvp_analytic` (a 1-D strip with uniform recharge between two coasts, the parabola; and with a
plateau that the parabola would rise above, the seepage face) and `tests/bvp_start` (a lake fixture: an
equilibrium run from the BVP answer with `lakes: spill` against one from saturated, in residual evaluations).

Shared with other agents' branches: `src/WTM.cpp` (dispatch and a lake-level function that READS
`g_drainage.hierarchy`; nothing in `src/extended_fsm*.hpp` or `src/network_hierarchy.hpp` is edited).
`src/transient_groundwater.cpp` gains functions and changes none of the transient ones.

No test's answer can move: the BVP run is a new run type, and no existing path reads anything it adds.

## 9. What was measured (2026-12-26, Agate; numbers pasted from the job logs named)

THE CLOSED FORMS (tests/bvp_analytic; jobs 11253907, 11255166): parabola within 4.9e-10 m, the discrete obstacle
problem (seepage face, 9 of 21 cells at the ground) within 1.1e-10 m, two parabolas to a held lake within 2.3e-10 m
and that lake's exchange within 1.4e-9 of the closed form, by Anderson, Picard and Newton alike. With the cap at the
ground taken out (job 11252621) the seepage arm fails by 1.372 m and the others pass.

MINNEOPA, THE DEM WATERSHED (inputs_3600_dem_outlet_1m, 8 hierarchy ranks pinned, make_config.sh's config; jobs
11252631, 11255167; tolerance_share 1e-3; walls on shared nodes, load 25 to 92):

    lakes    solver     result                       iterations  evaluations  solve wall
    ground   anderson   converged                    474         475          58.5 s
    ground   newton     converged                    12          13           3.0 s
    ground   picard     DIVERGED_LINEAR_SOLVE        8           9            38.4 s
    spill    anderson   converged                    328         329          24.7 s
    spill    newton     converged                    10          11           3.5 s
    spill    picard     DIVERGED_LINEAR_SOLVE        9           10           37.2 s
    full     anderson   converged                    282         283          1.2 s
    full     newton     converged                    10          11           1.3 s
    full     picard     DIVERGED_LINEAR_SOLVE        18          19           42.1 s

Newton from saturation needed no continuation here: the line search was enough. Picard with a full step blew up
(its last iterate's largest imbalance 7.6e4, 2.7e2 and 9.4e1 m/yr), as the Python prototype's Picard left about
12,000 deep cells oscillating by up to 38 m; the model's Newton and Anderson converge those cells. The guard (cells
with no conducting face) held 4 cells at the converged answers.

AS A START (equilibrium runs, the same config, each settled by the third 50-yr report):

    start                 evaluations   against saturation (3144)   settled table vs saturation's
    full, Anderson        2031          0.646                       max 2.7e-04 m, no cell over 1 mm
    full, Newton          2059          0.655                       max 2.6e-04 m
    spill, Anderson       2728          0.868                       max 4.2e-04 m
    spill, Newton         2708          0.861                       max 4.8e-04 m
    ground, Anderson      2587          0.823                       max 6.4e-04 m
    ground, Newton        2756          0.877                       max 7.0e-04 m
    (Python prototype, same config: poisson_spill 2161, full 2503)

Every start still took its steps the same way (each step length three times, then doubled from the first step of 60
days), and every run stopped at the third report; the start shortens the first report only. On tests/bvp_start's
110-m fixture (324 land cells) the starts cut 1342 evaluations to 770 (spill) and 181 (ground).

IS IT THE MODEL'S EQUILIBRIUM FOR THOSE LAKES? (jobs 11253908, 11254842, 11255308; Newton, tolerance_share 1e-6.)
Given the saturated start's settled lakes, the BVP answer against that settled table, at the cells not held:
  the cells with water above their ground held: 27,336 of 294,652 over 1 mm, max 0.375 m, every one LOWER;
  with the cells at a lake's own level held too (the hold rule became `at or above`): 17,003 over 1 mm;
  with every cell at or above its ground held (121,015): median 2.3e-07 m, 16,608 of 290,841 over 1 mm (5.7 %),
  2,016 over 1 cm, max 0.343 m, all lower, in 85 patches within 30 cells of a lake, the settled depth there about 1 m.
The settled run is settled there (last report's change, median 2.2e-08 m). So the time-stepping model has a source of
water near its lakes that these BVP equations do not. ITS MECHANISM IS NOT MEASURED. The next check: the BVP
cell equation evaluated at the settled table, cell by cell, which maps that source where it acts.

LATER THE SAME DAY, on a small fixture (tests/bvp_equals_equilibrium, region bowl_spilling_flat_sill, then named
svspill; Agate jobs 11258885, 11269139): a spilling bowl whose spill side is a column of cells with the ground
exactly at the lake's level. The time run leaves those cells 0.52 to 1.64 m below their ground and feeds them (the
BVP cell equation at its settled table is out by +5.0 to +7.1 m/yr there and nowhere else); the BVP given the wet
cells leaves them free (lower), given spill or full holds them at the lake's level (higher). The same bowl with one
sill cell at the lake's level agrees to 6.4e-12 m of water. Whether that mechanism is Minneopa's is not measured.

LATER STILL (2026-12-26; jobs 11269040, 11330012, 11331119, build of fork-master 01406f6a): the gap on
bowl_spilling_flat_sill is the TIME model's equilibrium being NOT UNIQUE there. Four starts (A saturated; B A's
answer with the north half of the rim column lowered 0.3 m; C the rim raised to its ground; D every land cell 2 m
below min(A, 0)) settle up to 0.162 m apart, all at the rim, with the lake at its sill.

THE SWEEP (job 11330012; the spilling bowl with land evaporation E and no open-water evaporation; precipitation 0.3
m/yr; the lake level read at the bowl's center, the sill 12.0 m; the spread the largest |h - h_A| over the land of
B, C, D; the last two columns the largest difference in water, time run against BVP, at the tight level):

| land ET (m/yr) | lake level (m) | four-start spread (m) | wet arm (m water) | spill and full arms (m water) |
|---|---|---|---|---|
| 0    | 12.000000000 | 1.616424e-01 | 2.278e-01 | 3.295e-01 |
| 0.01 | 12.000000000 | 1.571376e-01 | 1.823e-01 | 3.839e-01 |
| 0.02 | 12.000000000 | 1.553985e-01 | 1.300e-01 | 4.362e-01 |
| 0.05 | 11.938960947 | 4.674687e-09 | 3.368e-11 | 5.874e-01 |
| 0.1  | 11.095734118 | 2.205834e-09 | 3.821e-11 | 9.043e-01 |

At 0.4 and 0.6 m/yr (job 11329768) the lake dries: no wet cell; spreads 2.076342e-08 and 2.546943e-08 m.

THE CORRECTION. The four-start agreement with land evaporation 0.1 m/yr (4.8e-09 m, job 11269040) was measured on
build b7f3234f, before the deficit ramp (01406f6a), when the ramp gated all of the land rate. Under the rule on master
a land rate below the precipitation is met at any depth (wtm::land_rate), so evaporation does not cure the
non-uniqueness: it removes it ONLY BY LOWERING THE LAKE OFF ITS SILL. While the lake spills (0 to 0.02 m/yr) the
starts still differ by 0.155 to 0.162 m.

IN THE SUITE: bowl_land_et carries 0.1 m/yr and keeps only its wet arm (agrees, 3.821e-11 m); bowl_spilling_flat_sill
is the bowl without evaporation, the one place a lake whose rim column sits at its level is tested. (Until 2026-12-28
the time model's equilibrium was not unique there, and until 2026-12-29 the fixture carried two expected failures,
its spill and full arms. What it tests now is at the end of this section.)

2026-12-28 (branch flat-at-level; Agate jobs 11442340, 11442341, 11442339): THE EQUILIBRIUM IS UNIQUE NOW, AND IT IS
NOT THE BVP's. The cause of the family was the extended FSM's give: a cell below its surface was given what it lacked at
its own head, so its path moved by the sheet alone whatever its head (benchmark/bowl_spilling_diagnose). Now such a
cell is given the even sheet alone (`wtm::lake_sheet_rate`), and the four starts agree to 4.968133e-10 m (no land
evaporation) and 1.615769e-09 m (0.01 m/yr), from 1.616424e-01 and 1.591334e-01 m on the base build. The rest they
agree on: the lake GIVING at its sill ground (12.000000000000 m), nothing over the sill, the 7 cells of its level
ground all below their surface (w -1.360 to -0.761 m), each given the same sheet, 4.350660 m/yr (3.402356 at 0.01
m/yr), and each with the inflow that sheet balances. So the lake neither holds the flat at its level (spill, full) nor
lets it go: a band between the two that the BVP's lakes do not describe. The spill and full arms are 3.438e-01 m of
water from it, for that reason.

2026-12-29: WHAT THE SUITE TESTS AT A FLAT SILL, AND THE TWO ARMS RETIRED (Andy). The BVP has no lake budget, so what a
lake hands its level ground from above must be given to it, as the lake's level is. The case
bowl_spilling_flat_sill_atground_sheet does that: the BVP holds the settled cells at or above their ground and has the
time run's own give (4.350660 m/yr on the 7 cells, from its give trace) added to those cells' precipitation. It then
equals the time run to 1.262e-07, 5.785e-09 and 1.075e-08 m of water at the loose, mid and tight levels (Agate jobs
11506474, 11506851), held at the tight level to the suite's bound (GAP_TOL 1e-7 m) with no tolerance of its own. Its
floor, about 1e-8 m, is the float32 precipitation raster. It asserts that the ground around a lake that feeds its
level ground is the BVP's ground; the size of the give it takes from the run.

The arms bowl_spilling_flat_sill_spill and bowl_spilling_flat_sill_full are out of the suite. They held the 7 cells at
the lake's level, and this model's lake cannot supply that state (benchmark/flat_at_level_checks, 2026-12-28):

- Started FROM the BVP's spill answer, the 7 cells held at 12.0 m, the time run leaves it within its first stage (35
  days: two of the seven cells below their surface) and settles on the rest it reaches from saturation, 1.950040e-09 m
  apart (job 11504651).
- By its own books the lake then has 4.996602e+05 m3/yr where the held cells need 5.768383e+05 (their groundwater
  outflow in the BVP's answer less their rain).
- That sign rests on how much of the land's seepage the model sends the lake: 1.415478e+05 of 3.273020e+05 m3/yr in
  the settled run (the accounting closes against the run log's surface water out, 1.857542e+05, to the 7 digits
  printed). By steepest descent the lake would get 2.496974e+05 and have 3.21e+04 m3/yr to spare. East of the bowl the
  plane has no north-south slope, so which lake a seeping cell belongs to is a tie order (an inference; the model's
  own labels were not read).

So as tests the two arms could only record a number. NOT BUILT, and not decided: (1) the time run started from the
BVP's spill answer returning to its rest, as a case of the suite (done by hand in
benchmark/flat_at_level_checks/flat_sill_from_bvp.sbatch); (2) a fixture where the lake DOES hold a flat sill at its
level, the surplus positive by a wide margin and the catchment not a tie, on which spill and full must pass; (3) the
size of the give asserted from the lake's budget (the sheet times the area of the 7 cells = the rain on the lake less
its groundwater outflow plus the seepage reaching it, 2.662265e+05 m3/yr here).
