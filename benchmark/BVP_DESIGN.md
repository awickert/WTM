# The boundary-value problem (BVP): `model: bvp`

THE BVP IS ONE OF WTM'S THREE MODELS (Andy, 2026-12-29: the BVP is its own model in the configuration). The first
line of a config says which: `model: fully_coupled` and `model: sequentially_coupled` step through time and find the
lakes with the groundwater; `model: bvp` takes no step, is given the lakes, and returns the resting water table
between them. From 2026-12-26 until 2026-12-29 it was asked for as `run.type: bvp` under `model: fully_coupled`,
and the measurements of sections 9 and 10 were made in that form. Only the configuration changed: no statement of
the cell equation, the residual or the solve was edited, and the BVP's rasters on its three suites and on Minneopa
are the same to the last bit before and after (section 7). In this file "the BVP" is `model: bvp`, and "a BVP run" in the measured sections is one run of it.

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

ONE BINARY, AND ONE CELL EQUATION. The BVP is `model: bvp` of `wtm.x`, not a separate executable: the residual calls
the same face flux, transmissivity, boundary faces and evaporation as the fully coupled model's time-stepping solve,
which is what makes "the model's equilibrium for those lakes" true by construction, and a separate executable would
have to link all of that anyway (the layout, the face table, the inputs and the restart file). No structural reason
for a second executable was found: what the BVP does not need is refused in its config, not compiled out. Being a
model of its own in the CONFIGURATION did not make it one in the code: nothing of the cell equation was copied, and
the code asks one question, `Parameters::fully_coupled_equations()`, wherever it must know whose equation a run
solves (true for `fully_coupled` and for `bvp`).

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

`model: bvp`, the first line of the file (since 2026-12-29). Its own section:

    model: bvp
    run:
      initial_water_table: saturated   # where the solve starts; there is no run.type
    bvp:
      lakes: ground             # raster:<path> | ground | spill | full   (config_bvp.yaml documents each)
      solver: newton            # newton (the default since 2026-12-26) | anderson | picard
      tolerance_share: 1.0e-3   # proposal
      max_iterations: 10000     # proposal

ITS OWN TABLE OF KEYS. The parser holds the BVP's keys in a table of their own (`bvp_schema`, `src/parameters.cpp`),
stated on their own and not as the fully coupled model's with keys taken out: `model`, `run.initial_water_table`,
the `bvp` section, `io`, `output` (directory, outfile_prefix, run_log, verbosity, if_exists), `boundaries.land`,
`transmissivity`, `evaporation.extinction_depth`, `surface_water` (runoff_ratio, runoff_ratio_of, and routing, which
may only be `off`), `solver.smoothing` and `parallel`. `config_bvp.yaml` shows exactly these, and tests/config_schema
holds the file and the table to each other.

REFUSED BY NAME under `model: bvp`, each with its reason (`bvp_refusals`), because nothing in the BVP reads them:
`run.type` (the model line says what the run is; it reads the inputs of an equilibrium run), the `time` section,
`run.equilibrium_stop`, `solver.*` other than `solver.smoothing`, `surface_water.coupling`, `dev`, `output.trace` and
`output.extra_rasters` (both are written per step). Any other key of the time-stepping models is refused too, and
named. The `bvp` section is refused under the two time-stepping models (`model_keys`).

WHAT WAS `run.type: bvp` IS REFUSED, under every model, with a message that says to write `model: bvp` (WTM is
pre-release and has no outside users, so there is no alias). `run.type` at any other value is refused under
`model: bvp` as a key it does not read.

WHAT CHANGED FOR A FILE THAT RAN BEFORE: the model line, `run.type` removed, and `output.trace` and
`output.extra_rasters` removed. Those two were taken when every channel was `false` and refused otherwise; a key
that may only be `false` is not a setting, so the BVP's table does not hold them. A PROPOSAL (2026-12-29), as is the
shape of the `run` section (one key, `initial_water_table`, kept where the time-stepping models have it, because it
is the same quantity read by the same lines).

THE SAME ANSWERS, TO THE LAST BIT (2026-12-29, Agate). The three BVP suites (tests/bvp_analytic,
bvp_equals_equilibrium, bvp_start) with their work dirs kept, on the build before the change (923fec81, job 11560799)
and on 102e1337, the commit that holds all of this change (job 11564730), every raster compared as an array, no mask
(`compare_rasters.py`, job 11564733):

    COMPARE TOTAL base 923fec81 against 102e1337 (model: bvp, before AT_GROUND): rasters in both 161; equal as values 161; equal as bytes of the arrays 161; NOT equal 0; of the BVP 96, of those equal as bytes 96; only in A 0; only in B 0

and bvp_equals_equilibrium's 21 printed lines (one a case: its differences in water and head) are the same, character
for character, wall times aside. ON MINNEOPA AT 30 m TOO: `benchmark/bvp_lakeshore_limit/bvp_arms.sbatch` in its new form (job 11564747,
the build of bc4428da, the landmark case's settled run of job 11555929) against the outputs of job 11557606: the
water tables of its five BVP arms (wet, at1e-6, at1e-9, sheet_at1e-6, sheet_at1e-9) are the same files byte for
byte, and their seepage and lake-exchange rasters are equal as arrays (0 cells differ).

THE REFUSAL BITES. tests/lake_in_solve_settings and tests/config_schema of this change, run on the binary of
923fec81 (job 11564732), fail: `FAIL BVP (run.type: bvp refused by name in a file of either time-stepping model, with
what to write): 0 of 2 refused by name`, and `FAIL  BVP        0 of 15 keys the BVP does not read are refused by
name, each with its reason`. On the build of the change both pass (job 11564731: 2 of 2, 15 of 15).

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

No test's answer can move: the BVP run is a new run type, and no existing path reads anything it adds. (Written
2026-12-26. Since 2026-12-29 the BVP is a model of its own, `model: bvp`; section 7.)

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
(MEASURED SINCE, 2026-12-29, by that check: the source is the extended FSM's give to shore cells, one cell a lake.
Section 10, "The limit at a lakeshore", has the numbers; this paragraph stands as the record of that day.)

LATER THE SAME DAY, on a small fixture (tests/bvp_equals_equilibrium, region bowl_spilling_flat_sill, then named
svspill; Agate jobs 11258885, 11269139): a spilling bowl whose spill side is a column of cells with the ground
exactly at the lake's level. The time run leaves those cells 0.52 to 1.64 m below their ground and feeds them (the
BVP cell equation at its settled table is out by +5.0 to +7.1 m/yr there and nowhere else); the BVP given the wet
cells leaves them free (lower), given spill or full holds them at the lake's level (higher). The same bowl with one
sill cell at the lake's level agrees to 6.4e-12 m of water. Whether that mechanism is Minneopa's is not measured.
(Measured 2026-12-29: it is. Section 10.)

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

## 10. The limit at a lakeshore (2026-12-29)

THE BVP GIVES THE WATER TABLE BETWEEN LAKES WHOSE LEVELS ARE KNOWN, AND IT PUTS EACH LAKE'S EDGE AT A CELL EDGE. A cell
is the lake's (held at its level) or the ground's (free, capped at its ground, recharged by its rain alone). The
time-stepping model has a third state, which the BVP's lakes do not describe: a lake that has come up to the ground of
a shore cell and stops there, because that cell's pores take all that the lake has to give. The lake stands at that
cell's ground, the cell rests BELOW its surface, and the extended FSM recharges it from above at the rate the lake's
water budget sets (its give; on level ground one rate per unit area, `wtm::lake_sheet_rate`). The BVP given the same
lake leaves that cell with its rain alone, so its table is lower there and for some distance around.

THE DECISION (Andy, 2026-12-29, as the coordinator passed it on; a paraphrase, not his words): the BVP gets no recharge
term for this. Its difference from the time run is where the lakeshore sits; the BVP is accepted as a good
approximation, provided that the limit is stated and measured. This section states it and measures it.
`benchmark/bvp_lakeshore_limit` holds the scripts, the jobs and the line of output behind each number.

THE SIZE ON THE FIXTURE (`bowl_spilling_flat_sill` of tests/bvp_equals_equilibrium: a lake that gives to a strip of 7
cells at its level; the suite's tight level; today's build; Agate job 11556836; the largest difference over the 435
land cells, time run against BVP):

| the lake given to the BVP as | in stored water (m) | in head (m) | the BVP is |
|---|---|---|---|
| the cells with water above their ground (`raster:wet`) | 2.581e-01 | 1.032e+00 | lower |
| every cell at or above its ground (`raster:atground`) | 2.581e-01 | 1.032e+00 | lower |
| the strip held at the lake's level (`spill`) | 3.438e-01 | 1.360e+00 | higher |
| `raster:atground`, and the time run's give (4.350660 m/yr) added to the strip's precipitation | 1.075e-08 | 4.299e-08 | the same |

THE SIZE ON MINNEOPA AT 30 m. Three settled runs of `model: fully_coupled` from saturation (8 pinned MPI ranks, master
30094f78's model source, `benchmark/minneopa/make_config.sh`), and for each the BVP (Newton, `tolerance_share: 1e-6`)
given every settled cell within 1e-6 m of its ground or above it as a lake cell at level = ground + max(w, 0):

- A, the landmark's case: `inputs_3600`, rectangles, the config's own stop (1 mm of water a 50-yr report); settled at
  150 yr. Jobs 11555929 (time run), 11557606 (BVP).
- B, the same case with a stop 100 times tighter (`run.equilibrium_stop.tol: 1e-5`); settled at 200 yr. Jobs 11558050,
  11558572.
- C, the case the comparison of 2026-12-26 was made on: `inputs_3600_dem_outlet_1m`, layout regions with that day's
  owner map, the config's own stop; settled at 150 yr. Jobs 11555930, 11557605.

The cell set of every statistic is THE LAND CELLS THE BVP DOES NOT HOLD. The difference is the BVP's water table less
the settled one, in head:

| | A | B | C |
|---|---|---|---|
| the time run's last report, largest change of the table | 6.773e-04 m | 1.493e-05 m | 2.032e-04 m |
| land cells; held; not held | 321763; 80099; 241664 | 321763; 80099; 241664 | 411856; 114888; 296968 |
| cells over 1 mm | 13929 (5.76 %) | 12071 (4.99 %) | 17857 (6.01 %) |
| of them, the BVP lower; higher | 12054; 1875 | 12071; 0 | 17857; 0 |
| cells over 1 cm, the BVP lower at all | 1246 | 1246 | 2131 |
| median of the absolute difference | 2.826e-07 m | 2.173e-07 m | 2.748e-07 m |
| largest, the BVP lower | 2.058e-01 m | 2.058e-01 m | 1.653e-01 m |
| largest, the BVP higher | 2.716e-03 m | 2.436e-04 m | 5.030e-04 m |
| patches of the over-1-mm cells (8-connected) | 47 | 46 | 69 |
| their distance to the nearest held cell: largest; median | 25.6; 5.7 cells | 18.9; 5.0 cells | 22.0; 5.0 cells |
| settled depth of the table at those cells, median | -1.800 m | -1.435 m | -1.574 m |

On 2026-12-26, on a build of that day and case C: 16,608 of 290,841 (5.7 %) over 1 mm, 2,016 over 1 cm, the largest
0.343 m, all lower, 85 patches. The size has not changed: the BVP is within 1 mm of the settled table at 94.24 %,
95.01 % and 93.99 % of the cells between the lakes, more than 1 cm off at 0.52 %, 0.52 % and 0.72 %, the worst cell
0.2 m lower, all within 26 cells of a lake. Given only the cells with water above their ground (`raster:wet`) it is
more than 1 mm off at 13.28 %, 13.35 % and 13.57 % of the cells it does not hold, and lower by up to 0.5693, 0.5693
and 0.7075 m: the hold AT OR ABOVE the ground is the right one (section 3).

WHERE THE BVP STANDS HIGHER, THE TIME RUN HAD NOT SETTLED. Run A's higher cells (1875; 1929 once the gives below are
added, and then one patch) lie a median of 10.0 cells from a held cell, with the settled table a median of 4.922 m
down. In its last report the time run was still moving there, towards the BVP's answer at every one of the 1929, by a
median of 4.343e-04 m in the 50 yr. In run B, one report longer, no cell has the BVP more than 2.436e-04 m higher. So
that patch is the time run's stop, and the BVP's side of the limit is LOWER only.

THE CAUSE, MEASURED WHERE IT ACTS. The check that the note of 2026-12-26 named as next: the BVP's cell equation F
(section 1) evaluated at the settled time-run table, cell by cell. An instrument does it with the BVP's own residual,
not with a port of it: `WTM_BVP_CELL_EQUATION=1` makes a BVP run evaluate F once at its starting table and write it
(`bvp_cell_equation.tif`, m/yr), solving nothing. F > 0 at a cell is a source that the settled table has there and the
BVP's equation lacks. (The instrument is checked in every job: at the BVP's own answer the largest F at a cell not
pinned is 1.239e-08, 1.243e-08 and 1.208e-07 m/yr, and at the pinned cells F is minus the seepage.) The extended FSM's
give in the settled state is read from its own trace (`WTM_TRACE_GIVE`, one file a rank, the run's last call), and
each cell it names is found on the raster by its ground, its row and its stored water.

THE IDENTITY, WHICH HOLDS IN ALL THREE: F is the lake's give at the cells that are given one, and zero at every other
cell below its ground.

| | A | B | C |
|---|---|---|---|
| cells the extended FSM gives to, all below their surface | 51 | 51 | 76 |
| the give (m/yr): smallest; median; largest | 0.124378; 1.914889; 18.220110 | the same | 0.201276; 2.013275; 14.696735 |
| the give summed (m3/yr) | 1.048772e+05 | 1.049352e+05 | 1.501975e+05 |
| F summed over those cells (m3/yr) | 1.048774e+05 | 1.049352e+05 | 1.501974e+05 |
| largest of the absolute value of F less the give, over those cells (m/yr) | 2.312e-04 | 2.871e-05 | 4.197e-05 |
| cells not held with F over 1e-3 m/yr; of them given water | 51; 51 | 51; 51 | 76; 76 |
| share of that F, by volume rate, at the cells given water | 100.0 % | 100.0 % | 100.0 % |
| the other cells below their ground: F from; to (m/yr) | -2.944254e-04; 3.117539e-05 | -4.454190e-05; 6.987611e-06 | -2.482947e-04; 1.025364e-04 |
| of them with the absolute value of F over 1e-3 m/yr | 0 of 241613 | 0 of 241613 | 0 of 296892 |

For scale, the rain less the land evaporation is 0.8910 - 0.6407 = 0.2503 m/yr on every cell of these inputs: the
median give is 7.7 (A) and 8.0 (C) times a cell's own net rain. Summed, the gives of run C are 0.083 % of the recharge
of the cells not held (1.501975e+05 of 1.812109712e+08 m3/yr).

THE SWITCH. The BVP run again with the give of those cells added to their precipitation (as the suite's case
`bowl_spilling_flat_sill_atground_sheet` does on the fixture; the land evaporation is below the precipitation at every
cell, so the added water all reaches the ground):

| | A | B | C |
|---|---|---|---|
| cells over 1 mm with the BVP lower, without the give | 12054 | 12071 | 17857 |
| cells over 1 mm with the BVP lower, with the give | 0 | 0 | 0 |
| largest with the BVP lower, with the give | 1.599e-05 m | 5.085e-06 m | 3.374e-05 m |
| cells over 1 mm with the BVP higher, with the give | 1929 (the patch that had not settled) | 0 | 0 |
| largest with the BVP higher, with the give | 2.728e-03 m | 2.963e-04 m | 9.000e-04 m |

So the whole of the BVP's shortfall on Minneopa is the give at 51 and 76 cells: with it, runs B and C agree with the
BVP within 1 mm at every cell that the BVP does not hold.

THE LAKES COUNTED, in the settled state, from the trace's GIVELAKE lines (one for every active node of the extended FSM
that has more than one ground above its water; the others are not written and are NOT COUNTED). A ground is the cells
of one elevation in a lake's depression. A lake PRESENT has at least one ground under water:

| what the lake is doing | A and B | C |
|---|---|---|
| present | 1300 | 1766 |
| FULL: at its sill, sending on its surplus | 998 | 1295 |
| GIVING: stopped at a shore cell's ground, which it recharges from above | 39 | 61 |
| STAYING: resting on a ground whose cells are all full | 29 | 47 |
| MOVING, the code's name for a level free to rise or fall: neither at its sill nor stopped at a ground | 234 | 363 |
| a depression with no water standing, giving to its lowest cell | 12 | 15 |
| cells given water; of them on level ground shared by more than one cell | 51; 0 | 76; 0 |

Every give on Minneopa is to ONE cell: no lake at rest there gives to a strip, as the fixture's does to its 7 cells.
In the 12 and 15 depressions with no standing water the time run soaks what arrives into the lowest cell and no lake
forms; the BVP has no lake to be given there.

HOW WIDE "AT ITS GROUND" MUST BE. The BVP must hold every cell that the settled run keeps at its ground, and those
cells do not all rest exactly there. Between 1e-9 and 1e-6 m below their ground rest 1 cell in run A, 479 in run B and
2685 in run C. Most of them seep, and the BVP's cap at the ground sheds the same water. But 47 (B) and 136 (C) of them
LOSE water through the ground (1.968791e+05 and 5.762017e+05 m3/yr; F up to 21.738946 and 31.720645 m/yr) and are
kept at their ground all the same, at most 3.885e-09 and 1.472e-08 m below it; 47 of the 47 and 135 of the 136 touch a
cell under water whose level is their ground. With the width 1e-9 m (`AT_GROUND` of tests/bvp_equals_equilibrium when
this was measured; 1e-6 m since 2026-12-29, accepted by Andy, one definition that `lakeshore.py` imports) the
BVP leaves them free and stands over 1 mm lower at 16798 cells (6.94 %) in B and 35202 (11.75 %) in C, and at 4859
and 17040 with the gives added. With 1e-6 m they are held, and the numbers are those of the tables above. A user's
raster of lake levels should therefore count as lake every cell whose ground the lake's level reaches, to well within
the DEM's precision.

NOT MEASURED, AND SAID SO.
- Which rule of the extended FSM keeps those 47 and 136 cells at their ground. Their supply is not a give in the trace:
  none of the 47 and 5 of the 136 are on a ground that the trace names (those 5 a STAYING lake's).
- Why such cells rest a few nanometers below their ground in runs B and C and not in run A.
- The lakes that the trace does not write (above).
- The limit at a strip of several cells: Minneopa has none at rest, so that is measured on the fixture alone.

WHAT A USER SHOULD EXPECT. Given the lakes of a landscape as a raster of levels, the BVP's water table is the
time-stepping model's within 1 mm at about 94 % of the cells between the lakes and within 1 cm at more than 99 %
(Minneopa at 30 m; the tables above). It is too low, by up to 0.2 m there, within about 25 cells of a shore cell that
the time-stepping model would keep wetting from a lake stopped at its ground. The BVP cannot know of that cell from
the lake levels alone. A user who has the give (from a time run's trace) can hand it to the BVP as precipitation on
that cell, and the two then agree.

