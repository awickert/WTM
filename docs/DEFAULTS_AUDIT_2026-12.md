# The configuration under the default model: an audit of every key (2026-12-24)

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

(2026-12-27: the separate model's evaporation keys were regrouped: evaporation.et_iterated and
tapers.surface_transition -> evaporation.method (iterated | implicit_sink | netted); depth_ramp -> extinction.shape;
taper and tapers.depth_extinction -> extinction.acts_on; et_sigmoid.* -> surface_transition.*. The text below
names the keys as they were.)

**STATUS: COMPLETE (2026-12-24).** Every key parsed has a row; every check named below ran. The behavior
change discussed under "The fallback" is not on this branch: a proposal of option (b) is on branch
`default-coherence-refuse`.

## In short

83 keys are parsed (77 settings and 6 output-only `derived.*`). Under the default model, `routing: in_solve`:
- **57 fine**: they act as documented, or do nothing and config.yaml says so.
- **16 comment wrong**: config.yaml's comment is false or incomplete about the default or about in_solve
  (`run.equilibrium_stop.tol`, `output.trace.fsm`, `solver.method`, `solver.time_integration`,
  `solver.tolerance`, `solver.convergence.residual_gate` (undocumented), `solver.time_step.error_tol`, `.dt_max`,
  `.grow`, `.shrink`, `solver.anderson.restart.enabled`, `dev.scaled_residual` and `dev.lake_owners`
  (undocumented), `surface_water.routing`, `.remove_after_step`, `.coupling.iterations`). All corrected on this
  branch, in config.yaml.
- **5 inert under in_solve and not said**: `solver.time_step.grow_if_niter_leq` (read by the Newton ramp only),
  and `solver.anderson.restart.rho`, `.patience`, `.max_it`, `.max_restarts` (the restart loop does not run under
  TR-BDF2). Said now. (The four restart keys were removed 2026-12-26.)
- **3 belong only to the old couplings**: `solver.newton.dt0` and `evaporation.tapers.surface_transition` say
  so; `surface_water.infiltration_during_flow` did not (it had no comment) and does now.
- **2 defaults questionable under in_solve**: `evaporation.et_iterated` (true, and switched off with a NOTE in
  every default run) and `surface_water.coupling.tolerance` (0.01 m, chosen under the coupling; being replaced
  on `pass-by-tolerance`). Below, with two more worth Andy's eye.
- One key does not do what it says under the default integrator: `solver.anderson.restart.enabled: true` runs
  no restart under TR-BDF2 and drops the per-solve water test (measured: the same table, bit for bit, as
  `solver.convergence.metric: head`). A defect in src/, recorded, not changed. **Removed 2026-12-26**: the whole
  `solver.anderson` section is gone, and a config that states it is refused by name (CHANGELOG, "Removed").
- Documented but not parsed: the `grid:` block (removed 2026-09-07). Parsed but not documented: `residual_gate`,
  `dev.scaled_residual`, `dev.lake_owners` (documented now).

## What this is

On 2026-12-21 the default surface-water routing became `surface_water.routing: in_solve`: every lake of the
depression hierarchy is followed inside the groundwater solve. The older couplings (`continuous`, `impulse`:
FillSpillMerge moving surface water between solves) stay selectable and tested. This file holds one row for
every key the model parses, and says, for each, what it does under `in_solve`, what it does under the old
couplings, whether its default was chosen for the old coupling, and whether `config.yaml`'s comment on it is
true today.

**How each row was settled.** By reading the code path that consumes the key (file:line given), not the comment
beside it. Where reading could not settle what a key does under `in_solve`, two short runs differing in that key
alone were made on Agate and their final water tables compared by value (the KEY checks below). What an absent
`routing` resolves to beside each setting was run too (the FALL checks).

**The checks (Agate).** Binary: `~/models/WTM-final/build/wtm.x`, built 2026-12-24 01:30 from 4058dc49, an
ancestor of master feb7fe6d. Between the two, `src/resolve_defaults.cpp`, `src/parameters.cpp` and
`src/parameters.hpp` are identical (`git diff 4058dc49 feb7fe6d` on them is empty); the 29 commits between them
touch `WTM.cpp`, `irf.cpp`, `restart.hpp`, `coupling_snapshot.hpp` and `ArrayPack.hpp`. The binary reports
that it was built from a DIRTY tree. Script: `keycheck.py` and `keycheck.sbatch` in
`agate:~/models/WTM-data/defaults/`; runs in `runs_<part>_<job>/` there.
- FALL: jobs 11079780 (A0 to A2_implicit; it then waits in A2_implicit, which never finishes its first step,
  until its time limit) and 11080110 (A2_off to the end). Fixture tests/fsm_consistency (lakes), 1 rank, 6 yr at a 1-yr first step, equilibrium
  stop off; the config states only what a run requires, plus the settings named in each row.
- KEY: job 11079949. Fixtures tests/fsm_consistency (`lakes`) and tests/et_eff with a runoff ratio of 0.3
  (`arid`, the one of tests/golden's fixtures with water tables inside the depth ramp); the same minimal
  config, routing absent (so `in_solve`), adaptive steps; each run differs from `ref` in one key; the number
  is max |final table - ref| over land, m. `ref_again` is `ref` run twice: the floor.

**Verdicts.** `fine` / `comment wrong` / `default questionable under in_solve` / `inert under in_solve and not
said` / `belongs only to the old couplings and should say so`. A row can carry two.

**Where a default is set.** `P.hpp` = src/parameters.hpp, `P.cpp` = src/parameters.cpp, `RD` =
src/resolve_defaults.cpp, `CS` = src/CreateSNES.cpp, `TG` = src/transient_groundwater.cpp, `W` = src/WTM.cpp.

## The keys


### run, time, io, output, derived: the run's clock and files (the same under every routing)

| key | default, where set | under in_solve | under continuous / impulse | chosen for the old coupling? | config.yaml comment true today? | verdict |
|---|---|---|---|---|---|---|
| `run.type` | none: required (`P.hpp:31` UNINIT, `P.cpp:942` refuses) | acts: `equilibrium` / `transient` / `test` (`W:274-308`); also picks the defaults of `equilibrium_stop.tol` and `error_tol` (`CS:278`, `CS:410-414`) | the same | no | yes, but does not say that the key is required | fine |
| `run.initial_water_table` | `saturated` (`P.hpp:331`, `supplied_wt = 0`) | acts; a saved snapshot continues the run with its carried state (`P.cpp:516-526`) | the same | no | yes | fine |
| `run.equilibrium_stop.tol` | 0.001 m of water for `equilibrium`, 0 for `transient` (`CS:277-278`; `P.hpp:140` holds the unset sentinel 0) | acts (the stop reads the step's water change; `W` run loop) | the same | no (2026-08/09) | partly: shows 0.001, does not say that a transient run's default is 0 | comment wrong (incomplete) |
| `run.equilibrium_stop.metric` | `frac` (`P.hpp:142`) | acts (`CS:287-300`) | the same | no | yes | fine |
| `run.equilibrium_stop.frac` | 0.001 (`P.hpp:287`) | acts with `metric: frac` | the same | no | yes | fine |
| `time.total` | none: required (`P.cpp:874`) | acts | the same | no | yes | fine |
| `time.report_interval` | 100 steps, with a WARNING on stderr (`P.cpp:862-867`) | acts; under adaptive steps (the default) it is the span the steps land on, in units of `solver.time_step.dt` | the same | no | yes ("steps between equilibrium checks / log lines (or a time)") | fine |
| `time.save_every_n_reports` | 1, with a WARNING on stderr (`P.cpp:889-893`) | acts | the same | no | yes | fine |
| `io.source`, `io.region`, `io.time_start`, `io.time_end` | none: required (`P.cpp:941-946`) | act | the same | no | yes | fine |
| `output.directory` | empty: the legacy form, `outfile_prefix` and `run_log` taken as literal paths (`P.hpp:392`, `W:4231`) | acts | the same | no | partly: describes what a stated directory does; does not say what omitting it does | fine (could say) |
| `output.outfile_prefix`, `output.run_log` | none: required (`P.cpp:940`, `:944`) | act | the same | no | yes | fine |
| `output.verbosity` | `normal` (`P.hpp:391`) | acts (`W:3589`, `W:4209-4214`) | the same | no | yes | fine |
| `output.if_exists` | `increment` (`P.hpp:394`) | acts (`W:4235-4264`) | the same | no | yes | fine |
| `output.trace.dt` | false (`P.hpp:235`) | acts: DTTRACE from the adaptive controller (`TG:2659`) | the same | no | yes | fine |
| `output.trace.fsm` | false (`P.hpp:235`) | acts: FillSpillMerge still runs on rank 0 every coupling pass under in_solve (`W:1698`), routing what runs off cells the lake walk does not follow, so FSMTRACE still prints. What it reports is then not "the lake configuration" the comment describes as FillSpillMerge's: under in_solve the lakes are the solve's | FSMTRACE after each FillSpillMerge call: the lake configuration | no | true for the old couplings; under in_solve the lines still print but the lakes they count were placed by the solve | comment wrong (frames it as FillSpillMerge's lakes) |
| `output.trace.budget` | false (`P.hpp:235`) | acts; adds LINKTRACE (`W:3061`, `:3190`) | acts (BUDGETTRACE, COUPLINGPASS, SKIMBACK, ETTRACE under et_iterated) | no | yes (says LINKTRACE is in_solve's) | fine |
| `output.trace.water_step` | false (`P.hpp:235`) | acts (`CS:108`) | the same | no | yes | fine |
| `output.trace.timing` | false (`P.hpp:236`) | acts; WALKTIME, LAKEREACH, UNITWORK are in_solve's only | STEPTIME, RANKTIME, SOLVETIME | no | yes | fine |
| `output.extra_rasters.post_groundwater` | false (`P.hpp:243`) | acts: writes the table after the solve and before FillSpillMerge (`W:2512`); under in_solve FillSpillMerge places only the runoff of cells the walk does not follow, so the two rasters differ by that alone | the two rasters differ by everything FillSpillMerge moved | no | partly: "separate solve error from routing error" is the old coupling's framing | fine (the framing is the old coupling's; one clause would say what it separates under in_solve) |
| `derived.*` (6 keys) | none: OUTPUT-ONLY, read from the input raster and written to full_config.yaml (`P.cpp:49-60`) | n/a | n/a | no | not in config.yaml, deliberately | fine |

### transmissivity, boundaries, parallel (the same under every routing)

| key | default, where set | under in_solve | under continuous / impulse | chosen for the old coupling? | config.yaml comment true today? | verdict |
|---|---|---|---|---|---|---|
| `transmissivity.fdepth.a`, `.b`, `.fmin` | none: required (`P.hpp:397-399` = -1, `P.cpp:923-925` refuses) | act | the same | no | the values are shown; it does not say they are required | fine (could say "required") |
| `transmissivity.additive_background_transmissivity` | 0 (`P.hpp:290`) | acts (`TG:1604`) | the same | no | yes | fine |
| `boundaries.land` | `neumann_toposlope`; `catchment_boundary` where the run holds a list of cells (since 2026-12-25) | acts (`TG:1613`, the residual `TG:3673`) | the same | no | yes | fine |
| `parallel.threads_per_rank` | 1 (`P.hpp:294`) | acts (`W:4218-4221`) | the same | no | yes | fine |
| `parallel.rank_cut` | `work` (`P.hpp:306`), since 2026-12-24 | acts; measured on Minneopa under in_solve | acts | no: chosen under in_solve (benchmark/minneopa/results.txt, 52) | yes | fine |

### solver: method, integrator, step and per-solve gates

| key | default, where set | under in_solve | under continuous / impulse | chosen for the old coupling? | config.yaml comment true today? | verdict |
|---|---|---|---|---|---|---|
| `solver.method` | `anderson` (an empty member resolves to it everywhere; `RD:47`, `CS:213`) | must be `anderson`: stated with in_solve, picard or newton is REFUSED by name (`RD:88-93`); with `routing` absent they make the run take `continuous`, printing a NOTE (`RD:49-51`, FALL A1); `picard` alone is then REFUSED (FALL A1_picard, below) | acts; picard and newton are the old coupling's | the Anderson default predates in_solve (2026-08) and is what in_solve needs | "CHOOSING THIS ALSO CHOOSES A DEFAULT SET -- see the table above": now also chooses the routing, which the table does not show | comment wrong (incomplete: the default set now includes the routing) |
| `solver.time_integration` | per method: anderson -> `tr-bdf2`, picard and newton -> `backward-euler` (`P.cpp:364-368`) | must be `tr-bdf2`: other stated values with in_solve are REFUSED (`RD:88-93`); with `routing` absent they make the run take `continuous` with a NOTE (FALL A1_be, A1_bdf2) | acts | no | yes for the integrator; does not say that another integrator changes the routing | comment wrong (incomplete) |
| `solver.tolerance` | **1e-8** (`CS:95-97`, set when the key is absent) | acts as PETSc's head step test (`snes_stol`) and as the restart phase bound (`CS:556`); under the default `metric: volume` the water test governs (`TG:1331` drops the head verdict) | the same | no | **no**: config.yaml writes `tolerance: 1e-6`, which is not the default (1e-8), and calls the default metric "`water`"; it is `volume` | comment wrong |
| `solver.max_iterations` | PETSc's per-method default (absent from the options database; full_config.yaml records what PETSc settled on, `W:4340-4349`) | acts | the same | no | yes (commented, "OMIT for PETSc's per-method default") | fine |
| `solver.convergence.metric` | `volume` (`P.hpp:220`, `convergence_metric_head = false`) | acts (`CS:107`, `TG:2115`) | the same | no | yes for this key; but the comment on `solver.tolerance` calls it `water` | fine (the error is in the tolerance comment) |
| `solver.convergence.water_volume_tol` | 1e-8 (`P.hpp:221`) | acts | the same | no | yes | fine |
| `solver.convergence.residual_gate` | 1e-5 (`P.hpp:232`) | acts (`CS:112`) | the same | no | **not documented** in config.yaml (tests/CONFIG_BASELINE.md has it) | comment wrong (absent) |
| `solver.convergence.residual_water_share` | 0.001 (`P.hpp:225`) | acts | acts | no: chosen 2026-12-23 on Minneopa under in_solve (8159f158; benchmark/minneopa/results.txt 25-28) | yes | fine |
| `solver.time_step.mode` | resolved (`P.cpp:817-820`): `ramp` under newton, `fixed` under the implicit collector, `adaptive` otherwise; so `adaptive` under in_solve | adaptive by default; `fixed` acts; `ramp` is refused off newton (`P.cpp:770`), and newton is refused with in_solve | acts | no (2026-09) | yes | fine |
| `solver.time_step.dt` | none: required (`P.hpp:396` NaN, `P.cpp:918`) | acts: under adaptive steps it is the first step and the unit of `report_interval` | the same | no | yes | fine |
| `solver.time_step.dt_min` | none (0, no floor) on a resolved adaptive run; REQUIRED when `mode: adaptive` is written (`P.cpp:801-812`) | acts on the adaptive path only (`TG:2674`, `:2713`) | the same | no | yes | fine |
| `solver.time_step.error_tol` | resolved (`CS`, InitialiseSNES): equilibrium: 0.5, the stop on or off; transient: 0.1. CHANGED 2026-12-26: an equilibrium run with the stop on took min(`equilibrium_stop.tol`, 0.5) = 0.001 until then (benchmark/minneopa/results.txt, 94) | acts | the same | no | yes, since 2026-12-26 (both files state 0.5 and 0.1 and why); until then "OMIT to track run.equilibrium_stop.tol" left out the transient 0.1 and the 0.5 of tol 0 | fine (was: comment wrong, incomplete) |
| `solver.time_step.dt_max` | under `adaptive` (the default): **none, no cap** (`CS:350`, the AppCtx default 0 at `CS.hpp:266`, `TG:2705` caps only when > 0); under `ramp`: 1000 x dt (`CS:310`) | acts on the adaptive path only when stated | the same | no | **no**: "OMIT for 1000 * time.deltat" is true of the Newton ramp only; under the default adaptive steps an omitted key means no cap (the step is still held to the report span) | comment wrong |
| `solver.time_step.grow` | 1.5 (`P.hpp:210`) | acts under adaptive as the largest factor the PI controller may take, and the only one growth may take ("grow by the full factor or not at all", `TG:2630`, `:2703`); under ramp the multiplier after an easy solve (`W:3430`) | the same | no | partly: "dt multiplier after an easy solve" is the ramp's rule; under adaptive it is the cap on the factor | comment wrong (describes the ramp) |
| `solver.time_step.shrink` | 0.25 (`P.hpp:211`) | acts under adaptive as the smallest factor the PI controller may take (`TG:2630`) and on a failed solve (`TG:2227`, `:2349`); under ramp the multiplier on a rejected solve (`W:3413`) | the same | no | partly: "dt multiplier after a rejected solve" is the ramp's rule (and the failed-solve rule); after an error rejection under adaptive the factor is the PI law's, floored at this | comment wrong (incomplete) |
| `solver.time_step.grow_if_niter_leq` | 8 (`P.hpp:212`) | **does nothing under adaptive steps** (since 2026-12-19, `W:4154-4155`; read only by the ramp, `W:3430`); adaptive is the default, and newton (the ramp) is refused with in_solve, so under in_solve it is never read | read only under the Newton ramp | the gate predates in_solve; its removal from the adaptive path (2026-12-19) predates it too | **no**: describes it as the gate on growth with no word that adaptive steps do not read it (parameters.hpp:212 says so) | inert under in_solve and not said |
| `solver.time_step.max_retries` | 15 (`P.hpp:213`) | acts (adaptive `W:3300`) | acts (adaptive, ramp `W:3415`) | no | yes | fine |
| `solver.time_step.norm` | `rms` (`P.hpp:254`) | acts on the adaptive path (`TG:2531`) | the same | no | yes | fine |
| `solver.newton.dt0` | dt / 200 (`CS:305`) | never read: the ramp runs only under newton, which in_solve refuses | read by the ramp | n/a | yes ("read only on the Newton path") | belongs only to the old couplings, and says so (Newton path) |
| `solver.t_bar` | false (`P.hpp:190`) | acts: KEY `t_bar` moves the table 5.923e-02 m (lakes) and 1.413e-02 m (arid) | acts (`TG:261`, `TG:1593`) | no (2026-08) | yes | fine |
| `solver.smoothing.ksat_surface` | 0 (`P.hpp:196`) | acts: KEY 4.377e-03 m (lakes), 5.686e-04 m (arid) at 0.1 | acts | no | yes | fine |
| `solver.smoothing.ksat_soilbottom` | 0 (`P.hpp:197`) | acts (the same transmissivity code, `TG:259-275`; not run) | acts | no | yes | fine |
| `solver.smoothing.storativity_surface` | 0.01 (`P.hpp:198`) | acts: it is the width of `storedVolume` (`update_effective_storativity.hpp`; under in_solve, since 2026-12-24, the thickness of the taper under the surface), which the lake walk and each cell's path use; KEY 4.781e-02 m (lakes), 4.315e-02 m (arid) at 0.05 | acts; tests/CONFIG_BASELINE.md records it MEASURED INERT under `active_set` on one 18x18 fixture | no | yes | fine (CONFIG_BASELINE's "inert" was measured under the old coupling; under in_solve it acts) |
| `solver.anderson.restart.enabled` | false (`P.hpp:202`) | **does not do what it says.** Under TR-BDF2 (which in_solve requires, and which is Anderson's default integrator) the restart loop is the `else if` after the TR-BDF2 branch (`TG:2120` / `TG:2278`), so it never runs; and asking for it removes the per-solve water test (`TG:2115`: the test is installed only when restart is off), so the solve stops on PETSc's head step test. MEASURED: KEY `ar_restart` gives a final table byte-identical to KEY `metric_head` on both fixtures (`cmp`, job 11079949), while the run prints "solver.anderson.restart: rho-triggered proactive Anderson restart ..." | the same under `continuous` / `impulse` with the default integrator (tr-bdf2); the loop runs only under backward-euler or bdf2 | no (2026-08, #87) | **no**: "restart Anderson's history when the convergence RATE degrades" is false under the default integrator | comment wrong; and a key that reads as honored and is not (a defect; src/, not changed here). **Key removed 2026-12-26** |
| `solver.anderson.restart.rho`, `.patience`, `.max_it`, `.max_restarts` | 0.9, 2, 40, 30 (`P.hpp:203-206`) | read only by the restart loop, which does not run under TR-BDF2 (above) | the same | no | yes as a description of the loop | inert under in_solve and not said (they follow `enabled`). **Keys removed 2026-12-26** |

### dev (developer keys; in config.yaml's commented block)

| key | default, where set | under in_solve | under continuous / impulse | chosen for the old coupling? | config.yaml comment true today? | verdict |
|---|---|---|---|---|---|---|
| `dev.under_relaxation` | 1 = off (`P.hpp:199`) | acts, strongly: KEY `relax` at 0.5 moves the table 11.29 m (lakes) and 5.304 m (arid) after 6 yr. It damps the committed table over the whole grid (`TG:2800`), lake cells included, which the lake walk then starts from | acts | no (flicker work, 2026-08) | yes ("Voids a TRANSIENT trajectory"); it does not say that under in_solve it also damps the lakes the solve placed | fine (commented; a developer key) |
| `dev.storage_form` | `volume` (`P.hpp:156`) | `secant` is REFUSED with the active set (`TG:1848`), which in_solve requires, so under in_solve only `volume` runs | `secant` runs with the other collectors | no | yes ("active_set REQUIRES volume") | fine |
| `dev.scaled_residual` | true (`P.hpp:97`), acts under in_solve only (`TG:3193`) | acts: KEY `scaled_false` moves the table 2.431e-03 m (lakes), 1.218e-03 m (arid) | `true` stated is REFUSED (`RD:128-132`); the default `true` is simply not applied | in_solve's own (2026-12) | **not documented** in config.yaml | comment wrong (absent) |
| `dev.lake_owners` | `cells` (`P.hpp:104`), in_solve only (`TG:2162`) | acts on which rank walks each lake unit; from a saturated start on 8 ranks the answers differ by up to 3.7e-06 m, which `P.hpp:99-103` records as not yet explained (not run here: 1 rank) | not read | in_solve's own (2026-12-22, "a TRIAL") | **not documented** in config.yaml | comment wrong (absent) |

### surface_water

| key | default, where set | under in_solve | under continuous / impulse | chosen for the old coupling? | config.yaml comment true today? | verdict |
|---|---|---|---|---|---|---|
| `surface_water.routing` | absent -> `in_solve` where the rest of the config allows it, else `continuous` with a NOTE on stdout (`RD:46-71`); `P.hpp:250` keeps `fsm_coupling_continuous = true`, so in_solve runs `continuous`'s machinery around the solve (`P.cpp:433`) | it IS the default model | `continuous`: FillSpillMerge's per-cell volume change is fed into the next step's recharge; `impulse`: FillSpillMerge's table replaces the step's; `off`: no FillSpillMerge | the absent-key fallback to `continuous` is Andy's choice of 2026-12-21 (RD:44-45) | mostly; "is refused by name with anything else" is not true of every setting: a STATED in_solve with `remove_after_step: true` RUNS and deletes the standing water every step (FALL S5, exit 0, no message), and with `infiltration_during_flow: true` it is refused by a message that names `routing: continuous` (FALL S4); the section's later paragraphs (THE REASON IS PHYSICAL, COSTS) compare `impulse` and `continuous` only | comment wrong (two statements); see Part 3 for the fallback |
| `surface_water.runoff_ratio` | off (`P.hpp:333`) | acts: the share of BARE precipitation that runs off (`W:439-441`, `W:462-465`: ET is not netted first, because the solve takes it) reaches the cell's lake inside the stage as a rate (`TG:2180-2199`) | `continuous` with et_iterated (its default): the share of P - ET_eff, routed by FillSpillMerge between passes; with et_iterated off: the share of max(0, P - ET), or of P - open-water evaporation where water stands (`W:442-449`) | no | the commented line says only what values it takes; the routing comment says "the runoff split is taken out of precipitation alone" under in_solve, which is true | fine |
| `surface_water.infiltration_during_flow` | false (`P.hpp:330`) | cannot run: stated with in_solve it is REFUSED, by the message written for `continuous` ("routing: continuous cannot be used with ...", FALL S4; `RD:177-184` fires because in_solve sets `fsm_coupling_continuous`); with routing absent it makes the run take `continuous` (NOTE), which then REFUSES it ("routing must be STATED", FALL A4) | runs only under `impulse` (the serial rank-0 recharge, `W:2464`); refused under `continuous` | it predates both (v2.0.1) | **no comment at all** | belongs only to the old couplings (`impulse`) and should say so; the refusal under in_solve names the wrong routing (src message, not changed here) |
| `surface_water.remove_after_step` | false (`P.hpp:119`), and REQUIRED where the config writes `tapers.surface_transition: false` (`P.cpp:700-709`) | **runs, unannounced**: stated in_solve with `true` deletes every cell's standing water at the end of each accepted step (`W:3225-3238`; FALL S5 exit 0, no NOTE or WARNING). With routing absent it makes the run take `continuous` (NOTE, FALL A5) | the disposal: mode 1 (`off` + true) and mode 3 (`continuous` + true) | the three modes were written for the FillSpillMerge coupling (#130/#131, 2026-09/12) | partly: the three-mode table names only `off` and `continuous`; nothing says what `true` does under in_solve | comment wrong (incomplete); and see Part 3 (a stated in_solve accepts what an absent routing falls back from) |
| `surface_water.collection.method` | `active_set`; `explicit` on picard, with a NOTE on stdout (`RD:31-38`) | must be `active_set`: others stated with in_solve are REFUSED (`RD:94-98`); with routing absent they make the run take `continuous` (NOTE), after which `explicit` is REFUSED ("routing must be STATED", FALL A2_explicit), `off` runs with a NONPHYSICAL warning every step (FALL A2_off), and `implicit` runs at fixed steps and **never finishes its first step**: with no pass cap (the default) the passes go on and on (FALL A2_implicit, job 11079780: pass 409,600 of step 1, the exchange still changing by 6.139 m at one cell) | all four run in some pairing (the WHAT COMBINATIONS table) | the default predates in_solve and is what it needs | yes for the key; the WHAT COMBINATIONS table has no in_solve rows | fine (the table is the gap) |
| `surface_water.coupling.iterations` | `unlimited` (`P.hpp:347`, since 2026-12-22); resolved to 1 under `impulse` and `off` (`RD:215-222`) | **acts**: in_solve keeps `fsm_coupling_continuous` (`P.cpp:433`), so a step takes coupling passes (`W:2665`); FillSpillMerge still places the runoff of cells no lake follows and the skim, and the passes iterate that. KEY `citer_1`: 1.489e-03 m (lakes), 6.714e-04 m (arid) | the lag removal of the continuous coupling | the passes were built for `continuous`; the no-cap default was set on 2026-12-22, after in_solve became the default | **no**: "NEEDS routing: continuous, and is REFUSED otherwise by name" is false of in_solve, which accepts any count; "THE LAG THIS ADDRESSES" describes the continuous coupling only | comment wrong |
| `surface_water.coupling.tolerance` | 0.01 m of water (`P.hpp:352`) | acts, weakly on these fixtures: KEY `ctol_1e-4` 0.000 (lakes) and 7.002e-04 m (arid, runoff ratio 0.3); `ctol_0.1` 0.000 on both | the stop of the coupling passes (`W:2790`, `W:3124`) and the give-back threshold (`W:3015`) | **yes**: a constant in take_step chosen on Esquibel under the FillSpillMerge coupling (2026-12-18, benchmark/esquibel/passes), made a key on 2026-12-19 (80fe01e4), before in_solve became the default | yes as a description | default questionable under in_solve (being replaced on branch `pass-by-tolerance` by a share of the accuracy the run asks for; not touched here) |
| `surface_water.coupling.tolerance_share` | 0.1 since 2026-12-24 (Andy; `benchmark/minneopa/results.txt`, 74); at the audit, and in the rest of this row: 0.01 under `in_solve` (`P.hpp`, `kDefaultCouplingToleranceShare`; applied in `RD`, THE COUPLING TOLERANCE), added 2026-12-25 | acts: the coupling tolerance is 0.01 x `requested_accuracy()` (`CS`), 1e-5 m on a run asking for 0.001 m, 1e-3 m on the fixtures asking for 0.1 m; a stated `tolerance` overrides it; both stated refused (`P.cpp`) | not in force; stated, it is refused (`RD`); `full_config.yaml` records `tolerance` instead | no: chosen under in_solve (Andy, 2026-12-25: "Tolerance decision: 0.01, and as a default for a parameter a user can set"; benchmark/minneopa/results.txt, 56 and 68) | yes (written 2026-12-26 by the integration; the row in the solver-dependent defaults table is checked by tests/config_defaults) | fine |
| `surface_water.coupling.loose_passes` | true (`P.hpp:358`) | acts: KEY `loose_false` 1.246e-03 m (lakes), 1.070e-03 m (arid) | acts | yes: chosen 2026-12-18 on Esquibel under the FillSpillMerge coupling | yes | fine (a test and diagnosis key; "nothing a run needs" was measured under the old coupling and not under in_solve, where it moves the table by about the step error) |

### evaporation

| key | default, where set | under in_solve | under continuous / impulse | chosen for the old coupling? | config.yaml comment true today? | verdict |
|---|---|---|---|---|---|---|
| `evaporation.et_iterated` | **true** (`P.hpp:134`, since 2026-12-10, #137); switched OFF under in_solve (`RD:108-117`) with a NOTE on stdout when absent and a WARNING on stdout when stated true (KEY `ref` and FALL S6) | does nothing (`RD:79-82`); the shipped config.yaml states `false` | acts: phreatic ET as an iterated term in the coupling's recharge grid (`W:451-454`, `W:2809`) | **yes**: chosen 2026-12-10 for the FillSpillMerge coupling, before in_solve existed as a routing | the block comment leads with "THE DEFAULT, since 2026-12-10 (#137), is et_iterated: true", which is the coupling's default; the in_solve paragraph at its end is true; the shipped value `false` sits under a heading that says the default is `true` | default questionable under in_solve (a default that the default model must switch off, with a NOTE in every default run); comment wrong (leads with the old model) |
| `evaporation.et_sigmoid.wtd_center`, `.logistic_width` | 0.05, 0.1 (`P.hpp:315-316`) | does nothing: read only by the surface-transition taper (`TG:391-402`), which in_solve refuses. KEY `sigmoid`, `sigmoid_w`: 0.000 on both fixtures | read by `tapers.surface_transition` only | n/a | yes ("read by surface_transition only") | fine (inert under in_solve, and the comment's "surface_transition only" says it) |
| `evaporation.extinction_depth` | 8 m (`P.hpp:56`) | acts: the depth at which the line ramp of each cell's path reaches zero (`TG:3194`). KEY `ext_depth_4`: 1.367e-03 m (lakes), 1.921 m (arid) | acts under et_iterated and under surface_transition with depth_extinction; does nothing with both off (and says so, `TG:3282-3289`) | no | yes | fine |
| `evaporation.depth_ramp` | `line` (`P.hpp:62`, since 2026-12-21) | always `line`: `curve` stated is overridden with a WARNING on stdout and recorded as `line` (`RD:101-107`). KEY `depth_ramp_curve`: 0.000 on both | acts; `line` is refused with surface_transition (`P.cpp:667-670`) | chosen 2026-12-21 for in_solve, and the coupling's ET_eff follows the same rule | yes | fine |
| `evaporation.tapers.surface_transition` | false (`P.hpp:73`, since 2026-12-10) | REFUSED when in_solve is stated (`P.cpp:660-664`); with routing absent, stated true is refused first by the depth ramp unless `depth_ramp: curve` is stated (FALL A3_taper), and then makes the run take `continuous` (NOTE, FALL A3_taper_ok) | the legacy implicit sink | the false default was chosen 2026-12-10 for the coupling | yes ("The LEGACY option") | belongs only to the old couplings, and says so |
| `evaporation.tapers.depth_extinction` | true (`P.hpp:126`) | does nothing: `false` earns a WARNING on stdout (`RD:120-126`). KEY `depth_ext_off`: 0.000 on both | read by the surface-transition taper only; does nothing under et_iterated (WARNING on stderr when false, `TG:3260-3266`) | no | yes | fine |

## Keys documented but not parsed

- `grid.cells_per_degree`, `grid.southern_edge`. config.yaml shows them in a commented `grid:` block, "Override
  only for ungeoreferenced inputs". The block was REMOVED on 2026-09-07 (dbba64d8, "geometry has ONE source, the
  geotransform"): `grid` is not in the schema (`P.cpp:44-45`), so uncommenting it aborts the run as an unknown key.
- (In the source, not config.yaml.) `W:4204` still reads `surface_water.collection.sink`, which the schema refuses,
  so the block is dead; `P.hpp:45` lists a collector value `legacy` that `P.cpp:963-968` refuses.

## Keys parsed but not documented in config.yaml

- `solver.convergence.residual_gate` (1e-5; tests/CONFIG_BASELINE.md documents it).
- `dev.scaled_residual` (true, in_solve only) and `dev.lake_owners` (`cells`, in_solve only, "a TRIAL").
- `derived.*` (six keys): deliberately absent; they are output-only.
- Documented only as COMMENTED lines (the key is named, its value is not active): `solver.max_iterations`,
  `solver.time_step.error_tol`, `solver.time_step.dt_max`, `solver.newton.dt0`, `surface_water.runoff_ratio`,
  `dev.storage_form`, `dev.under_relaxation`.

## The values config.yaml writes that are not the defaults

Parsed as shipped (with its own `io`, `time` and `output`), config.yaml asks for what an empty config would get in
every key but two:
- `solver.tolerance: 1e-6`. The default is 1e-8 (`CS:95-97`). Under the default `metric: volume` the head test it
  sets does not govern: KEY `stol_1e-6` gives the same table as `ref` to the bit on both fixtures.
- `solver.time_step.dt_min: "315.36s"`. A config that writes `mode: adaptive` must state a floor (`P.cpp:801`); a
  config that leaves `mode` out gets no floor. config.yaml writes `mode: adaptive`, so the floor is required there,
  and the difference is the documented one, not a wrong value.
(From the code; the test of Part 4 checks it by running both.)

## Defaults that are questionable under in_solve (decisions for Andy)

1. **`evaporation.et_iterated`, default true.** It is the FillSpillMerge coupling's ET model (#137, 2026-12-10).
   Under in_solve it does nothing, and the model switches it off and prints a NOTE in every run that leaves it
   out, which is every default run. The choice: (i) keep `true` and the NOTE; (ii) make its default follow the
   routing, as the collector's follows the solver: `false` under in_solve, `true` under `continuous`, resolved
   in `RD` and recorded, with no NOTE (a stated `true` under in_solve would still WARN, and with routing absent
   would still select the coupling, or be refused under Part 3's (b)). (ii) changes no answer: in_solve already
   runs with it off. Nothing needs measuring.
2. **`surface_water.coupling.tolerance`, 0.01 m of water.** Chosen on Esquibel under the FillSpillMerge
   coupling (2026-12-18). Under in_solve the passes still run and the key still acts, weakly here: KEY
   `ctol_1e-4` moved the arid table by 7.0e-04 m and the lakes table not at all; `ctol_0.1` moved neither. Being
   replaced on branch `pass-by-tolerance` by a share of the accuracy the run asks for; nothing is changed here.
   What would settle it: that branch's own measurements.
3. **`surface_water.coupling.loose_passes`, true.** Chosen 2026-12-18 on Esquibel under the coupling, as "nothing
   a run needs". Under in_solve `false` moves the table by 1.2e-03 m (lakes) and 1.1e-03 m (arid) after 6 yr at
   the default error_tol 0.001: about the step's own error. Which of the two is nearer the truth is not determined.
   What would settle it: `ref` and `loose_false` against a run of the same fixture solved at `error_tol: 1e-5`.
4. **`surface_water.coupling.iterations`, unlimited.** Fine under in_solve on these fixtures. Under the old
   coupling with the implicit collector, which an absent routing reaches today, the first step never ends (FALL
   A2_implicit: 409,600 passes, still changing by 6 m). That is a property of the old coupling, but the default
   leads a run there with no word but a NOTE every so many passes.

Not a default question, but found on the way and of the same weight: `solver.anderson.restart.enabled: true`
does not restart Anderson under TR-BDF2, the default integrator, and quietly drops the per-solve water test
(row above; byte-identical to `metric: head`). The option was removed 2026-12-26.

## The fallback: what happens today, and the choice (Part 3; no behavior changed on `default-coherence`)

`src/resolve_defaults.cpp:46-71`. When `surface_water.routing` is ABSENT and one of six settings is one in_solve
cannot take, the run takes `continuous` and prints, on **stdout** (PetscPrintf), "NOTE: surface_water.routing
defaults to `continuous` (the FillSpillMerge coupling) for this run, not to `in_solve`, because of <setting>.
State surface_water.routing to choose." Refusals go to **stderr** as "ERROR: config: ...", exit 1. Measured by
FALL (jobs 11079780 and 11080110), each config stating only the required keys and the setting named:

| what the user wrote (routing absent) | what they get | printed |
|---|---|---|
| nothing else | in_solve | stdout: NOTE that et_iterated is off (FALL A0) |
| `solver.method: newton` | `continuous`, newton, backward-euler, ramp; runs | stdout: the NOTE (A1_newton) |
| `solver.method: picard` | **refused**: the collector resolves to `explicit` (NOTE), the routing to `continuous` (NOTE), and `explicit` cannot take `continuous` | stdout: two NOTEs; stderr: "routing must be STATED when surface_water.collection.method resolves to `explicit`. The documented default is `continuous` ..." (A1_picard). The message's "documented default" has been in_solve since 2026-12-21 |
| `solver.time_integration: backward-euler` (or `bdf2`) | `continuous` on Anderson; runs | stdout: the NOTE (A1_be, A1_bdf2) |
| `surface_water.collection.method: explicit` | **refused**, as picard | stdout: the NOTE; stderr: the same "must be STATED" message (A2_explicit) |
| `surface_water.collection.method: implicit` | `continuous`, fixed steps; **runs and never finishes its first step**: no pass cap, and the exchange does not settle | stdout: the NOTE, then "step 1 is at coupling pass 25, 50, ..., 409600" (A2_implicit; job 11079780 waits for its time limit) |
| `surface_water.collection.method: off` | `continuous`; runs | stdout: the NOTE and "NONPHYSICAL" every step (A2_off) |
| `evaporation.tapers.surface_transition: true` | **refused** first by the depth ramp ("depth_ramp: line (the default) is not built for ...", A3_taper); with `depth_ramp: curve` and `et_iterated: false` also stated: `continuous`, runs | stdout: the NOTE (A3_taper_ok) |
| `surface_water.infiltration_during_flow: true` | **refused** after the NOTE: "routing must be STATED when surface_water.infiltration_during_flow is true. The documented default is `continuous` ..." | stdout: the NOTE; stderr: the ERROR (A4) |
| `surface_water.remove_after_step: true` | `continuous` with the disposal (mode 3); runs | stdout: the NOTE (A5) |
| `evaporation.et_iterated: true` | `continuous` with et_iterated; runs | stdout: the NOTE (A6) |

And with `routing: in_solve` STATED beside the same settings: newton, picard, other integrators, other collectors
and the surface-transition taper are refused by name (S1-S3); `et_iterated: true` runs in_solve with a WARNING
(S6); **`infiltration_during_flow: true` is refused by the message written for `continuous`** ("routing:
continuous cannot be used with ...", S4); and **`remove_after_step: true` runs in_solve, deleting every cell's
standing water at the end of each step, and says nothing** (S5). So two of the six reasons the fallback gives
(remove_after_step, et_iterated) do not stop a stated in_solve, and one stated combination is refused in the
wrong words.

### Which configs rely on the fallback today

Scanned: every `*.yaml` in the tree, and the suite scripts that remove a `routing` line or build a config.
- `tests/combination_sweep/config.yaml` (`old-coupling`): `routing` absent on every cell but the explicit ones,
  beside `tapers.surface_transition: true` (with `depth_ramp: curve`, `et_iterated: false`), so every such cell
  resolves `continuous` through the taper; picard and newton cells as well.
- `benchmark/mass_balance_config.yaml` (suite `mass_balance`, `old-coupling`): `routing` absent beside the
  surface-transition taper: `continuous`.
- The fallback's own tests, where it is the subject: `tests/lake_in_solve_settings` FALLS BACK (`n_be`,
  `n_implicit`, `n_taper`, `n_infil`, `n_remove`); `tests/lake_in_solve` DEFAULT's `dflt_fsm` arm (et_iterated:
  true stated, routing absent: `continuous`, said); `tests/config_schema` CONFOUND (explicit collector or
  infiltration with routing absent must abort with "surface_water.routing must be STATED").
- Relying on the DEFAULT (not the fallback): `tests/golden_in_solve` DEFAULTS, `tests/lake_in_solve` DEFAULT's
  plain arm, and every config that leaves `routing` out with nothing in_solve cannot take.
- Every other config in tests/, benchmark/ and examples/ states `routing` (scan above).

### The options, with their full cost

**(a) Keep the quiet fallback with its NOTE.** No config changes. What a user sees: a NOTE on stdout, among
the run's other lines, and `routing: continuous` in full_config.yaml. Costs that stay: a run silently becomes the
other model (for `remove_after_step`, one that deletes its lakes); `solver.method: picard` alone and the explicit
collector alone are refused anyway, by a message that calls `continuous` the documented default; the implicit
collector reached this way never finishes a step. Two message fixes are owed in any case (the "documented
default" text in `RD:164-171` and `RD:187-192`; the in_solve + infiltration message, `RD:177-184`).

**(b) Refuse every one of the six when `routing` is absent**, with one message naming the setting and the two
ways out ("state surface_water.routing: continuous for the FillSpillMerge coupling, or remove <setting> for the
lakes in the solve"). What a user sees: a stopped run, on stderr, naming the setting, before anything is
computed. Must be edited: `tests/combination_sweep` (state `routing: continuous` on the cells that leave it out:
its config and the `@ROUTING_LINE@` its run.sh fills); `benchmark/mass_balance_config.yaml` (state `routing:
continuous`); `tests/lake_in_solve_settings` (FALLS BACK becomes REFUSED, one check per setting);
`tests/lake_in_solve` (the `dflt_fsm` arm expects the refusal); `tests/config_schema` CONFOUND (passes unchanged
if the message keeps the words "surface_water.routing must be STATED"); config.yaml (the table's routing row,
the routing comment). The solver-dependent default set of 2026-09-10 then no longer includes a routing: choosing
newton means also stating `routing: continuous`.

**(c) Refuse some.** The defensible line: keep the fallback where it is part of a SOLVER's default set (Andy,
2026-09-10: "Choosing `method` therefore selects a whole default SET"), that is `solver.method` and
`solver.time_integration`, and refuse the rest: a collector, the taper, `infiltration_during_flow`,
`remove_after_step` and `et_iterated` are each a statement about surface water or evaporation that in_solve
replaces, and taking the other model for them is a different model rather than a different solver. Edits: as
(b) except the newton/picard/integrator arms (`tests/lake_in_solve_settings` keeps `n_be`; combination_sweep's
cells still need `routing` stated, because they also state the taper). Picard alone stays refused (its default
collector cannot take `continuous`).

**Recommendation: (b).** It is the rule the model already keeps everywhere else (#109: "when one setting makes
another's default unreachable, the second must be stated"; the absent routing was made to refuse rather than
downgrade to `impulse` on 2026-10-01 for exactly this reason, RD:140-148). Under (c) the one surviving fallback
(newton) is the path least used and the one whose default set a user is least likely to read; under (b) the
two-line message costs a user one edit, and a run can no longer be the other model without its config saying
so. What argues for (c): Andy's 2026-09-10 design, which (b) narrows; and his choice on 2026-12-21 of the NOTE over
refusing, which (b) reverses. Both are his to weigh. Independent of the option: a STATED in_solve with
`remove_after_step: true` should not run silently (refuse it, as its fallback reason says), and the in_solve +
infiltration refusal should name in_solve.

## A guard against drift (Part 4)

Before this branch nothing tied config.yaml's values to what the model resolves. tests/config_schema checks
that config.yaml's KEYS parse (and reports, without failing, keys it does not document); tests/golden_in_solve's
DEFAULTS holds that suite's own config to what an almost-empty config resolves to, not config.yaml.

`tests/config_defaults` (area `config`, model `in-solve`) is the smallest test that does:
- SHIPPED: config.yaml as shipped, with only its case changed (the keys a run must state, and its files),
  against a config stating only those keys; full_config.yaml compared key by key. One allowed difference,
  `solver.time_step.dt_min`.
- TABLE: config.yaml's solver-dependent defaults table parsed (columns split at two or more spaces) and every
  cell checked against a run of that solver; a REFUSED cell against a refusal naming the row's key.
- CONTROL: each check reports a value made wrong on purpose (extinction_depth 8 -> 7; newton's mode in the
  table -> adaptive).
Results (Agate job 11080643, a build of this branch at 9369dd88, on a shared node): SHIPPED 0 of 59 keys
differ (dt_min allowed, and differs); TABLE 4 rows, 12 cells, 0 wrong; CONTROL reports exactly the value made
wrong in each check; 3.5 s. Against master's config.yaml (feb7fe6d, job 11080649) it FAILS: SHIPPED on
`solver.tolerance: config.yaml gives '1e-6', left out it is '1e-8'`, TABLE on a table of three rows with no row
for the routing. The same job: `tests/check.sh unit` 5 of 5; `tests/check.sh --model new` 36 of 36 in 298 s
wall (two at once); `tests/check.sh config` 14 of 14 in 192 s wall (the config area with the unit level and
the golden area). No suite config was edited on this branch.

## Where other branches' merges will need a line

- `pass-by-tolerance` (the coupling tolerance as a share of the accuracy asked for): config.yaml's
  `surface_water.coupling.tolerance` comment (written on this branch: "Chosen on 2026-12-18 on Esquibel ...",
  and the KEY numbers) and its row here; tests/config_defaults needs nothing unless the shipped value and the
  default part, or the key is renamed (then config.yaml must say the new name, and SHIPPED will say so).
- `step-growth` (a step-growth policy key): config.yaml's `solver.time_step` block, whose `grow`, `shrink` and
  `grow_if_niter_leq` comments this branch rewrote to say what they do under adaptive steps; this audit's rows
  for them.
- `restart-transit` (a snapshot version): config.yaml's `run.initial_water_table` comment on continuing a run.
- `cell-pass-profile` (a compile option): BUILD_HPC.md and README's Compilation section, not config.yaml.
- `margin-walk`, `explain-*`: nothing found on master to document; a new key from either needs a config.yaml
  line (tests/config_schema reports it otherwise) and a row here.
- Any new key whose default depends on the solver needs a row in config.yaml's table, which tests/config_defaults
  then checks.
