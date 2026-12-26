# Water in transit across a restart and across the coupling rollback: measurement and design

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

DECIDED AND BUILT 2026-12-25, not as recommended below. Andy: old snapshots need not stay readable ("we are in heavy
development with no need to keep anything as it is"), which removes design A's one defect. So the water in transit is
CARRIED in the snapshot (version 2; version 1 refused), the baseline is taken after the state is read with one
function (ModelStoredVolume), and design B's leveling is kept as a check (RESTARTCHECK, under output.trace.budget).
What was built and measured: `benchmark/minneopa/results.txt`, section 60.

COMPLETE (2026-12-24). Agent restart-transit-design, branch `restart-transit-design` from fork `master` 8f4af4e9.
Measured on Agate, jobs 11076036, 11076037, 11076200, 11076226, 11076360. Nothing here is built into the model;
the fix below is a design.

## What was found, in plain words

A run continued from a snapshot continues the WATER exactly, and loses one number from its BOOKS: the water in
transit. Every band of the final snapshot of a split run equals the unbroken run's, 0.000e+00 in all 13
continuations measured, including splits where water was in transit (up to 6.6e+04 m3), on 1 and 4 ranks, under
another rank cut, with fixed and adaptive steps, under `in_solve` and under `continuous`. But the continued run's
budget starts from the written water table alone, so the water in transit at the split is missing from its
starting stored volume, while its first step sheds that water to the ocean and books it as leaving. Its budget
residual is then off by exactly that water, at every report to the end of the run, not just the first:

| split | water in transit at the split (m3) | continued run's budget residual minus the unbroken run's change (m3) | ratio |
|---|---|---|---|
| chains, fixed, 8 yr | 6.253549865720e+03 | -6.253552894593e+03 (first report), -6.253556190490e+03 (second) | -1.000000484345 |
| chains, fixed, 8 yr, written on 1 rank, continued on 4 | 6.253549865720e+03 | -6.253553108213e+03 | -1.000000518504 |
| chains, fixed, 8 yr, equal cut then land cut, 4 ranks | 6.253549865720e+03 | -6.253553077693e+03 | -1.000000513624 |
| chains, fixed, 4 yr | 4.061831235890e-01 | -4.062099456786e-01 | -1.000066034476 |
| chains, adaptive, 8 yr | 4.981613159180e-01 | -4.945068359370e-01 | -0.992664063097 |
| shipped (`continuous`), fixed, 12 yr | 6.621515772250e+04 | -6.621514475632e+04 | -0.999999804181 |
| shipped (`continuous`), adaptive, 12 yr | 3.941287250140e+04 | -3.941287398340e+04 | -1.000000037602 |

What is left after the water in transit is taken off is a few thousandths of a cubic meter, the noise of
comparing budget totals of about 1e+11 m3 printed to 12 digits: where nothing is in transit at the split
(chains, 6 yr, 1.8e-05 m3 in transit) the same difference is -2.7e-03 to -7.9e-03 m3. So `water_in_transit` is
the only thing a restart loses, at the precision of the run log, on these fixtures. Relative to one report's
recharge (6.59e+10 m3 on the chains fixture) the loss is 9.5e-08: small for the science, and 1000 times the bound
the budget suites hold a report to (1e-10).

The coupling ROLLBACK needs nothing. Filling `water_in_transit` with NaN after every rollback (each repeated pass,
each rejected step, both outer loops) leaves the run log byte for byte the same as the clean build's, and the
final table the same, on four arms with 37 to 313 coupling passes and 3 rejected steps. Filling it with NaN after
each accepted step instead puts NaN in every row of every arm, so the test sees the number the report reads.
`water_in_transit` is written before it is read, and leaving it out of the rollback is right; it now rests on
measurement, not on argument.

A rebuild is exact. Running the coupling's own leveling at the start of a continued run, on the snapshot's
`solve_table` and `owed` bands, reproduces band 1 bit for bit (0 cells differ, in all 9 continuations tried) and
gives the water in transit to every digit the run log prints (6253.5498657226562 against 6253.54986572 at the
split). So the design below needs no new field in the snapshot and reads every snapshot written so far.

## Words used below

- **Table of record**: the water table the model writes (band 1 of every snapshot) and the run log reads. Under
  `continuous` and `in_solve` it is the solve's table with the owed water laid on it and then leveled by
  FillSpillMerge.
- **Solve table**: the table the groundwater solve holds (`starting_wtd`, every rank its own cells).
- **Owed water**: water FillSpillMerge (or the skim given back) has assigned to cells that no solve has delivered
  yet. It lives in `coupling_handoff` (every rank, its own cells, meters of water), and the next step's build adds
  it to the recharge grid.
- **Water in transit** (`ArrayPack::water_in_transit`, rank 0, m3): what the leveling of the table of record sent
  over a sill. It is owed water standing on a lake at its sill. The run log's stored volume is the table of
  record's plus it (since 14c28c63).
- **Budget baseline** (`Parameters::stored_volume_initial`, rank 0, m3): the stored volume at the start of the run,
  which every report's budget residual is measured from. Taken in `initialise` (WTM.cpp:340) from the starting
  table, before a restart file's state is read.
- **Rollback**: inside a step, the coupling passes undo the solve and repeat it (`CouplingSnapshot` and
  `CouplingVecSnapshot`, src/coupling_snapshot.hpp); a rejected step undoes everything it did. `restore_except`
  restores the listed PETSc vectors except the lake ceiling, between passes.

## The inventory: everything a step hands to the next step

Read from src/WTM.cpp (write_snapshot 1125, continue_from_restart 1238, take_step 2651, couple_surface_and_recharge
1571), src/coupling_snapshot.hpp, src/irf.cpp, src/ArrayPack.hpp and AppCtx in src/CreateSNES.hpp. "In the file"
names the snapshot band or scalar. "Rollback" says what a repeated pass and a rejected step do with it.

| what | where it lives | in the restart file? | rollback |
|---|---|---|---|
| solve table | `starting_wtd`, every rank, own cells, m | yes, `solve_table` | restored (pass and reject) |
| owed water (the FillSpillMerge increment plus skim given back) | `coupling_handoff`, every rank, m of water | yes, `owed` | restored; reassigned at every pass |
| owed water, rank 0 copies | `g_flow.owed`, `g_flow.returned`, rank 0, m | no; rewritten in the step before any read | not restored; rewritten each pass |
| table of record | `arp.wtd`, rank 0, m | yes, band 1 `water_table` | not restored; rewritten each pass (poison-measured before) |
| **water in transit** | `arp.water_in_transit`, rank 0, m3 | **NO: lost, 0 at the start of a continued run. Its water is in `owed`; the number is not, and the budget baseline misses it** | not restored; **poison-measured here: written before read** |
| **budget baseline** | `params.stored_volume_initial`, rank 0, m3 | **taken from band 1 alone; misses the water in transit** | not touched |
| budget totals (the 12 accumulators), run counters | `arp.total_*`, `params.*_done`, per rank | no, by design: a continued run keeps its own books | accumulators restored (spill and routed runoff kept across passes) |
| the step's placement | `fsm_delta_dist`, every rank, m | yes, `placement` | restored, then raised to the step's total |
| next step's starting placement (a rate) | `g_flow.guess`, `guess_dt`, rank 0 | yes, `placement_guess`, `guess_dt` | not restored (commit flag) |
| lake ceiling | `lake_stage`, every rank, m above ground | yes, `lake_ceiling` | kept between passes; restored on reject |
| ceilings at the end of the last two accepted steps | `g_flow.stage_acc`, `stage_acc_prev`, rank 0 | yes, `ceiling_now`, `ceiling_before` | not restored (commit flag) |
| lake cells' evaporation fractions (kept rates) | `g_lake.frac`, rank 0 | yes, `lake_evap_fraction` | not restored (commit flag) |
| standing-water memo of the lake walk | `wtm::LakeStandingMemo`, every rank | rebuilt: a cache keyed on the network and the starting water; the walk's answer is the same without it | not involved |
| step controller memory | `deltat`, `dt_prev_est`, `dtc_*` | yes, scalars (taken up only when the step mode is the same and not fixed) | `deltat` kept on reject; others restored or reset by the outer loop |
| TR-BDF2 / BDF2 previous step | `starting_wtd_prev`, `bdf2_prev_dt`, `bdf2_have_history` | yes, `table_before` and scalars | restored |
| did the last step leave owed water | `params.coupling_prev_step_consumed_delta` | yes, scalar | set after the step |
| the last second pass's change | `g_flow.second_pass_change` | yes, scalar | not restored |
| the solver's learned residual floor | `snes_floor_ref` | yes, scalar | not restored (not examined here) |
| the clock | `params.elapsed_time_s`, `runoff_booked_upto_s` | no, by design: a continued run's clock starts at 0 | restored |
| per-step carriers: `g_flow.P`, `offer`, `base`, `report`, the secant arrays, `infiltration_excess_routed`, `arp.runoff`, `rech_dist`, `et_eff_dist`, `infiltration_excess_dist`, `saturation_excess_dist`, `tr_stage_shift`, `pass_guess_*` | various | not needed: each is reset or assigned at the start of a step before it is read | `arp.runoff` and the listed Vecs restored |

The measurements say the table is complete for what they cover: every band of the final snapshot matches, and
once the water in transit is taken off, the books match to the noise of the printed totals. Not covered by any
fixture here: transient forcing across the split, `surface_water.remove_after_step: true` under `continuous`,
`impulse` routing, and `infiltration_during_flow`.

## The measurements

Fixtures: tests/lake_in_solve_ranks' chains (34 x 34, pits in chains, `in_solve`, runoff ratio 0.3, coupling
tolerance 1e-6, 12 passes at most, 1-yr steps, a report every 2 yr), and tests/lake_in_solve's shipped arm
(`continuous`, `et_iterated`, 0.25-yr steps, a report every 4 yr). Adaptive arms use tests/lake_in_solve_restart's
adaptive block. Each run whole and as two halves, the second started from the first's last snapshot. Scripts:
~/models/WTM-data/restart/measure.sh and analyze.py on Agate (copies in the scratchpad's restart/ folder).

Water in transit at each report of the unbroken chains run (fixed steps, run log column 29): 0,
0.406183123589, 1.81198120117e-05, 6253.54986572, 1.90734863281e-06, 1.90734863281e-06 m3. The shipped run:
0 at 4 and 8 yr, 6.62e+04 at 12 yr, 6.70e+04 at 16 yr. So the split points were chosen where it is not zero, and
each arm states its value (the GUARD lines below).

(a) The water. Every band of the final snapshot, largest |unbroken - continued|, every arm (jobs 11076036, 11076200):

    chains fixed, split at 4 yr: ceiling_before 0.000e+00, ceiling_now 0.000e+00, lake_ceiling 0.000e+00, owed 0.000e+00,
      placement 0.000e+00, placement_guess 0.000e+00, solve_table 0.000e+00, table_before 0.000e+00, water_table 0.000e+00
    (the same, all 0.000e+00, for chains fixed at 6 and 8 yr; adaptive at 6 and 8 yr; 1 rank then 4; equal cut then land cut;
     shipped fixed and adaptive at 8 and at 12 yr, which also carry lake_evap_fraction)

(b) The books at the first reports after the split (chains fixed, split at 8 yr, job 11076036):

    GUARD water_in_transit at the split: first half 6.253549865720e+03 m3; unbroken at that report 6.253549865720e+03 m3
    (b) report 0 after the restart (unbroken report 4): water_in_transit unbroken 1.907348632810e-06 continued 1.907348632810e-06;
        budget_residual change unbroken 2.861022949000e-03 continued -6.253550033570e+03 DIFF -6.253552894593e+03;
        exact_budget_residual change unbroken -3.845215e-03 continued -3.814697e-05; recharge change unbroken 6.592496400000e+10 continued 6.592496400000e+10
    (b) report 1 after the restart (unbroken report 5): budget_residual change unbroken 6.172180176000e-03 continued -6.253550018310e+03
        DIFF -6.253556190490e+03
    residual DIFF / W at split: -1.000000484345

The stored volume itself is the same in both runs after the split (the water is); the exact budget residual,
which is built from the solver's own per-step accumulators and not from a starting volume, agrees. Only the
budget residual moves, and by the water in transit.

(c) Adaptive steps: chains split at 8 yr, 4.981613159180e-01 m3 in transit, DIFF -4.945068359370e-01 m3 (ratio
-0.993; the remainder is the 3e-03 m3 noise); shipped split at 12 yr, 3.941287250140e+04 m3, ratio -1.000000037602.

The rollback (job 11076037; a throwaway build of 8f4af4e9 with `WTM_POISON_TRANSIT`, never committed):

    == poison Cf restore: run-log rows 6 (clean 6), byte-identical to clean: True; rows with NaN: 0; rejected steps in clean 0; COUPLINGPASS lines in clean 37; final snapshot max|diff| 0.000e+00
    == poison Cf control: run-log rows 6 (clean 6), byte-identical to clean: False; rows with NaN: 6
    == poison Ca restore: byte-identical to clean: True; rows with NaN: 0; COUPLINGPASS lines in clean 47
    == poison Ct restore: byte-identical to clean: True; rows with NaN: 0; rejected steps in clean 3; COUPLINGPASS lines in clean 161
    == poison Sf restore: byte-identical to clean: True; rows with NaN: 0; COUPLINGPASS lines in clean 313
    (control: NaN in every row of Ca, Ct and Sf too)

Cf: chains fixed; Ca: chains adaptive; Ct: chains adaptive at error_tol 0.003, to make it reject; Sf: shipped
fixed. `restore` puts NaN in `water_in_transit` right after each of the four rollback sites (the pass restore,
the reject restore inside take_step, and the adaptive and ramp loops' restores); `control` puts it after every
accepted step, where the report reads it.

The rebuild (job 11076226; a throwaway probe build of 8f4af4e9, never committed): at the start of the second half,
level `solve_table` + `owed` exactly as couple_surface_and_recharge levels the table of record, compare with band 1,
and report the spill. The probe changed nothing (final bands 0.0 against the unbroken runs).

    Q_Cf_h2_8:  W_rebuilt=6253.5498657226562 W_identity=6253.5498682812649 record_cells_differ=0 record_maxdiff=0.000e+00 baseline_now=49983221795.145683 baseline_with_W=49983228048.695549
    Q_Cf_h2_4:  W_rebuilt=0.40618312358856201 W_identity=0.40622459237791997 record_cells_differ=0
    Q_Cf_h2_6:  W_rebuilt=1.811981201171875e-05 W_identity=-0.00021657371483457154 record_cells_differ=0
    Q_Ca_h2_8:  W_rebuilt=0.49816131591796875 record_cells_differ=0
    Q_Cr_h2_8:  W_rebuilt=6253.5498657226562 record_cells_differ=0   (continued on 4 ranks)
    Q_Cc_h2_8:  W_rebuilt=6253.5498657226562 record_cells_differ=0   (written on 4 under the equal cut, continued under the land cut)
    Q_Sf_h2_12: W_rebuilt=66215.157722473145 W_identity=66215.157717820184 record_cells_differ=0
    Q_Sa_h2_12: W_rebuilt=39412.872501373291 record_cells_differ=0
    Q_Sf_h2_8:  W_rebuilt=0 W_identity=0.00023621537502549472 record_cells_differ=0

Against the first half's run log at the split: 6253.54986572, 0.406183123589, 1.81198120117e-05, 0.498161315918,
66215.1577225, 39412.8725014 and 0 m3, and stored volume 49983228048.7 m3 against `baseline_with_W`
49983228048.695549. `W_identity` is the other way to get the number, the solve's water plus the owed water less
the table of record's; it differs from the leveling's value by 2.6e-06 to 2.3e-04 m3 (it is even negative at the
6-yr split), so it is not the same number and is not used below.

## The fix (designed, not built)

### Design B, recommended: rebuild the water in transit with the function that makes it

1. **One leveling function.** Move the leveling of the table of record out of couple_surface_and_recharge
   (WTM.cpp 1780-1845: the table of record made from the solve table and the owed water, then leveled by
   FillSpillMerge with nothing offered, each moved cell written through the solve's count of stored water, and the
   spill measured) into one rank-0 function, `level_table_of_record(params, deps, arp, solve_table, due, record)`,
   which returns the spill. The coupling calls it with `arp.wtd_mid` and `inc + returned`, as now, and keeps its
   trace line (OWEDTRACE). Answer-neutral by construction; to be shown byte-identical on the suites that read
   OWEDTRACE and the run log.
2. **One stored-volume function.** `ModelStoredVolume(params, arp) = ComputeStoredVolume(params, arp) +
   arp.water_in_transit` in src/irf.cpp, called by PrintValues and by CaptureInitialStoredVolume. Today the two
   write the sum differently (the baseline leaves the second term out).
3. **At a restart**, continue_from_restart (which then needs `arp` and the depression hierarchy `deps`; it is
   called from update(), where both exist) calls `level_table_of_record` on rank 0 with the file's `solve_table`
   and `owed` bands, and
   - checks that the record it makes is band 1, bit for bit. If it is not, the run stops and says how many cells
     differ and by how much, and that the file's water table is not the leveled solve table plus its owed water.
     (Measured: 0 cells differ in all 9 continuations. Predicted from reading, unmeasured: a file written under
     `continuous` with `remove_after_step: true` would fail this check, because the step deletes standing water
     after the leveling. Whether such a restart should be refused, or should carry the number as a scalar
     (design A) for that case only, is Andy's call; see Open.)
   - sets `arp.water_in_transit` to the spill and takes the baseline again with `ModelStoredVolume`.
   - prints one line, "budget baseline: X m3 stored (the water table's Y m3 and Z m3 of water in transit,
     rebuilt from the snapshot's solve table and owed water)", at full precision, so the baseline is observable.
4. **For the reader, not the run**: write_snapshot adds the scalar `stored_volume_of_that_run` =
   `ModelStoredVolume` at the moment of writing (%.17g), beside `elapsed_years_of_that_run`. The model never reads
   it; the test does.

Why it is exact: the leveling is serial, on rank 0, on whole fields in the grid's own order, and FillSpillMerge
starts from a reset hierarchy (ResetDH) each call. The file holds the same doubles the coupling leveled (the solve
table is gathered from the same array; `owed` on land is `inc + returned`, formed the same way). Measured: band 1
reproduced bit for bit, and the spill equal to the run log's to all its digits, on 1 and 4 ranks and across cuts.

How a snapshot from before the change is read: the same way. Every snapshot that carries state has `solve_table`
and `owed`, so the rebuild works on all of them and the format does not change (version stays "1"); the new
reader-only scalar is simply absent from old files. A file whose band 1 is not reproduced stops the run with the
message above, never silently.

Rank count and `parallel.rank_cut`: the rebuild uses no rank's part of anything, only whole fields on rank 0, so
the number cannot depend on either; measured equal on 1 rank, 4 ranks, and the equal cut followed by the land cut.

The rollback: no change. The poison measurement above replaces the argument in the comment above
WTM_COUPLING_RANK0_LIST (src/coupling_snapshot.hpp); that comment should say so and cite job 11076037.

With `pass-by-tolerance`: that branch will carry owed water below the coupling tolerance to the next step instead
of taking another pass, so more water will be in transit at a step's end. Design B covers it unchanged as long as
the carried water lives where owed water lives now, in `coupling_handoff`, and enters the table of record through
the same `due` the leveling function takes. If that branch keeps carried water anywhere else, that place must (1)
be in the snapshot and (2) be added to `due` inside the one function; the BOOKS check below fails otherwise,
provided its fixture has carried water at the split (the guard). Read from that branch's plan only: it had no
commits on 2026-12-24. The poison run should be repeated on that branch once it ends steps differently.

Cost: src/WTM.cpp (move about 60 lines into the function; 1 coupling call site; continue_from_restart's signature
and its one call site in update(); the rebuild, check and line, about 30 lines; one write_snapshot line);
src/irf.cpp and irf.hpp (one function, two call sites). The snapshot format does not change. One extra
FillSpillMerge call per continued run, on rank 0. Tests: tests/lake_in_solve_restart (promote KNOWN TRANSIT
BOOKS, add BASELINE); tests/restart_continues has no arm with water in transit at its split that I know of (not
measured), so a `continuous` BOOKS arm there would use tests/lake_in_solve's shipped fixture split at 12 yr; every
suite that prints OWEDTRACE or reads `water_in_transit` (lake_in_solve_ranks STORED, coupling_convergence,
log_schema) must stay byte-identical. Docs: src/restart.hpp's header ("WHAT IS NOT IN IT ... the budget totals"
needs a sentence on the rebuilt baseline), the comments at ArrayPack::water_in_transit and at PrintValues ("0 at
t = 0"), the rollback comment in coupling_snapshot.hpp, CHANGELOG, tests/README.

### Design A, not recommended: write the number into the snapshot

write_snapshot adds the scalar `water_in_transit` (%.17g, which reads back to the same double);
continue_from_restart reads it into `arp.water_in_transit`; the baseline is taken again with `ModelStoredVolume`
(steps 2 and 3 of design B, less the rebuild). About 10 lines, no extra FillSpillMerge call, and it also works
when band 1 is not the leveled table (`remove_after_step`). Its cost is the files already written: they lack the
key, and a run from one must either be refused (every restart file written since 2026-12-19) or have the number
made some other way. Making it some other way is design B, and
the other cheap formula, the solve's water plus the owed water less the table's (`W_identity` above), is a
different number (2.6e-06 to 2.3e-04 m3 off). So design A alone either breaks old files or carries two
definitions. It also checks nothing about the file, where B checks that band 1 is what the rest of the file says
it is.

Recommendation: B. It is not the nearer one (A is fewer lines); it is the one that is exact on every file that
exists, keeps one definition of the water in transit (the leveling), and checks the file's consistency for free.

## The test that holds it

Carried now as an expected failure (commit 2ff88fc7, tests/lake_in_solve_restart, KNOWN TRANSIT BOOKS; job 11076360):

    xfail KNOWN TRANSIT BOOKS (chains, 8 + 2 yr against 10: the second half's budget_residual at its first report against the
    unbroken run's change): apart -6.253553e+03 m3 = 9.5e-08 of the report's recharge (tol BOOKS_TOL=1e-10); water in transit
    at the split 6.253550e+03 m3 (guard: above 100 x the bound)

With the suite otherwise passing (CONTINUES 0, RANKS 3.79e-12 m, CUT 3.91e-13 m). It prints FAIL "NOW CLOSES" the
day the books continue, so it cannot be forgotten.

When design B is built, two checks replace it:

- **BASELINE (an identity)**. (1) The quantity the code touches: the continued run's budget baseline,
  `stored_volume_initial`, which the fix makes from band 1 and the rebuilt water in transit. (2) The quantity the
  test reads: the baseline line the continued run prints (%.17g), against `stored_volume_of_that_run` in the
  snapshot it started from (%.17g), which the writing run computed with the same function on the same state.
  (3) The same object: both are `ModelStoredVolume` of one state, so they must be equal exactly, with no tolerance.
  Breaks that make it fail: the baseline taken before the rebuild (today's code: off by 6253.55 m3); the rebuild
  given `owed` without the skim given back; the rebuild on the table of record instead of the solve table; a
  carried quantity of the pass-by-tolerance branch left out of `due`.
- **BOOKS** (the KNOWN arm promoted). The continued run's budget residual at its first report against the
  unbroken run's change over the same report, within BOOKS_TOL = 1e-10 of the report's recharge (a proposal: the
  bound tests/lake_in_solve_ranks holds a report to). Not the same object as the baseline, but with the water equal
  (CONTINUES) and the report's inputs and outputs equal, the baseline is the only term that can move it by more
  than rounding; it catches anything else the books might lose that BASELINE does not name.

Both on the chains fixture split at 8 yr with its guard (water in transit at the split far above the bound), and a
`continuous` arm on tests/lake_in_solve's shipped fixture split at 12 yr (6.62e+04 m3 in transit). Shown to bite
before merging, by the house method: a throwaway build where an environment switch skips the rebuild must fail
both checks.

## Open

- `continuous` with `remove_after_step: true`: the band-1 check is predicted to fail (reading, unmeasured); refuse
  such a restart, or carry the number as a scalar there. Andy's call. Whether that configuration's books close
  even without a restart is also unmeasured.
- Not measured on any fixture: transient forcing across a split, `impulse` routing, `infiltration_during_flow`.
- The water in transit of 1.907348632812e-06 m3 (2^-19) at reports where no lake is at its sill looks like
  single-precision rounding inside FillSpillMerge; not examined.

## Log of this work (for a restart of it)

- Agate worktrees: ~/models/WTM-restart (8f4af4e9 build; tests synced to 2ff88fc7), ~/models/WTM-restart-poison
  (8f4af4e9 + ~/models/WTM-data/restart/poison.patch), ~/models/WTM-restart-probe (8f4af4e9 +
  ~/models/WTM-data/restart/probe.patch). The two patches are throwaway and never committed.
- Scripts and outputs: ~/models/WTM-data/restart/{measure.sh, analyze.py, restart.sbatch, analysis-11076036.txt,
  analysis-11076037.txt, probe-11076226.txt}; run directories work-11076036 (clean, shipped12 and probe arms) and
  work-11076037 (poison arms).
- Jobs: 11076036 (clean build; chains and shipped arms), 11076037 (poison build and arms), 11076200 (shipped split
  at 12 yr), 11076226 (probe build; rebuild at 9 continuations), 11076360 (tests/lake_in_solve_restart at 2ff88fc7
  on the 8f4af4e9 binary: PASSED, KNOWN TRANSIT BOOKS xfail).
- Dead ends: the shipped arms split at 8 yr had nothing in transit there (W = 0), so they test the water but not
  the books; split again at 12 yr. The ordinary adaptive arms rejected no step, so the poison set has a tight arm
  (error_tol 0.003, 3 rejected). The identity formula for the water in transit (`W_identity`) is not the
  leveling's number, so it is not a way to rebuild it exactly.
- Commits on branch restart-transit-design: 2ff88fc7 (the expected-failure arm), and this document.
