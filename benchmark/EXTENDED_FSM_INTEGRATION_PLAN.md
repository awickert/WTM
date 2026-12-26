(2026-12-26: files renamed: lake_network.hpp -> extended_fsm.hpp, lake_path.hpp ->
extended_fsm_one_lake.hpp, lake_parts.hpp -> extended_fsm_parts.hpp, extended_fsm.hpp ->
fsm_on_cells.hpp, so `extended_fsm.hpp` here is now src/fsm_on_cells.hpp; tags WALKTIME -> EFSMTIME,
UNITWORK -> EFSMUNIT. 'The walk' here is FillSpillMerge's walk of the depression hierarchy, not the
lake walk, which is now called the extended FSM.)

STATUS: DRAFT FOR ANDY'S MARKUP. (2026-12-25: not carried out as written. The integrated model now makes the call, but
for the movement of water alone, with every loss at zero; the evaporation is taken in the solve. See
`move_surface_water`, `src/WTM.cpp`.)

# Using the extended FillSpillMerge inside the model: a plan

2026-12-18. A plan only. Nothing here is built. Written by a forked agent from a reading of the
code at `5c1eab1`; line numbers are for that commit. Where the code was not read, it says NOT READ.

The piece: `src/extended_fsm.hpp` (stage 0, stand-alone, unit-tested in
`src/test_extended_fsm.cpp`). The design: `benchmark/EXTENDED_FSM_DESIGN.md`. What it would
replace: the three `dh::FillSpillMerge` calls per coupling pass and the lake equation on patches,
all in `src/WTM.cpp` under `routing: continuous` (the new method). The old method (`impulse`) is
not touched by any step below.

## The short version

- One call to `extended_fill_spill_merge` per coupling pass can give, from one walk of the tree,
  four things that today come from four separate calculations: the whole step's placement, the
  lake levels (the ceiling), each lake cell's evaporation, and a level table of record.
- The swap is mostly mechanical. Two parts are new numerics: evaporation moves INSIDE the keep or
  spill decision (a lake must now pay a full lake's losses before it reaches its sill), and the
  lake's cells come from the tree in place of connected patches.
- Seven steps. The first two change no answer. Step 3 is the first that can move a number
  (evaporation only). Step 4 is the large one (the placement).
- The one-cell perched lake under study in the main session touches steps 3 and 4. I recommend not
  starting step 3 until that study has an answer, so that a moved number has one cause.

## 1. The mapping, object by object

"Sharp count" below is FillSpillMerge's: depth above the ground, porosity times depth below it.
"Rounded count" is the solve's `storedVolume()`. They differ by at most 3.75 mm of water at the
surface at the defaults (`src/WTM.cpp:1149-1158`). `extended_fsm.hpp` works in the sharp count
(`src/extended_fsm.hpp:53-54`, `:536-541`). Every conversion stays in `src/WTM.cpp`, as now.

| # | What the model computes today | Where | What replaces it | Counterpart exists? |
|---|---|---|---|---|
| 1 | `g_flow.offer`: all surface water the step has produced so far, per cell | `WTM.cpp:1067-1069` | `CellInputs::arriving` | yes |
| 2 | `g_flow.base`: the solve's table with this step's placement `P` taken off, through the rounded count's inverse | `WTM.cpp:1070-1072` | `CellInputs::w` | yes; the conversion line stays as it is |
| 3 | Standing water swept up by FillSpillMerge (`runoff += wtd`) | inside `dh::FillSpillMerge`; described at `WTM.cpp:1335` | the gather, `max(w,0) + arriving` | yes (`extended_fsm.hpp:323-324`) |
| 4 | `g_flow.rearranged`: what moves with nothing offered (first call) | `WTM.cpp:1084-1095` | a second extended call with `arriving = 0`, or see step 5 | yes, by calling twice |
| 5 | The whole step's placement `P_new` = sharp count after less sharp count of the base (main call) | `WTM.cpp:1110`, `:1159-1163` | `Result::placed` | yes, same definition (`extended_fsm.hpp:536-541`) |
| 6 | Ocean spill, booked into `arp.total_loss_to_ocean` | inside `dh::FillSpillMerge` (`fill_spill_merge.hpp:350`, `:815`, `:1198`, `:1214`, `:1243`); reset to the step's start at `WTM.cpp:1096` | `Result::ocean`, booked by the caller | yes; the booking line is new |
| 7 | `FSMLEDGER`: placed = handed in less ocean spill | `WTM.cpp:1170-1182` | the same line, plus evaporation and ground terms from `DepressionBooks` | yes; the identity gains two terms |
| 8 | `g_flow.pending`, `guess`, `pending_dt`, `guess_dt`: the next step's starting guess, as a rate | `WTM.cpp:1185-1187`, `:1878-1888` | unchanged; fed from `Result::placed` | caller-side, stays |
| 9 | `g_flow.owed` and `coupling_handoff`: the change in `P` no solve has delivered | `WTM.cpp:1190-1194`, `:1479` | unchanged; fed from `Result::placed` | caller-side, stays |
| 10 | `g_flow.report`: the solve's table plus owed, then leveled by a third FillSpillMerge call, written through the rounded count | `WTM.cpp:1195-1230`, `:1489` | `Result::w` of a call on the right input, written through the rounded count | PARTLY. See 2.6 |
| 11 | `g_flow.stage`, `stage_acc`, `stage_acc_prev`, `lake_stage`: the ceiling `w <= lake_stage` the active set reads | written `WTM.cpp:1304-1319`; anticipated `:1908-1919`; seeded `:1761-1767`; read `transient_groundwater.cpp:2314-2328` | `Result::level_above` | PARTLY. See 2.2 |
| 12 | Which cells are a lake: ponded by the last call, or charged above the land rate | `WTM.cpp:556` | the tree: the cells of each lake's leaves at or below its sill (`extended_fsm.hpp:444-452`) | yes, but a different set. See 2.3 |
| 13 | A lake = a connected patch (eight neighbors), split again below an internal sill | `lake_evaporation.hpp`, `solve_lakes_on_grid` | a node of the tree; a split is two unmerged children | yes |
| 14 | The lake's budget: standing water (rounded count, less the count at the surface) + owed + evaporation charged | `WTM.cpp:561-563` | the node's water `W[d]`: gathered standing water + arriving | DIFFERENT OBJECT. See 2.4 |
| 15 | Each lake cell's evaporation over the step; partial on the cells the level sits on | `WTM.cpp:565-574`, applied `:709-711` | `Result::evap` | yes |
| 16 | A lake cell left dry gets the land rate reduced with depth | `WTM.cpp:568-570` | `CellInputs::evap_dry`, which the caller fills with that same number | yes; the ramp stays with the caller |
| 17 | `g_lake.pending`, `frac`: each lake cell's fraction between land and open water, carried to the next step | `WTM.cpp:572`, `:1880`, `apply_carried_lake_rates` `:583-629` | unchanged; computed from `Result::evap` | caller-side, stays |
| 18 | The census `arp.fsm_n_depressions`, `fsm_n_full_depressions` | `fill_spill_merge.hpp:262-263`; printed `WTM.cpp:2315-2316` | count of `NodeState::AT_SILL` and `MERGED_INTO_PARENT` | derivable; NOT CHECKED that it is the same count as `MarkFullness` |
| 19 | `FSMTRACE` wet cells, lake volume, deepest | `WTM.cpp:1123-1138` | the same line read from `Result::w` | yes |
| 20 | Infiltration along the flow path (`infiltration_during_flow`) | `fill_spill_merge.hpp:336` onward | none | NO. See 2.7 |

Where the conversions sit after the swap, all in `src/WTM.cpp`:

- Going in: the base table is made by the existing line (`:1071`). No change.
- Coming out, to the solve: `Result::placed` is already a depth of water in the sharp count, which
  is what the solve must be given (`:1155-1157`). No conversion.
- Coming out, to the table of record: a cell the call moved is written as
  `wtdFromStoredVolume(storedVolume(before) + placed)`, the existing pattern at `:1224-1225`.
- The lake budget (row 14) is where the two counts meet in a new way. Today it mixes them: stored
  water in the rounded count, level in the sharp count (`LAKE_EQUATION_DESIGN.md`, "Standing water
  at level h"). After the swap the node's water is all in the sharp count, because it is gathered
  from the base table that the call itself reads. That removes the mix.

## 2. What `extended_fsm.hpp` still lacks for the model

2.1 **Andy's split rule.** Not built; the place is marked (`extended_fsm.hpp:434-439`). It needs
to know whether the lake was joined at the start of the step. The model can supply that: last
accepted step's `lake_of` per node. It also needs each side's own net rate, which the one-shot
solve does not have. NOT DESIGNED here beyond section 11 item 1 of the design note.

2.2 **The ceiling.** Today the ceiling is `max(0, w)` of the main call's table, raised to the
pre-call table where that is higher (`WTM.cpp:1311-1313`), then at the next step's start raised by
the lake's rise over the last accepted step as a rate (`:1913-1916`). `Result::level_above` gives
the first part. Two differences to settle by measurement, not by reading:

- `level_above` is 0 on a cell that is not under water, also on a cell with standing water that
  the gather swept up and no lake returned to. The `max` with the pre-call table (`:1313`) must be
  kept by the caller.
- With evaporation inside the call, the level is the END-of-step level after losses. Today's
  ceiling is the level with the whole step's placement dropped on and no evaporation taken. For a
  lake that evaporation holds below its sill, the new ceiling is LOWER. Whether the solve then
  sheds water it should keep is the main numerical risk of step 4.

2.3 **A lake's cells.** The tree gives every cell of the lake's leaves at or below the sill, wet
or not. Today's patches hold only cells that are ponded or were charged the open-water rate
(`WTM.cpp:556`). The solve handles the extra dry cells (they stay dry and pay nothing,
`extended_fsm.hpp:450`), so the answer should agree where a patch is the wet part of one node. It
will NOT agree where one patch spans two unmerged nodes, or two patches sit in one node. Measured
in step 2.

2.4 **"Arrived as a rate through the step."** The extended call takes all the water at once, like
FillSpillMerge. The model already turns the answer into a move over time: the solve receives
`placed` as a source through the step, and the passes repeat (`WTM.cpp:1464`). That stays. What
changes is the budget of the evaporation solve. Today: what the SOLVE left on the cell, plus owed,
plus the evaporation it was charged (`:561-563`), so the leak through the step is already out.
After: the base table's standing water plus the offer, so the leak is NOT out, unless it is handed
in as `to_ground`. See 2.5.

2.5 **The ground exchange.** `CellInputs::to_ground` exists (`extended_fsm.hpp:241`) and is
charged like evaporation on cells under water. Nothing fills it. Andy's follow-up in the design
note: the sideways leak stays with the solve, pass by pass. Two ways to do that, to be chosen by
the side-by-side step:

- (a) Leave `to_ground` null and keep today's base-table trick: the base is the solve's table less
  `P`, so a lake that leaked shows room again (`WTM.cpp:482-483`). The leak then enters through
  `w`, not through a term. Evaporation is the only vertical term handed in.
- (b) Hand in the leak the last pass measured, per lake cell, as `to_ground`. Cleaner books, but
  it is a rate taken from one pass and applied in the next, and it must not be negative
  (`extended_fsm.hpp:555-556` refuses a cell that gains water by being under water). A lake fed
  from the ground would be refused.

I recommend (a) for steps 3 and 4. (b) is stage 3 of the design note and stays undesigned.

2.6 **The table of record.** Today: solve's table plus owed, leveled by a call with no offer
(`WTM.cpp:1201-1227`). With the extended call there are two candidates: `Result::w` of the main
call (the base with the whole placement on it and the step's evaporation taken), or a second call
with `arriving = 0` and no losses on the solve's table plus owed. The first is "not a state the
model was ever in" by the comment at `:1199-1200`. The second is today's third call with a
different function. I plan the second. It keeps a second call per pass; see cost.

2.7 **Infiltration along the flow path.** Not built (`extended_fsm.hpp:60-61`). The model's
`infiltration_during_flow: true` uses `flowdirs` inside `MoveWaterIntoPits`
(`fill_spill_merge.hpp:336` onward). The swap must either refuse `continuous` with
`infiltration_during_flow: true`, or keep the current FillSpillMerge for that case. NOT READ:
whether any suite runs `continuous` with it on.

2.8 **Ocean cells and labels.** The extended gather sends water on a cell in no leaf's `my_cells`
to the ocean (`extended_fsm.hpp:316-318`, `:327`). The current code uses `arp.label == OCEAN`
(`fill_spill_merge.hpp:346-350`). The subset test passes on its grids. NOT CHECKED on a grid with
a land mask, NoData cells, or the mirrored rows of a real domain.

2.9 **Cells listed twice in a flat.** `dephier` lists a flat's cell in `my_cells` more than once;
the extended code takes each once (`extended_fsm.hpp:441-449`). Nothing to add, but any new code in
`src/WTM.cpp` that sums over `my_cells` must do the same.

2.10 **MPI.** The current calls run on rank 0 after a gather (`WTM.cpp:988`, `:1109-1110`), and
`g_flow` and `g_lake` live on rank 0 (`:488`, `:507`). `extended_fsm.hpp` is serial and pure.
Nothing changes: it runs on rank 0 in the same places. The evaporation answer is scattered as now
(`:692`).

2.11 **Types and layout.** `CellInputs` wants flat `double` arrays, row-major (`extended_fsm.hpp:230-242`).
`arp.wtd`, `arp.runoff`, `arp.porosity` are indexed `.data()[k]` in the same order
(`WTM.cpp:1064`). `arp.topo` is `float` and `arp.cell_area` is per row (`:562`), so two arrays
must be built once per hierarchy: `z` and `area` as `double` per cell. `evap_wet`, `evap_dry` per
step. NOT READ: the element type of `arp.wtd` and `arp.porosity`; if they are not `double` a copy
per call is needed.

2.12 **The jump table.** Not built (`extended_fsm.hpp:60`). The design note reports at most 27
overflow steps for 15 depressions in the random tests. Cost on Corsica or Esquibel: NOT MEASURED.
Step 1 measures it.

2.13 **Transient runs.** The hierarchy is rebuilt when the topography changes (`WTM.cpp:1678`).
The per-hierarchy arrays of 2.11, and the "was joined last step" record of 2.1, must be rebuilt
with it. `g_flow` and `g_lake` are per cell and survive, as now.

## 3. The steps

Each step is one logical commit that leaves all 57 suites and the unit cases passing
(`tests/check.sh all -j 8`). "Can move" names the suites whose numbers may change; all others must
be bit-identical. Suite names are from `tests/AREAS.tsv`.

### Step 1. Side by side, zero losses: the extended call next to the main call

- **What.** Behind `output.trace: [fsm]` only, on rank 0, right after the main call
  (`WTM.cpp:1110`): run `extended_fill_spill_merge` on `g_flow.base` and `g_flow.offer` with no
  vertical terms. Print one line: largest cell difference between `Result::placed` and
  `fsm_delta_r0`, difference in ocean spill, node visits, overflow steps, wall time of each.
  Change nothing else.
- **Files.** `src/WTM.cpp`; a helper that builds the `z` and `area` arrays.
- **The check.** An identity inside the run: the two placements agree to round-off on every call.
  This is the subset test of stage 0, now on real domains with a land mask (2.8). Run on
  `tests/marginal_lake`, `tests/multilake`, `tests/fsm_cascade` and Corsica.
- **Can move.** Nothing. The trace is off by default; the answer path is untouched.
- **STOP** if the placements differ by more than round-off anywhere except exact ties with empty
  pore space (the one known difference, design note section 12 choice 2). A difference is a
  finding about the walk or about 2.8, to be understood before going on.

### Step 2. Side by side, with evaporation: the extended call next to the lake equation

- **What.** Still trace only. After `solve_lake_rates` (`WTM.cpp:691`), run the extended call with
  `evap_wet` = the open-water depth and `evap_dry` = the ramped land depth, option (a) of 2.5.
  Print: how many cells differ in evaporation by more than a small bound, the largest difference,
  and how many of today's patches do not map onto one node (2.3).
- **Files.** `src/WTM.cpp`.
- **The check.** Not an identity. The two are different calculations (2.4): today's budget has the
  leak out; the extended call's does not. So this step MEASURES. Expected on `tests/marginal_lake`
  (a bowl with no leak to speak of): agreement to the size of the per-pass corrections. Expected
  on Corsica: unknown.
- **Can move.** Nothing.
- **STOP and bring the numbers to Andy** if they differ by more than the pass-to-pass corrections
  on the bowl. That would say the budget of 2.4 needs the leak handed in, which is open question 2.

### Step 3. Evaporation from the tree

- **What.** `solve_lake_rates` takes its lakes from the hierarchy: per node, the cells at or below
  the sill, each once, solved with `solve_node_level`. The BUDGET stays today's (row 14), so the
  only change is which cells are solved together. `solve_lakes_on_grid` and the patch search are no
  longer called by the model; `src/lake_evaporation.hpp` and its unit tests stay in the tree.
- **Files.** `src/WTM.cpp`.
- **The check.** Step 2's printed map said which lakes are one patch and one node; on those the
  rates must be unchanged to round-off. `tests/marginal_lake` unchanged within its bounds.
- **Can move.** `golden` (the case `default_transient`, the one the lake equation moved before, by
  1.7e-05 m; `EXTENDED_FSM_DESIGN.md`, section 9, stage 1), `marginal_lake`, `et_eff`, `budget_step_ledger`, `multilake`. Corsica as shipped
  must stay unchanged, as it did for the lake equation (1.1e-11 m, `LAKE_EQUATION_DESIGN.md`).
- **STOP** if `tests/marginal_lake` gets worse, or Corsica as shipped moves.
- **Interaction with the one-cell perched lake.** A one-cell lake in a deep pit is one leaf node
  with many dry cells above it. Today it is a patch of one cell. The answer for that cell should be
  the same, but this is exactly the place the two could part. Do not start this step until the main
  session's study of that lake has an answer.

### Step 4. The placement from the extended call

- **What.** Replace the main `dh::FillSpillMerge` call under `continuous` (`WTM.cpp:1110`) and the
  no-offer call before it (`:1084-1095`) with extended calls. Evaporation is handed in, so the keep
  or spill decision now includes it. `fsm_delta_r0` is `Result::placed`. The ocean spill is booked
  from `Result::ocean`. The ceiling is read from `Result::level_above` with the `max` of 2.2 kept.
  `FSMLEDGER` gains the evaporation term. The evaporation of step 3 now comes from the same call
  (`Result::evap`), and `solve_lake_rates` shrinks to a scatter of it plus the carried fractions.
  The third call (the leveling of the table of record) stays on `dh::FillSpillMerge` in this step.
- **Files.** `src/WTM.cpp`; `CHANGELOG.md`; `benchmark/FLOW_DIRECTED_ROUTING_DESIGN.md` and
  `benchmark/LAKE_EQUATION_DESIGN.md` re-led, not patched.
- **The check.** First with `evap_wet` forced to zero in the call (a temporary switch in the
  working tree, not committed): every suite must then be bit-identical to step 3, because the call
  is the subset. Only then turn evaporation on inside the call and read what moves.
- **Can move.** Every suite with a lake under `continuous`: `lake_fill`, `multilake`,
  `fsm_cascade`, `fsm_fullness`, `fsm_exit_path`, `fsm_consistency`, `fsm_conservation`,
  `coupling_iteration`, `coupling_convergence`, `marginal_lake`, `budget_step_ledger`,
  `budget_closure`, `active_set`, `et_eff`, and every `golden` case with surface water under
  `continuous`. Arms pinned to `impulse` must not move.
- **STOP** if (i) the zero-evaporation check is not bit-identical; (ii) the budget stops closing to
  today's level (1e-09 on Corsica); (iii) the settled Corsica table at 1 yr against 5 yr differs by
  more than today's 1.3e-03 m; (iv) the Corsica table itself moves from today's by more than that
  with no lake to point at.
- **Interaction with the one-cell perched lake.** All three places meet here. The coupling passes:
  a lake that must pay a full lake's losses to reach its sill changes what each pass offers back.
  The ceiling: lower for an evaporation-limited lake (2.2). The evaporation rate: now decided with
  the placement, not after it. If that lake is still unexplained, this step will move it and
  nobody will know why.

### Step 5. The table of record from the extended call

- **What.** Replace the third call (`WTM.cpp:1214-1230`) with an extended call, no offer, no
  losses, on the solve's table plus owed (2.6). Under `continuous` the model then makes no call to
  `dh::FillSpillMerge`.
- **Files.** `src/WTM.cpp`.
- **The check.** An identity: with no losses the extended call is the subset, so the reported
  table must be bit-identical to step 4 except at exact ties with empty pore space.
- **Can move.** Nothing, except by the ties rule.
- **STOP** if any golden reference moves.

### Step 6. One call in place of two, if the measurements allow

- **What.** Ask whether `g_flow.rearranged` (the no-offer call) is still needed. It exists so that
  the one-time disposal of an initial condition's surface water is not carried forward as a rate
  (`WTM.cpp:1074-1083`). The books of the extended call separate `gathered` standing water from
  arriving water only in sum (`extended_fsm.hpp:323-328`). A split of `placed` into "caused by the
  offer" and "rearrangement" inside one walk is NOT DESIGNED. If it cannot be had exactly, this
  step is dropped and two calls per pass stay.
- **Files.** `src/extended_fsm.hpp`, `src/test_extended_fsm.cpp`, `src/WTM.cpp`.
- **The check.** An identity against step 5's two-call answer on `tests/newton_solver` (the
  fixture the rearrangement was found on) and every suite.
- **Can move.** Nothing.
- **STOP** and drop the step if the identity does not hold to round-off.

### Step 7. Andy's split rule

- **What.** In `make_lake()`, with the model handing in which nodes were one lake at the end of the
  last accepted step.
- **Files.** `src/extended_fsm.hpp`, `src/test_extended_fsm.cpp`, `src/WTM.cpp`, the design notes.
- **The check.** A new unit case with a hand-worked answer (two basins joined over a sill, drying),
  and a new arm or suite for it in a model run (item 3 of the plan in `LAKE_EQUATION_DESIGN.md`).
- **Can move.** Only runs in which a lake splits within a step. NOT KNOWN which suites have one.
- **STOP** if a suite with no splitting lake moves.

After step 5 (or 6): delete what is dead in one commit of its own. `g_flow.rearranged` only if step
6 held. The `EXPERIMENT` comment at `WTM.cpp:1312` is resolved or kept, not silently removed.

## 4. What must not change

- **`impulse` (the old method).** It keeps `dh::FillSpillMerge` untouched: the call at
  `WTM.cpp:1110` in the non-continuous branch and the write-through at `:1232-1275`. Every step
  above edits only code under `fsm_continuous` / `flux`. `src/fill_spill_merge.hpp` is not edited
  in any step. `tests/lake_fill`'s impulse arms and the lagged arms of `golden` are the guard.
- **The serial recharge path** (`distribute_recharge` false). `fsm_continuous` requires
  `distribute_recharge` (`WTM.cpp:1047`), so that path uses the current FillSpillMerge and stays.
- **The water budget.** `FSMLEDGER`'s `open` at round-off on every call; `budget_residual` at
  today's level; `tests/budget_step_ledger`, `budget_closure`, `fsm_conservation` green.
- **`tests/marginal_lake`.** Its five checks at their present bounds (SETTLES 1e-3, SAME 5e-3,
  CLOSES 1e-6).
- **The Corsica step-size agreement.** 5-yr against 1-yr step, 1.3e-03 m at the worst cell; adaptive
  against fixed, 1.4e-03 m (`FLOW_DIRECTED_ROUTING_DESIGN.md`).
- **One rank against four.** The extended call is serial on rank 0 like the current one, so the
  cross-rank suites (`fsm_consistency`, `mpi_consistency`, `xrank_adaptive`, `xrank_growth`) keep
  their bounds.
- **The debit-once-per-parcel invariant** (`WTM.cpp:1359-1404`). The swap changes who decides the
  placement, not what is deposited or debited.

## 5. Cost and risk, as far as reading can tell

**Mechanical.** Building the input arrays; booking the ocean spill; `FSMLEDGER`; the census; the
trace lines; steps 1, 2 and 5.

**New numerics.**

- Evaporation inside the keep or spill decision (step 4). The design note, section 12: "A lake
  reaches its sill only if its water can also pay for a full lake's losses over the step." Today a
  lake can reach its sill, spill, and be charged evaporation afterward. So spills to the next lake
  and to the ocean get smaller wherever evaporation is a real share of a lake's budget. This is the
  intended physics (the stall) and it is also the main reason the Corsica table could move.
- The ceiling from an end-of-step level with losses taken (2.2).
- The lake's budget changing object (2.4), if option (a) of 2.5 does not hold up in step 2.
- Lakes from the tree where a patch and a node disagree (2.3).

**What could move the settled Corsica table.** As shipped, Corsica's lakes spill and none is
limited by evaporation (`LAKE_EQUATION_DESIGN.md`: unchanged to 1.1e-11 m by the lake equation).
So I expect step 3 to leave it alone and step 4 to move it only through the first bullet above,
by an amount set by how much the open-water loss matters to lakes that sit at their sills.
UNVERIFIED; step 4's stop rule is the check.

**Run time.** Today FillSpillMerge is about 0.14 % of the run time (`WTM.cpp:1083`), three calls
per pass. The extended call has no jump table and solves each lake below its sill with a sort.
NOT MEASURED on any real domain. Step 1 prints both wall times before anything depends on it.

**Tests to re-read, not only regold.** `lake_fill`, `multilake`, `fsm_cascade`, `fsm_fullness`,
`fsm_exit_path` and `coupling_iteration` assert things about keep or spill. After step 4 each must
be read for whether its assertion is still the right one, as was done for `multilake` when the
routing changed.

**Could not determine by reading.**

- Whether the four coupling passes converge as well with evaporation inside the placement. Today
  the placement and the evaporation are two legs updated one after the other in a pass
  (`WTM.cpp:2056`, then `:2070`). After step 4 they are one leg. That may help or hurt.
- Whether `Result::level_above` holds the lake the way today's ceiling does on a rising lake
  (`tests/lake_fill`), where the anticipation at `:1913-1916` was needed.
- The count of full depressions against `MarkFullness` (row 18).
- The element types of the `arp` arrays (2.11), and the behavior on masked and mirrored rows (2.8).
- Whether any suite or user config runs `continuous` with `infiltration_during_flow: true` (2.7).

## 6. Open questions for Andy

1. **A lake pays its evaporation before it spills.** After step 4, a lake reaches its sill only if
   its water for the step also covers a full lake's evaporation for the step. Water that today
   spills and is evaporated afterward will then not spill. Is that the model you want? It is what
   makes a chain stall.
2. **The lake's losses to the ground: seen through the table, or handed in as a term?** Option (a)
   of 2.5 keeps today's way (the leak shows up as room in the table). Option (b) gives each lake
   closed books with a "down" term but needs a rule for a lake that GAINS water from the ground.
   Step 2 will show whether (a) is good enough numerically; which one the model should be is yours.
3. **`infiltration_during_flow` under the new method.** The extended algorithm does not have it.
   Refuse the combination, or keep the current FillSpillMerge for it?
4. **When.** Steps 1 and 2 change no answer and could run now. Steps 3 and 4 overlap the one-cell
   perched lake that is under study. Do you want steps 1 and 2 now and the rest after that study,
   or all of it after?
