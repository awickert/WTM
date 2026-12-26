# The real margin walk: design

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

STATUS (2026-12-25): STAGE ONE BUILT on the fork's branch `margin-walk` (from master 122d9855): the steps C1 to C5,
all in `src/lake_network.hpp` (and its unit cases), each bit-identical, with the identity check built first and kept
(section 8, below, says what was built and where it departs from this design; `benchmark/minneopa/results.txt`,
section 63, what was measured). NOT BUILT: C6 (the model's side) and C7.

STATUS (2026-12-24, superseded): designed and measured, NOT BUILT, deferred. The measuring trial (the design's step C0;
`benchmark/minneopa/results.txt`, section 49; fork branch `margin-walk-trial`, commit 32719078) found that on Minneopa
at 30 m at most about 30 % of the start and end passes could leave every evaluation, about 1 s a rank, some 2 % of
the run; 38 % would only move into the model's pass and 21 % follows the wet cells, which are 24 % of the lake
cells. The two assumptions flagged below (F1, F4) held without exception in that trial. Worth measuring again on a
domain where fewer cells stand under water.

Written by reading the code at `bdf2-adaptive-dt` ad28a9a; the line numbers are of that commit. LN =
`src/lake_network.hpp`, TG = `src/transient_groundwater.cpp`, LP = `src/lake_parts.hpp`, RES =
`benchmark/minneopa/results.txt`.


## 1. What `start` and `end` do today

### 1a. `start` (LN:1284 to 1525; the lap is read at LN:1525)

**Surface pass, every cell (LN:1295 to 1301).** Writes `surf[c] = storedVolume(0, porosity)`.

**Leaf pass (LN:1302 to 1323).** For each leaf with cells, ground by ground, cell by cell:

| Step | Line | Reads | Writes |
|---|---|---|---|
| Standing water to the lake | LN:1313 | `stored0`, `surf`, `area` | `run[k].W` (one sum a leaf) |
| Stored water at the surface | LN:1315 | `stored0`, `surf` | `S[c]` |
| `plan(c)` | LN:1089 to 1103 | `base_t`, `pin`, `give`, `S`, own triple (LN:1094 to 1095), `surf`, `area` | `plan_S`, `plan_E` (LN:1097 to 1098); feed and arrival via `shed_set` (LN:1082 to 1088, LN:710 to 712) |
| Ground's inflow | LN:1317, 1320 | `inflow`, `area` | `ground_in` (one sum a leaf ground) |
| Direct runoff | LN:1318 | `direct`, `area` | `direct_all[k]` (one sum a leaf) |

It also calls `set_active(k, true)` for each leaf (LN:1306).

**Who reads each later, and whether every cell is needed:**

| Quantity | Later readers | Needed at |
|---|---|---|
| `surf` | settle LN:1211 to 1224; relevel LN:1243 to 1251; partition LN:1348 to 1388; rules LN:1829; event LN:2513 to 2538; end LN:2575 | Reached and wet cells only |
| `S` | plan, settle, relevel, partition, memo LN:1538 and 1599, end LN:2576 | Reached cells only |
| `plan_S`, `plan_E` | settle LN:1220; end LN:2577 | Every dry cell not held, as its answer. For an unreached cell this is the own path's answer and nothing else |
| feed, arrival | `shed.make` LN:700 to 705 (tree of sums, waiting heaps); settle LN:1213 and 1223; partition LN:1388; `lake_without_ground` LN:1332 | **Every cell**, through each lake's dry rate (LN:1078) |
| `ground_in` | `pooled_own` LN:1169 to 1174; inner nodes LN:1135 to 1140 | **Every cell**, through a sum by ground |
| `run[k].W` | standing phase LN:1548; memo LN:1589 | **Every cell**, but it depends on the starting water alone, so once a stage |
| `direct_all` | LN:1178 | **Every cell**, through a sum by node |

An inner node that becomes a lake also sums its direct runoff over all its cells (LN:1175). That is one more per-cell pass, inside the units.

### 1b. `end` (LN:2560 to 2589; lap at LN:2590)

For each active node:

- `came_out` for every ground under water (LN:2563, 1196 to 1204): adds to `E[c]` for every wet cell.
- The level `h` (LN:2565 to 2570).
- `awet` summed over all the node's cells (LN:2571).
- For every cell of the node (LN:2572 to 2578): reads `wet`, `held`, `surf`, `S`, `E`, `plan_S`, `plan_E`, `z`; writes `res.stored_end`, `res.evaporated`, `res.shed`.
- `res.lake` for the wet prefix and the `Lake` object (LN:2579 to 2587).

Of these, only the dry-not-held branch (LN:2577) concerns cells no lake reached, and there it copies the own path.

### 1c. Per-cell work around the walk in the model

- Five gathers in: `to_local` for q, s0 and the own triple (TG:3774 to 3778; LP:285 to 292).
- Three scatters out, each with a whole-grid `VecSet` (TG:3820 to 3822; LP:294 to 302).
- A final loop over all owned cells (TG:3830 to 3839).
- Setup fills in the walk: the result's four arrays (LN:931 to 934), `E`, `base_t`, `wet`, `held`, `give`, `pin` (LN:968 to 981), feed and arrival (LN:681 to 685).
- The memo compares every cell's starting water (LN:1527) and restores every touched cell (LN:1535 to 1540). Most touched cells are those under standing water: 17,764 of 127,800 on rank 0 (RES:1322).

## 2. What the model's pass computes per cell, and what to add

**Today (TG:3518 to 3750, an OpenMP parallel loop, TG:3511 to 3517):**

- For a member cell: `lake_cell_own_path` (TG:3600 to 3603 and 3638 to 3641), stored to three grid Vecs.
- For every cell: inflow and starting stored water (TG:3605, 3643).
- It does not compute `surf`, `S`, feed or arrival, any sum, or the member cell's residual. The residual is written after the walk (TG:3835 to 3838).

**To add in the pass (per cell, no sums, so it is safe under threads):**

- The member cell's own answer at once: target `min(own.stored_end, surf)`, evaporation `own.evaporated`, shed 0, and `f` by the formula of TG:3835 to 3836.
- For a cell whose home rank also walks it: store inflow and the own triple straight into the rank's lake-ordered arrays. This needs a per-grid-cell index made in `LakeParts::build` from `needed` (LP:258 to 260).

**To add after the pass:** one serial function `lake_hand()` in lake order (section 3).

**Why sums are not made inside the threaded loop:** two cells of one ground on two threads would race. The benchmark jobs set `OMP_NUM_THREADS=1`; whether any production run uses more is not determined.

## 3. The new contract

### Handed in

| Object | Made | Content |
|---|---|---|
| `LakeCellsIn` | by the pass each evaluation | Per cell, lake order: inflow, own_end, own_evap, own_at. The walk reads them only at a cell it opens; `lake_hand` reads them once |
| `LakeStageIn` | when the stage mark moves | Per cell: `stored0`, `surf`, `S0`. Per leaf: the standing sum `W0`, summed in today's order |
| `LakeHanded` | by `lake_hand()` each evaluation | `ground_in` by leaf ground, in today's order (bit-identical). `direct` by leaf. Each cell's feed and arrival, through the shared function. Arrivals by unit in cell order, so the heap is the same heap as LN:703 to 706 |

Unchanged: the exchange, the memo, timing, check.

**Why feed and arrival are made in `lake_hand` and not in the pass:** one path then serves home and away cells, and nothing more is shipped. The cost is one cheap sequential sweep over the cells that stays in every evaluation.

### Handed back

`LakeAnswer`:

- A list of cells (opened, plus the wet prefix of each lake) with `stored_end`, `evaporated`, `shed`.
- `lakes` (level, area, volume, evaporated) and the counters, as today.
- Cells not in the list keep the own answer the pass wrote.

### State the walk keeps

- `LakeWalkSpace`'s arrays as now, plus a stamp per cell (the walk's number) and the `opened` list.
- **`open(c)` is the one place a cell's state is made.** It takes, in this order:
  1. the kept standing entry, if the cell has one;
  2. the under-standing-water state, if its ground is under the kept lake: `S = surf`, wet, shed nothing, `base_t = 0`;
  3. otherwise the cell's own start, from the shared function.
- Raw access to the per-cell arrays should not compile, following the `LakeRulesDue::Kept` pattern (LN:799 to 805).

### How the margin set grows

| Event | Line | Cells opened |
|---|---|---|
| Rise | relevel LN:1243; event LN:2513 | The ground the level reaches |
| Fall | LN:2536 to 2538 | The ground that comes out |
| Give, stay | partition LN:1346; rules LN:1829, 1838; advance LN:2486 | The ground at the level, already open. The inflow reads at LN:1796 and 2483 are inputs and need no open |
| Merge | LN:1405 | The wet cells of both parts, because `came_out` writes their `E` |
| Split | LN:1419 | The wet cells of the parent, for the same reason |
| Spill | LN:2509 | None |
| A lake drying | repeated falls | Each ground as it comes out, until `mg` is 0 |
| Arrival | LN:1884 to 1890 | None; it changes the tree only |

The set never shrinks within a walk. Between walks the stamp empties it.

Merges and splits open O(wet cells of those lakes). That is event-proportional, not all-cells. About 15 merges and 4 splits a walk over four ranks (RES:1292).

`wet` read at merge and split (LN:1412, 1428) becomes a read accessor: the cell's own `wet` if opened, else its standing flag.

### Decided and used: flags

| Flag | Decided | Used | Verdict |
|---|---|---|---|
| F1. Sameness of the starting water | Where the stage begins (TG:2207, 2245) | Every walk of the stage | Today re-derived by value at LN:1527. The new stage mark is sample-and-apply unless every writer of `starting_wtd` and `tr_ygamma` moves the mark. I found the two stage switches; other writers (coupling passes, step retries) are **not determined**. Keep the value comparison under the check flag |
| F2. The standing flags | By the standing phase, inside the walk | By `lake_hand`'s tree leaves | The pass must not use them: the first evaluation's pass runs before the phase. So the tree's leaf values are written after the standing phase, as `shed.make` is today (LN:1621). No cross-evaluation use |
| F3. The own answer, then the override | By the walk | In the residual | Complete only if every state write goes through `open`. Held by construction and by the identity test |
| F4. Wet cells as a prefix of the lake's cells | By the events | In the end's `awet` and prefix writes | Merge counts `mg` by each ground's first cell (LN:1412). A ground within `tie` that mixes wet and dry cells of two parts would break the prefix. Whether that occurs is **not determined**. Count it in `LakeWalkCheck`; do not guard it |

No new threshold or guard is needed.

## 4. One quantity, one definition

**Shared functions, in LN beside `lake_cell_own_path` (LN:373):**

- `lake_cell_surface(porosity)`: replaces LN:1298.
- `lake_cell_sheds(path, surf, area, dur, base_t)`: LN:1097 to 1102 lifted out. Used by `plan` and by `lake_hand`.
- `lake_cell_start(...)`: `S`, `plan_S`, `plan_E`. Used by `open` and by the pass's own answer.
- `lake_cell_residual(w, porosity, target, scale)`: TG:3835 to 3836. Used by the pass and by the write after the walk.
- `lake_hand()`: the only maker of the sums. Used by the model and by the old-signature wrapper.
- `LakeShedding::shedding` (LN:679) stays as it is.

**Identity test, unit level.** Today's body is frozen as `lake_network_path_all_cells`. `lake_network_path` keeps its signature as a wrapper (hand, walk, expand), so the 79 call sites in `src/test_lake_network.cpp` stand. A new case runs both on every existing landscape, with every per-cell array spoiled to not-a-number first. It compares:

- every cell: `stored_end`, `evaporated`, `shed`, lake tag;
- every lake: level, area, volume, evaporated;
- the counts, `dropped`, and every change sent;
- **the mechanism's own object:** every cell outside the answer list must equal, to the bit, the own answer; and every cell whose old-walk state differs from its start must be in the opened list.

**Identity test, model level.** A check flag runs the all-cells walk beside the new one, as `benchmark/minneopa/old_walk_beside.py` does on one rank. It compares `f`, the target, the evaporation and the shed field at every member cell, which are the objects the mechanism writes. For several ranks, a recording wrapper on the `LakeExchange` (a `std::function`, LN:617) replays what came in to the old walk and compares what it sends.

## 5. Interactions

- **Exchange between ranks.** Untouched. It carries what units send, not cells (LN:1485 to 1498; LP:306 to 354).
- **`dev.lake_owners: cells`.** Home cells need no gather. Away cells go through a scatter built on that subset: four fields an evaluation, s0 once a stage, answers back. `cells_at_home` is printed (TG:2169); its value is not determined.
- **`dev.lake_owners: catchment`.** A rank's lake cells are mostly not its own (LP:75 to 76). The walking rank cannot know in advance which cells it will reach, so per-cell traffic for away cells stays. The gain there is in the walk's parts only. A list exchange for answers is possible later, on the pattern of `LakeParts::exchange`.
- **Standing memo.** Keeps the nodes' runs and the lumps as now (LN:1531 to 1541). It keeps cells only where they were touched and are not wet, and a standing flag per cell.
- **`LakeShedding`.** Structure, `set`, `advance` and `rate` are unchanged. `begin`'s fill goes. `make` takes the leaf values from `lake_hand`. Sums of two stay.
- **Restart.** The kept state is process-static (TG:3798 to 3800) and derivable from the network and the stage's starting water. Nothing joins the snapshot. It must be dropped when the network is rebuilt (TG:2148 to 2163).
- **Budget ledger.** It reads `evap_path_vec` (TG:2844), the shed through `exfiltration_vec` (TG:3838, 2241), `lake_dropped` (TG:3819), and `lake_target_vec` as "followed" (TG:2750; `src/WTM.cpp`:1518). Each is now written in two places through one function. A cell left with a stale own answer would show in the ledger suites and in the identity test.
- **Series and windows.** They touch no cell: between LN:1944 and 2460 only `shed.next` is read (LN:2046, 2134). The heaps must be complete before the units, and they are.

## 6. Build order

| Commit | Content | Answer | Check |
|---|---|---|---|
| C0 | Trial, not merged: count leaf grounds, `cells_at_home`, wet cells outside the prefix; time `start`'s sub-parts; time work against wait in lake_in and lake_out | n/a | Gates C6 |
| C1 | The shared functions lifted; `plan` and the model use them | Bit-identical | Unit, golden, `compare_rasters.py` 0 |
| C2 | Per-cell state behind `open`, with stamps and the list; every cell still opened at the start; the six fills go | Bit-identical | LAKE WALK SPACE case with those arrays spoiled too |
| C3 | Lazy open; the end over wet prefix plus opened; the walk fills unopened cells' own answers in the result, so the interface stands | Bit-identical | The beside case; `old_walk_beside.py` |
| C4 | Standing water by ground; the stage mark with the value check | Bit-identical | Same |
| C5 | `lake_hand` and the answer list; the wrapper | Bit-identical | Same |
| C6 | Model: own answers in the pass, the list written after, home cells stored in lake order, away scatter, s0 once a stage; `from_local` and the final loop go | Bit-identical | The check flag at 1, 4 and 16 ranks under both owners; ledger and `tests/lake_in_solve` |
| C7 | Optional: inner nodes' direct sums from children; under-water evaporation by ground at merges; a tree by ground | Rounding | `compare_land.py`; `LakeWalkCheck` worst |

## 7. Cost and risk

**Size.** Six files: LN, LP, TG, `src/CreateSNES.hpp`, `src/WTM.cpp` (timing report), `src/test_lake_network.cpp`. About 30 per-cell access sites in about 12 lambdas of the walk. In the model: the two stage branches of the pass and the block at TG:3760 to 3843.

**What could go wrong:**

- A state write that bypasses `open` leaves a stale own answer.
- The stage mark is missed by a writer (F1).
- The prefix assumption fails (F4).
- A thread race, if sums creep into the pass.
- Away-cell handling under catchment owners.
- The frozen old walk doubles the header for a while.

**What the saving can be.**

- Upper bound in the walk: start 1.7 s plus end 1.2 s a rank over 3120 evaluations, with setup, standing and shedding on top. In the 4-rank run those three were 0.82, 0.76 and 0.46 s summed (RES:1373 to 1374); they are not known for the 16-rank run.
- What disappears: the fills; the stores of `S`, `plan_S`, `plan_E`; the restore of wet cells; the end at unreached dry cells, about 70 % of cells (RES:1317 to 1319); three `VecSet`s; the final loop; the home gathers.
- What merely moves: the shedding arithmetic and the sums.
- What stays in proportion to wet cells: the end's wet writes, 21 % of cells.
- My estimate is 1.5 to 2.5 s a rank in the walk. It is not measured.
- The wall is set by the busiest rank and by waits (RES:1085), so the gain in wall time cannot be told by reading.

**Not determined:**

- The number of leaf grounds per cell.
- Why `start` costs 33 ns a cell. Local cells are numbered in leaf order (LP:258 to 260), so the pass is already in memory order.
- How much of lake_in and lake_out is work.
- `cells_at_home`.
- The writers of the stage's starting state.
- Whether a wet cell outside the prefix occurs.
- The thread count in production.

**Option 1, for comparison.** Inside the walk: the fills set back only at cells the last walk wrote, and the end over reached cells, the start having written every cell's answer. It is C2 plus part of C3, touches LN only, and is bit-identical. It saves setup's 0.82 s and part of the end; start, shedding, standing and all traffic stay; at most about 2 s of 16.5 s summed, by the estimate in section 36(e).

## 8. Stage one as built (2026-12-25, fork branch `margin-walk`, from master 122d9855)

Steps C1 to C5, all in `src/lake_network.hpp` and `src/test_lake_network.cpp`; `src/transient_groundwater.cpp`,
`src/WTM.cpp` and `src/lake_parts.hpp` are not touched. Every commit builds, passes the lake unit cases, and is the
frozen walk to the last bit (RES, section 63, has the numbers).

| Commit | Step | What it is |
|---|---|---|
| 7457dbcf | the check | `src/lake_network_all_cells.hpp`: the walk of 122d9855 verbatim, as `all_cells::lake_network_path_all_cells` (`benchmark/minneopa/margin_frozen_check.py` makes it again from git and compares). `lake_network_path` becomes a wrapper; `LakeWalkBeside` holds every walk against the frozen one |
| ad7085b9 | C1 | `lake_cell_surface`, `lake_cell_plan`, `lake_cell_sheds`; `lake_cell_own_path` takes its surface from the first |
| 8294981d | C2 | `LakeCellState` (one struct a cell), `LakeCells` (private states, stamps, the opened list); `open(c)` the only way to a cell; every cell still made on the way in; the six fills and the surface pass go |
| f0bc4c86 | C3 | lazy: a cell is made when a lake first acts on it (`lake_cell_start`, `lake_cell_plan_of`); the end over the cells made and each lake's first `g0[mg]` cells; `LakeNetworkResult::outside_prefix` (F4) |
| b968fd70 | the bite | `benchmark/minneopa/bite_margin_open.patch` |
| 55ef00a4 | the check | the check's file of one line a walk is line-buffered |
| 38ace22e | C4 | the cells under the standing water kept by a flag (`LakeStandingMemo::standing`, `lake_cell_made`), checked where the memo is made (`standing_unlike`); the leaves' standing sums only where the phase is made; `LakeStandingMemo::mark` with the water compared by the check (F1) |
| 70b36259 | C5 | `lake_hand` (`LakeHanded`), the walk's `LakeAnswer` (the list of the cells it made), `lake_network_margin` (hand, walk, every cell's answer); `LakeShedding::begin` no longer fills |

**Where it departs from this design, and why.**

1. *The model-level check lives in the header.* The model's files were being edited by other work, so the check
   could not go into the model (section 4 has a check flag there). With `WTM_WALK_BESIDE` set, `lake_network_path`
   makes every walk twice and compares; what the exchange hands the walk is written down and handed to the frozen
   walk again, so the check makes no collective call and holds on any number of ranks (the design's "recording
   wrapper on the LakeExchange", placed in the walk's wrapper).
2. *The frozen walk keeps its own copies of the three types this stage changes* (`LakeStandingMemo`,
   `LakeShedding`, `LakeWalkSpace`): otherwise the reference would change with the thing it checks.
3. *`open()` is the only access to a cell, for reading as well as writing.* The design opens at the event sites. Here
   a cell is made wherever the walk asks for it, so the set of cells made contains every cell written by
   construction, and does not depend on the `reach()` sites being complete. Its cost, measured: on Minneopa the
   cells made are 23.96 % of the cell-walks and the cells under water at the end 23.90 % (RES, 63).
4. *Merge and split read a ground's first cell through `open()`* (it makes that cell), not through a separate
   read accessor: one access path, and a few cells a merge.
5. *F4 is counted by the walk itself*, at no cost (the end goes over each lake's first grounds and over the cells
   made in any case): `LakeNetworkResult::outside_prefix`, said on the error stream whenever it is not zero. With
   the check on, it is one more way a walk differs.
6. *C3 kept the memo's restore of every kept cell*; C4 then keeps the cells under water by a flag. Measured, C3 alone
   made the standing part dearer (RES, 63): restoring a cell now makes it, its start path included.
7. *The stage mark is a field of the memo* (`mark`, set by the caller), not a new argument. The model sets none in this
   stage, so it still compares the starting water cell by cell; F1 is shown only by the unit case and its bite. The
   design's `LakeStageIn` (per cell s0, surface and S0 handed once a stage) is not built.
8. *`lake_hand` writes the cells' shedding into the walk's `LakeShedding` directly*, and `LakeShedding::make` is
   unchanged, so the waiting heap is made in the cells' order as before (the design has `make` take leaf values
   from `lake_hand`: the same effect with one object fewer).
9. *Not lifted*: `lake_cell_residual` (it is the model's, TG:3835 to 3836 at ad28a9a) and `LakeCellsIn` (the walk
   still reads the grid-local vectors the model gathers). Both are stage two's.

**Found by building it.** The design expected the end to shrink with C3 by the dry cells' copies (about 70 % of the
cells). On Minneopa on one rank it barely moved at C3 (RES, 63): the end's time is in the cells under water (their
evaporation under water handed out ground by ground, and their level), about a quarter of the cells, not in the
dry cells' copies.

**What stage two (C6) needs, and what it should gain.** The model's pass writes each lake cell's own answer
(`lake_cell_own_path`, `lake_cell_plan` and `lake_cell_dry_answer` with the surface, as `lake_hand` does) where the
cell lives, calls `lake_hand` with the gathered fields, and applies `LakeAnswer::cells` alone: for a cell walked at
home, written straight into the model's arrays; for one walked away, sent back by a list. It sets
`LakeStandingMemo::mark` at the two stage switches (TG:2207 and 2245 at ad28a9a) and keeps the value comparison
under `WTM_WALK_BESIDE` as the F1 check. What it should remove: the walk's own-answer writes on the way in, the four
result arrays and their fills, `from_local`'s three `VecSet`s and scatters, the final loop over every owned cell,
and, for home cells, the gathers. Those are the model's `lake_out` and `lake_resid` and part of `lake_in` (on
Minneopa on one rank 9.428, 15.566 and 17.384 s of a 335.358 s residual, job 11081121, the build before, round 1;
RES, 63); how much of each goes is NOT MEASURED.
A further option, NOT MEASURED and not built: a cell under the standing water is made with its start plan, which
the walk never reads before it plans the cell again; making it without one would save a plan a wet cell a walk,
and the identity check would say at once if that reasoning is wrong.
