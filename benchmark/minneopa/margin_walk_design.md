# The real margin walk: design

STATUS (2026-12-24): designed and measured, NOT BUILT, deferred. The measuring trial (the design's step C0;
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
