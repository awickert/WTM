(2026-12-26: files renamed: lake_network.hpp -> extended_fsm.hpp, lake_path.hpp ->
extended_fsm_one_lake.hpp, lake_parts.hpp -> extended_fsm_parts.hpp, extended_fsm.hpp ->
fsm_on_cells.hpp, so `extended_fsm.hpp` here is now src/fsm_on_cells.hpp; tags WALKTIME -> EFSMTIME,
UNITWORK -> EFSMUNIT. 'The walk' here is FillSpillMerge's walk of the depression hierarchy, not the
lake walk, which is now called the extended FSM.)

STATUS: COMPLETE

# Extended FillSpillMerge, stage 0: progress

Worktree `/home/awickert/models/WTM/.claude/worktrees/agent-acf7843f2c669a398`, branch
`extended-fsm-stage0`, started from `71b9801` (the tip of `bdf2-adaptive-dt`). The worktree was
created on `master`; the branch was made at once so that the design note and the lake equation are
present. Nothing pushed. `common/` holds symbolic links to the main checkout's submodules and is in
no commit.

What was built and what it shows is in `benchmark/EXTENDED_FSM_DESIGN.md`, section 12.

## Done

- `src/extended_fsm.hpp`: the node solve (`solve_node_level`) and the walk
  (`extended_fill_spill_merge`). Header only, called by nothing in the model.
- `src/test_extended_fsm.cpp`, one line in `CMakeLists.txt`.
- Section 12 of the design note.

## To reproduce

    make -C build -j4 test_dmda.x
    OMP_NUM_THREADS=1 mpirun -n 1 build/test_dmda.x

Last run, pasted:

    [extended_fsm] subset test: 336 cases on 68 grids; largest table difference 1.510e-14 m; largest ocean difference 0.000e+00 of the water handed in
    [extended_fsm] losses on random terrain: 2106 lakes (879 at their sill), 104 cells at a partial rate; books close to 4.12e-15; current FillSpillMerge moves the result by at most 1.30e-15 m; most overflow steps in a call: 27 for 15 depressions
    [doctest] test cases:     74 |     74 passed |      0 failed |      0 skipped
    [doctest] assertions: 176922 | 176922 passed |      0 failed |

Before this work the binary had 58 test cases; the 16 new ones are in `src/test_extended_fsm.cpp`.

## The tests bite

The header was broken on purpose three ways, one at a time, rebuilt, run, and restored from a saved
copy (script kept outside the repository; the header was compared byte for byte afterwards). Output:

    == BREAK 1: the merge forgets the neighbor's water
       FAILS: TEST CASE:  losses on random terrain: one pass, closed books, monotone, and settled for the current FillSpillMerge
       FAILS: TEST CASE:  losses: two pits. Split, one feeding the other, and merged
       FAILS: TEST CASE:  subset: nested depressions
       FAILS: TEST CASE:  subset: random rough terrain with random water
       FAILS: TEST CASE:  subset: rows alike, so that whole columns tie in elevation, on saturated ground
       FAILS: TEST CASE:  subset: two pits, from a dry sill to one merged lake to the ocean
       [doctest] test cases:     74 |     68 passed |      6 failed |      0 skipped
    == BREAK 2: capacity ignores the losses of a full lake
       FAILS: TEST CASE:  losses on random terrain: one pass, closed books, monotone, and settled for the current FillSpillMerge
       FAILS: TEST CASE:  losses: a chain of three lakes, each overflowing into the next, in one call
       FAILS: TEST CASE:  losses: a chain that stalls. The middle lake evaporates all it receives
       FAILS: TEST CASE:  losses: spill. A full lake keeps what a full lake holds and loses; the rest goes on
       FAILS: TEST CASE:  losses: two pits. Split, one feeding the other, and merged
       [doctest] test cases:     74 |     69 passed |      5 failed |      0 skipped
    == BREAK 3: a cell the level sits on is charged the full wet rate
       FAILS: TEST CASE:  losses on random terrain: one pass, closed books, monotone, and settled for the current FillSpillMerge
       FAILS: TEST CASE:  losses: a chain that stalls. The middle lake evaporates all it receives
       FAILS: TEST CASE:  losses: fill. A level between two elevations, and a level that sits on one
       FAILS: TEST CASE:  node solve: without a sill it is solve_lake_level
       [doctest] test cases:     74 |     70 passed |      4 failed |      0 skipped
    == RESTORED
       [doctest] test cases:     74 |     74 passed |      0 failed |      0 skipped
    header restored byte for byte: True

Break 2 leaves every subset test passing, as it should: with zero losses the capacity is the same.

## Notes as they came up

- A full node's losses do not depend on how much more water arrives, so a node's capacity is one
  fixed number per call and FillSpillMerge's walk can be kept. Tested; see section 12.
- First run: every hand-worked case on profiles with rows alike failed, and the subset test passed.
  Cause: in a flat, `dephier` lists a cell in `my_cells` more than once, and the lake summed over
  the list. Each cell is now taken once; a test asserts that the duplicates exist.
- The subset test passed the first time it ran, on 304 cases. Nothing was loosened and no fixture
  was special-cased. The one difference between the two algorithms with zero losses is the rule
  for pore space under cells of exactly equal elevation; it is a choice, it has its own test, and
  it is item 2 of the proposals in section 12.

## Not done

- Andy's split rule; the jump table; infiltration along the flow path; the reproduction test
  against `tests/marginal_lake` and Corsica (stage 1). All listed in section 12.
- No suite under `tests/` was run: nothing they build was changed.
