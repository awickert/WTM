# The first steps of a run started from a water table alone

2026-12-19. Two parts. "The probes" below is what was tried before anything was built;
`probes_first_steps.patch` is the patch that was applied to `src/WTM.cpp` (at d01f586) to make
those runs, and then removed. "What was built" is the model as it now stands.

## What was built

1. A supplied starting table is leveled once, before the first step (`level_supplied_table`).
2. The first step takes coupling passes like every other step.
3. A secant step between passes (`accelerate_placement`).
4. A loosely solved pass no longer rejects a step; it asks for a full solve, and that one decides.
5. Skim taken from a cell in an early pass is given back when the cell then stands below its
   ceiling. (First built as a rejection of steps whose passes grow apart, 587522e; that treated
   the symptom and was taken out again once the cause was found.)

The settled Corsica table, largest movement over land in the first ten years (`results_built.txt`,
arms `sk1`, `sk5`, `skA`; `fix1` and `fix5_guard` are the model before):

| | before | built |
|---|---|---|
| fixed 1-yr steps | 1.522e-01 m | 2.829e-03 m |
| fixed 5-yr steps | 8.062e+00 m | 4.696e-02 m |
| adaptive | | 3.924e-03 m |

Why 3: the passes crept. Following the slowest cell (row 132, col 111) through the first step at
5-yr steps: it sits in a pit that the routing keeps filling, 5.7 m below the surface at pass 12,
and each pass gave it the pore space still empty, 0.25 times the depth (1.4165 m of water for
5.666 m). It keeps 7 % of what it is given within the step, so each pass closed 7 % of the gap.
With the secant step it reaches its placement of 48.07 m of water in 6 passes.

Why the slope is taken against what a cell KEPT: a one-cell lake at its sill (row 125, col 131)
was overfilled by a full secant step, the solve skimmed 11.7 m, and the passes cycled with
corrections of 13 m. The skim is surface water the routing must place again, so the placement
alone overstates what the cell holds.

Why 4 and 5 (found by the test suites and by `../corsica_transient`, not planned):
- 4: tests/mpi_consistency, 1 rank against 4, ended 5.069e-03 m apart. The first attempt of the
  first step read an error estimate of 0.9154 on 1 rank and 0.8997 on 4 from its loose first
  pass, and the rejected step's retry length came from that number.
- 5: the adaptive arm of `../corsica_transient` stood 0.58 m from the 1-yr arm at one cell around
  year 360. At 8-yr steps the change of the grid grew by about 1.3 times per pass at one cell
  (1.52e-02 m at pass 5, 1.33e-01 m at pass 12), with the secant step on or off. Following that
  cell and its four neighbors through the passes of a 9.5-yr step showed the cause. Two seepage
  cells sit side by side on a hillslope (rows 154, cols 101 and 102; 527 m and 495 m). The first
  pass skimmed 6.4 m and 11.9 m from them and debited the grid by that. The lower cell then ended
  pass 2 at 0.057 m BELOW the surface: it had been skimmed a little too much, and a skim could
  only ever be taken, never returned (the routing carries it away downhill). A cell below the
  surface conducts less, so the upper cell passed less water down through the ground and shed
  more at the surface, which starved the lower cell further: 0.116, 0.202, 0.327, 0.53, 1.0,
  6.0 m below by pass 8, the upper cell's skim growing 0.025, 0.033, 0.047, 0.068, 0.11, 0.24,
  2.2 m. With the give-back the pair settles: +3.4e-03 and -3.1e-03 m at pass 2, tenths of a
  millimeter after. The transient run, against 1-yr steps, worst over all saves: 5-yr steps
  9.293e-02 -> 4.373e-02 m; adaptive 5.279e-02 m (0.58 m with neither the rejection nor the
  give-back; 6.813e-02 m with the rejection alone).

What the golden cases did: `golden_moves.txt` (the first-steps change), then `default_transient`
by 5.3e-04 m and `default_arid` by 2.1e-03 m with the give-back. Item 5 is covered by
`tests/skim_return`.

## The probes

## The question

A run started from a snapshot that carries the model's state continues exactly
(`tests/restart_continues`). A run started from a table alone has no carried placement. Its first
two steps take a single coupling pass, which fills every lake in one instant. On Corsica at 5-yr
steps that moves a settled table by 8 m. What should those first steps do instead?

## The runs

Corsica, the committed settled table (`../corsica_transient/inputs/corsica_wet_wtd.tif`), the wet
forcing held fixed, 40 yr, 4 ranks, `../corsica_transient/config.yaml`. `go.sh <stem> <mode> <dt>
<report steps>`, with the probe switches in the environment:

- `WTM_PROBE_ITERATE`: the first two steps take coupling passes like any other step.
- `WTM_PROBE_NOREARR`: no first-step call of FillSpillMerge with nothing offered.
- `WTM_PROBE_PRIME=<L>`: before the first step, one solve with `L` m of water added at every
  ponded cell, so that every lake is held at its level; what each cell kept of it (`L` less what
  the solve skimmed) becomes the first step's starting guess. The solve is then undone.

Arms: `fix1`, `fix5_guard` (the model as it is, 1-yr and 5-yr steps); `*_iter` (ITERATE);
`*_iter_norearr` (ITERATE and NOREARR); `*_prime` (all three, L = 1000).

## What was measured (`results.txt`)

The table is settled, so a right start leaves it where it is. Largest movement over land from the
starting table after 10 yr:

| | 1-yr steps | 5-yr steps |
|---|---|---|
| as it is | 1.522e-01 m | 8.062e+00 m |
| first steps iterate | 2.521e-03 m | 3.222e-01 m |
| ... and primed | 2.718e-03 m | 3.213e-01 m |

- Iterating from the first step is most of it: 60 times less movement at 1-yr steps, 25 times
  less at 5-yr steps.
- At 5-yr steps the first step does not converge within the cap of 12 passes. The largest change
  at one cell shrinks by a factor of about 0.93 per pass (1.50 to 1.39 m from pass 11 to 12).
  At 1-yr steps the factor is about 0.70 and pass 12 still changes one cell by 5.6e-02 m.
- The priming solve did not help. It gave a need of 4.585 m/yr at the worst cell (22.93 m per
  5-yr step, 4.585 m per 1-yr step), and the passes after it converged at the same slow rate.
- With `WTM_PROBE_ITERATE` alone, 10 of the 59 test suites fail (`tests/check.sh all`):
  `coupling_iteration` (asserts the single-pass rule itself), `restart_continues` (its BITES arm:
  a start from the table alone now lands 1.2e-07 m from the continued run, so there is nothing
  left to bite on), `golden`, `coupling_tolerance` (the first step is not converged at the cap),
  `newton_solver` (a Jacobian check), and five that compare 1 rank with 4 (`fsm_consistency`,
  `taper`, `mpi_consistency`, `xrank_adaptive`, `xrank_growth`), which differ by up to 2e-02 m.

## Reading (hypotheses, not measured)

- The slow factor looks like water going round: a leaky lake loses water to the ground, most of
  it comes back to the surface inside the same catchment, and FillSpillMerge returns it to the
  lake. Each pass then recovers only the share that came back. If so, the limit is the
  geometric sum, and extrapolating the passes would reach it in a few.
- The rank-count failures are on fixtures whose supplied table holds misplaced surface water. The
  single-pass rule was written for those. Leveling the supplied table once, before the first step,
  would separate that from the first step's coupling.
