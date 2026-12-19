# The first steps of a run started from a water table alone

2026-12-19. Probes only; nothing here is in the model. `probes_first_steps.patch` is the patch
that was applied to `src/WTM.cpp` (at d01f586) to make these runs, and then removed.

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
