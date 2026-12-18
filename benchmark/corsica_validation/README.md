# Corsica under the shipped defaults, 2026-12-18

The first real-domain run after the week's fixes. Corsica (240 x 156 cells, 14064 land cells), the
shipped defaults (Anderson, TR-BDF2, active-set collection, continuous routing, iterated ET, four
coupling passes), cold start with the water table at the surface, 2000 yr, reports every 10 yr.
Numbers: `results_three_runs.txt`. Scripts: `mkcfg.sh`, `run_all.sh`, `report.py`. The run
directory is `examples/island_equilibrium/_work_validate/` (not in git).

## What holds

| run | wall | solves | budget residual / recharge at the end | worst at any report |
|---|---|---|---|---|
| adaptive, 1 rank | 557 s | 1863 (51 rejected) | -1.5e-09 | 2.5e-07 |
| fixed 1 yr, 1 rank | 572 s | 2000 | -4.4e-10 | 6.0e-07 |
| adaptive, 4 ranks | 213 s | 1721 (12 rejected) | -3.2e-09 | 2.5e-07 |

- The water budget closes in all three, through the filling of the lakes and after.
- Per FillSpillMerge call, what the solve is handed matches what was placed to 1e-10 of the water in.
- All three end with 252 wet cells, the deepest lake at 79.00 m, and the same lake volume to four
  digits (3.0305e+09 to 3.0307e+09 m^3).

## OPEN: the settled water table depends on the time step

- Adaptive and fixed stepping differ at 2000 yr by up to 0.90 m, and by more than 1 cm in 585 of
  14064 land cells. The median difference is 1.5e-09 m.
- The fixed run is settled (8e-08 m per report). The adaptive run repeats the same 8 steps every
  report, and within each report its table swings by up to 1.458 m and comes back.
- Continued for 300 yr from the settled 1-yr table at a FIXED step: at 1 yr the table stays put
  (1.9e-06 m); at 2.5 yr it moves by up to 8.2 m (1134 cells above 1 cm) and settles there; at 5 yr
  by up to 15.7 m (1452 cells). The budget closes in every one of these.
- One setting changed at a time, step 1 yr against 5 yr: the dependence remains with the runoff
  ratio at 0, with one coupling pass, and under the legacy ET model. With routing off it falls to
  0.22 m in 154 cells (and those two runs were still adjusting to the change of routing).

## What it is (2026-12-18, later the same day)

**The settled state is a single-valued function of the step, and it converges as the step shrinks.**
Continued for 300 yr from the settled 1-yr table at fixed steps, and compared with the 0.25-yr step:

| step (yr) | max difference (m) | cells above 1 cm | cells above 10 cm | lake cells |
|---|---|---|---|---|
| 0.25 | 0 | 0 | 0 | 254 |
| 0.5 | 2.03 | 428 | 46 | 253 |
| 1 | 4.71 | 827 | 276 | 252 |
| 2.5 | 9.83 | 1265 | 577 | 251 |
| 5 | 17.32 | 1523 | 771 | 246 |

The settled 5-yr state, stepped at 1 yr for 300 yr, returns to the 1-yr state to 5e-05 m. So there
is one state per step size, not two competing ones. The difference grows roughly in proportion to
the step. The 0.25-yr state is not shown to be converged.

**Andy's two questions.**
- *Low storativity turning a little water into a lot of head?* No. Porosity is 0.25 everywhere in
  this example, and the difference is real water: up to 5.2 m of water at the worst cell, with
  water / head = 0.30 summed over the cells that move. It IS a time-step accuracy matter, though:
  first order in the step.
- *Shoreline flicker?* Not flicker: each fixed-step state is steady (8e-09 m of movement within a
  report at 1 yr). But it is at the lakes. The cells that move sit at a median of 2.8 cells from a
  lake (5.0 for all land), 407 of 1452 touch one, and none is farther than 10 cells. 1380 of the
  1452 are LOWER at the bigger step. `results_where.txt`.

**The worst cell is a perched one-cell lake.** Row 108, column 132: a pit 2 m deep at 68 m
elevation, whose neighbors' water tables lie 10 to 60 m below their surfaces. It holds 1.95 m of
water at a 0.25-yr step, 1.76 m at 0.5 yr, 0.30 m at 1 yr, and is dry with its table at -7.9 m at
2.5 yr and -15.4 m at 5 yr. With no routed inflow for one 1-yr step (the first step after a
restart) the solve drains it from +0.30 m to -8.75 m, which is about 2.5 m of water per year of
leakage. Sixteen coupling passes instead of four change nothing.

**THE CAUSE, tested directly (`results_deptrace.txt`).** FillSpillMerge fills a depression in an
instant, once per step: it leaves in the pit only what the pit has room for at that moment (2 m of
standing water here, plus the empty pore space under it), and sends the rest on. The lake leaks
through the whole step. Andy's reading on 2026-12-18: "This is very reasonable."

A scratch build printed, for this pit, the water routed in, the room it had and the water it kept,
at every FillSpillMerge call. First coupling pass of a settled step, in meters of water over the
pit cell:

| step (yr) | routed in | room at that instant | kept | room per year of step | lake at the end of the step |
|---|---|---|---|---|---|
| 0.25 | 1.44 | 2.00 | 2.00 | 8.0 | 1.95 m of water |
| 1 | 2.23 | 4.19 | 4.19 | 4.2 | 0.30 m of water |
| 5 | 11.73 | 8.39 | 8.39 | 1.7 | dry, table at -15.4 m |

At a 5-yr step the pit is handed 11.73 m of water in one call, keeps the 8.39 m it has room for,
passes at least 3.34 m on, and still ends the step dry, because 8.39 m over 5 yr is 1.7 m per year
against a leak of 2.5 m per year or more. At 1 yr the room is 4.2 m per year and the lake barely
holds; at 0.25 yr it is 8 m per year and the lake stays nearly full. ("Kept" exceeds "routed in"
at the two shorter steps because other depressions overflow into this one; the instrument does not
count that inflow, so the water passed on is a lower bound.)

**The fix Andy chose to pursue (2026-12-18), not yet designed.** Under `continuous` routing the
water FillSpillMerge keeps is already applied as a source over the step. What is still decided in
an instant is HOW MUCH is kept. The fix: use FillSpillMerge for where the water goes, offer each
depression its whole routed inflow as a source through the step, let the solve hold the lake at its
sill (the existing lake ceiling) and shed the excess, and route only that excess onward.

## Earlier notes

So it sits in the coupling between the solve and FillSpillMerge, it is not a water-budget error,
and it is not one of this week's defects. The mechanism is NOT found. GitHub issue 6 ("Marginal-lake
equilibrium depends on GW/FSM coupling frequency") describes the same kind of dependence. The small
fixtures did not show it: the suites compare step sizes over short runs, not settled states on
real relief.

Adaptive runs on 1 and 4 ranks differ by up to 7.3 cm (14 cells above 1 cm) and take different
numbers of steps. That follows from the same dependence: the step pattern differs, so the state does.
