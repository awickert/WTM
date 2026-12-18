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

So it sits in the coupling between the solve and FillSpillMerge, it is not a water-budget error,
and it is not one of this week's defects. The mechanism is NOT found. GitHub issue 6 ("Marginal-lake
equilibrium depends on GW/FSM coupling frequency") describes the same kind of dependence. The small
fixtures did not show it: the suites compare step sizes over short runs, not settled states on
real relief.

Adaptive runs on 1 and 4 ranks differ by up to 7.3 cm (14 cells above 1 cm) and take different
numbers of steps. That follows from the same dependence: the step pattern differs, so the state does.
