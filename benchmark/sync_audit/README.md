# Audit of 2026-12-19: quantities defined one way and used another, and hard limits

Five read-only agent reports, written after the skim was found to be shed per stage of the step
and debited at an even rate (`benchmark/first_steps/results_skim_cause_stages.txt`).

| file | scope |
|---|---|
| `stages.md` | what the two-stage solve takes in and reports, and with which weights |
| `coupling.md` | every term of the recharge grid between coupling passes |
| `steplength.md` | depths and rates built for one interval and used over another |
| `duplicates.md` | one physical quantity defined at two sites; booking against application |
| `guards.md` | hard limits, caps and thresholds, and test thresholds |

**Status of the contents.** Every finding is from reading the code at `f21da9e`. Nothing was
built or run by the agents, and no effect size is measured. Line numbers refer to that commit.

Checked against the code by a second reading (the lines say what the report says; the size of
the effect is still unmeasured):

- the adaptive error estimate limits its prediction at the land surface, under one collector only
- the "did the routing touch this cell" test is written with two different rules
- the recharge booking clips at standing water and `add_recharge` does not
- transient forcing advances by report count
- `(5 / 3)` in `src/fill_spill_merge.hpp:670` is integer division
- a step runs one pass when the step before left nothing owed
- the ocean spill of the leveling of the reported table is not booked
- the lake evaporation solve budgets dry cells at the full land rate and charges the reduced one
- the solver's reference residual is a running maximum
- `tests/xrank_growth` DRIFT_MAX is above the drift the suite was written to catch
- a step that reaches the pass cap is accepted with no message and no count

Everything else in the five files is a lead, not a finding.

## Acted on, 2026-12-19 (after the list above was written)

| lead | outcome | commit |
|---|---|---|
| skim shed per stage, debited evenly | debit kept per stage (`trbdf2::SkimDebit`); identity test `tests/skim_stage` | b9d9fe6, ca6b941 |
| step accepted at the pass cap in silence | counted, reported at the end of the run, `COUPLINGCAP` in the trace | 1ff9b60 |
| "routing touched this cell" written twice | one function; backward-Euler step trace now the same on 1, 2 and 4 ranks | 2d88baf |
| recharge booking clips, solve does not | clip removed; no fixture reaches the condition | bb94874 |
| `(5 / 3)` integer division | made real; no fixture shows a difference | 16a5310 |
| `tests/xrank_growth` bar above its failure | 1e-8 -> 1e-9 m | 8f65c92 |
| `tests/skim_return` 4-yr arm rests on cap parity | asserts the cap report instead | 1ff9b60 |
| error-estimate predictor not limited at the lake ceiling | tried, measured, NOT adopted (`results_predictor_limit.txt`) | 0102278 |

Seen on the way and not acted on: `tests/taper_off`'s `rem` arm (remove_after_step: true) ends with
an exact budget residual of -2.099e+10 against 1.040e+10 of recharge, before and after today's
changes. `duplicates.md` F12 (the removal is booked from one array and taken from another) is the
lead for it; not checked.

Waiting for Andy's decisions: which end of the step evaporation belongs to (and whether it should
follow the table through the step), how owed water is delivered, forcing by model time and a
clock in the snapshot, and the land rate a lake's dry cells lose.
