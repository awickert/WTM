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
