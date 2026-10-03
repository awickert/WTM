# What a test ASSUMES, declared rather than remembered

Each `tests/*/run.sh` may carry one line near the top:

    # ASSUMES: <tag>, <tag>, ...

The tags name the **model behaviours its checks rest on**. The point is to answer one question
mechanically: *I changed X -- which tests depend on X?* Without it, that question is answered from
memory, and memory picks the tests you happen to recall rather than the ones that matter.

This exists because of a concrete failure (2026-10-03). A change to how the recharge grid is built
per time step was verified against six suites and declared safe. It broke `coupling_iteration`, the
**only** suite that checks whether iterating the coupling changes the answer -- and nothing connected
the change to that suite. The break cost more time than the change.

## The tags

| tag | the test's result depends on |
|---|---|
| `fixed-dt` | running at a constant time step |
| `adaptive-dt` | the controller's chosen step pattern |
| `pass-invariance` | the answer being the same for 1 coupling pass and for many |
| `rank-invariance` | the answer being the same at 1 MPI rank and at several |
| `dt-invariance` | the answer being the same (or convergent) across time-step sizes |
| `solver-invariance` | the answer being the same across solver methods |
| `restart-equivalence` | a restarted run matching an uninterrupted one |
| `serial-recharge-path` | the rank-0 recharge build, not the distributed one |
| `distributed-recharge-path` | the distributed recharge build |
| `collector-equivalence` | different surface-water collectors resolving to the same water |
| `golden-reference` | a pinned reference field, so any deliberate answer change requires a regold |
| `conservation` | the water budget closing |
| `phreatic-et` | evaporation drawn from the water table |
| `surface-water-routing` | FillSpillMerge running |

## The rule that makes it worth maintaining

**A claim that a change is safe must cite tests that ASSUME the thing that changed.** Citing six
tests that assume nothing related is not evidence -- it is the appearance of evidence, which is
worse, because it stops the search.

`tests/assumes.sh` queries the declarations and lists every suite that has none. An undeclared suite
is a gap, not a pass.
