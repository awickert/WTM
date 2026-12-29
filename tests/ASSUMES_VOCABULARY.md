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
| `pass-invariance` | the answer being the same once the coupling's outer stop fires -- i.e. across pass CAPS above the convergence point. NOT "1 pass equals many": one pass is the LAGGED scheme and is supposed to differ. That misreading is what `coupling_iteration` asserted until 2026-10-03 |
| `step-source-dt` | each step's source volume being built at THAT step's dt, so the total source over a run does not depend on how the run chopped the time up (8196321) |
| `rank-invariance` | the answer being the same at 1 MPI rank and at several |
| `dt-invariance` | the answer being the same (or convergent) across time-step sizes |
| `solver-invariance` | the answer being the same across solver methods |
| `restart-equivalence` | a restarted run matching an uninterrupted one |
| `serial-recharge-path` | the rank-0 recharge build, not the distributed one |
| `distributed-recharge-path` | the distributed recharge build |
| `collector-equivalence` | different surface-water collectors resolving to the same water |
| `golden-reference` | a pinned reference field, so any deliberate answer change requires a regold |
| `conservation` | the water budget closing |
| `log-contract` | the run log's column names and order, which every other suite parses. A suite carrying this tag is in the required set: a header change breaks readers everywhere, so its pin has to run on every commit |
| `phreatic-et` | evaporation drawn from the water table |
| `surface-water-routing` | FillSpillMerge running |
| `run-type-equivalence` | a transient run whose inputs do not change in time matching the equilibrium run from the same starting state. A suite carrying this tag is in the required set |
| `model-equivalence` | the BVP (`model: bvp`) and the fully coupled model's equilibrium being one resting water table: the BVP, given a settled time run's lakes, matching that run's table, and a time run started from a BVP answer settling where a saturated start does. A suite carrying this tag is in the required set |
| `row-geometry` | which latitude band each raster row is given: cell areas and N-S face lengths, checked against the band's edge latitudes in the geotransform rather than against the model itself. In the required set: a pin computed from the input, like `log-contract`, so it can see a change every self-consistent identity is blind to (`benchmark/GRID_ROW_ORIENTATION.md`) |

## The rule that makes it worth maintaining

**A claim that a change is safe must cite tests that ASSUME the thing that changed.** Citing six
tests that assume nothing related is not evidence -- it is the appearance of evidence, which is
worse, because it stops the search.

`tests/assumes.sh` queries the declarations and lists every suite that has none. An undeclared suite
is a gap, not a pass.

## A limit of this, stated rather than discovered later

`assumes.sh --undeclared` finds suites with NO line. It cannot find a suite whose line is
**incomplete** -- one that depends on a behaviour and does not name it. Such a suite is invisible to
the lookup in exactly the way an undeclared one is, and it looks declared.

There is no mechanical check for that, so the practice has to carry it: when a change breaks a suite
that did not declare the thing you changed, add the tag in the same commit as the fix. Two
declarations were added that way on 2026-10-03 -- `coupling_iteration` and `serial_recharge` both
depend on `step-source-dt` and neither named it, which is how the morning's break got through.

`log-contract` is in the required set for a different reason from the invariance tags: it does not
compare two configurations, it pins a CONTRACT the other suites read. It was added 2026-10-03 after
`log_schema`'s HEADER PINNED was found red for the entire life of the commit that broke it -- the
suite declared nothing, so nothing ran it. A pin that is never run is not pinning anything.

A second limit: the tags describe what a test's RESULT rests on, not what its configuration happens
to contain. A suite that runs at fixed dt does not depend on `step-source-dt`, because at fixed dt
the nominal and the actual step are the same number and the behaviour cannot be observed there.
