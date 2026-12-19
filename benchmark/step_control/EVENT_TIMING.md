# Can the coupling of lakes and groundwater be second order in time? (2026-12-19)

A note of where this stands, for Andy. Short answer: yes in principle, by locating lake events
inside a step; not by a better time integrator. Not built. Filed as an enhancement.

## What was measured (`results_refinement.txt`, `SECOND_ORDER_PLACEMENT.md`)

- Away from lakes the groundwater solve (TR-BDF2) is at its floor: 4e-08 m at every step size.
- At the cell a filling lake's level sits on, the error against a 1536-step run is 0.2296,
  0.0312 and 0.0062 m at 24, 96 and 384 steps: factors of 7.4 and 5.0 per fourfold refinement.
  First order would give 4, second order 16.
- The error is nil until the lake reaches the cell, enters in the one step in which the cell
  starts to fill, and then stays constant while the cell fills at 35 m of water table per year.
  It is a timing offset of 2.6, 1.4 and 1.1 % of the step. It ends when the cell is full.
- It is the same under backward Euler; the same when FillSpillMerge is also asked at the middle
  stage of the step (branch `stage-placement`); the same at pass caps of 4 and 12.

## Why the present form stops there

A second-order method assumes the solution bends smoothly through a step. At a lake event it does
not: when the lake reaches a new cell, that cell's filling rate jumps at one instant, and the
solution has a corner. A method that steps across a corner without knowing where it is can place
it only to within a fraction of the step, and that fraction times the jump in rate is the error.
This is a property of systems with switches in general and not of this model's equations.
(Stated from the numerical literature on such systems; not established here beyond the table
above.)

## What would make it second order

Locate the events. The depression hierarchy lists every event a lake can have, and the water
volume at which each happens: each cell in order of elevation, each sill, each merge. With the
rate at which water arrives, the time at which a lake reaches each volume follows directly. So the
routing could report, for each cell, not only how much water it receives over the step but from
what moment within the step. The solve would then treat the smooth stretches between events at
second order and put the corners at their times.

This is the next step of "the intention to move, then the move over time" (Andy, 2026-12-18): the
move over time has corners, and the graph knows where they are.

## Difficulties

1. The event times depend on the groundwater. A lake's leak changes how fast it fills, so the
   event time and the solve have to be brought into agreement together, as the coupling passes
   now do for amounts.
2. A large domain has many events in every step. Cutting the global step at each is not
   affordable, so the event times have to be handled cell by cell inside the step. That is new
   machinery in the solve: a source that switches on partway through a stage.
3. It matters only while lakes fill or drain. A settled state has no events and is already
   accurate to millimeters across step sizes.

## What is asked of the extended FillSpillMerge now

Only that the design does not close the door: its answer for a step should be able to carry, per
cell, the time within the step at which its placement begins (and ends). Nothing reads it yet.
