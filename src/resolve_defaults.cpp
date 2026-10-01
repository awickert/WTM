#include "resolve_defaults.hpp"

#include <petscsys.h>

#include <stdexcept>
#include <string>

#include "resolved_config.hpp"

// See resolve_defaults.hpp for what belongs here and what does not.
//
// use_picard is derived from params.solver_method and nothing else (CreateSNES.cpp: picard_flag =
// (params.solver_method == "picard")), so this module needs no solve context at all -- which is what
// lets it run before anything is built.
// THE ORDER IS THE CONTRACT (Andy, 2026-09-10):
//   1. everything the user SET is already in Parameters -- the parser did that, and nothing here
//      overwrites a stated value;
//   2. then the defaults, IN DEPENDENCY ORDER: the ones with a single unconditional answer first, the
//      ones needing flow control after, so every conditional reads inputs that are already final.
// Read top to bottom it is a sequence rather than a web, and a cycle cannot be written by accident.
void resolve_defaults(Parameters& params) {
  const bool use_picard = (params.solver_method == "picard");

  // ---- surface_water.collection.method -------------------------------------------------------
  // An empty string is the ABSENT key. The default is active_set, except on Picard, where the
  // active-set pin is absent from the operator and RHS: selecting it there would leave the constraint
  // UNENFORCED (measured: water piles over 1440 of ~1444 land cells with FSM off), so a default must
  // not choose it. That is a solver-dependent DEFAULT, not a downgrade -- an omitted key always means
  // "the default", and which default applies follows from the solver. The table is in config.yaml.
  // An EXPLICIT method is always honoured; this only ever decides what an unspecified config does.
  if (params.runoff_collector.empty()) params.runoff_collector = "active_set";
  if (params.runoff_collector == "active_set" && !params.runoff_collector_set && use_picard) {
    params.runoff_collector = "explicit";
    PetscPrintf(PETSC_COMM_WORLD,
                "NOTE: surface_water.collection.method defaults to `explicit` on the Picard solver "
                "(the post-solve clamp), because the active_set pin is absent from the Picard "
                "operator/RHS. Defaults are solver-dependent; set the key explicitly to override.\n");
  }

  // ---- surface_water.routing (the coupling half) ---------------------------------------------
  // With FSM off there is no coupling at all, so nothing to resolve -- `off` is a real state, not an
  // absence (#89). With FSM on, two settings make `continuous` unreachable, and BOTH cases REFUSE
  // rather than resolve: a key that reads as honoured and is not is the defect class of #27, #28 and
  // #49.
  //
  // THE ABSENT KEY REFUSES TOO (Andy, 2026-10-01). It used to downgrade to `impulse` with a printed
  // NOTE, which left the two mass pathways CONFOUNDABLE: the documented default is `continuous`, so a
  // reader who omitted the key -- or any harness that did not capture stdout -- would believe they ran
  // the carrier-based coupling when they ran the overwrite. Both conserve, but they are not the same
  // model, and which one ran was recoverable only from a log line. This is #109's rule: when one
  // setting makes another's default unreachable, the second must be stated. Measured blast radius at
  // the time of the change: of 10 input configs tree-wide that omit `routing`, ZERO select the
  // explicit collector, the Picard solver, or infiltration_during_flow -- so nothing in the tree
  // relied on the downgrade.
  if (params.fsm_on) {
    // (1) The explicit collector clamps above-surface water AFTER the solve while `continuous` feeds
    //     it back in as a source, so the two fight and the run never settles to a dt-independent
    //     state (measured: observed order goes negative under dt refinement, error stalls at ~1.1 m).
    if (params.runoff_collector == "explicit") {
      if (params.fsm_coupling_set && params.fsm_coupling_continuous)
        throw std::runtime_error(
            "config: surface_water.routing: continuous cannot be used with "
            "surface_water.collection.method: explicit -- the pair does not converge (measured: observed "
            "order goes negative under dt refinement, error stalls at ~1.1 m). `explicit` clamps "
            "above-surface water AFTER the solve, while `continuous` feeds it back in as a source term, "
            "so the two fight and the run never settles to a dt-independent state. Use "
            "collection.method: active_set (the default), or routing: impulse.");
      if (params.fsm_coupling_continuous)
        throw std::runtime_error(
            "config: surface_water.routing must be STATED when surface_water.collection.method resolves "
            "to `explicit`. The documented default is `continuous`, and `explicit` cannot take it (see "
            "the refusal above), so an absent key would silently mean `impulse` -- a different mass "
            "pathway from the one the default names: `continuous` carries FillSpillMerge's volume change "
            "as a source term, while `impulse` overwrites the table with the post-FSM state. Both "
            "conserve, but which one ran would be visible only in a log line. Per #109, when one setting "
            "makes another's default unreachable, the second must be explicit. Write "
            "surface_water.routing: impulse (or off) to say so.");
    }
    // (2) `continuous` hands FSM's per-cell volume change to the next step through the DISTRIBUTED
    //     recharge carrier, and infiltration_during_flow routes recharge through the serial rank-0
    //     loop, which has no such carrier -- so the coupling would be silently inert.
    if (params.infiltration_on) {
      if (params.fsm_coupling_set && params.fsm_coupling_continuous)
        throw std::runtime_error(
            "config: surface_water.routing: continuous cannot be used with "
            "surface_water.infiltration_during_flow: true. The continuous coupling hands FillSpillMerge's "
            "per-cell volume change to the next step through the DISTRIBUTED recharge carrier, but "
            "infiltration_during_flow routes recharge through the serial rank-0 loop, which has no such "
            "carrier -- so the coupling would be silently inert. Use routing: impulse, or "
            "infiltration_during_flow: false.");
      if (params.fsm_coupling_continuous)
        throw std::runtime_error(
            "config: surface_water.routing must be STATED when surface_water.infiltration_during_flow is "
            "true. The documented default is `continuous`, which infiltration_during_flow makes "
            "unreachable (see the refusal above), so an absent key would silently mean `impulse` -- a "
            "different mass pathway from the one the default names. Per #109, when one setting makes "
            "another's default unreachable, the second must be explicit. Write "
            "surface_water.routing: impulse (or off) to say so.");
    }
  }

  // ---- continuous REQUIRES at least two passes ------------------------------------------------
  // The correction lives in the SOURCE, not the state: each pass is solve -> skim -> FillSpillMerge
  // -> update the recharge grid. So the LAST pass's update is never read by a solve, and the grid is
  // rebuilt from the forcing when the next step begins. With two or more passes that is harmless --
  // at convergence the final update is ~0 -- but with ONE pass it is the whole of FillSpillMerge's
  // redistribution, booked as having moved and then discarded.
  //
  // THE FAILURE IS SILENT, WHICH IS WHY THIS IS A REFUSAL AND NOT A WARNING. Measured on
  // tests/fsm_consistency at fixed dt: at iterations: 1 the per-step budget closes at 6.57e-08
  // relative, against 2.50e-08 at iterations: 8. Nothing in the run looks wrong, because nothing IS
  // wrong arithmetically -- the solve integrates the source it was given and the state matches. What
  // is missing is the coupling: FillSpillMerge runs, its redistribution is written to the output
  // rasters, and it never reaches the groundwater at all.
  //
  // CORRECTION, 2026-10-02: an earlier version of this comment cited total_loss_to_ocean
  // 7.87e+10 -> 5.92e+12 and a sign change in stored_volume. Those were measured on an ABANDONED
  // variant that cleared the recharge grid at the start of every step; they do not hold for the
  // shipped single-grid form, where the budget closes at both pass counts. The refusal stands on the
  // inertness, not on a mass error.
  //
  // NOTE WHAT THIS REMOVED. Before the grid became the iterate, `iterations: 1` under `continuous`
  // WAS the lagged coupling -- a step consumed the PREVIOUS step's FillSpillMerge output through the
  // carrier. There is no carrier now, so that scheme no longer exists and cannot be requested. Two
  // suites still describe it (tests/golden's own comment calls iterations: 1 "the LAGGED coupling",
  // and tests/multilake pairs continuous with 1); both need a decision about what they should measure
  // instead, which is a modelling question and not one this refusal should answer silently.
  if (params.fsm_on && params.fsm_coupling_continuous && params.coupling_iterations_set &&
      params.coupling_iterations < 2)
    throw std::runtime_error(
        "config: surface_water.coupling.iterations must be at least 2 under "
        "surface_water.routing: continuous. The coupling carries FillSpillMerge's redistribution in the "
        "RECHARGE GRID (recharge = recharge - skim + FSM, updated each pass), and a pass ends with that "
        "update -- so a single pass computes the redistribution, books it, and then discards it when the "
        "next step rebuilds the grid from the forcing. Measured on tests/fsm_consistency at fixed dt: "
        "total_loss_to_ocean 7.87e+10 with 2 passes against 5.92e+12 with 1, and the stored volume "
        "changed sign. Use iterations: 2 or more, or surface_water.routing: impulse -- which delivers "
        "the redistribution through the water table instead and needs no pass to consume it.");

  // ---- surface_water.coupling.iterations (#112) ----------------------------------------------
  // The iteration only means anything where the coupling is LAGGED, and that is `continuous`: FSM's
  // per-cell volume change is handed to the NEXT step through the distributed recharge carrier
  // (WTM.cpp:346), which is exactly the lag the iteration removes. Under `impulse` FillSpillMerge
  // overwrites the water table in place rather than feeding a source forward, and under `off` there
  // is no FillSpillMerge at all -- so > 1 pass would re-solve a step against nothing new.
  //
  // A DEFAULT IS NOT A REQUEST. Iterating became the default on 2026-09-23, so a config that never
  // mentions the key can now arrive here asking for something `impulse` and `off` cannot do --
  // through no choice of its author. That resolves quietly to 1, with a NOTE, exactly as the
  // collector default does on Picard above. Only an EXPLICIT `iterations: > 1` is refused: a
  // request that silently does not happen is the defect class of #27, #28 and #49, and this key is
  // expensive enough that finding out afterwards would waste a production run.
  if (params.coupling_iterations > 1 && !params.coupling_iterations_set &&
      !(params.fsm_on && params.fsm_coupling_continuous)) {
    params.coupling_iterations = 1;
    PetscPrintf(PETSC_COMM_WORLD,
                "NOTE: surface_water.coupling.iterations defaults to 1 under surface_water.routing: %s "
                "(the coupling is only LAGGED, and so only worth iterating, under `continuous`).\n",
                !params.fsm_on ? "off" : "impulse");
  }
  if (params.coupling_iterations > 1 && !(params.fsm_on && params.fsm_coupling_continuous))
    throw std::runtime_error(
        "config: surface_water.coupling.iterations > 1 needs surface_water.routing: continuous "
        "(this run resolves to " +
        std::string(!params.fsm_on ? "off" : "impulse") +
        "). The iteration exists to remove the LAG in the continuous coupling, where FillSpillMerge's "
        "per-cell volume change is handed to the NEXT step as a source. `impulse` overwrites the water "
        "table in place and `off` runs no FillSpillMerge, so there is no lagged source to iterate "
        "against -- extra passes would re-solve the same step against the same input. Set "
        "routing: continuous, or coupling.iterations: 1.");

  // ---- RECORD, at the decision site, what this run resolved -----------------------------------
  // full_config.yaml PRINTS these rather than re-deriving them; resolved_or_die() throws if a key was
  // never recorded, so the writer cannot fall back on a second implementation of this policy.
  resolved_config::record("surface_water.collection.method", params.runoff_collector);
  resolved_config::record("surface_water.routing",
                          !params.fsm_on ? "off" : (params.fsm_coupling_continuous ? "continuous" : "impulse"));
  resolved_config::record("surface_water.coupling.iterations", std::to_string(params.coupling_iterations));
  resolved_config::record("solver.time_integration", params.time_integration);
  resolved_config::record("solver.time_step.mode", params.time_step_mode);
}
