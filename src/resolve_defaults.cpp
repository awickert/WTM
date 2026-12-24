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

  // ---- surface_water.routing, ABSENT: THE DEFAULT IS in_solve (Andy, 2026-12-21: "promote it") ----
  // The lakes and the groundwater in one solve is the model. It is built for one configuration of
  // the rest (below). A config that does not state `routing` and states a setting in_solve cannot take
  // is REFUSED, naming the setting and the two ways out: state the coupling, or drop the setting.
  // Until 2026-12-24 such a config ran the FillSpillMerge coupling (`continuous`) with a NOTE naming the
  // setting (Andy's choice of 2026-12-21 between that and refusing), so a run could become the other
  // model with one line on stdout to say so. Refusing is #109's rule, kept for this key since
  // 2026-10-01 (below): when one setting makes another's default unreachable, the second must be stated.
  // A STATED in_solve with such a setting is refused too, below.
  if (!params.fsm_coupling_set) {
    const std::string method = params.solver_method.empty() ? "anderson" : params.solver_method;
    std::string       why;
    if (method != "anderson" || params.time_integration != "tr-bdf2")
      why = "solver.method: " + method + " with time_integration: " + params.time_integration +
            " (in_solve needs anderson with tr-bdf2)";
    else if (params.runoff_collector != "active_set")
      why = "surface_water.collection.method: " + params.runoff_collector + " (in_solve needs active_set)";
    else if (params.taper_surface_transition)
      why = "evaporation.tapers.surface_transition: true (in_solve takes evaporation inside the solve itself)";
    else if (params.infiltration_on)
      why = "surface_water.infiltration_during_flow: true (not built for in_solve)";
    else if (params.remove_after_step)
      why = "surface_water.remove_after_step: true (it deletes the standing water in_solve follows)";
    else if (params.et_iterated_set && params.et_iterated)
      why = "evaporation.et_iterated: true, stated (it belongs to the FillSpillMerge coupling; in_solve finds "
            "evaporation inside the solve)";
    if (why.empty()) {
      params.lakes_in_solve = true;
    } else {
      // The explicit collector and infiltration_during_flow cannot take `continuous` either (below).
      const bool impulse_only = params.runoff_collector == "explicit" || params.infiltration_on;
      throw std::runtime_error(
          "config: surface_water.routing must be STATED in this config, because of " + why +
          ". The default routing, in_solve (the lakes followed inside the groundwater solve), cannot take "
          "that. Either state surface_water.routing: " +
          std::string(impulse_only ? "impulse (or off)" : "continuous") +
          " for the FillSpillMerge coupling, or remove that setting to run the lakes in the solve.");
    }
  }

  // ---- surface_water.routing: in_solve -------------------------------------------------------
  // The lakes followed inside the groundwater solve. What it needs is checked here, where the
  // solver and the collector are final, and what it does to two other keys is done here and SAID:
  //   evaporation.depth_ramp   it always evaporates from ground by the LINE, because its cell paths
  //                            are then exact (evaporation_path.hpp). A config that asked for the
  //                            curve is told so; the resolved config records `line`.
  //   evaporation.et_iterated  it finds evaporation inside the solve, which is the job et_iterated
  //                            does between coupling passes. Under it et_iterated DOES NOTHING
  //                            (Andy, 2026-12-20) and is switched off: a WARNING when the config
  //                            asked for it, a NOTE when it is only the default.
  //   evaporation.tapers.depth_extinction   it always applies the depth ramp, so `false` DOES NOTHING
  //                            (measured: benchmark/minneopa/results.txt, 39 iii) and earns a WARNING.
  //                            The key is left as stated: nothing under in_solve reads it.
  if (params.lakes_in_solve) {
    const std::string method = params.solver_method.empty() ? "anderson" : params.solver_method;
    if (method != "anderson" || params.time_integration != "tr-bdf2")
      throw std::runtime_error(
          "config: surface_water.routing: in_solve needs solver.method: anderson with "
          "solver.time_integration: tr-bdf2 (this run resolves to " + method + " with " + params.time_integration +
          "). On any other path the run would take no evaporation at all. Use those, or state "
          "routing: continuous for the FillSpillMerge coupling.");
    if (params.runoff_collector != "active_set")
      throw std::runtime_error(
          "config: surface_water.routing: in_solve needs surface_water.collection.method: active_set (this run "
          "resolves to " + params.runoff_collector + "): the lakes hold the surface water the other "
          "collectors would remove. Use active_set, or state routing: continuous.");
    // remove_after_step: true deletes at the end of every step the standing water the solve has just followed
    // as lakes. It ran so, without a word, until 2026-12-24 (measured: docs/DEFAULTS_AUDIT_2026-12.md, FALL S5);
    // an absent routing beside it is refused for the same reason, above.
    if (params.remove_after_step)
      throw std::runtime_error(
          "config: surface_water.routing: in_solve cannot take surface_water.remove_after_step: true, which deletes "
          "at the end of every step the standing water the solve follows as lakes. Use routing: continuous (iterate, "
          "then remove) or routing: off (no routing, surface water removed), or remove_after_step: false.");
    // infiltration_during_flow sends the recharge through FillSpillMerge's serial rank-0 path (WTM.cpp,
    // distribute_recharge), which the lakes in the solve do not use. Refused here, in in_solve's words: until
    // 2026-12-24 the refusal came from the coupling's check below and named `continuous`.
    if (params.infiltration_on)
      throw std::runtime_error(
          "config: surface_water.routing: in_solve cannot take surface_water.infiltration_during_flow: true, which "
          "sends the recharge through FillSpillMerge's serial path; the lakes in the solve take it on the "
          "distributed one. Use routing: impulse, or infiltration_during_flow: false.");
    params.evaporation_path = true;
    params.lake_path        = true;
    if (!params.depth_ramp_line) {
      PetscPrintf(PETSC_COMM_WORLD,
                  "WARNING [evaporation.depth_ramp + surface_water.routing: in_solve]: depth_ramp: curve does "
                  "nothing under routing: in_solve, which follows each cell exactly along the straight-line ramp. "
                  "This run uses depth_ramp: line.\n");
      params.depth_ramp_line = true;
    }
    if (params.et_iterated) {
      PetscPrintf(PETSC_COMM_WORLD,
                  "%s [evaporation.et_iterated + surface_water.routing: in_solve]: et_iterated does nothing under "
                  "routing: in_solve, which finds evaporation inside the solve along each cell's path. It is OFF "
                  "for this run%s\n",
                  params.et_iterated_set ? "WARNING" : "NOTE",
                  params.et_iterated_set ? "; set evaporation.et_iterated: false to remove this warning."
                                         : " (it is on by default; the config did not set it).");
      params.et_iterated = false;
    }
    // The default is true, so false was stated. The key switches the depth ramp for the surface_transition
    // taper only (FanDarcyGroundwater::depth_ramp_applied); here the ramp is part of each cell's path.
    if (!params.taper_depth_extinction)
      PetscPrintf(PETSC_COMM_WORLD,
                  "WARNING [evaporation.tapers.depth_extinction + surface_water.routing: in_solve]: depth_extinction: "
                  "false does nothing under routing: in_solve, where evaporation always falls to zero at "
                  "evaporation.extinction_depth (%g m). The depth at which it stops is set by extinction_depth; set "
                  "evaporation.tapers.depth_extinction: true to remove this warning.\n",
                  params.extinction_depth);
  }
  // surface_water.coupling.tolerance_share: built for routing: in_solve only. The FillSpillMerge coupling keeps
  // its tolerance in meters, as it was measured; a share stated there would read as honored and not be.
  if (params.coupling_tolerance_share > 0.0 && !params.lake_path)
    throw std::runtime_error(
        "config: surface_water.coupling.tolerance_share acts under surface_water.routing: in_solve only. Under the "
        "FillSpillMerge coupling (continuous, impulse) state surface_water.coupling.tolerance in meters of water.");
  // THE COUPLING TOLERANCE, ONE RULE, written here and nowhere else (parameters.hpp, coupling_tolerance_share):
  // under routing: in_solve it is a share of the accuracy the run asks for, the default share unless one is stated;
  // a stated `tolerance` (m of water) overrides it and no share is applied (both stated is refused at parse). Under
  // the other routings `tolerance` stands, 0.01 m unless stated.
  if (params.lake_path && !params.coupling_tolerance_set && !(params.coupling_tolerance_share > 0.0))
    params.coupling_tolerance_share = Parameters::kDefaultCouplingToleranceShare;
  if (params.scaled_residual_set && params.scaled_residual && !params.lake_path)
    throw std::runtime_error(
        "config: dev.scaled_residual: true is built for surface_water.routing: in_solve only. With the "
        "FillSpillMerge coupling's passes the scaled solve was measured to stall "
        "(benchmark/marginal_lake_evaporation/path_in_solve/results_long_steps_solver.txt).");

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
      // (An ABSENT routing with the explicit collector was refused here until 2026-12-24, as "must be
      // STATED"; it is now refused where the absent routing is resolved, above, naming the collector.)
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
      // (An ABSENT routing with infiltration_during_flow was refused here until 2026-12-24; it is now
      // refused above, naming the setting.)
    }
  }

  // NO MINIMUM PASS COUNT. An earlier version of this file refused iterations: 1 under
  // `continuous`, because the grid update landed after the only solve and was then discarded when the
  // next step rebuilt the grid -- FillSpillMerge ran and never reached the groundwater. The
  // cross-step handoff (AppCtx::coupling_handoff) removes the cause rather than the configuration:
  // the unconsumed increment is carried to the next step, so one pass IS the lagged coupling and a
  // single-iteration run is a simple special case of a many-iteration run (Andy, 2026-10-02).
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
                          !params.fsm_on ? "off"
                                         : params.lakes_in_solve ? "in_solve"
                                                                 : (params.fsm_coupling_continuous ? "continuous" : "impulse"));
  resolved_config::record("surface_water.coupling.iterations",
                          params.coupling_iterations == Parameters::kNoPassCap ? std::string("unlimited")
                                                                               : std::to_string(params.coupling_iterations));
  resolved_config::record("solver.time_integration", params.time_integration);
  resolved_config::record("solver.time_step.mode", params.time_step_mode);
}
