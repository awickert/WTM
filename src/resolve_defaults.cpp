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
  // "the default", and which default applies follows from the solver. The table is in config_sequentially_coupled.yaml.
  // An EXPLICIT method is always honoured; this only ever decides what an unspecified config does.
  if (params.runoff_collector.empty()) params.runoff_collector = "active_set";
  if (params.runoff_collector == "active_set" && !params.runoff_collector_set && use_picard) {
    params.runoff_collector = "explicit";
    PetscPrintf(PETSC_COMM_WORLD,
                "NOTE: surface_water.collection.method defaults to `explicit` on the Picard solver "
                "(the post-solve clamp), because the active_set pin is absent from the Picard "
                "operator/RHS. Defaults are solver-dependent; set the key explicitly to override.\n");
  }

  // ---- model: fully_coupled, and model: bvp, which solves the same cell equation ------------------
  // The lakes followed inside the groundwater solve, or, with surface_water.routing: off, no lakes: the same
  // solve of the groundwater alone. What it runs on is fixed: Anderson, TR-BDF2 and the
  // active-set collector, which are what the absent keys resolve to, and a config that states any of them is
  // refused at parse, because they are the sequentially coupled model's to choose (model_keys, parameters.cpp). It
  // evaporates from ground by the LINE, because its cell paths are then exact (evaporation_path.hpp), and it
  // finds evaporation inside the solve, which is the job et_iterated does between coupling passes.
  if (params.fully_coupled_equations()) {
    params.evaporation_path = true;
    params.lake_path        = params.fsm_on != 0;
    params.depth_ramp_line  = true;
    params.et_iterated      = false;
    // Not a choice a config can reach; it holds the two places above to each other.
    if (use_picard || params.solver_method == "newton" || params.time_integration != "tr-bdf2" ||
        params.runoff_collector != "active_set" || !params.volume_storage || params.infiltration_on ||
        params.remove_after_step || params.taper_surface_transition)
      throw std::runtime_error(
          "resolve_defaults: model: " + params.model + " resolved to a solver or surface-water setting it does not run on "
          "(solver " + params.solver_method + ", " + params.time_integration + ", collector " +
          params.runoff_collector + "). A setting of the sequentially coupled model reached it: see model_keys in "
          "src/parameters.cpp.");
    // THE COUPLING TOLERANCE is a share of the accuracy the run asks for, the default share unless one is stated.
    // The sequentially coupled model's is `tolerance`, 0.01 m unless stated.
    if (!(params.coupling_tolerance_share > 0.0))
      params.coupling_tolerance_share = Parameters::kDefaultCouplingToleranceShare;
  }

  // ---- surface_water.routing (the coupling half) ---------------------------------------------
  // With FSM off there is no coupling at all. With FSM on, two settings make `continuous` unreachable, and
  // both are REFUSED: a key that reads as honoured and is not is the defect class of #27, #28 and #49. The
  // key itself is required under model: sequentially_coupled (parameters.cpp), and absent under model: fully_coupled it means
  // that the lakes are followed, so nothing here resolves an absent one.
  if (params.fsm_on && params.fsm_coupling_continuous) {
    // (1) The explicit collector clamps above-surface water AFTER the solve while `continuous` feeds
    //     it back in as a source, so the two fight and the run never settles to a dt-independent
    //     state (measured: observed order goes negative under dt refinement, error stalls at ~1.1 m).
    if (params.runoff_collector == "explicit")
      throw std::runtime_error(
          "config: surface_water.routing: continuous cannot be used with "
          "surface_water.collection.method: explicit -- the pair does not converge (measured: observed "
          "order goes negative under dt refinement, error stalls at ~1.1 m). `explicit` clamps "
          "above-surface water AFTER the solve, while `continuous` feeds it back in as a source term, "
          "so the two fight and the run never settles to a dt-independent state. Use "
          "collection.method: active_set (the default with solver.method: anderson and newton; picard's is "
          "explicit), or routing: impulse.");
    // (2) `continuous` hands FSM's per-cell volume change to the next step through the DISTRIBUTED
    //     recharge carrier, and infiltration_during_flow routes recharge through the serial rank-0
    //     loop, which has no such carrier -- so the coupling would be silently inert.
    if (params.infiltration_on)
      throw std::runtime_error(
          "config: surface_water.routing: continuous cannot be used with "
          "surface_water.infiltration_during_flow: true. The continuous coupling hands FillSpillMerge's "
          "per-cell volume change to the next step through the DISTRIBUTED recharge carrier, but "
          "infiltration_during_flow routes recharge through the serial rank-0 loop, which has no such "
          "carrier -- so the coupling would be silently inert. Use routing: impulse, or "
          "infiltration_during_flow: false.");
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
                "(%s).\n",
                !params.fsm_on ? "off" : "impulse",
                params.fully_coupled_equations() ? "there is no exchange with the surface to iterate"
                                                : "the coupling is only LAGGED, and so only worth iterating, under `continuous`");
  }
  if (params.fully_coupled_equations() && params.coupling_iterations > 1 && !params.fsm_on)
    throw std::runtime_error(
        "config: surface_water.coupling.iterations > 1 has nothing to iterate under surface_water.routing: off: with no "
        "lakes and no FillSpillMerge there is no exchange between the surface and the ground, and extra passes would "
        "re-solve the same step against the same input. Remove the key, or set coupling.iterations: 1.");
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
  // Under model: fully_coupled only `off` is a value of the key; with the lakes on it is absent.
  if (params.model == "sequentially_coupled" || !params.fsm_on)
    resolved_config::record("surface_water.routing",
                            !params.fsm_on ? "off" : params.fsm_coupling_continuous ? "continuous" : "impulse");
  resolved_config::record("surface_water.coupling.iterations",
                          params.coupling_iterations == Parameters::kNoPassCap ? std::string("unlimited")
                                                                               : std::to_string(params.coupling_iterations));
  resolved_config::record("solver.time_integration", params.time_integration);
  resolved_config::record("solver.time_step.mode", params.time_step_mode);
}
