#ifndef _parameters_hpp_
#define _parameters_hpp_

#include "across.hpp"
#include "runoff_split.hpp"

#include <stdint.h>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <vector>

struct Parameters {
  Parameters() = default;
  Parameters(const std::string& config_file);
  void check() const;
  std::string get_path(const std::string& time, const std::string& layer_name) const;
  std::string get_path(const std::string& layer_name) const;

  static constexpr auto UNINIT_STR = "uninitialized";

  // report_interval: the number of timesteps (or a simulated time, e.g. "50yr") between equilibrium checks +
  // log lines. Parsed into report_steps (the fixed-dt loop count) and report_seconds (the report duration, the
  // span the adaptive loop covers and the unit of the output year). Default 100 steps + a LOUD warning if the
  // user omits it. This is NOT a coupling interval: FillSpillMerge runs every timestep regardless.
  int32_t report_steps   = -1;
  double  report_seconds = std::numeric_limits<double>::signaling_NaN();
  bool    report_interval_is_time = false;   // true if the user gave a time (so report_steps is derived via deltat)
  double  report_interval_time    = std::numeric_limits<double>::signaling_NaN();  // the user's time value (s), if any

  // model: fully_coupled | sequentially_coupled | bvp, the first line of every config (Andy, 2026-12-24; named by how
  // each solves since 2026-12-27; the BVP a model of its own since 2026-12-29). `fully_coupled` is the lakes and the
  // groundwater in one simultaneous solve, stepped in time; `sequentially_coupled` is groundwater, then surface water
  // by FillSpillMerge, in turn (WTM v2.0.1 and its relatives), stepped in time; `bvp` is the boundary-value problem:
  // given known lake levels, the resting water table between them, solved once. Each takes its own settings
  // (key_in_model, below). This member is what the FILE says, for the messages and the record.
  std::string model;
  // WHOSE CELL EQUATION THE RUN SOLVES. The BVP's is the fully coupled model's (benchmark/BVP_DESIGN.md: the same
  // transmissivity, the same faces, its evaporation where the stored water stands still), and there is one
  // definition of it in the code. So whatever in the code asks "is this the fully coupled model's solve?" asks
  // HERE, and never compares `model` with a name: a comparison would leave the BVP out, or tempt a second copy.
  bool fully_coupled_equations() const { return model == "fully_coupled" || model == "bvp"; }

  std::string outfile_prefix = UNINIT_STR;
  std::string region         = UNINIT_STR;
  std::string run_type       = UNINIT_STR;
  std::string surfdatadir    = UNINIT_STR;
  std::string textfilename   = UNINIT_STR;
  std::string time_start     = UNINIT_STR;
  std::string time_end       = UNINIT_STR;
  // Surface-water routing selector: how the wtd <= topo + surface_water_depth exfiltration constraint is
  // ENFORCED. DEFAULT "active_set": the semismooth constraint solved INSIDE the residual. It is the only
  // enforcement measured to leave no SPURIOUS dt-dependence -- `implicit`'s in-residual siphon removes at
  // rate max(0,wtd)/dt, so its retained head is ~LINEAR in dt (1.97 / 0.68 / 0.34 m at dt = 1, 1/3, 1/6
  // week), and FSM routes that dt-dependent excess into a different set of lakes: the lake COUNT itself
  // moves with dt (tests/multilake). Active-set also eliminates the between-step FSM shock (ratio 0.985 ->
  // 3.6e-13) and is 2-100x cheaper across solvers (benchmark/scheme_bench).
  // Alternatives: "implicit" (in-residual siphon -- the former default, dt-dependent), "explicit"
  // (post-solve clamp -- robust on every solver, dt-lagged), "off" (no collection -- NONPHYSICAL, warns),
  // "legacy" (the old -wtm_ surface-flag band-sink defaults). "" is a synonym for the default.
  // CAVEAT: the active-set pin lives in the Anderson residual only; the Picard operator and Newton Jacobian
  // carry no tangent for it, so those paths warn and should use "explicit" until that lands.
  // See README / SURFACE_WATER_ROUTING.md.
  std::string runoff_collector = "active_set";
  // True only if surface_water.collection.method was PRESENT in the config. Lets the solver-dependent
  // default resolution below distinguish "the user chose active_set" from "active_set is the default",
  // so an explicit choice is always honoured (with a warning) and never silently downgraded.
  bool runoff_collector_set = false;

  // evaporation.extinction_depth (both models): the depth below which evaporation cannot reach the table [m].
  double extinction_depth = 8.0;

  // THE SEQUENTIALLY COUPLED MODEL'S EVAPORATION (2026-12-27): three questions, three keys, read in parameters.cpp.
  //   evaporation.method              WHERE phreatic ET is taken: iterated | implicit_sink | netted
  //   evaporation.extinction          HOW it tapers with depth to extinction_depth: shape (line | curve) and
  //                                   acts_on (all | deficit | none)
  //   evaporation.surface_transition  the land-to-open-water blend across the ground surface (implicit_sink only):
  //                                   wtd_center, logistic_width
  // The members below are the INTERNAL FORM the solver and the recharge build read, set from those keys and
  // nowhere else; evaporation_method() and extinction_acts_on() give the keys back from them. The fully coupled
  // model takes none of the three keys (model_keys): its evaporation follows each cell's path in the solve, and
  // resolve_defaults.cpp sets the switches it needs.
  //
  // extinction.shape: `line`, THE DEFAULT SINCE 2026-12-21 (Andy's decision), is straight in stored water: the
  // shape model: fully_coupled always uses because its cell paths are then exact, so the FillSpillMerge coupling and
  // the single solve evaporate from ground by the same rule and can be compared. `curve` is the smooth quintic that
  // was the only shape until then; method: implicit_sink is built on it, takes it by default and refuses a stated line
  // (the shape's default depends on the method, parameters.cpp). Read only under
  // method: iterated (src/et_access_ramp.hpp); implicit_sink takes the curve by name, and netted tapers nothing.
  bool depth_ramp_line = true;
  // method: implicit_sink, the LEGACY option (it was the default until 2026-12-10, Andy's decision, #137): ET as an
  // implicit sink inside the solve, blended to the open-water rate across the surface (surface_transition.*). It
  // charges the full ET to the water table AFTER runoff has taken its share of gross rain, which put Corsica inside
  // the band where the model has a limit cycle (benchmark/ET_EFF_DESIGN.md sec 9).
  bool taper_surface_transition = false;  // method: implicit_sink
  // model: fully_coupled (2026-12-24; model: fully_coupled before, from 2026-12-21). THE LAKES AND THE
  // GROUNDWATER ARE ONE SOLVE: evaporation is taken inside the solve along the path each cell follows through a
  // stage (src/evaporation_path.hpp: open water, sitting at the surface, land with the depth ramp, the crossing
  // found and not sampled), and every lake of the depression hierarchy is followed through the stage event by
  // event (src/extended_fsm.hpp). It runs on Anderson with TR-BDF2 and the active-set collector, and a config
  // cannot ask it for another. The two flags are set from `model` in resolve_defaults.cpp and nowhere else.
  // With surface_water.routing: off (2026-12-25) it is the groundwater alone: the first flag on, the second off.
  bool evaporation_path = false;   // evaporation along each cell's path, inside the solve
  bool lake_path        = false;   // each lake followed inside the solve
  // dev.scaled_residual: under model: fully_coupled, divide each cell's residual by the diagonal of its
  // own linearization as well as by its specific yield (transient_groundwater.cpp, g_scaled_residual).
  // The answer is the same; the solver reaches it at steps where it otherwise cannot. On by default
  // there, and a key so that a test can turn it off and compare. Not built for the FillSpillMerge
  // coupling: the sequentially coupled model does not take the key.
  bool scaled_residual     = true;
  // dev.lake_owners: cells | catchment. A TRIAL (2026-12-22): which rank runs the extended FSM on each lake unit under
  // the fully coupled model. `cells` (the default): the rank that holds most of the unit's cells. `catchment`: whole
  // subcatchments of the overflow tree to a rank, of equal numbers of cells (src/extended_fsm_parts.hpp, build).
  // Minneopa at 30 m, two steps: the same answers from the settled state (0 m); from a saturated start they
  // differ by up to 3.7e-06 m on 8 ranks, which is not yet explained.
  bool lake_owners_by_catchment = false;
  // dev.lake_clocks_from: a number of nodes of the depression hierarchy (EFSMUNIT's `lakes`). The extended FSM runs a
  // lake unit of at least this many with per-lake clocks, a smaller one by turns (src/extended_fsm.hpp,
  // wtm::ExtendedFsmClocks; 2026-12-26). 58, A PROPOSAL: the best single threshold measured on the Minneopa DEM
  // watershed and HUC-10 (Agate jobs 11228470, 11207246), where clocks ran the largest unit (483 nodes) at 0.447 of its
  // time by turns and were no faster in units of fewer than about 58. A number above every unit's size runs every unit
  // by turns, the extended FSM as it was before, to the last bit; 1 runs every unit with clocks. The answers of the two
  // differ by rounding (Minneopa HUC-10: final tables at most 9.5e-10 m apart).
  long lake_clocks_from = 58;
  // dev.fill_spill_merge was REMOVED 2026-12-26 (refused by name in parameters.cpp). It brought back, under the
  // fully coupled model, a serial FillSpillMerge between solves, which only moved water the solve had already placed
  // (benchmark/minneopa/results.txt, sections 84, 86 and 88).

  // surface_water.remove_after_step (#130/#131) -- DELETE whatever surface water remains at the END
  // of a step, after the coupling iteration has converged. The Fan Reinfelder et al. (2013) /
  // Miguez-Macho groundwater-alone disposal, and the second of the two switches that select the
  // three supported surface-water modes:
  //
  //   1 FRMM            routing: off         + remove_after_step: true
  //   2 full FSM        routing: continuous  + remove_after_step: false   (lakes persist)
  //   3 iterate, remove routing: continuous  + remove_after_step: true
  //
  // It is a BOOLEAN and not a collection.method value on purpose. As an enum member it was mutually
  // exclusive with active_set, so mode 3 -- which needs the active-set pin DURING the iteration --
  // could not be expressed: measured, that cost 122 solves against mode 2's 59 on 32 steps and never
  // converged. As a boolean it COMPOSES with the collector instead of competing with it.
  // THE DELETED WATER LEAVES THE BOOKS as a loss, total_removed_after_step (run log column 30), booked where it
  // is cut (WTM.cpp, remove_standing_water); since 2026-12-25, when the books began to close under it.
  bool remove_after_step = false;
  // An absent key is false, keep standing water. Until 2026-12-27 a file that STATED
  // `evaporation.tapers.surface_transition: false` had to state this key too (#130: that taper-off once deleted
  // standing water, the #109 rule). That key is now refused by name, with the rule in its message (parameters.cpp),
  // and no value of evaporation.method was ever written to mean the deletion, so nothing else asks for it.

  // extinction.acts_on under method: implicit_sink. true = `deficit` (its DEFAULT, as depth_extinction's was): the
  // ramp tapers only what precipitation does not meet (the taper's own July rule, on the curve); false = `none`:
  // ET with no taper below ground, which in arid cells draws the table down without bound. Read by implicit_sink alone.
  bool taper_depth_extinction   = true;
  // method: iterated (#137), THE DEFAULT since 2026-12-10: phreatic ET as a FOURTH ITERATED TERM in the
  // coupling's recharge grid -- ET_eff(w) = ET_input * A(w), with A the extinction ramp -- instead of as an
  // implicit sink inside the residual (implicit_sink) or as a build-time netting of the forcing (netted).
  // Andy, 2026-10-03: "ET_eff(w) is just like skim and FSM: it cannot be known until a prior pass is complete and
  // is iterated over. And like these: it can be listed explicitly in the iteration. And should."
  // Both this and taper_surface_transition false is method: netted.
  bool et_iterated              = true;
  // extinction.acts_on under method: iterated (2026-12-26). false = `all` (its DEFAULT: ET_eff = L A, as always);
  // true = `deficit` (Andy's July rule, the fully coupled model's: ET_eff = min(L, P_met) + (L - P_met)_+ A, P_met
  // from wtm::split_rain), built on the line. Andy, 2026-12-26: "The separate model can have the July rule as an
  // option."
  bool taper_deficit            = false;
  // The keys back from the members above: one definition, beside them, for the writer of full_config.yaml and
  // for every message that names the method. Defined in parameters.cpp, beside the parse they invert.
  std::string evaporation_method() const;   // iterated | implicit_sink | netted
  std::string extinction_acts_on() const;   // all | deficit | none (none under netted: nothing tapers)

  // run.equilibrium_stop: tol is a WATER depth [m] (0 = the stop is off). Its DEFAULT is run-type
  // dependent -- 0.001 for equilibrium, 0 for transient (a time-evolution run must play out in full) --
  // so the was-it-set flag is required: an absent key must reach that per-run-type default, not a
  // constant. metric selects how the per-cycle change is aggregated (max|rms|frac).
  double      eq_tol     = 0.0;
  bool        eq_tol_set = false;
  std::string eq_metric  = "frac";

  // boundaries.land: what lies beyond land at the raster's own edge, as the kind of that edge (across.hpp). (The ocean is
  // always Dirichlet h = 0, not configurable.) `neumann_toposlope`: terrain-following no-flow, the default on a raster.
  // `dirichlet_sea_level`: head at sea level. `catchment_boundary`: no groundwater crosses; the default, and the only one
  // taken, where the run's cells are a list. THE NAME catchment_boundary IS A PROPOSAL.
  wtm::Across land_edge = wtm::Across::EDGE_TOPOSLOPE;
  static const char* land_edge_name(const wtm::Across edge) {
    return edge == wtm::Across::COAST ? "dirichlet_sea_level" : edge == wtm::Across::CATCHMENT_BOUNDARY ? "catchment_boundary" : "neumann_toposlope";
  }

  // dev.storage_form: which ASSEMBLY the backward-Euler storage term uses -- `volume` (exact dV, RHS b=0)
  // or `secant` (S*dh, RHS b=h^n). NOT an accuracy choice: S is the exact secant, so the two are the same
  // equation BY ALGEBRA, and tests/storage_equivalence holds the code to it. DEFAULT volume, which is what the
  // active-set constraint requires; `secant` exists so that equivalence test has something to compare.
  // Since the default is volume, `false` here can only mean an EXPLICIT dev.storage_form: secant.
  bool volume_storage = true;

  // solver.method: the solver path. "" = unset, which resolves to the matrix-free Anderson default.
  // -wtm_picard and -wtm_newton are RETIRED; solver.method: anderson remains a flag for now (it FORCES the
  // matrix-free path and is the last of the three), so CreateSNES still ORs this member with it.
  std::string solver_method;

  // solver.time_integration: backward-euler (default) | bdf2 | tr-bdf2. "" = unset = backward-euler.
  // solver.time_integration: bdf2 and solver.time_integration: tr-bdf2 are retired one at a time; while either remains, CreateSNES ORs this
  // member with the surviving flag rather than replacing it.
  std::string time_integration;
  // True when the key was ABSENT rather than explicitly written, so the run can report what it resolved
  // to instead of leaving the user to infer it. Named _absent, not _auto: `auto` was a writable value
  // once, is refused now, and leaving the old name here kept the retired word in front of every reader.
  bool time_integration_absent = false;

  // solver.newton.dt_continuation: PSEUDO-TRANSIENT CONTINUATION (PTC) -- the standard method for
  // globalising Newton toward a STEADY STATE (Kelley & Keyes 1998 -- CITATION UNVERIFIED, written from
  // memory; confirm the reference before this ships). A
  // pseudo-time term S/dt is added to the Jacobian, which makes it diagonally dominant and keeps a far
  // or cold guess inside the basin; dt is then RAMPED from small toward large as the state warms, so
  // the term fades and the iteration approaches the true steady Newton step. "Continuation" is the
  // literature's word for that deformation from an easy problem to the hard one -- it does NOT mean
  // continuing or resuming a run, which is tests/snapshot_restart's subject.
  //
  // Its control law is SOLVE-EASE, not error: grow when the step converged in <= grow_if_niter_leq
  // iterations, hold when it was hard, reject-shrink-retry when it did not converge. There is no error
  // estimate on this path, and simulated time is not respected -- it marches a COUNT of accepted steps.
  //
  // RESOLVED here, because its default is not constant:
  // solver.method: newton IMPLIES it, since plain Newton does not converge from a cold start
  // (DIVERGED_LINE_SEARCH). solver.newton.dt_continuation: false opts out -- legitimate for a warm finish --
  // and CreateSNES warns. The `_set` flag distinguishes "the user declined" from "nobody asked", which
  // is what makes the newton default overridable rather than sticky.
  bool t_bar = false;

  // solver.smoothing.* and dev.under_relaxation: read STRAIGHT from here by the consumers in
  // transient_groundwater.cpp. They used to travel YAML -> string -> PETSc options DB -> re-parsed,
  // which was symmetrical back when the -wtm_ FLAG was the interface and is pure overhead now that the
  // config is. Defaults below are the consumers' own compile-time values.
  double ksat_surface_smoothing        = 0.0;   // eps0: surface conductivity clamp width [m]
  double ksat_soilbottom_smoothing     = 0.0;   // eps1: -1.5 m conductivity transition width [m]
  double storativity_surface_smoothing = 0.01;  // sub-grid roughness: over how much depth the yield goes from porosity to 1 at the surface [m]; always on
  double under_relaxation              = 1.0;   // 1 = off

  // solver.time_step.{grow,shrink,grow_if_niter_leq,max_retries} and solver.newton.dt0. Defaults are
  // AppCtx's own; dt0 keeps a _set flag because its default is DERIVED (deltat/200), not constant.
  double dtc_grow        = 1.5;
  double dtc_shrink      = 0.25;
  int    dtc_easy_iters  = 8;   // grow_if_niter_leq: the ramp's growth gate. NOT read under mode: adaptive (2026-12-19); model: sequentially_coupled only
  int    dtc_max_retries = 15;
  double dtc_dt0         = 0.0;
  bool   dtc_dt0_set     = false;

  // solver.convergence.*: what the PER-SOLVE step test judges. volume is the default (#61: the head
  // step tolerance is a LENGTH and the budget it must agree with is a VOLUME, so 88% of solves were
  // exiting on a test the budget could not honour); `head` is the off-switch.
  bool   convergence_metric_head = false;
  double water_volume_tol        = 1e-8;
  // solver.convergence.residual_water_share: a solve also ends once the residual, as a depth of water in its
  // worst cell, is below this share of the accuracy the run asks for (0 = off). See VolumeStepConverged for the
  // measurements behind the test, the cell, and the default.
  double residual_water_share    = 1e-3;
  double residual_water_ref      = 0.0;   // what the share was taken of (resolved in InitialiseSNES; for the report)
  // Cells left below the head of every neighbor with no sink of their own (WTM.cpp, cells_below_all_neighbors):
  // the accepted steps after which there were any, the most cells after one step, the furthest one stood under.
  long long hole_steps      = 0;
  long      hole_cells_most = 0;
  double    hole_worst      = 0.0;
  double residual_gate           = 1e-5;   // #104: the water-step verdict is refused above this x fnorm_0

  // output.trace: [dt|water_step|budget|fsm] -- PRINTING ONLY, never the answer.
  bool trace_dt = false, trace_water_step = false, trace_budget = false, trace_fsm = false;
  bool trace_timing = false;   // output.trace.timing: clock time by step (STEPTIME), by rank inside the residual (RANKTIME) and outside it (SOLVETIME), by part of the extended FSM (EFSMTIME) and by lake unit (EFSMUNIT); the cells a lake reaches (LAKEREACH)
  // output.extra_rasters.post_groundwater -- write the table AFTER the groundwater solve and BEFORE
  // FillSpillMerge, beside the ordinary (post-FSM) snapshot. The two are different quantities and the
  // names matter: an error measured against the ordinary snapshot is the WTM ERROR (the model's answer),
  // one measured against this is the POST-GROUNDWATER ERROR (the solve's answer). Comparing one to the
  // other manufactures a difference that is not there.
  bool write_post_groundwater = false;

  // surface_water.routing, the sequentially coupled model's (the fully coupled model sets this as `continuous` does).
  // TRUE is `continuous`: FSM's per-cell volume change is delivered to the next step's source term rather
  // than overwriting the step baseline, which is `impulse`. The one record of the choice: resolved with the
  // config, before any step.
  bool fsm_coupling_continuous = true;

  // solver.time_step.norm: rms (default, robust on cold spin-up) | max (worst cell).
  bool dt_norm_rms = true;

  // solver.time_step.mode: WHO SIZES THE STEP -- fixed | adaptive | ramp. ONE key, because these are
  // three answers to ONE question. They used to be two independent booleans, solver.adaptive_dt and
  // solver.newton.dt_continuation, which could BOTH be true; adaptive then silently won and the ramp
  // never ran. An enum makes that contradiction unrepresentable rather than something to abort on.
  // See the resolution block in parameters.cpp for what an ABSENT key resolves to, and why adaptive is
  // not a superset of ramp.
  std::string time_step_mode;              // always concrete after parse: fixed | adaptive | ramp
  bool        time_step_mode_set = false;  // the user WROTE it, rather than it being resolved

  // DERIVED from time_step_mode, in ONE place (parameters.cpp), so they cannot disagree with the mode
  // or with each other. The solver paths read these; nothing else sets them.
  bool adaptive_dt     = false;
  bool dt_continuation = false;

  // solver.time_step.error_tol: per-step local-error target in WATER volume. An ABSENT key leaves it
  // unset so the consumer's own default (which tracks eq_tol) applies. Named
  // solver.water_volume_timestep_error_tol until it joined the rest of the controller.
  double dt_tol     = 0.1;
  bool   dt_tol_set = false;

  // solver.time_step.crossing_rule: whether a step is also rejected when a land cell's water table goes from above or
  // between its neighbors' heads to below all of them (src/neighbor_heads.hpp; transient_groundwater.cpp,
  // count_crossings). It is a guard: it rejects what the error estimate did not see. On Minneopa at 30 m it cost
  // 5044 evaluations against 3200 without it and moved the settled table by at most 3.3e-04 m
  // (benchmark/minneopa/results.txt, section 79). Andy, 2026-12-25: "The crossing rejection seems like something
  // that's not actually necessary." Off by default; true turns it on.
  bool crossing_rule = false;

  // solver.dt_max: cap on the adaptive/continuation step [s]. An ABSENT key leaves this UNSET, and each consumer keeps its own default -- they differ deliberately: the continuation ramp
  // caps at 1000*deltat, while the adaptive controller treats 0 as "no cap". A single shared default
  // would silently change one of them, so the was-it-set flag carries that distinction.
  double dtc_dt_max     = 0.0;
  bool   dtc_dt_max_set = false;
  // solver.time_step.dt_min -- the FLOOR, seconds. See CreateSNES.cpp for the default and
  // src/transient_groundwater.cpp for the two DIFFERENT things it does on the two paths.
  double dtc_dt_min     = 0.0;
  bool   dtc_dt_min_set = false;

  // Equilibrium stop: fraction of land cells allowed above eq_tol for the `frac` metric.
  double eq_frac = 0.001;

  // Background (bedrock) transmissivity floor [m^2/s], 0 = off (v2.0.1 behaviour).
  double t_bedrock = 0.0;

  // parallel.threads_per_rank as RESOLVED. Applied via omp_set_num_threads rather than a PETSc option,
  // so it is retained here for full_config.yaml.
  int threads_per_rank = 1;

  // parallel.rank_cut: equal | land | work. How the grid is cut into the rectangles the MPI ranks hold. `equal`
  // is PETSc's own cut: columns of equal width and rows of equal height. `land` places the cuts by the mask's
  // land cells, so that the fullest rectangle holds as few as straight cuts allow (src/rank_cut.hpp): a rank's
  // pass over its cells in the residual takes time by its land cells above all, and every rank waits for the
  // slowest (benchmark/minneopa/results.txt, sections 46f and 47). `work` places them by that pass's work, in
  // which a cell outside the mask counts too, as one where a land cell counts kLandCellWork (WTM.cpp). The cut
  // changes which rank computes a cell, not what is computed; sums over the ranks are then taken in another
  // order, so answers differ at rounding level. `work` is the default since 2026-12-24: it is the cut by what the
  // pass costs, and of the three the one whose slowest pass is least at 16 and at 64 ranks on Minneopa
  // (results.txt, section 52). `equal` gives the cut every run had before.
  std::string rank_cut = "work";
  // The cut under `land` or `work`, worked out on rank 0 from the mask before the DMDA is made and sent to every
  // rank (WTM.cpp, choose_rank_cut): the columns' widths and the rows' heights. Empty under `equal`: PETSc decides.
  std::vector<int> rank_cut_lx, rank_cut_ly;

  // parallel.layout: rectangles | regions. What a rank's cells are: a rectangle of the grid, cut as rank_cut says; or
  // the land cells that the raster named by parallel.owner_map gives it, of any shape, and no cell outside the mask
  // (src/owner_map.hpp, src/region_cells.hpp). Under `regions` rank_cut is not used. THE NAMES ARE A PROPOSAL, and are
  // written once in the code, here; the messages, the schema and full_config.yaml take them from these.
  static constexpr auto kLayoutKey   = "layout";
  static constexpr auto kOwnerMapKey = "owner_map";
  static constexpr auto kRectangles  = "rectangles";
  static constexpr auto kRegions     = "regions";
  std::string layout_kind = kRectangles;
  std::string owner_map;   // a path; empty under rectangles, and on one rank if none was given
  bool regions() const { return layout_kind == kRegions; }
  // Does the run hold the mask's land cells as a list, and no others (cell_list.hpp)? Otherwise its cells are the whole
  // raster's. The sequentially coupled model hands whole rasters to FillSpillMerge, so it stays on them whatever its ranks hold.
  bool cells_in_a_list() const { return fully_coupled_equations() && regions(); }

  // evaporation.surface_transition (method: implicit_sink only): the soil<->open-water ET sigmoid across the ground
  // surface. Config-owned -- these were reached only through -wtm_evap_taper_wtdc / -wtm_evap_taper_s, which the
  // YAML bridge set from these very keys, so the flags were pure transport with no CLI callers anywhere in the
  // repo. Held here instead: the value is stored, schema-checked, and printed in the resolved-config log.
  double evap_taper_wtdc = 0.05;  // wtd_c: half-rate depth [m] (small +, pond->exposed)
  double evap_taper_s    = 0.1;   // s: logistic transition width [m]

  // Grid geometry. cells_per_degree / southern_edge are DEPRECATED config inputs (the `grid:` block),
  // kept only as an override for inputs that lack georeferencing. By default the geometry is derived from
  // the input topography's GDAL geotransform (#124): ns_deg_per_cell / ew_deg_per_cell are the true
  // (possibly non-square) degree spacings, and southern_edge the domain's southern-edge latitude.
  double cells_per_degree = -1;
  double ns_deg_per_cell  = std::numeric_limits<double>::signaling_NaN();  // N-S degrees per cell (|dy|)
  double ew_deg_per_cell  = std::numeric_limits<double>::signaling_NaN();  // E-W degrees per cell (dx)

  double UNDEF = -1.0e7;

  // Defaults adopted from the docs/history/config_flags_prototype.yaml schema (Phase 2 hard cutover): an omitted key takes
  // the prototype default rather than erroring (the old parser used -1 sentinels + required them all).
  int32_t infiltration_on = 0;   // surface_water.infiltration_during_flow: false
  int32_t supplied_wt     = 0;   // run.initial_water_table: omit -> saturated (wtd = 0)   [TODO: folder auto-detect]
  int32_t fsm_on          = 1;   // surface_water.routing: continuous|impulse, or model: fully_coupled (off -> 0)
  int32_t runoff_ratio_on = 0;   // surface_water.runoff_ratio: omit -> 0 (off)
  // surface_water.coupling.iterations (#112): the CAP on how many times a step re-solves against
  // its OWN FillSpillMerge output instead of the previous step's. A step stops earlier, once the
  // largest change of its recharge grid at any one cell is under 1 cm of water (take_step in
  // WTM.cpp; until 2026-12-18 the stop was the solver's water tolerance on the grid total, which
  // on a real domain never fired) -- so this binds only where the coupling is still in motion. ITERATING IS THE DEFAULT (Andy, 2026-09-23: "iterations must be
  // default for correctness"); `1` is the documented opt-out and reproduces every pre-#112 result.
  // See benchmark/FSM_COUPLING_ITERATION.md.
  // NO CAP UNLESS THE CONFIG SETS ONE (Andy, 2026-12-22: "I would like there to be no default cap. A
  // user can set it, but otherwise, we just wait for convergence."). The passes of a step end when
  // the exchange stops changing (coupling_tolerance, below). It was 12 from 2026-12-19 and 4 before.
  // A step that is still iterating says so in the run's output at pass 25, 50, 100 and so on, so
  // that a step which never settles is seen and not waited on in silence.
  static constexpr int32_t kNoPassCap = 2147483647;
  int32_t coupling_iterations = kNoPassCap;
  // surface_water.coupling.tolerance: the passes of a step stop when the water exchanged between the
  // surface and the ground changes, from one pass to the next, by less than this at every cell.
  // Meters of water over the step. The exchange is the routing's placement, the skim, and
  // evaporation, including evaporation taken directly from a shallow water table.
  // Under model: fully_coupled the FIRST pass is measured too, against the grid the step was built
  // with, by the same test (take_step, exchange_settled), and a full first pass under this is accepted.
  double  coupling_tolerance = 0.01;
  // surface_water.coupling.tolerance_share (model: fully_coupled only): the tolerance above as a share of the
  // accuracy the run asks for (requested_accuracy, CreateSNES.cpp, m of water), the same number
  // solver.convergence.residual_water_share is a share of. Resolved in InitialiseSNES into coupling_tolerance.
  // THE ONE RULE (resolve_defaults.cpp, where it is applied): the fully coupled model takes the share,
  // kDefaultCouplingToleranceShare unless stated; the sequentially coupled model takes `tolerance` (default 0.01 m). Each
  // refuses the other's key (model_keys). 0 here = no share in force.
  // THE DEFAULT, 0.1 (Andy, 2026-12-24; 0.01 before): on a run asking for 0.001 m it is 1e-4 m of water at one
  // cell. Against 0.01 on Minneopa: 6.5 % and 5.8 % fewer evaluations (the first 10 yr, to equilibrium), and the
  // table moved by at most 1.433e-04 m (benchmark/minneopa/results.txt, section 74).
  static constexpr double kDefaultCouplingToleranceShare = 0.1;
  double  coupling_tolerance_share = 0.0;
  // dev.loose_passes: every coupling pass but the one expected to be accepted
  // stops its solve early (take_step, rule 1), which is what makes the passes cheap. false solves
  // every pass fully. That costs solver iterations and buys nothing a run needs; it exists so a
  // test or a diagnosis can compare one pass with the next without the solver's own early stop
  // in between (tests/skim_stage).
  bool    coupling_loose_passes = true;
  bool    coupling_iterations_set = false;   // did the CONFIG say so, or is this the default?
  // Total coupling passes actually taken, summed over steps. REPORTED AS RUN-LOG COLUMN 28 since
  // 2026-10-03 -- it had been written and never read, so the claim here that the cost was "visible
  // in the run rather than inferred" was false and the suites were inferring it from solver-call
  // counts, which also count rejected steps. With the outer stop active a step usually takes 2, and
  // the cap is only reached where the coupling is still moving.
  int64_t coupling_passes_total = 0;
  // STEPS ACCEPTED AT THE CAP. A step whose passes reach surface_water.coupling.iterations while
  // the exchange is still changing by more than surface_water.coupling.tolerance is accepted as it
  // stands. Until 2026-12-19 nothing counted them: the run log's pass total cannot tell "settled on
  // the last pass" from "stopped by the cap". Counted here with the largest last change at one
  // cell among them (m of water), and reported once at the end of the run.
  int64_t coupling_cap_steps      = 0;
  int64_t coupling_iterated_steps = 0;   // steps that took more than one pass: what the count is out of
  // model: fully_coupled: steps accepted at their first pass (its exchange within coupling_tolerance),
  // and the largest such pass-1 change at one cell (m of water). Reported at the end of the run.
  int64_t coupling_one_pass_steps = 0;
  double  coupling_one_pass_worst = 0.0;
  double  coupling_cap_worst      = 0.0;
  // THE LAG CHAIN. The iteration exists to retire the ONE-STEP LAG in the continuous coupling, so it
  // is only meaningful once there IS a lag. A run does not start with one: the carrier is zeroed at
  // startup, so step 0 consumes nothing and instead performs the one-time disposal of the initial
  // condition's surface water, and step 1's source IS that disposal, handed over late. Neither is a
  // lag, and iterating against them is iterating against an initialisation transient. This records
  // whether the PREVIOUS step consumed a delta; the step after that one is the first in the steady
  // lagged regime. See benchmark/FSM_COUPLING_ITERATION.md (AMENDMENT 17) for the measurements.
  // (2026-12-19: it now starts TRUE and records whether the step just taken LEFT the routing
  // anything to deliver, so the first step iterates; see take_step in WTM.cpp.)
  // (2026-12-25: under model: fully_coupled it decides nothing; the step's own first pass does. It is
  // still worked out, written to the restart file and read back, so the other routings are unchanged.)
  bool    coupling_prev_step_consumed_delta = true;
  double  runoff_ratio_uniform = -1.0;  // >=0: uniform runoff ratio everywhere; <0: read the runoff_ratio raster
  // surface_water.runoff_ratio_of: how the runoff ratio splits the rain (src/runoff_split.hpp). NO DEFAULT: required
  // whenever a runoff ratio acts (runoff_ratio_on), refused otherwise (Andy, 2026-12-26: "Making it required is
  // safer. Yes."). WITHOUT A RATIO it stays `surplus`, the mode under which no ratio changes nothing: no runoff in
  // either mode, the met share all of P in the fully coupled model (as `precipitation` with r = 0 would give), and the
  // sequentially coupled model's ET_eff tapering all of ET as before. Not written to full_config.yaml then.
  wtm::RunoffOf runoff_of = wtm::RunoffOf::surplus;
  // model: bvp (benchmark/BVP_DESIGN.md). The boundary-value problem (BVP), its lake levels prescribed: the groundwater
  // solved once with no storage, against lakes held at given levels. Read only under that model, and the section is
  // refused under the two time-stepping models. bvp_run is `model == "bvp"`, set where the section is read.
  //   bvp.lakes             raster:<path> | ground | spill | full, which cells are held, and at what level (design, sec. 3)
  //   bvp.solver            anderson | picard | newton (design, sec. 4)
  //   bvp.tolerance_share   the solve ends when no cell's equation asks for more than this share of the mean
  //                           recharge over the land, m of water per year (design, sec. 5)
  //   bvp.max_iterations    a solve that reaches it fails the run
  // THE TWO NUMBERS ARE PROPOSALS (2026-12-26), not measured choices: 1e-3 of the mean recharge, and PETSc's own cap
  // for Anderson.
  bool        bvp_run               = false;
  std::string bvp_lakes             = "ground";
  std::string bvp_lakes_raster;     // the path, under bvp.lakes: raster:<path>
  std::string bvp_solver            = "newton";   // Andy, 2026-12-26: Newton measured best on Minneopa (10-12 iterations; Anderson 282-474; Picard diverges)
  double      bvp_tolerance_share   = 1.0e-3;
  int32_t     bvp_max_iterations    = 10000;
  std::string initial_wt_path;          // run.initial_water_table: <path> -> load the starting WT from this file
  // The file the starting water table was actually read from, whichever way the run named it (a
  // transient run reads <region>_<time_start>_wtd; an equilibrium run a path or the starting_wt
  // layer). Empty when the run starts saturated. Not a config key. If the file carries the
  // model's state (src/restart.hpp) the run continues from it.
  std::string start_table_path;
  std::string verbosity = "normal";     // output.verbosity: quiet | normal | verbose (console/log chatter level)
  std::string output_directory;         // output.directory: parent dir; each run gets its own subdir below.
                                        //   Empty = legacy (outfile_prefix / run_log used as literal paths).
  std::string if_exists = "increment";  // output.if_exists: increment (run<NNN>_<ts>/) | overwrite | error

  double deltat          = std::numeric_limits<double>::signaling_NaN();
  double fdepth_a        = -1.;
  double fdepth_b        = -1.;
  double fdepth_fmin     = -1.;
  double southern_edge   = std::numeric_limits<double>::signaling_NaN();
  // total_time: the total simulated time to run. Parsed from an explicit unit ("500yr" or "1000s"); a bare
  // number is REJECTED (unlike report_interval), to avoid a steps-vs-seconds ambiguity. Must be an integer
  // multiple of report_seconds (the report span = report_steps*deltat), because the loop advances one whole
  // report at a time -- resolved to total_reports below. Replaces the old user-facing total_cycles concept.
  double  total_time    = std::numeric_limits<double>::signaling_NaN();  // seconds
  int32_t total_reports = -1;  // derived from total_time / report_seconds (validated to be an exact integer)
  int32_t save_nreport_interval = -1;  // save a raster every K reports. Default 1 + a LOUD warning if omitted.

  double cellsize_n_s_metres = std::numeric_limits<double>::signaling_NaN();
  int32_t cycles_done        = 0;
  // Cumulative solve accounting, reported alongside the budget so the run log carries the DENOMINATORS
  // a reader needs to turn any cumulative volume into a rate -- and, more importantly, so this holds
  // where it can be checked:
  //     NO cumulative quantity may be proportional to the SOLVE COUNT.
  //     Every one must be proportional to ELAPSED TIME, or be a difference of states.
  // Three separate bugs violated that (the adaptive controller resizing dt before the step was
  // accounted; column 9's missing rech_dt_scale; the infiltration-excess channel delivered at nominal-step
  // size per sub-step), and each showed up as a column tracking solves instead of time. With both
  // denominators in the file the violation is visible by inspection. Deliberately NOT accompanied by
  // derived rate columns: a rate computed from a wrong amount is wrong in the same proportion, so it
  // adds no checking power -- only the denominators do.
  // TRUE elapsed simulated time, accumulated from the ACCEPTED steps themselves. It must not be
  // derived as cycles_done * report_seconds: that assumes every cycle covers one report span, which
  // holds for the fixed-dt and adaptive loops but NOT for -wtm_dt_continuation, whose loop runs
  // report_steps STEPS at a dt it is free to grow. Measured: a 20-cycle continuation run at
  // deltat 9.09e+06 s covers 5.77 yr while the derived form claimed 20.000 yr.
  double  elapsed_time_s     = 0.0;
  // Simulated time at which the INFILTRATION EXCESS was last handed over. The amount to book is the
  // rate times the interval SINCE THEN -- not one step's worth -- because the handoff cadence differs
  // by configuration: with FillSpillMerge on it happens every accepted step, with FSM off only once
  // per report. Scaling by a single step's dt under-counted by the steps-per-report factor.
  double  runoff_booked_upto_s = 0.0;
  int64_t solves_done        = 0;  // accepted groundwater solves
  int64_t rejects_done       = 0;  // rejected + retried steps (adaptive / dt-continuation only)
  // Per-cycle change in WATER VOLUME (|S*Dwtd|, water per unit area -- a depth in metres, not m^3),
  // carried here purely so PrintValues can write it to the run log. The authoritative copies live in
  // AppCtx (last_cycle_dw_water / last_cycle_rms_water) and drive the equilibrium stop; these are set
  // from them in WTM.cpp immediately before PrintValues, in the same unconditional block, so they
  // cannot go one cycle stale the way the budget baseline once did.
  double last_cycle_dw_volume  = 0.0;   // max over land cells
  double last_cycle_rms_volume = 0.0;   // rms over land cells
  double infiltration_change = 0.;
  // Exact stored water volume at t=0, captured by CaptureInitialStoredVolume at the END of
  // initialise() -- before any stepping -- so the budget-closing diagnostic differences a storage
  // change over the SAME cycles the flux accumulators cover. It used to be taken on the first
  // PrintValues call, which is the end of cycle 0, so the first cycle's storage change was missing
  // from d_stored while its fluxes were present. See benchmark/WATER_BUDGET.md.
  double stored_volume_initial      = 0.;
  bool   have_stored_volume_initial = false;

  // Set for convenience within the code
  int32_t ncells_x = -1;
  int32_t ncells_y = -1;

  void print() const;
};

// Parse a simulated-time value ("500yr" / "1000s"; a bare number = years, with a warning) into seconds.
double parse_time_seconds(const std::string& v, const char* key);

// Validate a config ENUM. The schema check in parameters.cpp validates KEYS; this validates VALUES, which
// is the same defect one level down: `solver.method: pickard` used to fall through the bridge's if/else
// chain to the DEFAULT and report success, so a sweep over a misspelled solver silently compared Anderson
// with Anderson. Throws naming the key, the allowed values, and what was actually given.
const std::string& require_enum(const std::string& value, const char* key,
                                std::initializer_list<const char*> allowed);

// The keys that belong to ONE model (parameters.cpp): a key of one of the two time-stepping models, or the BVP's own
// section. A key absent from the table is taken by both time-stepping models. The BVP's keys are stated on their
// own (bvp_schema, parameters.cpp).
struct ModelKey {
  std::string model;     // fully_coupled | sequentially_coupled | bvp: the model that takes the key
  std::string instead;   // what to do about it under another model
};
const std::map<std::string, ModelKey>& model_keys();
// Does `model` (fully_coupled | sequentially_coupled | bvp) take this key (a full dotted path)? The validator and
// the writer of full_config.yaml both ask here.
bool key_in_model(const std::string& key, const std::string& model);

// Phase 2b: translate the CLI-flag-backed config sections (solver / dev / boundaries / equilibrium_stop /
// transmissivity background / parallel.threads_per_rank) into PETSc options + omp_set_num_threads. Call once,
// AFTER PetscInitialize and before the SNES is built. CLI flags override the config.
void apply_config_petsc_options(const std::string& config_file);

#endif
