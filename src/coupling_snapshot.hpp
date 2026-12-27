#pragma once
// #112 -- SNAPSHOT AND RESTORE FOR THE FSM<->RECHARGE COUPLING ITERATION.
//
// Iterating the coupling within a step means re-solving that step, which means UNDOING it first.
// This is structure B of benchmark/FSM_COUPLING_ITERATION.md: keep FillSpillMerge where it is and
// snapshot/restore at the WTM.cpp level, rather than pulling a rank-0 serial operation inside the
// distributed solver.
//
// WHY THIS FILE EXISTS SEPARATELY FROM WTM.cpp: so a unit test can reach it. The design names the
// risk exactly -- "the rollback surface is ours to get right, and a missed item is a SILENT MASS
// ERROR" -- and a post-commit rollback is precisely where defects #13, #14, #15, #17 and #41 lived.
//
// SCOPE OF THIS HEADER, stated so it is not mistaken for the whole rollback: the SCALARS only --
// the TEN arp.total_* accumulators, params.elapsed_time_s, the accepted-step record and deltat.
// The Vec state (starting_wtd, lake_stage, rech_vec) and the BDF2/TR-BDF2 history are a separate
// commit; they need PETSc objects and duplicate-and-copy rather than assignment.
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "ArrayPack.hpp"
#include "CreateSNES.hpp"
#include "parameters.hpp"

namespace wtm {

// THE ACCUMULATORS (kAccumulators of them), enumerated from src/ArrayPack.hpp rather than assumed -- the design said
// NINE and was wrong; see total_storage_change below. Adding another
// without adding it here is the silent-mass-error case; tests/../test_coupling_snapshot.cpp pins
// the count so that addition fails loudly instead.
struct CouplingSnapshot {
  static constexpr std::size_t kAccumulators = 16;   // +total_et_not_applied_in_local_water_deficit (2026-12-26)

  double total_recharge_direct    = 0;
  double total_runoff_to_surface  = 0;
  double total_infiltration_excess_debited = 0;
  double total_loss_to_ocean      = 0;
  double total_loss_to_ocean_gw   = 0;
  double total_shed_to_ocean      = 0;
  double total_loss_over_boundary = 0;
  double total_shed_over_boundary = 0;
  double total_ocean_outflow_gw   = 0;
  double total_boundary_inflow_gw = 0;
  double total_surface_removed    = 0;
  // Booked only after a step is accepted, so neither rollback meets it changed; carried for the reason
  // tests/lint_norms.sh gives: an accumulator left out of this list is the silent case.
  double total_removed_after_step = 0;
  double total_evap_removed       = 0;
  double total_et_not_applied_in_local_water_deficit  = 0;   // not water, but booked with the evaporation, so rolled back with it
  double total_solver_recharge    = 0;
  // THE TENTH, which the design's "enumerated from source, not assumed" list missed. It reads
  // like a derived quantity -- ArrayPack documents the identity it should satisfy -- but it is
  // ACCUMULATED independently (transient_groundwater.cpp:883 `+=`, :2442 `-=`), so restoring the
  // other nine does NOT restore it. Found by tests/lint_norms.sh on its first run.
  double total_storage_change     = 0;

  // THE PARAMETERS FIELDS THE STEP BODY MUTATES. There are exactly two, and that is enumerated
  // rather than believed: `params.<field> =/+=/++` appears in the solve (transient_groundwater.cpp)
  // and in couple_surface_and_recharge at precisely these two sites. Every other params mutation in
  // the tree is per-CYCLE (cycles_done, last_cycle_*), per-REPORT (infiltration_change, inside
  // PrintValues), initialisation, or one of the per-step COUNTERS that Amendment 6 decided are to
  // describe the accepted pass only. tests/lint_norms.sh pins this set.
  static constexpr std::size_t kParamsFields = 2;
  double elapsed_time_s = 0;   // params; advanced by transient_groundwater (:2475)
  // THE ELEVENTH SCALAR, and it was missed the same way the tenth was -- by not being an
  // `arp.total_*`, so the lint that caught the tenth could not see it. The coupling sets it to
  // elapsed_time_s (WTM.cpp:383) as the watermark for "runoff booked up to here", and the NEXT
  // coupling scales the runoff handoff by (elapsed_time_s - runoff_booked_upto_s) / params.deltat.
  // Leave it unrestored and a second pass computes interval = 0, falls through the `interval > 0`
  // guard to a scale of exactly 1.0, and hands FillSpillMerge a silently different amount of water.
  // Found by reading the coupling for a different reason, which is the argument for the new lint.
  double runoff_booked_upto_s = 0;
  double step_dt        = 0;   // user_context.step.*, the accepted-step record
  double step_from      = 0;
  double step_to        = 0;
  double deltat         = 0;   // user_context.deltat, the NEXT proposed step size
  // THE STEP-SIZE HISTORY THE SOLVE OVERWRITES ON EVERY ACCEPTED SOLVE (#139). An accepted solve ends by
  // recording "this step's dt is the next step's previous dt" (bdf2_prev_dt), that a history now exists
  // (bdf2_have_history), and its error estimate for the PI controller (dt_prev_est). A second coupling
  // pass re-solves the SAME step, so it must see the values the first pass saw. Left unrestored, pass 2
  // read omega = dt / bdf2_prev_dt = 1 whatever the true step ratio was: the BDF2 coefficients and the
  // history predictor were both evaluated at the wrong ratio, and after a shrink the predictor's
  // estimate differed between pass 1 (true ratio, accepted) and pass 2 (ratio 1, rejected), so the
  // step was shrunk and retried without end ("step failed after max retries").
  double bdf2_prev_dt      = 0;
  bool   bdf2_have_history = false;
  double dt_prev_est       = 0;

  // Capture the pre-solve state. Const in, value out: a snapshot that could mutate the model
  // would defeat its own purpose.
  static CouplingSnapshot capture(const Parameters& params, const ArrayPack& arp, const AppCtx& uc) {
    CouplingSnapshot s;
    s.total_recharge_direct    = arp.total_recharge_direct;
    s.total_runoff_to_surface  = arp.total_runoff_to_surface;
    s.total_infiltration_excess_debited = arp.total_infiltration_excess_debited;
    s.total_loss_to_ocean      = arp.total_loss_to_ocean;
    s.total_loss_to_ocean_gw   = arp.total_loss_to_ocean_gw;
    s.total_shed_to_ocean      = arp.total_shed_to_ocean;
    s.total_loss_over_boundary = arp.total_loss_over_boundary;
    s.total_shed_over_boundary = arp.total_shed_over_boundary;
    s.total_ocean_outflow_gw   = arp.total_ocean_outflow_gw;
    s.total_boundary_inflow_gw = arp.total_boundary_inflow_gw;
    s.total_surface_removed    = arp.total_surface_removed;
    s.total_removed_after_step = arp.total_removed_after_step;
    s.total_evap_removed       = arp.total_evap_removed;
    s.total_et_not_applied_in_local_water_deficit  = arp.total_et_not_applied_in_local_water_deficit;
    s.total_solver_recharge    = arp.total_solver_recharge;
    s.total_storage_change     = arp.total_storage_change;
    s.elapsed_time_s           = params.elapsed_time_s;
    s.runoff_booked_upto_s     = params.runoff_booked_upto_s;
    s.step_dt                  = uc.step.dt;
    s.step_from                = uc.step.elapsed_from;
    s.step_to                  = uc.step.elapsed_to;
    s.deltat                   = uc.deltat;
    s.bdf2_prev_dt             = uc.bdf2_prev_dt;
    s.bdf2_have_history        = uc.bdf2_have_history;
    s.dt_prev_est              = uc.dt_prev_est;
    return s;
  }

  // Put it all back, EXACTLY. These are plain doubles, so restoration is bit-for-bit by
  // construction -- no tolerance is involved and none should be introduced.
  void restore(Parameters& params, ArrayPack& arp, AppCtx& uc) const {
    restore_accumulators(arp);
    params.elapsed_time_s        = elapsed_time_s;
    params.runoff_booked_upto_s  = runoff_booked_upto_s;
    uc.step.dt                   = step_dt;
    uc.step.elapsed_from         = step_from;
    uc.step.elapsed_to           = step_to;
    uc.deltat                    = deltat;
    uc.bdf2_prev_dt              = bdf2_prev_dt;
    uc.bdf2_have_history         = bdf2_have_history;
    uc.dt_prev_est               = dt_prev_est;
  }

  // THE ACCUMULATORS ALONE, and nothing else. The REJECT path needs exactly this: a rejected
  // step must leave no booking behind, but it must keep the shrunk deltat the solve just chose, and
  // the clock and the accepted-step record were never advanced by a rejected solve. The adaptive and
  // continuation loops used to restore only TWO accumulators by hand (recharge_direct, loss_to_ocean_gw)
  // -- the two the pre-solve code booked when that list was written. The recharge build later began
  // booking two more, infiltration_excess_debited and (#137) evap_removed, and the hand list did not
  // follow, so every rejected attempt left its debit and its ET_eff booked and the retry booked them
  // again. One enumeration, shared with the coupling rollback, so a twelfth accumulator cannot be
  // missed in one place and caught in the other.
  void restore_accumulators(ArrayPack& arp) const {
    arp.total_recharge_direct    = total_recharge_direct;
    arp.total_runoff_to_surface  = total_runoff_to_surface;
    arp.total_infiltration_excess_debited = total_infiltration_excess_debited;
    arp.total_loss_to_ocean      = total_loss_to_ocean;
    arp.total_loss_to_ocean_gw   = total_loss_to_ocean_gw;
    arp.total_shed_to_ocean      = total_shed_to_ocean;
    arp.total_loss_over_boundary = total_loss_over_boundary;
    arp.total_shed_over_boundary = total_shed_over_boundary;
    arp.total_ocean_outflow_gw   = total_ocean_outflow_gw;
    arp.total_boundary_inflow_gw = total_boundary_inflow_gw;
    arp.total_surface_removed    = total_surface_removed;
    arp.total_removed_after_step = total_removed_after_step;
    arp.total_evap_removed       = total_evap_removed;
    arp.total_et_not_applied_in_local_water_deficit  = total_et_not_applied_in_local_water_deficit;
    arp.total_solver_recharge    = total_solver_recharge;
    arp.total_storage_change     = total_storage_change;
  }
};

}  // namespace wtm

// ---------------------------------------------------------------------------------------------
// THE VEC HALF OF THE ROLLBACK -- MEASUREMENT FIRST, not a guess.
//
// The scalars above could be enumerated MECHANICALLY: `double total_*` is a syntactic signature, so
// tests/lint_norms.sh pins the set and caught a tenth accumulator the design had missed. THE VECS
// HAVE NO SUCH SIGNATURE. They are written through the layout's views
// (`layout.write_own(user_context.rech_vec)`, then `rech[c] = ...`), not through PETSc calls, so no
// grep can list which ones a step mutates.
//
// The design says "3 arrays + BDF2 history". AppCtx holds 39. Since the design's scalar list was
// already wrong by one, its Vec list is not something to build a silent-mass-error surface on.
//
// So: capture ALL of them, run a step, and ask which actually CHANGED. The answer is a measured
// list, prunable with evidence -- the same discipline as sweeping a tolerance instead of assuming
// it. Over-capturing is safe here (restoring an unchanged Vec is a no-op); under-capturing loses
// water silently, which is the asymmetry that decides the default.
#define WTM_APPCTX_VEC_LIST(X) \
  X(b) \
  X(coupling_handoff) \
  X(et_eff_vec) \
  X(evap_vec) \
  X(exfiltration_vec) \
  X(fdepth_local) \
  X(fdepth_vec) \
  X(fsm_delta_vec) \
  X(ksat_local) \
  X(ksat_vec) \
  X(lake_stage) \
  X(mask) \
  X(cover_local) \
  X(open_water_evap_vec) \
  X(picard_r) \
  X(porosity_vec) \
  X(precip_vec) \
  X(rech_source) \
  X(rech_vec) \
  X(infiltration_excess_dist_vec) \
  X(runoff_ratio_vec) \
  X(saturation_excess_dist_vec) \
  X(starting_wtd) \
  X(starting_wtd_local) \
  X(starting_wtd_prev) \
  X(T_local) \
  X(topo_local) \
  X(topo_vec) \
  X(tr_exfil_stage1) \
  X(tr_expl) \
  X(tr_fwork) \
  X(tr_head_old) \
  X(tr_ygamma) \
  X(vol_prev_x) \
  X(wtd_global) \
  X(x)

namespace wtm {

// Capture-and-compare only. NO restore: this exists to MEASURE which Vecs a step touches, so the
// rollback can carry the measured set rather than a judged one. Restore lands once the list is known.
struct CouplingVecProbe {
  std::vector<std::pair<const char*, Vec>> saved;

  void capture(const AppCtx& uc) {
    destroy();
#define X(name) if (uc.name) { Vec d; VecDuplicate(uc.name, &d); VecCopy(uc.name, d); saved.emplace_back(#name, d); }
    WTM_APPCTX_VEC_LIST(X)
#undef X
  }

  // Names of the Vecs that differ from the capture, MATCHED BY NAME -- never by position.
  //
  // POSITION-MATCHING IS A SEGV, and it is what the first version of this did. A STEP CREATES VECS:
  // tr_head_old, vol_prev_x, tr_exfil_stage1 and tr_fwork are allocated lazily on first use
  // (transient_groundwater.cpp:732, :1004, :1876, :1877), so a capture taken before the solve held
  // 33 entries while 37 were live at compare time, and saved[k] walked off the end. Measured on
  // fsm_cascade: "captured=33 live=37 appeared: tr_exfil_stage1 tr_fwork tr_head_old vol_prev_x".
  //
  // The lifetime cases are reported SEPARATELY from the value case because the rollback must do
  // something different with each. A Vec that did not exist before the step has no pre-image to
  // copy back; undoing its creation means DESTROYING it. Folding that into "changed" would name
  // the right Vec and imply the wrong repair.
  //
  // Exact: a step that touches a Vec and puts it back bit-for-bit is correctly reported as
  // untouched, which is what the rollback cares about.
  std::vector<std::string> changed(const AppCtx& uc) const {
    std::vector<std::string> out;
    auto captured_as = [&](const char* nm) -> Vec {
      for (const auto& p : saved)
        if (std::string(p.first) == nm) return p.second;
      return nullptr;
    };
#define X(name) { Vec pre = captured_as(#name); \
      if (uc.name && !pre) out.emplace_back(std::string(#name) + " [CREATED]"); \
      else if (!uc.name && pre) out.emplace_back(std::string(#name) + " [DESTROYED]"); \
      else if (uc.name && pre) { PetscBool eq = PETSC_FALSE; VecEqual(uc.name, pre, &eq); \
                                 if (!eq) out.emplace_back(#name); } }
    WTM_APPCTX_VEC_LIST(X)
#undef X
    return out;
  }

  void destroy() {
    for (auto& p : saved) VecDestroy(&p.second);
    saved.clear();
  }
  ~CouplingVecProbe() { destroy(); }
};

}  // namespace wtm


// ---------------------------------------------------------------------------------------------
// THE ROLLBACK ITSELF: the MEASURED SET, copied -- plus a RUNTIME CHECK on everything else.
//
// Andy chose this shape (2026-09-23) over "capture the measured set" and "capture all 39". The
// measured set alone is smaller but breaks SILENTLY when a new integrator appears, and unlike the
// scalars there is no syntactic signature a lint could pin. Capturing all 39 cannot go stale but
// costs ~120 MB at Esquibel's 384,703 cells, linear in the grid. This carries the measured set and
// lets the RUN verify the enumeration, so a stale list fails loudly instead of losing water.
//
// THE CHECK USES FINGERPRINTS, NOT COPIES -- my choice, and it is the only way the shape makes
// sense: holding copies of the other 21 to compare against would cost exactly the memory the choice
// was made to avoid. Three norms per Vec (1, 2, infinity) is 3 doubles instead of a grid. WHAT THAT
// GIVES UP, stated rather than glossed: a mutation that preserves all three norms is invisible to
// it -- a permutation of entries between ranks, or a sign flip on a symmetric field. It is a
// tripwire for "this Vec is not inert after all", not a proof of equality.
//
// THE SET IS THE 18 MEASURED IN AMENDMENT 5, over seven arms on one fixture. It is a LOWER BOUND
// (see `ar_best_x` there: a Vec of the Anderson restart, removed 2026-12-26, which was enabled and never
// fired), which is exactly why the check exists.
//
// WHAT THIS DOES NOT COVER, so the check is not read as broader than it is: rank-0 ArrayPack
// ARRAYS. The coupling writes five -- arp.wtd, arp.runoff, arp.rech, arp.wtd_mid and
// arp.infiltration_excess_nominal -- and none is copied or fingerprinted here. Each is believed safe because it
// is REDERIVED from state that is restored (wtd re-gathered from starting_wtd, runoff zeroed and
// re-armed every coupling, rech recomputed from precip/evap), but that is an argument rather than a
// measurement, and the evidence is only indirect: iterations 1/2/3 agree bit-for-bit and the exact
// budget holds at ~1e-11 relative. OPEN GAP, recorded in AMENDMENT 7. The fix is this same
// fingerprint shape applied to those five, and it is cheap because they are serial rank-0 arrays.
//
// FOUR OF THE 18 ARE PROVABLY SCRATCH and are captured anyway. tr_head_old is refilled from
// starting_wtd + topo over the whole owned range on every call (transient_groundwater.cpp:732-740);
// vol_prev_x is reset at it == 0 of each solve (:1004-1005); tr_fwork and tr_exfil_stage1 are
// written by SNESComputeFunction and VecCopy before they are read (:1876-1879). Their pre-step
// contents cannot matter. Capturing them is 4 grid vectors of 18 -- and the asymmetry that decides
// every question in this file says a wrong prune loses water silently while a wasted copy costs
// memory and says so. Prune them only with a measurement, never with this paragraph.
// coupling_handoff is in the list below for the REJECT path. It is ASSIGNED at the end of every pass,
// so restoring it at the top of the next pass is harmless -- it is overwritten moments later. But a
// rejected step DID NOT HAPPEN, and the reject path does a full restore, so the increment that step
// computed must not be handed to the retry. Without it a rejected step leaves a stale handoff behind.
// (The prose lives here rather than inside the macro: a // comment between \-continued lines would
// swallow the continuation.)
#define WTM_COUPLING_ROLLBACK_LIST(X) \
  X(coupling_handoff) \
  X(exfiltration_vec) \
  X(fsm_delta_vec) \
  X(lake_stage) \
  X(picard_r) \
  X(rech_vec) \
  X(saturation_excess_dist_vec) \
  X(starting_wtd) \
  X(starting_wtd_local) \
  X(starting_wtd_prev) \
  X(T_local) \
  X(tr_exfil_stage1) \
  X(tr_expl) \
  X(tr_fwork) \
  X(tr_head_old) \
  X(tr_ygamma) \
  X(vol_prev_x) \
  X(wtd_global) \
  X(x)

// THE COUPLING'S ITERATE, outside the rollback set ON PURPOSE: the recharge grid that a pass hands to the next, and the
// two levels recorded beside it (the ET and the infiltration excess it has subtracted), which are assigned with it. A
// pass must keep them, and a rejected step's retry builds all three anew. They MOVE at every pass by design, so the
// fingerprint check leaves them alone, by name and here; anything else outside the set that moves is still reported.
//
// Until 2026-12-25 the check needed no such list, for a bad reason: the model wrote these through arrays checked out for
// the whole run, PETSc keeps a vector's norms until an array is given back, and so the "after" fingerprint was the
// "before" one read again. The check could not see any vector written that way. Views are now given back where they are
// used, and it can.
#define WTM_COUPLING_ITERATE_LIST(X) \
  X(rech_source) \
  X(et_eff_vec) \
  X(infiltration_excess_dist_vec)

// THE THIRD CATEGORY: rank-0 ArrayPack ARRAYS. Neither PETSc Vecs nor scalars, so neither of the
// mechanisms above can see them -- and the coupling WRITES five. Enumerated from the source rather
// than judged (couple_surface_and_recharge, and gather_wtd_to_all which it calls):
//
//   arp.wtd                          written by the gather (transient_groundwater.cpp:2513)
//   arp.wtd_mid                      `arp.wtd_mid = arp.wtd`, the pre-FSM table
//   arp.runoff                       `.setAll(0)` then `+= routed`
//   arp.rech                         recomputed from precip/evap, then the infiltration excess subtracted
//   arp.infiltration_excess_nominal  `= rr`, the share the serial recharge path reads
//
// FOUR OF THE FIVE ARE REDERIVED BEFORE THEY ARE READ; THE FIFTH IS NOT. That was settled by
// MEASUREMENT, not argument: each array was filled with NaN immediately after the rollback and the
// run compared against a clean one. Filling wtd, wtd_mid, rech or infiltration_excess_nominal changed the answer by
// 0.000e+00 -- every read of them is preceded by a write. Filling arp.runoff moved the answer by 4.000 m, the entire
// depth of the fixture's lake.
//
// arp.runoff IS STEP STATE, and the reason is an ordering: the coupling ACCUMULATES into it
// (`arp.runoff(i,j) += routed`, in the exfiltration gather) BEFORE it zeroes it and re-arms it for
// the next step. So its pre-step contents are read, and a second pass that inherits the re-armed
// value from the first is reading the NEXT step's carrier. It is therefore restored -- see
// rank0_runoff below -- and the other four are not.
//
// THE EXEMPTION FOR THE OTHER FOUR IS EARNED BY THAT MEASUREMENT and by nothing else. Re-run the
// poison experiment before trusting it against changed code; the design doc records the method.
//
// A FINGERPRINT CHECK WAS TRIED HERE FIRST AND REMOVED. Comparing each array before and after the
// step reported wtd and wtd_mid -- both harmless -- and stayed SILENT on arp.runoff, the one that
// mattered, because the step can leave it with the same sum, sum of squares and max|.| it started
// with. Two false alarms every run and a miss on the real defect is worse than no check: it trains
// the reader to scroll past the line that matters.
//
// A SIXTH, A SCALAR, 2026-12-24: arp.water_in_transit, what the leveling of the table of record sent over a sill
// (ArrayPack.hpp). It is ASSIGNED with arp.wtd at every leveling, so every coupling call writes the two together,
// and its readers are PrintValues and write_snapshot, after the report's last accepted pass. Not restored, like
// arp.wtd, and that is MEASURED (2026-12-24, job 11076037, a throwaway build): filled with NaN after every
// rollback (the pass restore, the reject restore in take_step, the adaptive and ramp loops' restores), the run
// logs stayed byte for byte the clean build's on four arms (37 to 313 coupling passes, 3 rejected steps); filled
// with NaN after each accepted step instead, every row read NaN. Re-run it against a changed pass loop.
#define WTM_COUPLING_RANK0_LIST(X) \
  X(wtd) \
  X(wtd_mid) \
  X(runoff) \
  X(rech) \
  X(infiltration_excess_nominal) \
  X(water_in_transit)

namespace wtm {

struct CouplingVecSnapshot {
  static constexpr std::size_t kRollbackVecs = 19;   // +coupling_handoff (2026-10-02)

  std::vector<std::pair<const char*, Vec>> saved;   // full copies: the measured set
  // name -> {1-norm, 2-norm, inf-norm} for every Vec OUTSIDE the measured set, but for the iterate.
  std::vector<std::pair<const char*, std::array<double, 3>>> outside;

  static std::array<double, 3> fingerprint(Vec v) {
    std::array<double, 3> f{};
    VecNorm(v, NORM_1, &f[0]);
    VecNorm(v, NORM_2, &f[1]);
    VecNorm(v, NORM_INFINITY, &f[2]);
    return f;
  }

  // arp.runoff, copied. ONE rank-0 array, because one is what the poison measurement showed is
  // read before it is rewritten. A plain vector rather than a DoubleField so the snapshot owns its storage.
  std::vector<double> rank0_runoff;
  bool                rank0_runoff_held = false;

  void capture(const AppCtx& uc) { capture(uc, nullptr); }

  void capture(const AppCtx& uc, const ArrayPack* arp) {
    destroy();
#define X(name) if (uc.name) { Vec d; VecDuplicate(uc.name, &d); VecCopy(uc.name, d); saved.emplace_back(#name, d); }
    WTM_COUPLING_ROLLBACK_LIST(X)
#undef X
#define X(name) if (uc.name && !in_rollback_set(#name) && !in_iterate(#name)) outside.emplace_back(#name, fingerprint(uc.name));
    WTM_APPCTX_VEC_LIST(X)
#undef X
    if (arp && arp->runoff.size()) {
      rank0_runoff.assign(arp->runoff.size(), 0.0);
      for (std::size_t i = 0; i < arp->runoff.size(); ++i) rank0_runoff[i] = arp->runoff(i);
      rank0_runoff_held = true;
    }
  }

  // Put arp.runoff back. Rank-0 only by nature: on every other rank the array is empty and this is
  // a no-op, which is why it is guarded on size rather than on the rank id.
  void restore_rank0(ArrayPack& arp) const {
    if (!rank0_runoff_held || arp.runoff.size() != rank0_runoff.size()) return;
    for (std::size_t i = 0; i < rank0_runoff.size(); ++i) arp.runoff(i) = rank0_runoff[i];
  }

  // Put the measured set back, bit-for-bit. Matched by NAME, for the reason changed() is: a step
  // CREATES Vecs, so positions do not line up across a step.
  void restore(AppCtx& uc) const { restore_except(uc, nullptr); }

  // RESTORE EVERYTHING EXCEPT THE ITERATION VARIABLE -- what a coupling pass actually needs.
  //
  // A rollback that put rech_source back would restore the very quantity the iteration is solving
  // for, and the loop could never move: pass k+1 would re-solve against pass k's INPUT rather than
  // its OUTPUT. So the one carrier FillSpillMerge writes for the next step is kept, and everything
  // else is undone. That is the fixed-point iteration written out:
  //
  //     Phi(w) = G(w_n, F(w))   -- restore the state, keep F(w).
  //
  // rech_vec is deliberately NOT kept, and the opposite is tempting. Its post-step value is the
  // recharge for step n+1, computed from the POST-step water table; a re-solve of step n must use
  // step n's own recharge, which the previous step's coupling set. The final accepted pass
  // recomputes the next step's value regardless, so restoring costs nothing -- while keeping it
  // would advance the forcing by one step inside the iteration. See AMENDMENT 6.
  // NO EXCLUSION IS NEEDED, and that is the point. The coupling iteration's iterate is the recharge
  // grid (rech_source), which updates in place as `recharge - skim + FSM`; it is NOT a member of
  // WTM_COUPLING_ROLLBACK_LIST, so a plain restore() already leaves it alone. The old
  // restore_keeping_fsm_delta() existed to spare a separate FSM carrier that WAS in the list and WAS
  // part of the solver's source. With one recharge grid there is nothing to spare, so the exclusion
  // mechanism is gone rather than re-pointed -- an exclusion naming a non-member would be a silent
  // no-op, which is worse than no exclusion at all.
  //
  // ONE MEMBER IS KEPT BETWEEN PASSES, through restore_except below: lake_stage, the active set's
  // ceiling. The previous pass's FillSpillMerge wrote this step's lake surface into it, and the
  // re-solve must be allowed to fill the lake to that surface. It is a member, so naming it is not
  // a no-op, and it must stay one: a REJECTED step restores it with everything else.

  void restore_except(AppCtx& uc, const char* keep) const {
#define X(name) if (uc.name && !(keep && std::string(keep) == #name)) { \
      for (const auto& p : saved) if (std::string(p.first) == #name) { VecCopy(p.second, uc.name); break; } }
    WTM_COUPLING_ROLLBACK_LIST(X)
#undef X
  }

  // THE RUNTIME CHECK. Empty means the enumeration still holds for this run. Anything here is a
  // rollback that would have been incomplete -- report it loudly; do not filter it.
  std::vector<std::string> unrestorable(const AppCtx& uc) const { return unrestorable(uc, nullptr); }

  std::vector<std::string> unrestorable(const AppCtx& uc, const ArrayPack* arp) const {
    std::vector<std::string> out;
    // (a) a Vec outside the measured set whose fingerprint moved: the set is too small for this run.
#define X(name) if (uc.name && !in_rollback_set(#name)) { \
      for (const auto& p : outside) if (std::string(p.first) == #name) { \
        const auto now = fingerprint(uc.name); \
        if (now != p.second) out.emplace_back(std::string(#name) + " moved but is OUTSIDE the rollback set"); \
        break; } }
    WTM_APPCTX_VEC_LIST(X)
#undef X
    (void)arp;   // rank-0 arrays are settled by the poison measurement, not by a per-run check
    // (b) a Vec in the set that did not exist at capture. Today all four such Vecs are scratch
    // (see the header note), so this is a NOTICE rather than a defect -- but a future one might be
    // history, and then restoring nothing into it would be the silent case. So it is reported.
#define X(name) if (uc.name) { bool had = false; \
      for (const auto& p : saved) if (std::string(p.first) == #name) { had = true; break; } \
      if (!had) out.emplace_back(std::string(#name) + " was CREATED during the step; nothing to restore"); }
    WTM_COUPLING_ROLLBACK_LIST(X)
#undef X
    return out;
  }

  static bool in_rollback_set(const char* nm) {
#define X(name) if (std::string(nm) == #name) return true;
    WTM_COUPLING_ROLLBACK_LIST(X)
#undef X
    return false;
  }

  static bool in_iterate(const char* nm) {
#define X(name) if (std::string(nm) == #name) return true;
    WTM_COUPLING_ITERATE_LIST(X)
#undef X
    return false;
  }

  void destroy() {
    for (auto& p : saved) VecDestroy(&p.second);
    saved.clear();
    outside.clear();
    rank0_runoff.clear();
    rank0_runoff_held = false;
  }
  ~CouplingVecSnapshot() { destroy(); }
};

}  // namespace wtm
