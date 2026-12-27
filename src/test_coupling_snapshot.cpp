// Unit tests for the #112 coupling-iteration rollback (src/coupling_snapshot.hpp).
//
// WHAT THIS DEFENDS. Iterating the FSM<->recharge coupling means re-solving a step, which means
// undoing it. benchmark/FSM_COUPLING_ITERATION.md names the risk in one line -- "a missed item is a
// SILENT MASS ERROR" -- and a post-commit rollback is exactly where defects #13, #14, #15, #17 and
// #41 lived. A rollback that restores eight of nine accumulators loses water without saying so.
//
// WHY THE TEST IS NOT VACUOUS. The field list below is written from src/ArrayPack.hpp, NOT from
// CouplingSnapshot. If a field is absent from capture()/restore(), the round-trip leaves the SECOND
// perturbation in place and the assertion fires. A test that enumerated the snapshot's own members
// would pass with a field missing from both -- which is the trap this repo has hit six ways
// (tests/ASSERTION_HEALTH.md).
//
// THE TENTH ACCUMULATOR is the failure this cannot catch on its own: a field added to ArrayPack and
// to neither the snapshot nor this list. tests/lint_norms.sh pins that separately by comparing the
// `double total_*` sets in the two headers.
//
// Pure scalar math (no MPI); compiled into test_dmda.x. doctest's main lives in test_dmda_gather.cpp.
#include <set>
#include <string>
#include "doctest.h"
#include "coupling_snapshot.hpp"

TEST_CASE("coupling snapshot: every scalar round-trips EXACTLY") {
  Parameters params;
  ArrayPack  arp;
  AppCtx     uc;

  // FIRST perturbation -- the state we must get back. Distinct values so a cross-wired field
  // (restoring evap into surface_removed, say) is caught as well as a missing one.
  arp.total_recharge_direct    = 1.5;
  arp.total_runoff_to_surface  = 2.5;
  arp.total_infiltration_excess_debited = 2.25;
  arp.total_loss_to_ocean      = 3.5;
  arp.total_loss_to_ocean_gw   = 4.5;
  arp.total_shed_to_ocean      = 4.75;
  arp.total_loss_over_boundary = 4.8;
  arp.total_shed_over_boundary = 4.9;
  arp.total_ocean_outflow_gw   = 5.5;
  arp.total_boundary_inflow_gw = 6.5;
  arp.total_surface_removed    = 7.5;
  arp.total_removed_after_step = 7.75;
  arp.total_evap_removed       = 8.5;
  arp.total_et_not_applied_in_local_water_deficit  = 8.75;
  arp.total_solver_recharge    = 9.5;
  arp.total_storage_change     = 9.75;
  params.elapsed_time_s        = 10.5;
  params.runoff_booked_upto_s  = 10.25;   // the ELEVENTH scalar: the runoff-handoff watermark
  uc.step.dt                   = 11.5;
  uc.step.elapsed_from         = 12.5;
  uc.step.elapsed_to           = 13.5;
  uc.deltat                    = 14.5;
  uc.bdf2_prev_dt              = 15.5;   // the step-size history an accepted solve overwrites (#139)
  uc.bdf2_have_history         = true;
  uc.dt_prev_est               = 16.5;

  const auto snap = wtm::CouplingSnapshot::capture(params, arp, uc);

  // SECOND perturbation -- stands in for "the step ran". Every field moves, so a field the
  // snapshot does not carry is left holding this value instead of the first one.
  arp.total_recharge_direct    = -1.0;
  arp.total_runoff_to_surface  = -2.0;
  arp.total_infiltration_excess_debited = -2.75;
  arp.total_loss_to_ocean      = -3.0;
  arp.total_loss_to_ocean_gw   = -4.0;
  arp.total_shed_to_ocean      = -4.0;
  arp.total_loss_over_boundary = -4.1;
  arp.total_shed_over_boundary = -4.2;
  arp.total_ocean_outflow_gw   = -5.0;
  arp.total_boundary_inflow_gw = -6.0;
  arp.total_surface_removed    = -7.0;
  arp.total_removed_after_step = -7.25;
  arp.total_evap_removed       = -8.0;
  arp.total_et_not_applied_in_local_water_deficit  = -8.25;
  arp.total_solver_recharge    = -9.0;
  arp.total_storage_change     = -9.25;
  params.elapsed_time_s        = -10.0;
  params.runoff_booked_upto_s  = -10.25;
  uc.step.dt                   = -11.0;
  uc.step.elapsed_from         = -12.0;
  uc.step.elapsed_to           = -13.0;
  uc.deltat                    = -14.0;
  uc.bdf2_prev_dt              = -15.0;
  uc.bdf2_have_history         = false;
  uc.dt_prev_est               = -16.0;

  snap.restore(params, arp, uc);

  // EXACT equality, not doctest::Approx. These are copies of doubles; a tolerance here would hide
  // precisely the kind of partial restore this test exists to catch.
  CHECK(arp.total_recharge_direct    == 1.5);
  CHECK(arp.total_runoff_to_surface  == 2.5);
  CHECK(arp.total_infiltration_excess_debited == 2.25);
  CHECK(arp.total_loss_to_ocean      == 3.5);
  CHECK(arp.total_loss_to_ocean_gw   == 4.5);
  CHECK(arp.total_shed_to_ocean      == 4.75);
  CHECK(arp.total_loss_over_boundary == 4.8);
  CHECK(arp.total_shed_over_boundary == 4.9);
  CHECK(arp.total_ocean_outflow_gw   == 5.5);
  CHECK(arp.total_boundary_inflow_gw == 6.5);
  CHECK(arp.total_surface_removed    == 7.5);
  CHECK(arp.total_removed_after_step == 7.75);
  CHECK(arp.total_evap_removed       == 8.5);
  CHECK(arp.total_et_not_applied_in_local_water_deficit  == 8.75);
  CHECK(arp.total_solver_recharge    == 9.5);
  CHECK(arp.total_storage_change     == 9.75);
  CHECK(params.elapsed_time_s        == 10.5);
  CHECK(params.runoff_booked_upto_s  == 10.25);
  CHECK(uc.step.dt                   == 11.5);
  CHECK(uc.step.elapsed_from         == 12.5);
  CHECK(uc.step.elapsed_to           == 13.5);
  CHECK(uc.deltat                    == 14.5);
  CHECK(uc.bdf2_prev_dt              == 15.5);
  CHECK(uc.bdf2_have_history         == true);
  CHECK(uc.dt_prev_est               == 16.5);
}

TEST_CASE("coupling snapshot: capture does not mutate the model") {
  Parameters params;
  ArrayPack  arp;
  AppCtx     uc;
  arp.total_solver_recharge = 42.0;
  params.elapsed_time_s     = 7.0;

  const auto snap = wtm::CouplingSnapshot::capture(params, arp, uc);
  (void)snap;

  CHECK(arp.total_solver_recharge == 42.0);
  CHECK(params.elapsed_time_s     == 7.0);
}

TEST_CASE("coupling snapshot: the Parameters-field count is pinned at two") {
  // The step body mutates exactly two params fields -- elapsed_time_s in the solve and
  // runoff_booked_upto_s in the coupling. tests/lint_norms.sh derives that set from the source and
  // compares it against this header, so a third appearing without a snapshot entry fails there.
  CHECK(wtm::CouplingSnapshot::kParamsFields == 2);
}

TEST_CASE("coupling snapshot: the accumulator count is pinned at ten") {
  // Not a tautology: tests/lint_norms.sh checks this constant against the number of `double total_*`
  // declarations in ArrayPack.hpp, so raising one without the other fails there. The constant is
  // here so the two places that must agree are both in the build.
  CHECK(wtm::CouplingSnapshot::kAccumulators == 16);   // 16 since total_et_not_applied_in_local_water_deficit (2026-12-26)
}

// ---------------------------------------------------------------------------------------------
// THE PROBE'S OTHER FAILURE MODE, and it took down a real run before it was understood: A STEP
// CREATES VECS. tr_head_old, vol_prev_x, tr_exfil_stage1 and tr_fwork are allocated lazily on
// first use (transient_groundwater.cpp:732, :1004, :1876, :1877), so a capture taken before the
// solve holds FEWER entries than are live afterwards -- measured on fsm_cascade as
// "captured=33 live=37". The original changed() walked saved[k] by POSITION and read off the end:
// SEGV, which the suite reported only as "RUN FAILED", exit 2. It was mislabelled for a day as the
// probe perturbing the run; it was never a perturbation, it was a crash.
//
// These three cases pin the name-matched behaviour. WHAT EACH ONE IS WORTH, checked by reverting
// changed() to position-matching and running them (not assumed -- the first guess was wrong):
//   CREATED   -- SIGSEGV. The crash case, and the one that took down fsm_cascade.
//   DESTROYED -- does NOT crash: it reports "x" instead of "tr_fwork [DESTROYED]", comparing x
//                against tr_fwork's saved copy. A SILENT WRONG ANSWER, which is the worse failure:
//                it would have named an innocent Vec for the rollback and omitted a guilty one.
//   VALUE     -- PASSES under the old implementation too. It is a CHARACTERISATION test, not a
//                regression test, and is kept as the ordinary case the other two must not swamp.
//                Saying so here rather than letting it pose as a third guard.
TEST_CASE("coupling vec probe: a Vec CREATED during the step is named, not walked past") {
  AppCtx uc;
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.x);
  VecSet(uc.x, 1.0);

  wtm::CouplingVecProbe probe;
  probe.capture(uc);   // one entry: x

  // "the step ran", and it created a history vector the capture never saw.
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.tr_head_old);
  VecSet(uc.tr_head_old, 7.0);

  const auto ch = probe.changed(uc);
  REQUIRE(ch.size() == 1);
  CHECK(ch[0] == "tr_head_old [CREATED]");

  VecDestroy(&uc.x);
  VecDestroy(&uc.tr_head_old);
}

TEST_CASE("coupling vec probe: a Vec DESTROYED during the step is named separately") {
  // The mirror case. It matters because the rollback's repair differs: a created Vec is undone by
  // DESTROYING it, a destroyed one by recreating it, and neither is a VecCopy.
  AppCtx uc;
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.x);
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.tr_fwork);
  VecSet(uc.x, 1.0);
  VecSet(uc.tr_fwork, 2.0);

  wtm::CouplingVecProbe probe;
  probe.capture(uc);   // two entries
  VecDestroy(&uc.tr_fwork);
  uc.tr_fwork = nullptr;

  const auto ch = probe.changed(uc);
  REQUIRE(ch.size() == 1);
  CHECK(ch[0] == "tr_fwork [DESTROYED]");

  VecDestroy(&uc.x);
}

TEST_CASE("coupling vec probe: a changed VALUE is named bare, and an untouched one is silent") {
  // The ordinary case, and the one that must not be swamped by the lifetime cases. Also pins the
  // exactness the rollback depends on: a Vec written and restored bit-for-bit reads as untouched.
  AppCtx uc;
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.x);
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.lake_stage);
  VecSet(uc.x, 1.0);
  VecSet(uc.lake_stage, 5.0);

  wtm::CouplingVecProbe probe;
  probe.capture(uc);

  VecSet(uc.lake_stage, 6.0);          // moved
  VecSet(uc.x, 2.0); VecSet(uc.x, 1.0);  // written, then put back exactly

  const auto ch = probe.changed(uc);
  REQUIRE(ch.size() == 1);
  CHECK(ch[0] == "lake_stage");

  VecDestroy(&uc.x);
  VecDestroy(&uc.lake_stage);
}

// ---------------------------------------------------------------------------------------------
// THE VEC ROLLBACK (CouplingVecSnapshot): the measured set is COPIED, everything else is
// FINGERPRINTED and checked. These pin both halves, and the second one pins the thing that makes
// the whole shape worth having -- an unmeasured Vec moving is REPORTED rather than lost.
TEST_CASE("coupling vec snapshot: a Vec in the measured set round-trips EXACTLY") {
  AppCtx uc;
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.lake_stage);
  VecSetValue(uc.lake_stage, 0, 3.25, INSERT_VALUES);   // distinct entries, so a zeroing "restore"
  VecSetValue(uc.lake_stage, 1, -7.5, INSERT_VALUES);   // cannot pass by accident
  VecAssemblyBegin(uc.lake_stage); VecAssemblyEnd(uc.lake_stage);

  wtm::CouplingVecSnapshot snap;
  snap.capture(uc);
  VecSet(uc.lake_stage, 99.0);            // "the step ran"
  snap.restore(uc);

  const PetscScalar* a;
  VecGetArrayRead(uc.lake_stage, &a);
  CHECK(a[0] == 3.25);
  CHECK(a[1] == -7.5);
  VecRestoreArrayRead(uc.lake_stage, &a);
  VecDestroy(&uc.lake_stage);
}

TEST_CASE("coupling vec snapshot: a Vec OUTSIDE the measured set that moves is REPORTED") {
  // The reason this shape was chosen over capturing the measured set alone. topo_vec changed on no
  // arm of the AMENDMENT 5 sweep, so it is fingerprinted, not copied -- and if some configuration
  // does move it, the run must SAY SO instead of silently failing to roll it back.
  AppCtx uc;
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.lake_stage);   // in the set
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.topo_vec);     // outside it
  VecSet(uc.lake_stage, 1.0);
  VecSet(uc.topo_vec, 2.0);

  wtm::CouplingVecSnapshot snap;
  snap.capture(uc);
  REQUIRE(snap.outside.size() == 1);       // NOT VACUOUS: there is something to check
  CHECK(snap.unrestorable(uc).empty());    // nothing moved yet

  VecSet(uc.topo_vec, 2.5);                // a Vec nobody measured moves
  const auto bad = snap.unrestorable(uc);
  REQUIRE(bad.size() == 1);
  CHECK(bad[0] == "topo_vec moved but is OUTSIDE the rollback set");

  VecDestroy(&uc.lake_stage);
  VecDestroy(&uc.topo_vec);
}

TEST_CASE("coupling vec snapshot: the report sees a write through a view, and leaves the iterate alone") {
  // The model writes its vectors through views, not through VecSet. PETSc keeps a vector's norms until an array is
  // given back, so a view held open across the check hid every write from it. Here the write is the model's kind.
  AppCtx uc;
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.topo_vec);      // outside the set, and nothing a pass should move
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.rech_source);   // the iterate: moves at every pass
  VecSet(uc.topo_vec, 2.0);
  VecSet(uc.rech_source, 1.0);

  wtm::CouplingVecSnapshot snap;
  snap.capture(uc);
  const auto write = [](Vec v) {
    PetscScalar* a;
    VecGetArray(v, &a);
    a[2] += 0.5;
    VecRestoreArray(v, &a);
  };
  write(uc.rech_source);
  CHECK(snap.unrestorable(uc).empty());
  write(uc.topo_vec);
  const auto bad = snap.unrestorable(uc);
  REQUIRE(bad.size() == 1);
  CHECK(bad[0] == "topo_vec moved but is OUTSIDE the rollback set");

  // The iterate is three AppCtx vectors, none of them in the rollback set.
  std::size_t in_appctx = 0;
#define X(name) if (wtm::CouplingVecSnapshot::in_iterate(#name)) ++in_appctx;
  WTM_APPCTX_VEC_LIST(X)
#undef X
  CHECK(in_appctx == 3);
#define X(name) CHECK_FALSE(wtm::CouplingVecSnapshot::in_rollback_set(#name));
  WTM_COUPLING_ITERATE_LIST(X)
#undef X

  VecDestroy(&uc.topo_vec);
  VecDestroy(&uc.rech_source);
}

TEST_CASE("coupling vec snapshot: a set member created DURING the step is reported, not skipped") {
  // All four Vecs a step creates today are scratch (transient_groundwater.cpp:732, :1004, :1876,
  // :1877), so this is a notice rather than a defect. It is reported because a FUTURE lazily
  // created Vec might be history, and then restoring nothing into it is the silent case.
  AppCtx uc;
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.lake_stage);
  VecSet(uc.lake_stage, 1.0);

  wtm::CouplingVecSnapshot snap;
  snap.capture(uc);
  VecCreateSeq(PETSC_COMM_SELF, 4, &uc.tr_head_old);   // lazily allocated by the solve
  VecSet(uc.tr_head_old, 4.0);

  const auto bad = snap.unrestorable(uc);
  REQUIRE(bad.size() == 1);
  CHECK(bad[0] == "tr_head_old was CREATED during the step; nothing to restore");

  VecDestroy(&uc.lake_stage);
  VecDestroy(&uc.tr_head_old);
}

TEST_CASE("coupling vec snapshot: the rollback list is a strict subset of the AppCtx Vec list") {
  // Guards drift this file cannot otherwise see. A rollback name that left AppCtx would not
  // compile; a rollback list that quietly stopped matching the MEASURED 18 would. Both counts are
  // asserted, so neither can move alone, and the complement is pinned so the check cannot become
  // vacuous by the set swallowing everything.
  std::size_t in_appctx = 0, in_rollback = 0, members_found = 0;
#define X(name) ++in_appctx; if (wtm::CouplingVecSnapshot::in_rollback_set(#name)) ++members_found;
  WTM_APPCTX_VEC_LIST(X)
#undef X
#define X(name) ++in_rollback;
  WTM_COUPLING_ROLLBACK_LIST(X)
#undef X
  // COUNTS MOVED 2026-10-02, 39/18 -> 40/19: coupling_handoff joined both lists. It carries the
  // coupling increment no solve has consumed yet, which is what makes `iterations: 1` the lagged
  // scheme rather than an inert one; it is in the ROLLBACK list for the reject path, since a rejected
  // step must not hand its increment to the retry. The complement is unchanged at 21, which is the
  // point of asserting it: a name added to the rollback set and NOT to AppCtx, or the reverse, moves
  // the difference and fails here. This guard firing on a deliberate addition is it working.
  //
  // MOVED AGAIN 2026-12-10, 40 -> 41 in AppCtx only: et_eff_vec (#137), the ET_eff depth the recharge
  // grid currently has subtracted. It joins AppCtx and NOT the rollback list -- it is a leg of the
  // iterate, pinned below beside rech_source -- so the complement rises 21 -> 22.
  //
  // AND 2026-12-26, 41 -> 40 in AppCtx only: ar_best_x went with solver.anderson.restart, 22 -> 21.
  //
  // AND 2026-12-25, 40 -> 36 in AppCtx only: the four vectors of row geometry (geom_*_vec, cellsize_EW_squared) went,
  // because the solver takes the faces and the cell areas from the layout's face table, 21 -> 17.
  CHECK(in_appctx == 36);
  CHECK(in_rollback == wtm::CouplingVecSnapshot::kRollbackVecs);
  CHECK(in_rollback == 19);
  CHECK(members_found == in_rollback);   // every rollback name IS an AppCtx Vec
  CHECK(in_appctx - in_rollback == 17);  // and 17 are left: 3 of the iterate, 14 for the fingerprint check
}

// ---------------------------------------------------------------------------------------------
// ROLLBACK COMPLETENESS, EVERY MEMBER OF THE SET -- and this is the test that actually bites.
//
// WHY IT EXISTS RATHER THAN A MODEL RUN. tests/coupling_iteration asserts that iterating does not
// move a CONVERGED EQUILIBRIUM answer, and that assertion was measured NOT to catch an incomplete
// rollback: dropping starting_wtd from WTM_COUPLING_ROLLBACK_LIST left it passing at 0.000e+00,
// even though the run visibly changed (393 -> 378 solver calls at k=3). Equilibrium is an
// ATTRACTOR; the lake refills to its sill whatever the trajectory did on the way, so the property
// that makes the physics argument work is exactly what makes that assertion blunt.
//
// So completeness is pinned HERE, where it is decidable: every Vec in the set is given a distinct
// value, captured, overwritten, and required to come back. Drop any one name from the list and its
// CHECK fails by construction -- no attractor to hide behind, and no dependence on a fixture.
TEST_CASE("coupling vec snapshot: EVERY member of the rollback set round-trips") {
  AppCtx uc;
  // Distinct value per Vec, so a cross-wired restore (putting lake_stage's copy into rech_vec) is
  // caught as surely as a missing one -- the failure mode the scalar test guards the same way.
  double v = 1.0;
  std::vector<std::pair<const char*, double>> want;
#define X(name) VecCreateSeq(PETSC_COMM_SELF, 3, &uc.name); VecSet(uc.name, v); \
                want.emplace_back(#name, v); v += 1.0;
  WTM_COUPLING_ROLLBACK_LIST(X)
#undef X
  REQUIRE(want.size() == wtm::CouplingVecSnapshot::kRollbackVecs);   // NOT VACUOUS: 18 were made

  wtm::CouplingVecSnapshot snap;
  snap.capture(uc);
  // "the step ran": every one of them moves, to a value no Vec started at.
#define X(name) VecSet(uc.name, -99.0);
  WTM_COUPLING_ROLLBACK_LIST(X)
#undef X
  snap.restore(uc);

  std::size_t k = 0;
#define X(name) { const PetscScalar* a; VecGetArrayRead(uc.name, &a); \
                  CHECK(a[0] == want[k].second); VecRestoreArrayRead(uc.name, &a); ++k; }
  WTM_COUPLING_ROLLBACK_LIST(X)
#undef X

#define X(name) VecDestroy(&uc.name);
  WTM_COUPLING_ROLLBACK_LIST(X)
#undef X
}

TEST_CASE("coupling vec snapshot: the coupling ITERATE is not in the rollback list") {
  // The iteration's variable is the recharge grid. A pass must re-solve the same step from the same
  // state against an UPDATED source, so rolling the recharge back between passes would reset the
  // iteration every pass -- the defect that pinned the coupling map's multiplier near -1. There is no
  // exclusion mechanism guarding that any more, and there should not be: rech_source is simply absent
  // from WTM_COUPLING_ROLLBACK_LIST, so a plain restore() cannot touch it. This test pins the ABSENCE,
  // because an exclusion naming a non-member is a silent no-op and absence is the real invariant.
  std::set<std::string> rollback;
#define X(name) rollback.insert(#name);
  WTM_COUPLING_ROLLBACK_LIST(X)
#undef X
  CHECK(rollback.count("rech_source") == 0);   // the iterate: must survive a pass restore
  // ET_eff's LEVEL (#137) is a leg of that iterate: rech_source carries `- et_eff`, and et_eff_vec
  // records how much. They must have the SAME lifetime. Rolled back alone, it would read the pass-1
  // level while the grid carries a later one, and the exact budget -- which adds this level back to
  // the solve's source -- would book the difference as a leak. A rejected step needs no rollback of
  // it either: the retry's build reassigns both.
  CHECK(rollback.count("et_eff_vec") == 0);
  std::set<std::string> appctx;   // ...and it IS an AppCtx Vec, so the absence above is not vacuous
#define X(name) appctx.insert(#name);
  WTM_APPCTX_VEC_LIST(X)
#undef X
  CHECK(appctx.count("et_eff_vec") == 1);
  CHECK(rollback.count("rech_vec") == 1);      // the DERIVED per-pass source: must be rebuilt
  CHECK(rollback.count("starting_wtd") == 1);  // the state: must be rolled back
}

TEST_CASE("coupling vec snapshot: arp.runoff round-trips, and the other four do NOT") {
  // THE THIRD STATE CATEGORY, settled by measurement rather than argument. Each of the five rank-0
  // arrays the step writes was filled with NaN just after the rollback and the run compared against
  // a clean one: wtd, wtd_mid, rech and infiltration_excess_nominal moved the answer by 0.000e+00 -- every read
  // of them is preceded by a write -- while arp.runoff moved it by 4.000 m, the whole lake. The
  // coupling ACCUMULATES into arp.runoff before it zeroes and re-arms it, so its pre-step contents
  // are read and a second pass must not inherit the first pass's re-armed value.
  //
  // This pins both halves. The negative half matters as much: if someone adds one of the other four
  // to the rollback, the exemption earned by that measurement has quietly changed meaning and this
  // says so, rather than the addition looking like harmless extra safety.
  AppCtx    uc;
  ArrayPack arp;
  for (DoubleField* a : {&arp.runoff, &arp.wtd, &arp.wtd_mid, &arp.rech, &arp.infiltration_excess_nominal}) {
    a->resize(4, 0.0);
    a->setAll(7.0);
  }

  wtm::CouplingVecSnapshot snap;
  snap.capture(uc, &arp);
  for (DoubleField* a : {&arp.runoff, &arp.wtd, &arp.wtd_mid, &arp.rech, &arp.infiltration_excess_nominal}) a->setAll(-1.0);
  snap.restore_rank0(arp);

  CHECK(arp.runoff(0) == 7.0);            // restored: it is read before it is rewritten
  CHECK(arp.wtd(0) == -1.0);              // not restored: measured inert
  CHECK(arp.wtd_mid(0) == -1.0);
  CHECK(arp.rech(0) == -1.0);
  CHECK(arp.infiltration_excess_nominal(0) == -1.0);
}

TEST_CASE("coupling vec snapshot: restore_rank0 is a no-op where the array is absent") {
  // Every rank but 0 holds an empty arp.runoff, so the guard is on SIZE rather than on a rank id --
  // a rank check would have to be threaded in, and would be wrong the moment the gather changes.
  AppCtx    uc;
  ArrayPack arp;                           // runoff never resized: size 0, as on a non-root rank
  wtm::CouplingVecSnapshot snap;
  snap.capture(uc, &arp);
  snap.restore_rank0(arp);                 // must not touch anything, must not crash
  CHECK(arp.runoff.size() == 0);
}
