#include <experimental/source_location>

struct DMDA_Array_Pack {
  PetscScalar** x                   = nullptr;
  PetscScalar** cellsize_EW_squared = nullptr;
  PetscScalar** mask                = nullptr;
  PetscScalar** rech_vec            = nullptr;
  // THE RECHARGE GRID, and the coupling iteration's ITERATE. Built once per step from the forcing
  // (build_step_recharge) and then updated IN PLACE by each pass as `-= skim; += FSM`. The outer
  // convergence residual is measured on THIS array, because it is the thing being iterated. Not
  // rolled back between passes -- see coupling_snapshot.hpp.
  PetscScalar** rech_dist           = nullptr;
  // INFILTRATION EXCESS: the runoff_ratio share of this step's recharge -- rain that never enters the
  // ground, so it is known from the FORCING alone and is debited from rech_dist at build time. Gathered
  // to rank-0 arp.runoff for FillSpillMerge. Owned range. See DISTRIBUTED_ARP_DESIGN.md (2c).
  PetscScalar** infiltration_excess_dist = nullptr;
  // ET_eff (#137): the phreatic-ET depth rech_dist currently has subtracted for this step. Paired
  // with rech_dist and, like it, not rolled back between passes. See AppCtx::et_eff_vec.
  PetscScalar** et_eff_dist = nullptr;
  // SATURATION EXCESS: water that entered the ground, reached the surface, and was shed (m depth).
  // Knowable only from a SOLVED state, so it accumulates during the solve -- by whichever collector is
  // configured, the implicit sink of taper 1 or the active set -- and is debited from rech_dist once per
  // pass. Owned range. See SURFACE_SINK_DESIGN.md.
  PetscScalar** saturation_excess_dist = nullptr;
  PetscScalar** porosity_vec        = nullptr;
  PetscScalar** starting_wtd        = nullptr;
  PetscScalar** lake_stage          = nullptr;  // depth above topo; the active-set obstacle
  // FillSpillMerge's per-cell volume change for THE CURRENT PASS. A DIAGNOSTIC, not a source: the
  // solver's source is rech_dist alone. Two readers, and nothing else may rely on it -- the adaptive
  // estimator uses it to identify the cells FSM touched (transient_groundwater.cpp, the COUPLING
  // population), and the trace reports what moved. ASSIGNED every pass, so it carries no state
  // between passes and has no lifetime to get wrong. It was part of the source until 2026-10-02,
  // which is what made its lifetime load-bearing and wrong.
  PetscScalar** fsm_delta_dist      = nullptr;
  PetscScalar** coupling_handoff    = nullptr;  // last pass's increment, unconsumed; see CreateSNES.hpp
  const AppCtx* context             = nullptr;

  // topo_vec, fdepth_vec, ksat_vec are intentionally NOT held here.
  // They are scattered to AppCtx local ghost vectors before each solve so that
  // FormFunctionLocal can safely access neighbor indices across MPI boundaries.

  DMDA_Array_Pack(const AppCtx& user) {
    assert(!context);  // Make sure we're not already initialized
    context = &user;
    DMDAVecGetArray(user.da, user.x, &x);
    DMDAVecGetArray(user.da, user.cellsize_EW_squared, &cellsize_EW_squared);
    DMDAVecGetArray(user.da, user.mask, &mask);
    DMDAVecGetArray(user.da, user.rech_vec, &rech_vec);
    DMDAVecGetArray(user.da, user.rech_source, &rech_dist);
    DMDAVecGetArray(user.da, user.infiltration_excess_dist_vec, &infiltration_excess_dist);
    DMDAVecGetArray(user.da, user.et_eff_vec, &et_eff_dist);
    DMDAVecGetArray(user.da, user.saturation_excess_dist_vec, &saturation_excess_dist);
    DMDAVecGetArray(user.da, user.porosity_vec, &porosity_vec);
    DMDAVecGetArray(user.da, user.starting_wtd, &starting_wtd);
    DMDAVecGetArray(user.da, user.lake_stage, &lake_stage);
    DMDAVecGetArray(user.da, user.fsm_delta_vec, &fsm_delta_dist);
    DMDAVecGetArray(user.da, user.coupling_handoff, &coupling_handoff);
  }

  void release() {
    assert(context);  // Make sure we are already initialized
    DMDAVecRestoreArray(context->da, context->x, &x);
    DMDAVecRestoreArray(context->da, context->cellsize_EW_squared, &cellsize_EW_squared);
    DMDAVecRestoreArray(context->da, context->mask, &mask);
    DMDAVecRestoreArray(context->da, context->rech_vec, &rech_vec);
    DMDAVecRestoreArray(context->da, context->rech_source, &rech_dist);
    DMDAVecRestoreArray(context->da, context->infiltration_excess_dist_vec, &infiltration_excess_dist);
    DMDAVecRestoreArray(context->da, context->et_eff_vec, &et_eff_dist);
    DMDAVecRestoreArray(context->da, context->saturation_excess_dist_vec, &saturation_excess_dist);
    DMDAVecRestoreArray(context->da, context->porosity_vec, &porosity_vec);
    DMDAVecRestoreArray(context->da, context->starting_wtd, &starting_wtd);
    DMDAVecRestoreArray(context->da, context->lake_stage, &lake_stage);
    DMDAVecRestoreArray(context->da, context->fsm_delta_vec, &fsm_delta_dist);
    DMDAVecRestoreArray(context->da, context->coupling_handoff, &coupling_handoff);
    context = nullptr;
  }
};

void populate_DMDA_array_pack(const Parameters& params, AppCtx& user_context, ArrayPack& arp);
void scatter_static_fields(AppCtx& user_context, ArrayPack& arp);
void scatter_forcing_fields(AppCtx& user_context, ArrayPack& arp);
