#include <experimental/source_location>

struct DMDA_Array_Pack {
  PetscScalar** x                   = nullptr;
  PetscScalar** cellsize_EW_squared = nullptr;
  PetscScalar** mask                = nullptr;
  PetscScalar** rech_vec            = nullptr;
  PetscScalar** rech_dist           = nullptr;  // per-cycle recharge, owned range (from arp.rech)
  PetscScalar** runoff_dist         = nullptr;  // per-cycle runoff = runoff_ratio*rech, owned range (2c)
  PetscScalar** sink_removed_dist   = nullptr;  // per-cycle sink removal (m depth), owned range (taper 1)
  PetscScalar** porosity_vec        = nullptr;
  PetscScalar** starting_wtd        = nullptr;
  PetscScalar** lake_stage          = nullptr;  // depth above topo; the active-set obstacle
  PetscScalar** fsm_delta_dist      = nullptr;  // FSM per-step delta; a SOURCE but NOT external input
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
    DMDAVecGetArray(user.da, user.runoff_dist_vec, &runoff_dist);
    DMDAVecGetArray(user.da, user.sink_removed_dist_vec, &sink_removed_dist);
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
    DMDAVecRestoreArray(context->da, context->runoff_dist_vec, &runoff_dist);
    DMDAVecRestoreArray(context->da, context->sink_removed_dist_vec, &sink_removed_dist);
    DMDAVecRestoreArray(context->da, context->porosity_vec, &porosity_vec);
    DMDAVecRestoreArray(context->da, context->starting_wtd, &starting_wtd);
    DMDAVecRestoreArray(context->da, context->lake_stage, &lake_stage);
    DMDAVecRestoreArray(context->da, context->fsm_delta_vec, &fsm_delta_dist);
    DMDAVecRestoreArray(context->da, context->coupling_handoff, &coupling_handoff);
    context = nullptr;
  }
};

void populate_DMDA_array_pack(AppCtx& user_context, ArrayPack& arp);
void scatter_static_fields(AppCtx& user_context, ArrayPack& arp);
void scatter_forcing_fields(AppCtx& user_context, ArrayPack& arp);
