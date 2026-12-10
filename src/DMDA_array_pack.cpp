std::tuple<PetscInt, PetscInt, PetscInt, PetscInt> get_corners(const DM da) {
  PetscInt xs, ys, xm, ym;
  DMDAGetCorners(da, &xs, &ys, nullptr, &xm, &ym, nullptr);
  return {xs, ys, xm, ym};
}

// Populate the static global vecs from arp. mask and porosity are scattered from rank-0 arp (float)
// so those arp arrays need not exist on non-root ranks; cellsize_EW_squared is derived from the 1-D
// Class-C array cellsize_e_w_metres (present on all ranks) by an owned-range copy. Writes the global
// vecs directly, so this must be called BEFORE DMDA_Array_Pack holds them.
void populate_DMDA_array_pack(AppCtx& user_context, ArrayPack& arp) {
  user_context.full_grid_gather->scatterFromZero(arp.land_mask.data(), user_context.mask);
  user_context.full_grid_gather->scatterFromZero(arp.porosity.data(), user_context.porosity_vec);

  // Distributed forcing fields for the (fsm-off) distributed recharge computation.
  scatter_forcing_fields(user_context, arp);

  const auto [xs, ys, xm, ym] = get_corners(user_context.da);
  PetscScalar **cellsize, **gew, **gjp1, **gjm1;
  DMDAVecGetArray(user_context.da, user_context.cellsize_EW_squared, &cellsize);
  DMDAVecGetArray(user_context.da, user_context.geom_ew_vec, &gew);
  DMDAVecGetArray(user_context.da, user_context.geom_jp1_vec, &gjp1);
  DMDAVecGetArray(user_context.da, user_context.geom_jm1_vec, &gjm1);
  for (auto j = ys; j < ys + ym; j++) {
    for (auto i = xs; i < xs + xm; i++) {
      cellsize[j][i] = arp.cellsize_e_w_metres[j] * arp.cellsize_e_w_metres[j];
      // Per-row conservative-FV flux geometry (see GRID_CONVENTION.md). Broadcast across i.
      gew[j][i] = arp.geom_ew[j];
      gjp1[j][i] = arp.geom_jp1[j];
      gjm1[j][i] = arp.geom_jm1[j];
    }
  }
  DMDAVecRestoreArray(user_context.da, user_context.cellsize_EW_squared, &cellsize);
  DMDAVecRestoreArray(user_context.da, user_context.geom_ew_vec, &gew);
  DMDAVecRestoreArray(user_context.da, user_context.geom_jp1_vec, &gjp1);
  DMDAVecRestoreArray(user_context.da, user_context.geom_jm1_vec, &gjm1);
}

// Scatter the per-cell recharge forcing fields (precip, evap, open_water_evap, runoff_ratio)
// from rank-0 arp into their DMDA global vecs. Called once at init and, for transient fsm-off
// runs, again each cycle after UpdateTransientArrays interpolates them (the distributed recharge
// reads these vecs over the owned range). The vecs are NOT held by DMDA_Array_Pack, so scattering
// into them directly is safe. All four forcing fields are float (arp f2d); scatterFromZero is
// templated on the source type and converts float -> PetscScalar (double).
void scatter_forcing_fields(AppCtx& user_context, ArrayPack& arp) {
  user_context.full_grid_gather->scatterFromZero(arp.precip.data(), user_context.precip_vec);
  user_context.full_grid_gather->scatterFromZero(arp.evap.data(), user_context.evap_vec);
  user_context.full_grid_gather->scatterFromZero(arp.open_water_evap.data(), user_context.open_water_evap_vec);
  user_context.full_grid_gather->scatterFromZero(arp.runoff_ratio.data(), user_context.runoff_ratio_vec);
}

// Populate the global topo/fdepth/ksat vecs from rank-0 arp and scatter to local ghost vectors.
// Sourcing from rank 0 (via the natural-ordering scatter) rather than an owned copy of a replicated
// arp is what allows arp.topo/fdepth/ksat to be dropped on non-root ranks. topo/ksat are float,
// fdepth is double; scatterFromZero converts to PetscScalar. Must be called while these global vecs
// are NOT under DMDAVecGetArray (DMDA_Array_Pack does not hold them, by design).
void scatter_static_fields(AppCtx& user_context, ArrayPack& arp) {
  user_context.full_grid_gather->scatterFromZero(arp.topo.data(), user_context.topo_vec);
  user_context.full_grid_gather->scatterFromZero(arp.fdepth.data(), user_context.fdepth_vec);
  user_context.full_grid_gather->scatterFromZero(arp.ksat.data(), user_context.ksat_vec);

  // The DMDA's internal PetscSF is shared across all GlobalToLocal operations on the same DM.
  // Overlapping Begin calls (Begin A, Begin B, End A, End B) confuse the SF state machine;
  // each pair must be completed sequentially.
  DMGlobalToLocalBegin(user_context.da, user_context.topo_vec,   INSERT_VALUES, user_context.topo_local);
  DMGlobalToLocalEnd(user_context.da, user_context.topo_vec,     INSERT_VALUES, user_context.topo_local);
  DMGlobalToLocalBegin(user_context.da, user_context.fdepth_vec, INSERT_VALUES, user_context.fdepth_local);
  DMGlobalToLocalEnd(user_context.da, user_context.fdepth_vec,   INSERT_VALUES, user_context.fdepth_local);
  DMGlobalToLocalBegin(user_context.da, user_context.ksat_vec,   INSERT_VALUES, user_context.ksat_local);
  DMGlobalToLocalEnd(user_context.da, user_context.ksat_vec,     INSERT_VALUES, user_context.ksat_local);
}
