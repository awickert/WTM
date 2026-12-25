#include "fill_vectors.hpp"

// Populate the static global vecs from arp. mask and porosity are scattered from rank-0 arp (float)
// so those arp arrays need not exist on non-root ranks; cellsize_EW_squared is derived from the 1-D
// Class-C array cellsize_e_w_metres (present on all ranks) by an owned-range copy.
void fill_vectors_at_start(const Parameters& params, AppCtx& user_context, ArrayPack& arp) {
  user_context.raster_faces = std::make_unique<wtm::RasterFaces>(
      params, arp, params.land_boundary_dirichlet ? wtm::Across::EDGE_SEA_LEVEL : wtm::Across::EDGE_TOPOSLOPE);
  user_context.layout->from_zero(arp.land_mask.data(), user_context.mask);
  // The mask with its ghosts, for what must know whether a face has the ocean across it, at rank boundaries too: the
  // face table (scatter_static_fields) and the books of the ocean's outflow. The mask is static within a run (a
  // coastline that moves would need this again).
  user_context.layout->from_zero_held(arp.land_mask.data(), user_context.mask_local);
  // The mask is filled here, once in a run, and so here is where the stretch of each row that the residual's
  // pass computes is made from it (src/pass_rows.hpp, src/layout.hpp). pass_cells_every holds every cell, for
  // output.trace.pass_check to hold the lists against. Ranks that hold regions hold land cells only, and compute each.
  if (user_context.layout->regions()) {
    user_context.pass_cells = wtm::PassCells(*user_context.layout);
  } else {
    PetscInt xs, ys, xm, ym, gxs, gys, gxm, gym;
    DMDAGetCorners(user_context.da, &xs, &ys, nullptr, &xm, &ym, nullptr);
    DMDAGetGhostCorners(user_context.da, &gxs, &gys, nullptr, &gxm, &gym, nullptr);
    const wtm::CellBox own{static_cast<int>(xs), static_cast<int>(ys), static_cast<int>(xm), static_cast<int>(ym)};
    const wtm::CellBox ghosted{static_cast<int>(gxs), static_cast<int>(gys), static_cast<int>(gxm), static_cast<int>(gym)};
    const PetscScalar** land;
    DMDAVecGetArrayRead(user_context.da, user_context.mask, &land);
    user_context.pass_rows = wtm::PassRows(own, ghosted, [&](const int j, const int i) { return land[j][i] != 0; });
    DMDAVecRestoreArrayRead(user_context.da, user_context.mask, &land);
    user_context.pass_cells       = wtm::PassCells(*user_context.layout, user_context.pass_rows);
    if (user_context.pass_check.on)
      user_context.pass_cells_every = wtm::PassCells(*user_context.layout, wtm::PassRows::every_cell(own, ghosted));
  }
  user_context.layout->from_zero(arp.porosity.data(), user_context.porosity_vec);

  // Distributed forcing fields for the (fsm-off) distributed recharge computation.
  scatter_forcing_fields(user_context, arp);

  // Per-row conservative-FV flux geometry (see GRID_CONVENTION.md): a cell takes the values of its row.
  const wtm::Layout& layout   = *user_context.layout;
  const auto         cellsize = layout.write_own(user_context.cellsize_EW_squared);
  const auto         gew      = layout.write_own(user_context.geom_ew_vec);
  const auto         gjp1     = layout.write_own(user_context.geom_jp1_vec);
  const auto         gjm1     = layout.write_own(user_context.geom_jm1_vec);
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    const auto         j = layout.natural_of(c).v / params.ncells_x;
    cellsize[c] = arp.cellsize_e_w_metres[j] * arp.cellsize_e_w_metres[j];
    gew[c]      = arp.geom_ew[j];
    gjp1[c]     = arp.geom_jp1[j];
    gjm1[c]     = arp.geom_jm1[j];
  }
}

// Scatter the per-cell recharge forcing fields (precip, evap, open_water_evap, runoff_ratio)
// from rank-0 arp into their DMDA global vecs. Called once at init and, for transient fsm-off
// runs, again each cycle after UpdateTransientArrays interpolates them (the distributed recharge
// reads these vecs over the owned range). All four forcing fields are float (arp f2d); from_zero is
// templated on the source type and converts float -> PetscScalar (double).
void scatter_forcing_fields(AppCtx& user_context, ArrayPack& arp) {
  user_context.layout->from_zero(arp.precip.data(), user_context.precip_vec);
  user_context.layout->from_zero(arp.evap.data(), user_context.evap_vec);
  user_context.layout->from_zero(arp.open_water_evap.data(), user_context.open_water_evap_vec);
  user_context.layout->from_zero(arp.runoff_ratio.data(), user_context.runoff_ratio_vec);
}

// Populate the global topo/fdepth/ksat vecs from rank-0 arp and scatter to local ghost vectors.
// Sourcing from rank 0 (via the natural-ordering scatter) rather than an owned copy of a replicated
// arp is what allows arp.topo/fdepth/ksat to be dropped on non-root ranks. topo/ksat are float,
// fdepth is double; from_zero converts to PetscScalar. Must be called after fill_vectors_at_start,
// which fills the mask the face table is made from.
void scatter_static_fields(AppCtx& user_context, ArrayPack& arp) {
  user_context.layout->from_zero(arp.topo.data(), user_context.topo_vec);
  user_context.layout->from_zero(arp.fdepth.data(), user_context.fdepth_vec);
  user_context.layout->from_zero(arp.ksat.data(), user_context.ksat_vec);

  // With their ghosts, and with the cells outside the mask beside this rank's land, which a loop reads across a coast
  // face and which no rank holds where the layout is of the land alone.
  user_context.layout->from_zero_held(arp.topo.data(), user_context.topo_local);
  user_context.layout->from_zero_held(arp.fdepth.data(), user_context.fdepth_local);
  user_context.layout->from_zero_held(arp.ksat.data(), user_context.ksat_local);

  // THE GROUND HAS JUST CHANGED, and the face table holds its rise at the map's edge: made here, from the ground as it
  // now is, so that no table outlives the ground it was made from.
  user_context.faces = std::make_unique<wtm::FaceTable>(*user_context.layout, *user_context.raster_faces,
                                                        user_context.mask_local, user_context.topo_local);
}
