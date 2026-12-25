#include "fill_vectors.hpp"
#include "cell_list.hpp"
#include "study_area.hpp"

#include <vector>

// Populate the static global vecs from arp. mask and porosity are scattered from rank-0 arp (float)
// so those arp arrays need not exist on non-root ranks.
void fill_vectors_at_start(const Parameters& params, AppCtx& user_context, ArrayPack& arp) {
  if (arp.cells) user_context.cell_supply = std::make_unique<wtm::CellList>(*arp.cells);
  else user_context.cell_supply = std::make_unique<wtm::RasterFaces>(params, arp, params.land_edge);
  user_context.layout->from_zero(arp.land_mask.data(), user_context.mask);
  // What covers each cell, with its ghosts, for what must know whether a face has land, the ocean or a cell outside the
  // study area across it, at rank boundaries too: the face table and the pass's lists (scatter_static_fields). It is
  // static within a run (a coastline that moves would need this again). Rank 0 alone has it whole.
  std::vector<double> cover(arp.land_mask.size());
  for (std::size_t k = 0; k < cover.size(); k++) cover[k] = cover_of(arp, k);
  user_context.layout->from_zero_held(cover.data(), user_context.cover_local);
  user_context.layout->from_zero(arp.porosity.data(), user_context.porosity_vec);

  // Distributed forcing fields for the (fsm-off) distributed recharge computation.
  scatter_forcing_fields(user_context, arp);
}

// Scatter the per-cell recharge forcing fields (precip, evap, open_water_evap, runoff_ratio)
// from rank-0 arp into their DMDA global vecs. Called once at init and, for transient fsm-off
// runs, again each cycle after UpdateTransientArrays interpolates them (the distributed recharge
// reads these vecs over the owned range). All four forcing fields are float (FloatField); from_zero is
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
// which fills the cover the face table is made from.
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
  user_context.faces = std::make_unique<wtm::FaceTable>(*user_context.layout, *user_context.cell_supply,
                                                        user_context.cover_local, user_context.topo_local);
  // And the lists of cells the residual's pass visits, which are read off the table.
  user_context.pass_cells = wtm::PassCells(*user_context.layout, *user_context.faces, user_context.cover_local);
}
