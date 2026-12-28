#pragma once

#include "cell_field.hpp"
#include "dephier/dephier.hpp"

#include <memory>
#include <string>
#include <vector>

namespace wtm {
class CellList;   // cell_list.hpp
}

typedef wtm::CellField<float>  FloatField;
typedef wtm::CellField<double> DoubleField;

typedef std::vector<double> dvec;

// The raster the inputs are read from and the outputs are written on: that of the topography.
struct RasterFrame {
  int                 columns = 0, rows = 0;
  std::vector<double> geotransform;   // GDAL's six numbers
  std::string         projection;
};

struct ArrayPack {
  RasterFrame frame;   // rank 0
  // THE CELLS THE FIELDS BELOW ARE OF, where the run is on a list of cells: the same list on every rank. Null: the fields
  // hold every place of the raster, row by row.
  std::shared_ptr<const wtm::CellList> cells;

  // input data files - transient:

  FloatField evap_start;
  FloatField evap_end;
  FloatField open_water_evap_start;
  FloatField open_water_evap_end;
  FloatField precip_start;
  FloatField precip_end;
  FloatField runoff_ratio_start;
  FloatField runoff_ratio_end;
  FloatField slope_start;
  FloatField slope_end;
  FloatField topo_start;
  FloatField topo_end;
  FloatField winter_temp_start;
  FloatField winter_temp_end;

  // input data files - equilibrium:

  FloatField evap;
  FloatField open_water_evap;
  FloatField precip;
  FloatField runoff_ratio;
  FloatField slope;
  FloatField topo;
  FloatField winter_temp;

  // input data files - both

  FloatField ksat;
  // 1 on land and 0 elsewhere (read_mask, study_area.hpp).
  FloatField land_mask;
  // Of the cells where land_mask is 0, which are outside the study area (NO_DATA_MARK) and which are outlets (OUTLET_MARK,
  // study_area.hpp); empty where none is. Read through cover_of.
  std::vector<unsigned char> outside_study_area;
  FloatField porosity;
  FloatField vert_ksat;

  // other data storage arrays:

  DoubleField effective_storativity;
  DoubleField fdepth;
  DoubleField infiltration_array;
  DoubleField rech;
  DoubleField runoff;
  // SERIAL (rank-0) recharge path only: the INFILTRATION EXCESS held at NOMINAL step size, handed to
  // FillSpillMerge at the top of the next coupling call scaled by the dt that step actually took. The
  // distributed path keeps the equivalent in AppCtx::infiltration_excess_dist_vec. Kept separate from
  // `runoff` because that carrier is additive and already mixes contributors that are true depths.
  DoubleField infiltration_excess_nominal;
  // The infiltration-excess LEVEL already handed to FillSpillMerge in the current step, per cell,
  // rank 0, row-major. Cleared when a step starts; see gather_infiltration_excess_to_zero. NOT in the
  // per-pass rollback, on purpose: it is what stops a later coupling pass routing the same water again.
  std::vector<double> infiltration_excess_routed;
  DoubleField transmissivity;

  // arrays recording various states of water table depth:

  DoubleField wtd;
  DoubleField wtd_mid;
  DoubleField wtd_old;

  // arrays used for calculations in code:

  dvec cell_area;   // m2, by row; area_of gives a cell's
  dvec cellsize_e_w_metres;
  // Per-row conservative-FV flux geometry factors (L_wall/d_centre); see GRID_CONVENTION.md.
  dvec geom_ew;  // E-W face: cellsize_n_s / cellsize_e_w[j]
  dvec geom_jp1;  // face toward row j+1: cellsize_e_w[shared edge] / cellsize_n_s (the SOUTH face, north-up)
  dvec geom_jm1;  // face toward row j-1: cellsize_e_w[shared edge] / cellsize_n_s (the NORTH face, north-up)

  // labels and flow directions:

  wtm::CellField<richdem::dephier::dh_label_t> label;        // No cells are part of a depression
  wtm::CellField<richdem::dephier::dh_label_t> final_label;  // No cells are part of a depression
  wtm::CellField<richdem::flowdir_t> flowdirs;               // No cells flow anywhere

  // Cumulative state variables
  //
  // THE TWO INPUT CHANNELS, reported separately because they are physically distinct and arrive by
  // different routes. Precipitation less evaporation is split by the runoff ratio the moment it is
  // computed (WTM.cpp, distributed_recharge / its serial twin):
  //   total_recharge_direct    (1-runoff_ratio)*(P-ET)*dt -- straight into the aquifer as the step's
  //                            source term. Accumulated PER SUB-STEP and scaled by rech_dt_scale, so a
  //                            sub-stepped cycle books the cycle total once rather than once per step.
  //   total_runoff_to_surface  runoff_ratio*(P-ET)*dt -- diverted to the surface for FillSpillMerge to
  //                            route. Accumulated where it is created, once per FSM handoff.
  // Their SUM is the run's total external input, which is what the physical budget's "water in" term
  // must be. It used to be a single `total_added_recharge` that summed only the DIRECT channel, so the
  // routed share was never counted as an input even though the lakes FSM builds from it do appear in
  // stored_volume -- which is why budget_residual could not close whenever runoff_ratio > 0 (measured:
  // col 9 scaled exactly as (1-runoff_ratio)). Both are per-rank owned-cell partials, reduced in
  // PrintValues. See benchmark/WATER_BUDGET.md.
  double total_recharge_direct   = 0;
  double total_runoff_to_surface = 0;
  // THE DEBIT SIDE of the infiltration-excess channel: the volume SUBTRACTED from the recharge grid
  // because it was set aside as infiltration excess, accumulated where the subtraction happens (both
  // build paths). total_runoff_to_surface above is the DEPOSIT side, booked where the water is handed
  // to FillSpillMerge. The debit-once-per-parcel invariant (WTM.cpp, couple_surface_and_recharge)
  // says these two must be equal, and tests/runoff_split asserts it. Booked here rather than inferred
  // from the deposit, because an inferred debit cannot disagree with the deposit and so could not
  // test anything.
  double total_infiltration_excess_debited = 0;
  double total_loss_to_ocean  = 0;
  // Groundwater-only ocean loss (set_starting_values + solve copy-back). Under MPI this is a
  // per-rank OWNED-cell partial, reduced to a global total in PrintValues. Kept separate from
  // total_loss_to_ocean, which FillSpillMerge accumulates on the full replicated grid on every
  // rank (already global, so it must NOT be reduced).
  double total_loss_to_ocean_gw = 0;
  // model: fully_coupled: water the SOLVE took to the ocean over the surface (the lake network's overflow
  // over the last sill, and what ground in no depression shed). Per-rank owned-cell partial,
  // reduced in PrintValues. Under the shipped coupling this water goes to FillSpillMerge and
  // arrives in total_loss_to_ocean; with the lakes in the solve nothing is handed over, so it is
  // booked here, where it is decided.
  // routing: off (2026-12-25): ALL the water the solve hands to the surface, which no routing receives, booked
  // once a step (WTM.cpp, shed_unrouted_surface_water). It used to be in total_surface_removed alone.
  double total_shed_to_ocean = 0;
  // model: fully_coupled: SURFACE WATER THAT LEFT OVER A CATCHMENT BOUNDARY, the outline of the study area where no sea lies
  // beyond it (2026-12-25), m3. The two counters above, for the other way out: total_loss_over_boundary is what the
  // moving of surface water between solves sent over it (rank 0, global, NOT reduced), and total_shed_over_boundary what
  // the solve sent over it (per-rank owned-cell partial, reduced in PrintValues). Each is booked where the water leaves,
  // by the way that cell or depression drains (wtm::ExitKind); none is what is left when the others are taken away.
  // 0 under model: sequentially_coupled, which does not tell the two ways apart and books both as the ocean's.
  double total_loss_over_boundary = 0;
  double total_shed_over_boundary = 0;
  // THE WATER THE TABLE OF RECORD DOES NOT SHOW (2026-12-24). Under `continuous` and in the fully coupled model the table
  // of record (arp.wtd, what the snapshots and the run log's stored volume read) is the solve's table with
  // the water owed to the next step laid on it (coupling_handoff), and then leveled by FillSpillMerge
  // (WTM.cpp, couple_surface_and_recharge). Where owed water stands on a lake at its sill, that leveling
  // sends it over the sill to the ocean, and it is not booked there: the water is still the model's, and
  // the next step's solve receives it and sheds it, where it is booked. So it is here: what the leveling
  // took from the table, ASSIGNED at every leveling, with the table it belongs to. Rank 0 only, like
  // arp.wtd. The run log's stored volume is the table's plus this, so the budget closes at the report
  // the water is owed at, not one report later. Measured before: tests/lake_in_solve_ranks, 6253.55 m3
  // at the 8-yr report, booked as leaving at the next (job 11065766).
  // CARRIED BY THE SNAPSHOT (version 2, 2026-12-25), like the owed water it is part of: write_snapshot writes this
  // value, a continued run reads it back, and its budget baseline (ModelStoredVolume, irf.cpp) includes it. Before,
  // a continued run's books were short of it for the whole run (6253.55 m3 on the chains fixture split at 8 yr).
  // UNDER surface_water.remove_after_step (2026-12-25) the deletion ADDS to it, after the step's last leveling: the
  // owed water standing on a lake, which the cut of the table of record takes and the next step still delivers
  // (WTM.cpp, remove_standing_water). The next leveling assigns it afresh, as always.
  double water_in_transit = 0;
  // Water leaving through land->ocean faces (the Darcy interface flux), summed over owned cells and
  // substeps as a per-rank partial (reduced to a global total in PrintValues). Ocean cells are
  // Dirichlet h=0, so the crossing flux is absorbed at the boundary and does NOT show up as
  // ocean-cell content -- total_loss_to_ocean_gw (which counts that content) therefore misses it.
  // This term is what makes the budget close: recharge = d(storage) + ocean_outflow + surface_removed.
  double total_ocean_outflow_gw = 0;
  // #105: water crossing the OFF-MAP GHOST faces under boundaries.land: neumann_toposlope. POSITIVE is
  // INFLOW (terrain rising away from the domain drives water in), so it is a SOURCE and must not be
  // folded into total_ocean_outflow_gw -- off-map upslope inflow is not ocean outflow, and merging them
  // would make the ledger close while describing the wrong physics.
  double total_boundary_inflow_gw = 0;
  // Water removed by the sub-surface surface-water sink (-wtm_surface_sink), summed over owned
  // cells and substeps as a per-rank partial (reduced to a global total in PrintValues, like
  // total_loss_to_ocean_gw). For the no-FSM case the removed water is discarded, so this scalar is
  // what closes the water budget: d(wtd_sum) = added_recharge - loss_to_ocean - surface_removed.
  // ONE MEANING ONLY since 2026-12-25: the water the solve hands to the surface (the sink, the collectors, the
  // active set's exfiltration), which the routing keeps in a lake or sends to the ocean. It is an internal
  // transfer, not a loss of the model (benchmark/WATER_BUDGET.md, sec 2). The water surface_water.remove_after_step
  // deletes was booked here too until then, and the report's books did not close; it has its own counter below.
  double total_surface_removed = 0;
  // THE WATER surface_water.remove_after_step TAKES OUT OF THE MODEL (2026-12-25). A LOSS of the model's books
  // (budget_residual, irf.cpp), booked where the water is cut from the solve's table, which is the table the next
  // step starts from: storedVolume(w) - storedVolume(0) over each cell the cut sets to the surface, summed over
  // owned cells (per-rank partial, reduced in PrintValues). Not a term of the solve's ledger: the cut happens
  // between solves, so no solve's storage sees it (WTM.cpp, remove_standing_water).
  double total_removed_after_step = 0;
  // Water evaporated by the implicit demand-identity taper (-wtm_evap_taper, taper 2), summed over
  // owned cells and substeps (per-rank partial, reduced in PrintValues). This water leaves to the
  // ATMOSPHERE (unlike the sink's exfiltration to FSM), so it is a separate budget-loss channel:
  // total_storage_change = total_solver_recharge - total_ocean_outflow - total_surface_removed
  // - total_evap_removed. See benchmark/SURFACE_SINK_DESIGN.md sec 14.
  // ALSO ET_eff (#137, evaporation.method: iterated), booked where the recharge build subtracts it. That
  // ET is netted out of the solve's source rather than applied inside the residual, so both input
  // terms -- total_solver_recharge and total_recharge_direct -- add it back and count the source GROSS
  // of ET. One identity then holds for both mechanisms, with evaporation as its own outflow.
  double total_evap_removed = 0;
  // UNMET ET (model: fully_coupled; 2026-12-26, Andy: "yes record it"): the potential evaporation the extinction depth
  // turned off, (L - P_met)_+ (1 - A) on land below ground (wtm::LandRate::unmet), integrated along each cell's path
  // with the evaporation it sits beside (wtm::EvapPath::unmet) and booked where total_evap_removed is, with the same
  // stages. NOT WATER: demand that was not met. It is in no balance and no residual reads it; run log column 32.
  double total_et_not_applied_in_local_water_deficit = 0;
  // EXACT budget-closing accumulators (Picard/BDF2 path): the solver's per-step discrete storage
  // change and specific-yield recharge, summed over owned land cells (per-rank partials). The
  // discrete balance guarantees total_storage_change = total_solver_recharge - total_ocean_outflow
  // - total_surface_removed to the SNES tolerance, so the budget closes to ~machine zero (vs the
  // ~1% of the physical snapshot). See benchmark/WATER_BUDGET.md.
  double total_storage_change  = 0;
  double total_solver_recharge = 0;
  // False once any step ran under a scheme with no single-step discrete identity to accumulate
  // (TR-BDF2: its two stages each satisfy their own balance and do not telescope). The exact budget
  // residual is then meaningless and PrintValues reports it as unavailable rather than as a number.
  bool exact_budget_valid = true;

  // FSM fullness-walk census (#122): set each FillSpillMerge call by MarkFullness() -- how many of the
  // (non-ocean) depressions are filled to capacity. Diagnostic only for now; the future prune skips the
  // fill/overflow descent into full subtrees.
  int fsm_n_depressions      = 0;
  int fsm_n_full_depressions = 0;

  // The area (m2) of a cell, by its number in the fields. The one place, for the books and the lakes, that says where a
  // cell's area comes from: the list, or the cell's row in the raster.
  double area_of(std::size_t cell) const;

  void check() const;
};
