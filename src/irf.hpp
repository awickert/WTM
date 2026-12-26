#pragma once

#include "ArrayPack.hpp"
#include "grid_geometry.hpp"  // derive_grid_geometry / cell_size_area -- shared with dephier.x
#include "parameters.hpp"

// THE ORDER AT THE START, on rank 0: ReadFrame, ReadMask, then the list of the cells where the run is on one, then the
// fields by one of the Initialise functions, which keep the values of the cells the run holds.
// The size and place of the topography's raster, into arp.frame and params.ncells_x and _y.
void ReadFrame(Parameters& params, ArrayPack& arp);
// The mask of every place of the raster, into arp.land_mask and arp.outside_study_area.
void ReadMask(const Parameters& params, ArrayPack& arp);

void InitialiseTransient(Parameters& params, ArrayPack& arp);

void InitialiseEquilibrium(Parameters& params, ArrayPack& arp);

void InitialiseTest(Parameters& params, ArrayPack& arp);

void InitialiseBoth(const Parameters& params, ArrayPack& arp);

void UpdateTransientArrays(const Parameters& params, ArrayPack& arp);

// The EXACT stored water, Sum storedVolume(w)*A over the cells the books count (wtm::in_the_books, across.hpp: the
// land of the study area) of rank 0's fields (rank 0 only).
// Factored out so the budget's INITIAL volume is produced by the SAME code as every later one:
// a second hand-written copy of this sum is precisely how a baseline drifts from the series it
// is differenced against. See benchmark/WATER_BUDGET.md.
double ComputeStoredVolume(const ArrayPack& arp);

// The model's stored water: ComputeStoredVolume plus the water in transit (ArrayPack::water_in_transit). The run
// log's stored volume and the budget baseline are both this, and nothing else (rank 0 only).
double ModelStoredVolume(const Parameters& params, const ArrayPack& arp);

// Capture the t=0 stored volume as the budget baseline, with ModelStoredVolume. MUST be called after the initial
// water table is loaded and BEFORE any stepping, and for a run continued from a snapshot AFTER the snapshot's
// state (the water in transit with it) has been read. See CaptureInitialStoredVolume's definition for why.
void CaptureInitialStoredVolume(Parameters& params, const ArrayPack& arp);

void PrintValues(Parameters& params, const ArrayPack& arp);

// THE SOLVE'S LEDGER, WRITTEN ONCE (2026-12-25). Over any span of accepted steps, what the solve was given less
// what its storage took and what left it: ~0 to the solve's tolerance (benchmark/WATER_BUDGET.md, sec 4). The run
// log's exact_budget_residual (a report, PrintValues) and BUDGETTRACE's d_resid (a step, WTM.cpp) are both this
// function of their own sums. They were two hand-written copies until now, and they had parted: the trace's left
// out the off-map inflow under boundaries.land: neumann_toposlope, which is zero on every fixture that runs it.
// surface_transfer is total_surface_removed, the water the solve hands to the routing (an internal transfer, not
// a loss of the model; WATER_BUDGET.md, sec 2).
inline double solver_ledger_residual(double solver_recharge, double boundary_inflow, double storage_change,
                                     double ocean_outflow, double surface_transfer, double evap) {
  return solver_recharge + boundary_inflow - storage_change - ocean_outflow - surface_transfer - evap;
}

// THE MODEL'S BOOKS: the ocean loss the books imply over the run so far, from the water that came in, what left by
// other ways, and the change of the model's stored water (ModelStoredVolume). The run log's ocean_loss_closing;
// budget_residual is it less the three ways out: groundwater to the sea, and surface water to the sea and over a
// catchment boundary (PrintValues). removed_after_step is the water
// surface_water.remove_after_step deleted (ArrayPack::total_removed_after_step), a loss since 2026-12-25.
// boundary_inflow is the groundwater that crosses the grid edge where land reaches it (boundary_inflow_gw, + is in),
// a source as in the solve's ledger above; until 2026-12-24 these books left it out, and on Esquibel budget_residual
// was that inflow, 1.75e-03 of the recharge.
inline double model_ocean_loss_closing(double recharge_in, double boundary_inflow, double evap,
                                       double removed_after_step, double d_stored) {
  return recharge_in + boundary_inflow - evap - removed_after_step - d_stored;
}
