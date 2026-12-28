#include <limits>
#include "ArrayPack.hpp"
#include "fill_spill_merge.hpp"
#include "grid_geometry.hpp"
#include "irf.hpp"         // the budget's two identities (solver_ledger_residual, model_ocean_loss_closing)
#include "parameters.hpp"
#include "raster_fields.hpp"   // from the files to the fields
#include "study_area.hpp"  // the mask
#include "restart.hpp"   // the snapshot version a starting table must have, if it is a snapshot
#include "carried_state.hpp"   // stored_water_terms: the budget column of the carried-state table
#include "update_effective_storativity.hpp"  // storedVolume, for the exact stored-water budget

#include <richdem/common/Array2D.hpp>

#define OMPI_SKIP_MPICXX 1  // we use the MPI C API only; skip the deprecated C++ bindings
#include <mpi.h>

namespace rd = richdem;
namespace dh = richdem::dephier;

// Boundary conditions use the mask-aware ghost-node scheme (task #96): Dirichlet h=0 at ocean edges,
// land-slope Neumann at land edges, computed at the true domain edge. The legacy alternative -- force
// every domain edge to sea-level ocean via setEdges(0) -- was retained behind -wtm_dev_padded_dirichlet
// until 2026-09-04 and is now retired; see benchmark/BOUNDARY_CONDITIONS.md for why, and
// tests/boundary_consistency for the standing check that the two agree on an ocean-ringed domain.


// Taper 2 accessor (defined in transient_groundwater.cpp): whether the smooth ET->open-water
// evaporation transition is on, so the initial recharge below feeds just precip. Forward-declared
// to avoid pulling the solver header (and its PETSc deps) into irf.cpp.
namespace FanDarcyGroundwater {
bool evap_taper_on();
}

constexpr double UNDEF             = -1.0e7;
constexpr double seconds_in_a_year = 31536000.;

/// We calculate the e-folding depth here, using temperature and slope.
double setup_fdepth(const Parameters& params, const double slope, const double temperature) {
  const auto fdepth = std::max(params.fdepth_a / (1 + params.fdepth_b * slope), params.fdepth_fmin);
  if (temperature > -5) {  // then fdepth = f from Ying's equation S7.
    return fdepth;
  } else if (temperature < -14) {  // then fdpth = f*fT, Ying's equations S7 and S8.
    return fdepth * std::max(0.05, 0.17 + 0.005 * temperature);
  } else {
    return fdepth * std::min(1.0, 1.5 + 0.1 * temperature);
  }
}

// A SNAPSHOT OF AN EARLIER VERSION is refused here, by name (src/restart.hpp, THE VERSION). There is no path
// that reads one: a version-1 snapshot does not carry the water in transit, so a run continued from it would
// continue its water exactly and start its budget short of that water for the whole run (6253.55 m3 on
// tests/lake_in_solve_ranks' chains split at 8 yr; benchmark/minneopa/restart_transit_design.md); a version-2
// snapshot does not carry the last first pass's change, which under model: fully_coupled decides how the next step's
// first pass is solved. A snapshot of the current version that lacks an item of the carried-state table is refused
// by that item's name when its state is read (read_carried, src/carried_state.hpp). Rank 0, at load, like the size
// check of the table (read_field).
static void require_current_snapshot(const Parameters& params) {
  if (params.start_table_path.empty()) return;
  const std::string v = wtm::RestartFile::version_of(params.start_table_path);
  if (v.empty()) return;
  if (v != wtm::RestartFile::kVersion) {
    std::string lacks;
    if (v == "1")
      lacks = "A version-1 snapshot (written before 2026-12-25) does not carry water_in_transit, the water owed to "
              "the next step that the leveling of the water table sent over a sill, so the budget of a run continued "
              "from it would start short of that water; nor first_pass_change. ";
    else if (v == "2")
      lacks = "A version-2 snapshot (written before 2026-12-25) does not carry first_pass_change, the last step's "
              "first coupling pass's change, from which model: fully_coupled forecasts whether the next step's first "
              "pass is solved in full. ";
    throw std::runtime_error(
        "the starting water table " + params.start_table_path + " is a snapshot of version " + v +
        ", and this build reads snapshot version " + wtm::RestartFile::kVersion + " only. " + lacks +
        "Write the snapshot again with this build, or start from its water table alone (band 1, written to a "
        "file of its own), which starts a new run rather than continuing one.");
  }
}

// LAND EVAPOTRANSPIRATION IS NEVER NEGATIVE ON LAND (Andy, 2026-12-27: a negative value "would be an error in the
// input"). The likeliest source is a sign convention, such as a product that stores evaporation as a negative
// (upward) flux, read as it is. Refused, with the count and the first such cell, rather than given a meaning: the
// model's two land rates (wtm::land_rate and the line ramp) never had to agree on one. Condensation, if it is ever
// wanted, is an input of its own. Off the land (the mask's 0), a raster holds what it likes.
static void require_nonnegative_land_et(const Parameters& params, const ArrayPack& arp, const FloatField& et,
                                        const std::string& path) {
  std::size_t negative = 0, first = 0;
  for (std::size_t i = 0; i < et.size(); i++)
    if (wtm::in_the_books(arp.land_mask(i)) && et(i) < 0.f && negative++ == 0) first = i;
  if (negative == 0) return;
  const auto [col, row] = wtm::place_of(params, arp, static_cast<std::int64_t>(first));
  throw std::runtime_error("the land evapotranspiration " + path + " is negative at " + std::to_string(negative) +
                           " land cell(s), the first at row " + std::to_string(row) + ", column " +
                           std::to_string(col) + " (" + std::to_string(et(first)) +
                           " m/yr). Evapotranspiration is a loss and is never negative: check the input's sign "
                           "convention.");
}

void ReadFrame(Parameters& params, ArrayPack& arp) {
  arp.frame       = wtm::read_frame(params.run_type == "test" ? params.get_path("topography")
                                                              : params.get_path(params.time_start, "topography"));
  params.ncells_x = arp.frame.columns;
  params.ncells_y = arp.frame.rows;
}

void ReadMask(const Parameters& params, ArrayPack& arp) {
  if (params.run_type != "test") {
    read_mask(params.get_path(params.run_type == "transient" ? params.time_end : params.time_start, "mask"), params, arp);
    return;
  }
  // border of 'ocean' with land everywhere else
  const std::size_t columns = static_cast<std::size_t>(arp.frame.columns), rows = static_cast<std::size_t>(arp.frame.rows);
  arp.land_mask.resize(columns * rows, 1.f);
  arp.outside_study_area.clear();
  for (std::size_t y = 0; y < rows; y++)
    for (std::size_t x = 0; x < columns; x++)
      if (x == 0 || y == 0 || x == columns - 1 || y == rows - 1) arp.land_mask(y * columns + x) = 0.f;
}

/// This function initialises those arrays that are needed only for transient
/// model runs. This includes both start and end states for slope, precipitation,
/// temperature, topography, ET, and relative humidity. It also includes the starting
/// water table depth array, a requirement for transient runs. ReadMask has read the mask,
/// the end time's.
void InitialiseTransient(Parameters& params, ArrayPack& arp) {
  arp.topo_start = wtm::read_field<float>(arp, params.get_path(params.time_start, "topography"));

  arp.slope_start           = wtm::read_field<float>(arp, params.get_path(params.time_start, "slope"));
  arp.precip_start          = wtm::read_field<float>(arp, params.get_path(params.time_start, "precipitation"));
  arp.evap_start            = wtm::read_field<float>(arp, params.get_path(params.time_start, "evaporation"));
  arp.open_water_evap_start = wtm::read_field<float>(arp, params.get_path(params.time_start, "open_water_evaporation"));
  arp.winter_temp_start     = wtm::read_field<float>(arp, params.get_path(params.time_start, "winter_temperature"));
  arp.topo_end              = wtm::read_field<float>(arp, params.get_path(params.time_end, "topography"));
  arp.slope_end             = wtm::read_field<float>(arp, params.get_path(params.time_end, "slope"));

  arp.precip_end          = wtm::read_field<float>(arp, params.get_path(params.time_end, "precipitation"));
  arp.evap_end            = wtm::read_field<float>(arp, params.get_path(params.time_end, "evaporation"));
  arp.open_water_evap_end = wtm::read_field<float>(arp, params.get_path(params.time_end, "open_water_evaporation"));
  arp.winter_temp_end     = wtm::read_field<float>(arp, params.get_path(params.time_end, "winter_temperature"));
  require_nonnegative_land_et(params, arp, arp.evap_start, params.get_path(params.time_start, "evaporation"));
  require_nonnegative_land_et(params, arp, arp.evap_end, params.get_path(params.time_end, "evaporation"));

  if (params.runoff_ratio_on && params.runoff_ratio_uniform < 0.0) {  // raster form
    arp.runoff_ratio_start = wtm::read_field<float>(arp, params.get_path(params.time_start, "runoff_ratio"));
    arp.runoff_ratio_end   = wtm::read_field<float>(arp, params.get_path(params.time_end, "runoff_ratio"));
  } else {  // uniform value (runoff_ratio_uniform >= 0) or off (0)
    const float rr = params.runoff_ratio_on ? static_cast<float>(params.runoff_ratio_uniform) : 0.0f;
    arp.runoff_ratio_start.resize(arp.topo_start.size(), rr);
    arp.runoff_ratio_end.resize(arp.topo_start.size(), rr);
  }

  if (params.infiltration_on) {
    arp.vert_ksat = wtm::read_field<float>(arp, params.get_path("vertical_ksat"));
  }

  // THE STARTING WATER TABLE IS WHAT run.initial_water_table SAYS, as in an equilibrium run (Andy,
  // 2026-12-21). Until then a transient run loaded <region>_<time_start>_wtd whatever the key said,
  // and the banner still printed "saturated (wtd = 0)": a run that did not do what its config, or
  // its own output, said.
  //   <path>      that raster
  //   supplied    the wtd result from the previous time, <region>_<time_start>_wtd in io.source
  //   saturated   the table at the surface (wtd = 0)
  if (!params.initial_wt_path.empty()) {
    params.start_table_path = params.initial_wt_path;
    arp.wtd = wtm::read_field<double>(arp, params.start_table_path, "the starting water table");
  } else if (params.supplied_wt) {
    params.start_table_path = params.get_path(params.time_start, "wtd");
    arp.wtd = wtm::read_field<double>(arp, params.start_table_path, "the starting water table");
  } else {
    arp.wtd.resize(arp.topo_start.size(), 0.);
  }
  require_current_snapshot(params);

  // calculate the fdepth (e-folding depth, representing rate of decay of the
  // hydraulic conductivity with depth) arrays:
  arp.fdepth.resize(arp.topo_start.size(), 0);

  for (size_t i = 0; i < arp.topo_start.size(); i++) {
    arp.fdepth(i) = setup_fdepth(params, arp.slope_start(i), arp.winter_temp_start(i));
  }

  // initialise the arrays to be as at the starting time:
  arp.topo            = arp.topo_start;
  arp.slope           = arp.slope_start;
  arp.precip          = arp.precip_start;
  arp.evap            = arp.evap_start;
  arp.open_water_evap = arp.open_water_evap_start;
  arp.winter_temp     = arp.winter_temp_start;
  if (params.runoff_ratio_on) {
    arp.runoff_ratio = arp.runoff_ratio_start;
  } else {
    arp.runoff_ratio.resize(arp.topo_start.size(), 0.0);
  }
}

/// This function initialises those arrays that are needed only for equilibrium
/// model runs.
/// This includes a single array for each of slope, precipitation, temperature,
/// topography, ET, and relative humidity. ReadMask has read the mask.
/// It also includes setting the starting water table depth array to
/// zero everywhere.
void InitialiseEquilibrium(Parameters& params, ArrayPack& arp) {
  arp.topo = wtm::read_field<float>(arp, params.get_path(params.time_start, "topography"));

  arp.slope = wtm::read_field<float>(arp, params.get_path(params.time_start, "slope"));

  arp.precip = wtm::read_field<float>(arp, params.get_path(params.time_start, "precipitation"));  // Units: m/yr.
  arp.evap   = wtm::read_field<float>(arp, params.get_path(params.time_start, "evaporation"));    // Units: m/yr.
  require_nonnegative_land_et(params, arp, arp.evap, params.get_path(params.time_start, "evaporation"));
  arp.open_water_evap =
      wtm::read_field<float>(arp, params.get_path(params.time_start, "open_water_evaporation"));  // Units: m/yr.
  arp.winter_temp =
      wtm::read_field<float>(arp, params.get_path(params.time_start, "winter_temperature"));  // Units: degrees Celsius

  if (params.runoff_ratio_on && params.runoff_ratio_uniform < 0.0) {  // raster form
    arp.runoff_ratio = wtm::read_field<float>(arp, params.get_path(params.time_start, "runoff_ratio"));  // Units: m/yr.
  } else {  // uniform value (runoff_ratio_uniform >= 0) or off (0)
    const float rr = params.runoff_ratio_on ? static_cast<float>(params.runoff_ratio_uniform) : 0.0f;
    arp.runoff_ratio.resize(arp.topo.size(), rr);  // Units: m/yr.
  }

  if (params.infiltration_on == true) {
    arp.vert_ksat = wtm::read_field<float>(arp, params.get_path("vertical_ksat"));  // Units of ksat are m/s.
  }

  if (!params.initial_wt_path.empty()) {
    params.start_table_path = params.initial_wt_path;
    arp.wtd = wtm::read_field<double>(arp, params.start_table_path, "the starting water table");  // run.initial_water_table: <path>
  } else if (params.supplied_wt == true) {
    params.start_table_path = params.get_path(params.time_start, "starting_wt");
    arp.wtd = wtm::read_field<double>(arp, params.start_table_path, "the starting water table");
  } else {
    arp.wtd.resize(arp.topo.size(), 0.);
  }
  require_current_snapshot(params);
  // we start with a water table at the surface for equilibrium runs.

  arp.fdepth.resize(arp.topo.size(), 0);
  for (unsigned int i = 0; i < arp.topo.size(); i++) {
    arp.fdepth(i) = setup_fdepth(params, arp.slope(i), arp.winter_temp(i));
  }
}

/// The inputs of run.type: test, made here but for the topography and the slope.
void InitialiseTest(Parameters& params, ArrayPack& arp) {
  arp.topo  = wtm::read_field<float>(arp, params.get_path("topography"));
  arp.slope = wtm::read_field<float>(arp, params.get_path("slope"));  // Slope as a value from 0 to 1.

  if (params.infiltration_on) {
    arp.vert_ksat.resize(arp.topo.size(), 0.00001f);  // Units of ksat are m/s.
  }

  arp.precip.resize(arp.topo.size(), 0.3);           // Units: m/yr.
  arp.runoff_ratio.resize(arp.topo.size(), 0.);      // Units: m/yr.
  arp.evap.resize(arp.topo.size(), 0.);              // Units: m/yr.
  arp.open_water_evap.resize(arp.topo.size(), 0.4);  // Units: m/yr.

  arp.winter_temp.resize(arp.topo.size(), 0);  // Units: deg C
  arp.wtd.resize(arp.topo.size(), 0.0);

  arp.fdepth.resize(arp.topo.size(), 60);

  for (std::size_t i = 0; i < arp.topo.size(); i++)
    if (arp.land_mask(i) != 0 && std::isnan(arp.topo(i))) arp.topo(i) = 0;

  arp.ksat.resize(arp.topo.size(), 0.0001f);   // Units of ksat are m/s.
  arp.porosity.resize(arp.topo.size(), 0.25);  // Units: unitless
  arp.effective_storativity.resize(arp.topo.size(), 0.25);

  // Set arrays that start off with zero or other values,
  // that are not imported files. Just to initialise these -
  // we'll add the appropriate values later.

  // These two are just informational, to see how much change
  // happens in FSM vs in groundwater
  arp.wtd_old = arp.wtd;
  arp.wtd_mid = arp.wtd;

  arp.runoff.resize(arp.topo.size(), 0);
  arp.infiltration_excess_nominal.resize(arp.topo.size(), 0);

  // This is used to see how much change occurred in infiltration
  // portion of the code. Just informational.
  arp.infiltration_array.resize(arp.topo.size(), 0);

  arp.rech.resize(arp.topo.size(), 0);
  arp.transmissivity.resize(arp.topo.size(), 0);

  // These are populated during the calculation of the depression hierarchy:
  // No cells are part of a depression
  arp.label.resize(arp.topo.size(), dh::NO_DEP);
  // No cells are part of a depression
  arp.final_label.resize(arp.topo.size(), dh::NO_DEP);
  // No cells flow anywhere
  arp.flowdirs.resize(arp.topo.size(), rd::NO_FLOW);

  // Change undefined cells to 0
  for (size_t i = 0; i < arp.topo.size(); i++) {
    if (arp.topo(i) <= UNDEF) {
      arp.topo(i) = 0;
    }
  }

// get the starting runoff using precip and evap inputs:
#pragma omp parallel for default(none) shared(arp, params)
  for (size_t i = 0; i < arp.topo.size(); i++) {
    arp.rech(i) = (std::max(0., static_cast<double>(arp.precip(i)) - arp.evap(i))) / seconds_in_a_year * params.deltat;
    if (arp.porosity(i) <= 0) {
      arp.porosity(i) = 0.0000001f;  // not sure why it is sometimes processing cells with 0 porosity?
    }
  }

// Wtd is 0 in the ocean and under the ice:
#pragma omp parallel for default(none) shared(arp)
  for (size_t i = 0; i < arp.topo.size(); i++) {
    if (arp.land_mask(i) == 0) {  // || arp.ice_mask(i) == 1){
      arp.wtd(i)  = 0.;
      arp.topo(i) = 0.;
    }
  }

  for (unsigned int i = 0; i < arp.topo.size(); i++) {
    arp.fdepth(i) = setup_fdepth(params, arp.slope(i), arp.winter_temp(i));
  }

// Label the ocean cells. This is a precondition for
// using `GetDepressionHierarchy()`.
#pragma omp parallel for default(none) shared(arp)
  for (unsigned int i = 0; i < arp.label.size(); i++) {
    if (arp.land_mask(i) == 0) {
      arp.label(i)       = dh::OCEAN;
      arp.final_label(i) = dh::OCEAN;
    }
  }
}


/// This function initialises those arrays that are used for both equilibrium
/// and transient model runs. This includes arrays that start off with zero
/// values, as well as the label, final_label, and flowdirs arrays.
void InitialiseBoth(const Parameters& params, ArrayPack& arp) {
  arp.ksat     = wtm::read_field<float>(arp, params.get_path("horizontal_ksat"));
  arp.porosity = wtm::read_field<float>(arp, params.get_path("porosity"));

  arp.effective_storativity.resize(arp.topo.size(), 0.);
  // Set arrays that start off with zero or other values,
  // that are not imported files. Just to initialise these -
  // we'll add the appropriate values later.

  // These two are just informational, to see how much change
  // happens in FSM vs in groundwater
  arp.wtd_old = arp.wtd;
  arp.wtd_mid = arp.wtd;

  arp.runoff.resize(arp.topo.size(), 0);
  arp.infiltration_excess_nominal.resize(arp.topo.size(), 0);

  // These are used to see how much change occurred in infiltration
  // and updating lakes portions of the code. Just informational.
  arp.infiltration_array.resize(arp.topo.size(), 0);

  arp.rech.resize(arp.topo.size(), 0);
  arp.transmissivity.resize(arp.topo.size(), 0);

  // These are populated during the calculation of the depression hierarchy:
  // No cells are part of a depression
  arp.label.resize(arp.topo.size(), dh::NO_DEP);
  // No cells are part of a depression
  arp.final_label.resize(arp.topo.size(), dh::NO_DEP);
  // No cells flow anywhere
  arp.flowdirs.resize(arp.topo.size(), rd::NO_FLOW);

  // AN OUTLET'S GROUND IS ITS WATER LEVEL (study_area.hpp), so an outlet whose ground is undefined has no level.
  for (std::size_t i = 0; i < arp.topo.size(); i++)
    if (is_outlet_cell(arp, i) && !(arp.topo(i) > UNDEF))
      throw std::runtime_error("the outlet at cell " + std::to_string(i) + " of the mask (row " +
                               std::to_string(i / static_cast<std::size_t>(arp.frame.columns)) + ", column " +
                               std::to_string(i % static_cast<std::size_t>(arp.frame.columns)) +
                               ") has no defined ground in the topography, and its ground is its water level.");

  // Change undefined cells to 0
  for (unsigned int i = 0; i < arp.topo.size(); i++) {
    if (arp.topo(i) <= UNDEF) {
      arp.topo(i) = 0;
    }
  }

#pragma omp parallel for default(none) shared(arp, params)
  for (unsigned int i = 0; i < arp.topo.size(); i++) {
    if (arp.porosity(i) <= 0) {
      arp.porosity(i) = 0.0000001f;  // not sure why it is sometimes processing cells with 0 porosity?
    }
  }

  // get the starting runoff using precip and evap inputs. Taper-first: the taper (2/3) governs
  // evaporation via the implicit E_eff, so feed just precip. With the taper OFF, ET is netted out of
  // precipitation here (max(0, P - ET) below the surface, P - open_water_evaporation above it), and NO
  // surface water is removed: that is surface_water.remove_after_step's job, once per accepted step.
  // The message used to say "p removing all surface water", which this code has not done since #130.
  // This field is only the INITIAL one: every step's build (build_step_recharge, WTM.cpp) rebuilds the
  // grid before a solve reads it, under et_iterated too.
  const bool evap_taper = FanDarcyGroundwater::evap_taper_on();
  std::cout << (evap_taper ? "p initial recharge field: precipitation (evaporation.method: implicit_sink applies ET)"
                           : "p initial recharge field: precipitation net of evaporation")
            << std::endl;
#pragma omp parallel for default(none) shared(arp, params, evap_taper)
  for (unsigned int i = 0; i < arp.topo.size(); i++) {
    if (evap_taper) {
      arp.rech(i) = arp.precip(i) / seconds_in_a_year * params.deltat;
    } else if (arp.wtd(i) > 0) {  // surface water present
      // #130: the open-water EVAPORATION rate is the taper's decision; DELETING the water is the
      // collector's (surface_water.collection.method: discard). They used to be one branch.
      arp.rech(i) = (arp.precip(i) - arp.open_water_evap(i)) / seconds_in_a_year * params.deltat;
    } else {  // water table below the surface; recharge is always positive
      arp.rech(i) =
          (std::max(0., static_cast<double>(arp.precip(i)) - arp.evap(i))) / seconds_in_a_year * params.deltat;
    }
    if (arp.rech(i) > 0) {
      // positive recharge may partly run off (runoff_ratio); subtract it from the recharge. Additive onto the
      // freshly-allocated (zeroed) carrier, matching the per-step arm in couple_surface_and_recharge (approach B).
      const double rr = arp.runoff_ratio(i) * arp.rech(i);
      // The init copy of DEBIT 1 (see the debit-once-per-parcel invariant in WTM.cpp's
      // couple_surface_and_recharge). It is paired here -- deposit and debit on adjacent lines -- and
      // MEASURED INERT: build_step_recharge redoes the split before the first handoff reads anything.
      arp.runoff(i) += rr;
      arp.rech(i) -= rr;
    }
  }

  // Wtd is 0 in the ocean and under the ice. An outlet keeps its ground, which is its level (study_area.hpp): the face
  // table reads it there (layout.hpp), and so does the surface network (network_of_study_area.hpp).
#pragma omp parallel for default(none) shared(arp)
  for (unsigned int i = 0; i < arp.topo.size(); i++) {
    if (arp.land_mask(i) == 0) {  //|| arp.ice_mask(i) ==1){
      arp.wtd(i)  = 0.;
      if (!is_outlet_cell(arp, i)) arp.topo(i) = 0.;
    }
  }

// Label the ocean cells, and with them those outside the study area: water that
// reaches either is gone. This is a precondition for
// using `GetDepressionHierarchy()`.
#pragma omp parallel for default(none) shared(arp)
  for (unsigned int i = 0; i < arp.label.size(); i++) {
    if (arp.land_mask(i) == 0) {
      arp.label(i)       = dh::OCEAN;
      arp.final_label(i) = dh::OCEAN;
    }
  }
}

/// In transient runs, we adjust the input arrays via a
// linear interpolation from the start state to the end state at each iteration.
/// We do so here, and also reset the label and flow direction arrays,
/// since the depression hierarchy needs to be
/// recalculated due to the changed topography.
void UpdateTransientArrays(const Parameters& params, ArrayPack& arp) {
  for (unsigned int i = 0; i < arp.topo.size(); i++) {
    const double f = static_cast<double>(params.cycles_done) / params.total_reports;

    arp.topo(i)            = (1 - f) * arp.topo_start(i) + f * arp.topo_end(i);
    // InitialiseBoth's two resets of arp.topo, RE-APPLIED: this line has just rewritten it from the
    // rasters. Without them the ocean cells went back to their raster elevation on every report,
    // so a transient run and an equilibrium run solved different problems; on a fixture whose
    // ocean ring sits at 100 m, 17 % of the recharge went missing from the budget
    // (tests/transient_fixed_inputs, benchmark/transient_ocean_elevation/README.md). A cell
    // undefined at EITHER end has no interpolant, so it is treated as undefined throughout.
    // An outlet keeps the level of the starting topography for the whole run, on a raster as on a list of cells, whose
    // edges are made once (list_the_cells, WTM.cpp).
    if (is_outlet_cell(arp, i))
      arp.topo(i) = arp.topo_start(i);
    else if (arp.topo_start(i) <= UNDEF || arp.topo_end(i) <= UNDEF || arp.land_mask(i) == 0)
      arp.topo(i) = 0;
    arp.slope(i)           = (1 - f) * arp.slope_start(i) + f * arp.slope_end(i);
    arp.precip(i)          = (1 - f) * arp.precip_start(i) + f * arp.precip_end(i);
    arp.runoff_ratio(i)    = (1 - f) * arp.runoff_ratio_start(i) + f * arp.runoff_ratio_end(i);
    arp.evap(i)            = (1 - f) * arp.evap_start(i) + f * arp.evap_end(i);
    arp.open_water_evap(i) = (1 - f) * arp.open_water_evap_start(i) + f * arp.open_water_evap_end(i);
    arp.winter_temp(i)     = (1 - f) * arp.winter_temp_start(i) + f * arp.winter_temp_end(i);
    arp.fdepth(i)          = setup_fdepth(params, arp.slope(i), arp.winter_temp(i));

    arp.label(i)       = dh::NO_DEP;   // No cells are part of a depression
    arp.final_label(i) = dh::NO_DEP;   // No cells are part of a depression
    arp.flowdirs(i)    = rd::NO_FLOW;  // No cells flow anywhere
  }

#pragma omp parallel for default(none) shared(arp)
  for (unsigned int i = 0; i < arp.label.size(); i++) {
    if (arp.land_mask(i) == 0) {
      arp.label(i)       = dh::OCEAN;
      arp.final_label(i) = dh::OCEAN;
    }
  }
}

/// In this function, we use a few of the variables that were created for
/// informational purposes to help us understand how much the water table
/// is changing per iteration, and where in
/// the code that change is occurring. We print these values to a text file.
// Over the cells the books count (wtm::in_the_books, across.hpp), the land of the study area, and no others: until
// 2026-12-26 it ran over every place of the raster, and on parallel.layout: rectangles the sea, the cells outside the
// study area and the outlets added 0.5 L (1 - porosity) of water each, a constant the budget's differences canceled
// and the stored water it reported did not.
double ComputeStoredVolume(const ArrayPack& arp) {
  double v = 0.0;
  for (std::size_t k = 0; k < arp.wtd.size(); k++)
    if (wtm::in_the_books(arp.land_mask.data()[k]))
      v += storedVolume(arp.wtd.data()[k], arp.porosity.data()[k]) * arp.area_of(k);
  return v;
}

// THE MODEL'S STORED WATER, the one definition every budget figure is made from: the table of record's water
// (ComputeStoredVolume) and the water in transit (ArrayPack::water_in_transit), which the leveling of that table
// sent over a sill and the next step's solve will shed. PrintValues reports it and CaptureInitialStoredVolume takes
// the baseline from it, so the two cannot be written differently. They were (2026-12-24): the baseline left the
// water in transit out, and a run continued from a snapshot started short of it for the whole run
// (benchmark/minneopa/restart_transit_design.md). Rank 0 only, like ComputeStoredVolume.
// THE TERMS ARE THE CARRIED-STATE TABLE'S BUDGET COLUMN (src/carried_state.hpp): each term is carried by exactly
// one row of that table, which refuses to be built otherwise, so stored water cannot be counted here without being
// carried in a snapshot, nor carried as water without being counted here. A new store of water is a term here and
// a row there; summed in this order (the table of record's water first), as before 2026-12-25.
namespace wtm {
const std::vector<StoredTerm>& stored_water_terms() {
  static const std::vector<StoredTerm> terms = {
      {"water_table", [](const Parameters&, const ArrayPack& a) { return ComputeStoredVolume(a); }},
      {"water_in_transit", [](const Parameters&, const ArrayPack& a) { return a.water_in_transit; }},
  };
  return terms;
}
const StoredTerm* stored_term(const std::string& name) {
  for (const auto& t : stored_water_terms())
    if (name == t.name) return &t;
  throw std::logic_error("the budget has no stored-water term '" + name + "' (wtm::stored_water_terms, irf.cpp)");
}
}   // namespace wtm

double ModelStoredVolume(const Parameters& params, const ArrayPack& arp) {
  double v = 0.0;
  for (const auto& t : wtm::stored_water_terms()) v += t.m3(params, arp);
  return v;
}

// THE BUDGET BASELINE, and the reason it is taken here rather than on the first report.
//
// PrintValues has ONE call site (WTM.cpp), at the END of a cycle. Capturing stored_volume_initial
// there meant the baseline was the state AFTER the first cycle had already run, while every flux
// accumulator -- recharge, evaporation, Darcy ocean outflow, FSM spill -- starts at cycle 0. The
// closure then differenced a storage change over cycles 1..N against fluxes over cycles 0..N, and
// the first cycle's storage change was silently absent from the books.
//
// On a cold start that term is not small; it is most of the residual. Measured on
// tests/fsm_consistency, 120 yr, active_set + FSM, overwrite coupling: the whole-run budget gap was
// -7.263575e+10 (34.84% of recharge), and the SAME run stopped after ONE cycle -- where d_stored is
// 0 by construction -- gave -7.261150e+10. The 120-year residual was the first cycle, essentially in
// its entirety: the supplied initial table drains, FSM spills 6.69e+10 m^3 to the ocean in year one,
// and none of the storage drop that fed it was in the budget.
//
// Rank 0 only, matching PrintValues, which returns early on every other rank and is the sole consumer.
void CaptureInitialStoredVolume(Parameters& params, const ArrayPack& arp) {
  int mpi_rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  if (mpi_rank != 0) return;
  params.stored_volume_initial      = ModelStoredVolume(params, arp);
  params.have_stored_volume_initial = true;
}

void PrintValues(Parameters& params, const ArrayPack& arp) {
  // total_added_recharge and total_loss_to_ocean_gw are per-rank owned-cell partials
  // (see set_starting_values), so reduce them to global totals. total_loss_to_ocean is
  // accumulated by FillSpillMerge on the full replicated grid on every rank, so it is
  // already global (rank 0's copy is correct) and must NOT be reduced. MPI_Allreduce is
  // collective -- every rank must reach these calls.
  double global_recharge_direct = 0.0;
  double global_runoff_to_surface = 0.0;
  double global_infiltration_excess_debited = 0.0;
  double global_gw_loss_to_ocean = 0.0;
  double global_surface_removed = 0.0;
  double global_evap_removed = 0.0;
  double global_et_not_applied = 0.0;   // not water: reported beside the evaporation, in no balance
  double global_ocean_outflow = 0.0;
  double global_boundary_inflow = 0.0;   // #105: off-map ghost flux under neumann_toposlope; + is INFLOW
  double global_storage_change = 0.0;
  double global_solver_recharge = 0.0;
  MPI_Allreduce(&arp.total_recharge_direct, &global_recharge_direct, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&arp.total_runoff_to_surface, &global_runoff_to_surface, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&arp.total_infiltration_excess_debited, &global_infiltration_excess_debited, 1, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD);
  // TOTAL external input = both channels. Column 9's name has always promised this; it used to deliver
  // only the direct share, so the infiltration-excess water was missing from the budget's "water in" while the
  // lakes it built were present in stored_volume. See benchmark/WATER_BUDGET.md.
  const double global_added_recharge = global_recharge_direct + global_runoff_to_surface;
  MPI_Allreduce(&arp.total_loss_to_ocean_gw, &global_gw_loss_to_ocean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&arp.total_surface_removed, &global_surface_removed, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  double global_removed_after_step = 0.0;
  MPI_Allreduce(&arp.total_removed_after_step, &global_removed_after_step, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  double global_shed_to_ocean = 0.0;
  MPI_Allreduce(&arp.total_shed_to_ocean, &global_shed_to_ocean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&arp.total_evap_removed, &global_evap_removed, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&arp.total_et_not_applied_in_local_water_deficit, &global_et_not_applied, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&arp.total_ocean_outflow_gw, &global_ocean_outflow, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&arp.total_boundary_inflow_gw, &global_boundary_inflow, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&arp.total_storage_change, &global_storage_change, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&arp.total_solver_recharge, &global_solver_recharge, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  double global_shed_over_boundary = 0.0;
  MPI_Allreduce(&arp.total_shed_over_boundary, &global_shed_over_boundary, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  int mpi_rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  if (mpi_rank != 0) {
    return;  // only rank 0 writes the diagnostic text file
  }

  // Total ocean loss = groundwater part (owned-partial, reduced) + FSM part (already global)
  // + what the solve itself took to the ocean over the surface (model: fully_coupled; owned-partial, reduced).
  const double global_loss_to_ocean = global_gw_loss_to_ocean + arp.total_loss_to_ocean + global_shed_to_ocean;
  // The same two of the water that left over a catchment boundary and not to the sea, booked on their own.
  const double global_loss_over_boundary = arp.total_loss_over_boundary + global_shed_over_boundary;

  std::ofstream textfile(params.textfilename, std::ios_base::app);
  // The run log is the water-BUDGET file: its purpose is verifying conservation to the SNES tolerance
  // (~1e-8 relative), and cross-checking columns against one another (col 9 == col 19 + col 20). The
  // stream default of 6 significant digits cannot support either -- a sum of two printed values misses
  // a printed total by ~5e-7, which is indistinguishable from a real accounting error. 12 digits is
  // still far short of double precision but comfortably below anything we assert on.
  textfile.precision(12);

  double abs_total_wtd_change = 0.0;
  double abs_wtd_mid_change   = 0.0;
  double abs_GW_wtd_change    = 0.0;
  double total_wtd_change     = 0.0;
  double wtd_mid_change       = 0.0;
  double GW_wtd_change        = 0.0;
  double wtd_sum              = 0.0;
  double stored_volume        = 0.0;  // exact Sum storedVolume(wtd)*cell_area over the land -- the physical stored water

  // Columns 2-8 and 11, over the cells the books count (wtm::in_the_books), as the stored water and every flux are.
  for (unsigned int k = 0; k < arp.wtd.size(); k++) {
    if (!wtm::in_the_books(arp.land_mask.data()[k])) continue;
    abs_total_wtd_change += std::abs(arp.wtd(k) - arp.wtd_old(k));
    abs_wtd_mid_change += std::abs(arp.wtd(k) - arp.wtd_mid(k));
    abs_GW_wtd_change += std::abs(arp.wtd_mid(k) - arp.wtd_old(k));
    total_wtd_change += (arp.wtd(k) - arp.wtd_old(k));
    wtd_mid_change += (arp.wtd(k) - arp.wtd_mid(k));
    GW_wtd_change += (arp.wtd_mid(k) - arp.wtd_old(k));
    params.infiltration_change += arp.infiltration_array(k);
    if (arp.wtd(k) > 0) {
      wtd_sum += arp.wtd(k) * arp.area_of(k);
    } else {
      wtd_sum += arp.wtd(k) * arp.porosity(k) * arp.area_of(k);
    }
  }

  // THE MODEL'S WATER: the table of record's, and what its leveling sent over a sill that the model has not
  // yet shed (ArrayPack::water_in_transit: 0 at the start of a new run, where level_supplied_table books its spill
  // as leaving; read from the snapshot at the start of a continued run). Without it the stored volume missed water
  // the inputs had booked, until the next step's solve shed it: the budget opened at one report and closed at the
  // next (tests/lake_in_solve_ranks, 6253.50 m3 at 8 yr). The baseline is taken with the same function.
  stored_volume = ModelStoredVolume(params, arp);

  // The baseline is captured at t=0 by CaptureInitialStoredVolume, NOT here. Taking it on the first
  // report would exclude the first cycle's storage change from d_stored while every flux accumulator
  // includes it -- which was most of the reported residual on a cold start. Assert rather than
  // silently fall back: a zero baseline would make d_stored the absolute volume and look plausible.
  if (!params.have_stored_volume_initial)
    throw std::runtime_error(
        "budget: the t=0 stored volume was never captured; CaptureInitialStoredVolume must run "
        "after the initial water table is loaded and before any stepping.");

  // Two ocean-loss measures, kept SEPARATE on purpose (see benchmark/WATER_BUDGET.md):
  //   * PHYSICAL   -- global_ocean_outflow: the direct Darcy flux across land->ocean faces.
  //   * BUDGET-CLOSING -- inferred by difference so the books balance exactly by construction:
  //       ocean_loss_closing = recharge_in + boundary_inflow - evap - removed_after_step - d(stored_volume)
  //     (model_ocean_loss_closing, irf.hpp; this line said "- surface_removed" long after the code had dropped it).
  // Their difference is the conservation residual: ~0 confirms the physical flux is conservative;
  // a nonzero value is the discretisation-consistency gap (BDF2 startup term + the specific-yield
  // recharge definition), NOT a leak. See the math in WATER_BUDGET.md.
  const double d_stored            = stored_volume - params.stored_volume_initial;
  // Physical balance: recharge + boundary_inflow (groundwater across the grid edge)
  //                 = d_stored + evap(->atmosphere) + ocean_outflow(Darcy) + loss_to_ocean(surface water to the sea)
  //                   + loss_over_boundary(surface water over a catchment boundary, 2026-12-25).
  // surface_removed (water skimmed / exfiltrated to FSM) is an INTERNAL GW->FSM transfer, NOT a sink -- FSM
  // either keeps it in a lake (already counted in d_stored) or routes it to the ocean (loss_to_ocean).
  // Counting it here double-counts water FSM recycles into a persistent lake: a closed lake re-skims the same
  // recharge every step, inflating surface_removed to ~8% of recharge while the water sits in storage (found
  // via tests/fsm_fullness + fsm_conservation once the active-set skim delivers its captured water to FSM).
  // So the inferred TOTAL ocean loss is recharge + boundary_inflow - evap - removed_after_step - d_stored, checked
  // against ALL THREE ways out (Darcy outflow, surface water to the sea, surface water over a catchment boundary). evap (taper 2) leaves to the atmosphere.
  // removed_after_step is the water surface_water.remove_after_step deleted, which leaves the model; until 2026-12-25 it was booked in
  // surface_removed, so these books left it out, and budget_residual grew by 4.9e-01 of the recharge on
  // tests/lake_in_solve's shipped fixture (benchmark/minneopa/results.txt, section 64). See
  // benchmark/WATER_BUDGET.md.
  const double ocean_loss_closing  = model_ocean_loss_closing(global_added_recharge, global_boundary_inflow,
                                                              global_evap_removed, global_removed_after_step, d_stored);
  const double budget_residual     = ocean_loss_closing - global_ocean_outflow - global_loss_to_ocean
                                 - global_loss_over_boundary;

  // EXACT (machine-zero) budget residual from the solver's accumulated discrete terms (Picard path):
  // storage_change = solver_recharge - ocean_outflow - surface_removed holds to the SNES tolerance,
  // so this residual is ~0 (unlike the physical budget_residual, which carries the BDF2-startup gap).
  // Its departure from 0, once the numerics are exact, is a clean measure of any UNaccounted vertical
  // flux (e.g. evap_mode-0 surface discard / the water handed to FSM). See benchmark/WATER_BUDGET.md.
  // Meaningless if any step ran under a scheme the accumulator cannot express as one per-step identity.
  // Report NaN rather than a number, so a stale zero is never mistaken for a closed budget. Every
  // scheme currently in the code CAN be expressed, TR-BDF2 included (its two stages telescope; see
  // src/tr_bdf2_coefficients.hpp), so this guard is now a backstop for a future scheme rather than a
  // live case -- but it stays, because the failure it prevents is silent.
  // + global_boundary_inflow, and the SIGN IS THE POINT (#105): the off-map ghost flux under
  // boundaries.land: neumann_toposlope is a SOURCE, not a sink. Terrain rising away from the domain edge
  // puts h_ghost above h_edge and drives water IN. It is added alongside recharge rather than subtracted
  // alongside the outflows, and it is a separate term rather than part of global_ocean_outflow because
  // water arriving from off-map upslope is not ocean outflow -- folding them together would close the
  // ledger while describing the wrong physics. Zero by construction on a flat edge, and on every
  // ocean-ringed fixture (no land edge at all), which is why no budget suite ever saw it.
  const double exact_budget_residual = arp.exact_budget_valid
                                           ? solver_ledger_residual(global_solver_recharge, global_boundary_inflow,
                                                                    global_storage_change, global_ocean_outflow,
                                                                    global_surface_removed, global_evap_removed)
                                           : std::numeric_limits<double>::quiet_NaN();

  textfile << params.cycles_done << " " << total_wtd_change << " " << GW_wtd_change << " " << wtd_mid_change << " "
           << abs_total_wtd_change << " " << abs_GW_wtd_change << " " << abs_wtd_mid_change << " "
           << params.infiltration_change << " " << global_added_recharge << " " << global_loss_to_ocean << " "
           << wtd_sum << " " << global_surface_removed << " " << global_ocean_outflow << " "
           << stored_volume << " " << ocean_loss_closing << " " << budget_residual << " "
           << exact_budget_residual << " " << global_evap_removed << " "
           // Columns 19-20: the two input channels whose sum is column 9. APPENDED so every existing
           // column index stays put -- three test scripts parse this file positionally.
           << global_recharge_direct << " " << global_runoff_to_surface << " "
           // Columns 21-23: the DENOMINATORS. Elapsed time is ACCUMULATED from the accepted steps, not
           // derived as cycles_done*report_seconds: that derivation assumes every cycle covers one
           // report span, which is true for the fixed-dt and adaptive loops but FALSE for
           // -wtm_dt_continuation, whose loop runs report_steps STEPS at a dt it may grow. The derived
           // form reported 20.000 yr for a continuation run that had simulated 5.77 yr.
           << params.elapsed_time_s << " "
           << params.solves_done << " " << params.rejects_done << " "
           // Columns 24-25: per-cycle change in WATER VOLUME (|S*Dwtd|), the units the model's own
           // equilibrium stop, adaptive step target and budget all use. Column 5 remains the HEAD change.
           << params.last_cycle_dw_volume << " " << params.last_cycle_rms_volume << " "
           // Column 26: the off-map ghost flux (#105), reported rather than left visible only
           // through the residual it participates in. Exactly 0 on a flat land edge and on any
           // ocean-ringed domain -- a null the residual alone cannot distinguish from two
           // errors cancelling.
           << global_boundary_inflow << " "
           // Column 27: the infiltration-excess DEBIT. Equals column 20 under the
           // debit-once-per-parcel invariant; tests/runoff_split asserts it per run.
           << global_infiltration_excess_debited << " "
           // Column 28: coupling passes TAKEN, summed over accepted steps. Written directly rather
           // than reduced: take_step() runs the same pass loop on every rank, so the counter is
           // already identical everywhere -- same as solves_done and rejects_done above.
           << params.coupling_passes_total << " "
           // Column 29: the water the table of record does not show (ArrayPack::water_in_transit), which
           // stored_volume (column 14) includes. Reported so that the difference between the written table
           // and the budget's stored water is never silent.
           << arp.water_in_transit << " "
           // Column 30: the water surface_water.remove_after_step took out of the model (2026-12-25), a loss in
           // column 15 and so in column 16. 0 wherever the key is false.
           << global_removed_after_step << " "
           // Column 31: the surface water that left over a catchment boundary (2026-12-25), a term of column 16
           // beside column 10, which is what went to the sea. 0 where the study area has no such boundary.
           << global_loss_over_boundary << " "
           // Column 32: the UNMET ET (2026-12-26), the potential evaporation the extinction depth turned off below
           // ground, beside column 18. NOT WATER: in no balance, so no residual above reads it. 0 in the sequentially coupled model.
           << global_et_not_applied << " " << std::endl;

  textfile.close();
}
