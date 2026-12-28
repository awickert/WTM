#ifndef WTM_RECHARGE_BUILD_HPP
#define WTM_RECHARGE_BUILD_HPP

// ONE CELL OF THE STEP'S RECHARGE BUILD AND ITS ET_eff LEVEL, out of WTM.cpp (2026-12-26) so that the unit tests can call
// the split where it happens (src/test_runoff_split.cpp). Both recharge paths of WTM.cpp (distributed_recharge and
// build_step_recharge) and the per-pass update call these; nothing else changed in the move.

#include "et_access_ramp.hpp"     // depthRamp
#include "evaporation_path.hpp"   // land_rate
#include "runoff_split.hpp"       // split_rain, RunoffOf

#include <algorithm>

namespace wtm {

constexpr double RECHARGE_SECONDS_IN_A_YEAR = 31536000.;   // WTM.cpp's seconds_in_a_year

// ET_eff's DEPTH for one cell and one step (#137). ONE expression, called by the build and by the
// per-pass update (update_et_eff_for_next_pass), so the two cannot drift apart -- a level computed one
// way and corrected another way would leave the grid carrying neither.
//
//     wtd > 0    open_water_evaporation * dt     standing water evaporates at the OPEN-WATER rate
//     otherwise  ET_input * A(wtd) * dt          the land rate, ramped to zero at -d_ext
//
// THE OPEN-WATER BRANCH IS ANDY'S DECISION OF 2026-12-10. Until then a ponded cell had A = 1 and lost the
// LAND `evaporation` rate, and open_water_evaporation was never read (benchmark/ET_EFF_DESIGN.md sec 10).
// The test is the one the taper-off build has always used to pick P - open_water_evaporation (wtd > 0,
// build_cell below), on the same table the ramp reads. It is a HARD switch at the surface: no blend width
// was chosen, so none is invented here; whether the jump makes a shoreline cell alternate between passes
// or steps is measured, not assumed (ET_EFF_DESIGN.md sec 10).
// MET (2026-12-26): the depth of precipitation that meets the land rate below ground, taken at any depth, the ramp
// tapering only the rest (land_rate). 0 under evaporation.extinction.acts_on: all, method: iterated's default, where
// ET_eff tapers all of ET as it always has (0 + L A is L A to the bit); split_rain's met share under acts_on: deficit (the July rule,
// the fully coupled model's).
inline double et_eff_depth(const float evap_f, const float owe_f, const double dt, const double wtd,
                                  const double d_ext, const double porosity, const double met) {
  if (wtd > 0) return static_cast<double>(owe_f) / RECHARGE_SECONDS_IN_A_YEAR * dt;
  return land_rate(static_cast<double>(evap_f) / RECHARGE_SECONDS_IN_A_YEAR * dt, met).at(depthRamp(wtd, d_ext, porosity));
}

// ONE CELL OF THE STEP'S RECHARGE BUILD, defined ONCE for both recharge paths (#137): the evaporation
// rule, ET_eff, and the infiltration-excess split, in the order
//     P  ->  - ET_eff  ->  x r
// The distributed build (distributed_recharge) and the serial rank-0 build (build_step_recharge) each
// loop over their own cells and call this, so the two cannot drift apart -- they had: the serial copy
// never booked its debit and kept a stale held share where recharge went non-positive. The forcing
// arrives as FLOAT because that is what the rasters hold and what both loops always read, and the
// arithmetic below is the two loops' own, operand for operand, so both stay bit-identical to before.
//   rech    the depth the solve receives from the forcing this step (before the coupling's terms)
//   et_eff  the ET_eff level the grid carries; 0 unless et_iterated, and 0 on ocean cells
//   ie      the infiltration excess held for the handoff; r * rech on land where rech > 0, else 0
struct BuiltCell {
  double rech;
  double et_eff;
  double ie;
};
// THE SPLIT (2026-12-26): split_rain under surface_water.runoff_ratio_of, the one function both models use, with
// the arithmetic each branch had before, operand for operand, so the mode that reproduces a config's old results does
// so bit for bit (fully coupled: precipitation; sequentially coupled: surplus).
//   integrated      (the bool; the fully coupled model) P bare (ET is the solve's); the split of P against the land
//                   rate L (surplus: r max(0, P - L) on every land cell, wet or dry: option a1, confirmed by Andy
//                   2026-12-26; precipitation: r P).
//   et_iterated     surplus: r (P - ET_eff) where positive; precipitation: r P first, ET_eff taken from the rest.
//                   ET_eff below ground tapers ALL of the land rate with extinction.acts_on: all (the default, as
//                   before), or only the deficit beyond the precipitation split_rain says it is met from, with deficit
//                   (Andy's July rule, the fully coupled model's; Andy, 2026-12-26: "The separate model can have the July
//                   rule as an option.").
//   taper off       surplus: v2.0.1 exactly (r max(0, P - ET), or r (P - open-water ET) on standing water);
//                   precipitation: r P first, then the same netting of what reaches the ground.
//   surface_transition  r P (precipitation; surplus is refused there, parameters.cpp).
inline BuiltCell build_cell(const float precip_f, const float evap_f, const float owe_f, const float rratio_f,
                                   const double wtd, const bool land, const bool et_applied_elsewhere,
                                   const bool et_iter, const double d_ext, const double dt, const double porosity,
                                   const bool integrated, const RunoffOf mode, const bool taper_deficit) {
  BuiltCell c{0.0, 0.0, 0.0};
  const bool by_rain = (mode == RunoffOf::precipitation);
  if (et_applied_elsewhere) {
    // ET is handled elsewhere -- the solve (taper 2, or model: fully_coupled), or ET_eff below. Feed bare precipitation.
    const double P = precip_f / RECHARGE_SECONDS_IN_A_YEAR * dt;
    if (!land) { c.rech = P; return c; }
    if (et_iter) {
      // ET_eff, subtracted BEFORE the split under surplus (as it always was), AFTER it under precipitation. Its met
      // share (extinction.acts_on: deficit) is split_rain's: (1 - r) P under precipitation, all of P under surplus.
      const RunoffSplit first = split_rain(P, 0.0, rratio_f, mode);   // its met share does not read E
      c.et_eff = et_eff_depth(evap_f, owe_f, dt, wtd, d_ext, porosity, taper_deficit ? first.met : 0.0);
      const RunoffSplit sp = split_rain(P, c.et_eff, rratio_f, mode);
      c.ie   = sp.runoff;
      c.rech = by_rain ? sp.ground - c.et_eff : (P - c.et_eff) - c.ie;
      return c;
    }
    const double E = integrated ? static_cast<double>(evap_f) / RECHARGE_SECONDS_IN_A_YEAR * dt : 0.0;
    c.ie   = split_rain(P, E, rratio_f, integrated ? mode : RunoffOf::precipitation).runoff;
    c.rech = P - c.ie;
    return c;
  }
  // TAPER OFF: ET is netted from precipitation where the recharge is built. The DISPOSAL of standing water is not
  // decided here -- it is surface_water.remove_after_step's and the collector's (#130).
  if (land && by_rain) {
    const double P = precip_f / RECHARGE_SECONDS_IN_A_YEAR * dt;
    const RunoffSplit sp = split_rain(P, 0.0, rratio_f, mode);
    c.ie   = sp.runoff;
    c.rech = (wtd > 0) ? sp.ground - static_cast<double>(owe_f) / RECHARGE_SECONDS_IN_A_YEAR * dt
                       : std::max(0., sp.ground - static_cast<double>(evap_f) / RECHARGE_SECONDS_IN_A_YEAR * dt);
    return c;
  }
  if (wtd > 0) {
    // with surface water present: the open-water rate.
    c.rech = (precip_f - owe_f) / RECHARGE_SECONDS_IN_A_YEAR * dt;
  } else {
    // below the surface: ET is netted from precipitation and never exceeds it.
    c.rech = (std::max(0., static_cast<double>(precip_f) - evap_f)) / RECHARGE_SECONDS_IN_A_YEAR * dt;
  }
  // DEBIT 1 of 2, the infiltration excess -- see the invariant in couple_surface_and_recharge.
  // LAND CELLS ONLY, like ET_eff above and like the input booking (build_step_recharge). An ocean cell is a
  // Dirichlet boundary: the rain on it never enters the model, so no share of it can run off. Split there too
  // until 2026-12-24, the ocean ring's share was debited, handed over and booked as runoff (column 20), and so as
  // input, and then as water leaving for the ocean, both sides by the same amount, so the budget still closed:
  // on tests/lake_in_solve_budget (76 ocean cells of 400) with a runoff ratio of 0.3, the input read 7.04e-02 of
  // the rain on the land too much and the runoff channel 1.2346 x its share.
  if (land) {
    c.ie    = split_rain(c.rech, 0.0, rratio_f, RunoffOf::surplus).runoff;   // v2.0.1: r of the netted rech
    c.rech -= c.ie;
  }
  return c;
}

}  // namespace wtm

#endif
