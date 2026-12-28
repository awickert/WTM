#ifndef WTM_RUNOFF_SPLIT_HPP
#define WTM_RUNOFF_SPLIT_HPP

// HOW THE RUNOFF RATIO SPLITS THE RAIN: surface_water.runoff_ratio_of (Andy, 2026-12-26: "Include in the yaml a setting
// for how runoff ratio operates"; required whenever a runoff ratio is set: "Making it required is safer. Yes.").
//
// ONE FUNCTION decides, for a cell, what runs off, what reaches the ground, and what precipitation the land
// evaporation below ground is met from, so the three cannot disagree. Both models call it (the fully coupled model's
// build, cell path, extended FSM and BVP; the sequentially coupled model's build and its per-pass update). Pure arithmetic: rates
// or depths, as long as P and E are in the same units.
//
//   precipitation   the ratio takes its share of the rain first: runoff r P (where P > 0), and evaporation is met
//                   from what reaches the ground, (1 - r) P. Andy, 2026-12-26: "This is a good question because our
//                   old runoff ratio was applied to recharge = P - ET. The new one makes more sense. ET should apply
//                   only to what infiltrates."
//   surplus         v2.0.1's rule (irf.cpp 361-374 at the tag): the ratio takes its share of what precipitation leaves
//                   after evaporation, runoff r max(0, P - E), and evaporation is met from all of P. A runoff-ratio
//                   raster made for v2.0.1 means the same here. E is the evaporation the model nets: in the
//                   fully coupled model the land rate L on every land cell, wet or dry (no step-start wet/dry decision;
//                   option a1, CONFIRMED by Andy 2026-12-26: against v2.0.1's open-water rate on cells wet at the step's
//                   start, a2, it ends in the same state to 1.9e-13 m of water, shoreline included, Agate job
//                   11318895); in the sequentially coupled model its ET_eff (the
//                   tapered one under et_iterated) or, with the tapers off, max(0, P - ET) / P - open-water ET as
//                   v2.0.1 netted it.
//
// A RATIO OF 0 IS NO RATIO (confirmed by Andy 2026-12-26): it splits nothing, and runoff_ratio_of is refused with it.
//
// IDENTITY (tests: src/test_runoff_split.cpp): runoff + ground = P, in both modes, for any r in [0, 1].

#include <algorithm>
#include <stdexcept>
#include <string>

namespace wtm {

enum class RunoffOf { precipitation, surplus };

inline RunoffOf runoff_of_from_name(const std::string& name) {
  if (name == "precipitation") return RunoffOf::precipitation;
  if (name == "surplus") return RunoffOf::surplus;
  throw std::runtime_error("config: surface_water.runoff_ratio_of must be `precipitation` or `surplus` (v2.0.1's rule), not `" +
                           name + "`.");
}
inline const char* runoff_of_name(const RunoffOf m) { return m == RunoffOf::surplus ? "surplus" : "precipitation"; }

struct RunoffSplit {
  double runoff;   // what the ratio sends off over the surface
  double ground;   // what reaches the ground: P - runoff
  double met;      // the precipitation the land evaporation below ground is met from (wtm::land_rate's P)
};

// P precipitation, E the evaporation the mode nets (read only by `surplus`), r the runoff ratio. The arithmetic is
// the builds' own, operand for operand, so a mode reproduces the results it replaced bit for bit: r * P where P > 0;
// r * (P - E) where P - E > 0.
inline RunoffSplit split_rain(const double P, const double E, const double r, const RunoffOf mode) {
  if (mode == RunoffOf::surplus) {
    const double net    = P - E;
    const double runoff = (net > 0) ? r * net : 0.0;
    return {runoff, P - runoff, P};
  }
  const double runoff = (P > 0) ? r * P : 0.0;
  return {runoff, P - runoff, P - runoff};
}

}  // namespace wtm

#endif
