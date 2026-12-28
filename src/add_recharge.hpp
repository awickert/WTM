#pragma once

#include <algorithm>

#include "ArrayPack.hpp"

extern bool g_extended_soil;  // [WIP] aquifer continues above surface; see update_effective_storativity.hpp

// VOLUME-BASED recharge. `my_rech` is the recharge water DEPTH for this step (rate*dt), signed:
// >0 recharge, <0 net evaporation. Returns the effective DEPTH (volume per unit area) to add to the
// stored-water balance V(wtd); the residual scales it by 1/storativity for its head-form units, so the
// realized volume is exactly this depth regardless of scheme. The pore-space-vs-surface-water partition
// is NOT baked here -- it is resolved dynamically by storedVolume() in the residual, so a cell that
// crosses the land surface within a step is handled CONSISTENTLY across every time-integration scheme.
//
// This replaces the old `/porosity` HEAD conversion, which -- computed from the STARTING water table and
// then re-scaled by each scheme's storativity (secant for backward-Euler, tangent for TR-BDF2 /
// BDF2-on-V) -- over-scaled surface-crossing cells by S/porosity and made the schemes disagree in the
// dt->0 limit. That defect is inherited from v2.0.1 (the old body was byte-identical upstream); it is
// dormant at equilibrium and bites transient surface-crossing cells. See
// benchmark/TRANSIENT_RECHARGE_INCONSISTENCY.md.
//
// ★ SIGNED, AND UNCLIPPED (Andy, 2026-10-03: "Just a negative recharge. That's all. Living in the same
// place in the numerics as a positive recharge would."). A negative depth is net evaporation and it
// rides exactly the path a positive depth does -- no branch, no cap, no sign test.
//
// WHAT WAS HERE BEFORE, and why removing it is the whole change: this function clipped twice. Below the
// surface it returned `(my_rech > 0) ? my_rech : 0`, DISCARDING net evaporation outright; at a ponded
// cell it capped the removal at `-my_wtd`, stopping evaporation exactly at the land surface. Its
// comment stated the policy -- "it never draws down groundwater" -- so the behaviour was intended, not
// an oversight. It also meant the build-time `max(0, precip - evap)` was not the only clip: removing
// that one alone would have changed nothing, because this one zeroed the result anyway.
//
// WHY NO SPECIAL HANDLING IS NEEDED. The pore-space-vs-surface-water partition is resolved dynamically
// by storedVolume() in the residual, not baked here, so a cell crossing the land surface within a step
// is handled consistently by every integration scheme -- in either direction. A negative depth is
// simply the same volume with the other sign.
//
// NOT BOUNDED BY DEPTH. Nothing here stops an arid cell drawing the table down indefinitely; the
// depth-limited form is evapRemoval()'s accessTaper on the taper-ON path
// (evaporation.method: implicit_sink with extinction.acts_on: deficit), which is a different mechanism in a different
// place; ET_eff (method: iterated) is another. See #137.
inline double add_recharge(const double my_rech, const double my_wtd, const double my_porosity) {
  (void)my_porosity;  // partition is now dynamic (storedVolume in the residual); no /porosity here.
  (void)my_wtd;       // no longer consulted: the sign of my_rech is the whole story.
  // Extended-soil: aquifer everywhere; the residual scales this depth by porosity.
  if (g_extended_soil) return my_rech;
  return my_rech;
}
