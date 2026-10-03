#pragma once

// THE ET ACCESSIBILITY RAMP A(wtd), in ONE place.
//
// A(wtd) is 1 at and above the land surface, falls as a C2 quintic smootherstep, and reaches exactly 0
// at the extinction depth wtd = -d_ext. It expresses the physical statement in config.yaml's own words:
// "roots and capillarity cannot reach the table there, so an arid cell stops drawing down instead of
// running away."
//
// WHY IT IS A HEADER. It was a `static` inside transient_groundwater.cpp, where it serves taper 3's
// implicit ET sink. The ET_eff formulation of #137 needs the SAME ramp in WTM.cpp's coupling pass loop,
// and a second copy of a shape function is how two code paths quietly stop agreeing. One definition,
// two callers.
//
// SMOOTHNESS IS THE POINT, and it is why this cannot be a hard cutoff: the transition spans the WHOLE
// extinction depth (u = (wtd + d)/d), not a narrow band at the bottom. There is no threshold to relay
// across, so a cell that over-draws finds LESS ET on the next pass rather than none, and the balance
// against lateral inflow is a stable fixed point instead of a two-state cycle. Contrast the lakeshore
// flicker (#103), which needed exactly such a switch to oscillate.
//
// A'(wtd) peaks at 30/(16 d_ext) -- about 0.23 per metre at the 8 m default -- which bounds how hard
// ET_eff can respond to a moving table and is why its feedback is the gentlest of the coupling's
// state-dependent terms.

namespace wtm {

// A(wtd): 1 at/above the surface, 0 at or below -d_ext, C2 quintic in between. d_ext must be > 0.
inline double etAccessRamp(const double wtd, const double d_ext) {
  if (wtd >= 0.0) return 1.0;      // at/above the surface: fully accessible
  if (wtd <= -d_ext) return 0.0;   // at/below the extinction depth: inaccessible
  const double u = (wtd + d_ext) / d_ext;              // (0,1): 0 at -d_ext, 1 at the surface
  return u * u * u * (u * (6.0 * u - 15.0) + 10.0);    // smootherstep, C2 at both ends
}

// dA/dwtd, the exact derivative of etAccessRamp. >= 0 everywhere, 0 at both ends (C2), peak
// 30/(16 d_ext) at u = 1/2. Non-negative by construction, which is what makes an ET removal built on
// this ramp SPD-preserving without a clamp.
inline double etAccessRampTangent(const double wtd, const double d_ext) {
  if (wtd >= 0.0 || wtd <= -d_ext) return 0.0;
  const double u = (wtd + d_ext) / d_ext;
  return 30.0 * u * u * (1.0 - u) * (1.0 - u) / d_ext;  // p'(u)/d, p'(u) = 30 u^2 (1-u)^2
}

}  // namespace wtm
