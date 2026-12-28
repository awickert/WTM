#pragma once

// THE ET ACCESSIBILITY RAMP A(wtd), in ONE place.
//
// A(wtd) is 1 at and above the land surface, falls as a C2 quintic smootherstep, and reaches exactly 0
// at the extinction depth wtd = -d_ext. It expresses the physical statement in config_sequentially_coupled.yaml's own words:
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
// A'(wtd) peaks at 30/(16 d_ext) -- about 0.23 per meter at the 8 m default -- which bounds how hard
// ET_eff can respond to a moving table and is why its feedback is the gentlest of the coupling's
// state-dependent terms.

// TWO SHAPES SINCE 2026-12-21 (evaporation.extinction.shape), and still ONE place. The paragraphs above
// describe the CURVE, the only shape until then. The LINE, the default since, is straight in STORED WATER from 0 at the
// extinction depth to 1 at the surface: with it a cell's stored water below ground obeys a linear
// equation, which the lake method (model: fully_coupled) solves exactly, with no time steps
// (wtm::LineRamp in evaporation_path.hpp, which is this same line: a unit case holds the two
// together). The line keeps what the paragraph on smoothness asks for: it spans the whole
// extinction depth, so a cell that over-draws finds less evaporation and not none. It gives up the
// C2 ends: its slope steps at the surface and at the extinction depth, though its value does not.
// The two shapes differ by up to a tenth of the land rate, so they are different physics, and the
// choice is the config's. Stored water is the porosity times the depth except in the last
// centimeter under the surface, so the line is straight in depth except there.

#include "update_effective_storativity.hpp"

namespace wtm {

enum class DepthRamp { curve, line };
// Set once at startup from evaporation.extinction.shape (WTM.cpp), before anything evaporates.
inline DepthRamp g_depth_ramp = DepthRamp::curve;

// THE CURVE. A(wtd): 1 at/above the surface, 0 at or below -d_ext, C2 quintic in between. d_ext > 0.
// Called by name only by the legacy method: implicit_sink, which is built on its smoothness and
// which the line is refused with (parameters.cpp); everything else calls depthRamp below.
inline double etAccessRampCurve(const double wtd, const double d_ext) {
  if (wtd >= 0.0) return 1.0;      // at/above the surface: fully accessible
  if (wtd <= -d_ext) return 0.0;   // at/below the extinction depth: inaccessible
  const double u = (wtd + d_ext) / d_ext;              // (0,1): 0 at -d_ext, 1 at the surface
  return u * u * u * (u * (6.0 * u - 15.0) + 10.0);    // smootherstep, C2 at both ends
}

// dA/dwtd, the exact derivative of etAccessRamp. >= 0 everywhere, 0 at both ends (C2), peak
// 30/(16 d_ext) at u = 1/2. Non-negative by construction, which is what makes an ET removal built on
// this ramp SPD-preserving without a clamp.
inline double etAccessRampCurveTangent(const double wtd, const double d_ext) {
  if (wtd >= 0.0 || wtd <= -d_ext) return 0.0;
  const double u = (wtd + d_ext) / d_ext;
  return 30.0 * u * u * (1.0 - u) * (1.0 - u) / d_ext;  // p'(u)/d, p'(u) = 30 u^2 (1-u)^2
}

// THE LINE, in stored water: (V(wtd) - V(-d_ext)) / (V(0) - V(-d_ext)) between the two, V the
// model's storedVolume. The porosity is needed for V and is therefore an argument of every call.
inline double etAccessRampLine(const double wtd, const double d_ext, const double porosity) {
  if (wtd >= 0.0) return 1.0;
  if (wtd <= -d_ext) return 0.0;
  const double dry = storedVolume(-d_ext, porosity);
  return (storedVolume(wtd, porosity) - dry) / (storedVolume(0.0, porosity) - dry);
}

// THE RAMP THE RUN USES: the shape the config chose.
inline double depthRamp(const double wtd, const double d_ext, const double porosity) {
  return g_depth_ramp == DepthRamp::line ? etAccessRampLine(wtd, d_ext, porosity) : etAccessRampCurve(wtd, d_ext);
}

}  // namespace wtm
