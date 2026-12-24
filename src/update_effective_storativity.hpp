#pragma once

#include <cmath>

// Smoothing width (metres) of the specific-yield -> surface-water transition at the land surface
// in the effective-storativity V(w). Default 0.01 m (1 cm); represents sub-grid land-surface
// roughness, physically defensible up to ~10 cm (esp. with large cells). Always on (no piecewise
// V form is wired); settable via -wtm_storativity_surface_smoothing_width.
//
// RECOMMENDATION (cold-start conditioning; see benchmark/SURFACE_SMOOTHING_STABILIZATION.md): the
// wtd=0 storativity jump is a driver of the frozen-coefficient contraction failure ("disease 2").
// A WIDER width (~0.1-0.5 m), composed with -wtm_Tbar, cuts cold-start iterations ~16-24% for BOTH
// Anderson and Picard (island AND 384k Esquibel) and lifts Picard's island ceiling 1->2 wk -- a real
// conditioning/speed win. It does NOT raise Anderson's step ceiling, and it SHIFTS the shallow-cell
// equilibrium ~0.2-0.35% (0.5 m; larger widths distort more -- 0.5 m is the sweet spot). Kept at the
// 0.01 m DEFAULT to preserve v2.0.1 numbers; raise it per-run when you want the speedup and can accept
// the small equilibrium shift.
extern double g_storativity_surface_smoothing_width;

// [WIP experiment -wtm_extended_soil] Treat the aquifer as continuing infinitely ABOVE the land
// surface: storativity = porosity everywhere (no jump to 1 for surface water), transmissivity
// continues past wtd=0 (no clamp), recharge always partitions as rech/porosity. This removes the
// wtd=0 FREE BOUNDARY from the GW time-stepping so the solve stays smooth (2nd order); the real
// surface is truncated later at the FSM handoff (excess -> depressions/off-map). See
// BDF2_RECHARGE_ORDER.md. Default off; when off, all functions use the standard surface physics.
extern bool g_extended_soil;
// STANDING WATER FOLLOWS THE PLAIN RULE (routing: in_solve; Andy, 2026-12-20: "Standing water must
// follow the plain rule"). Above the surface the stored water is the stored water of a cell full to
// its surface plus the depth of water standing on it, exactly: a lake's volume is its area times
// its depth. The smooth blend of the porosity into 1 stays for GROUND (wtd <= 0), where the solve
// needs it. Off by default: the shipped model's storage law, and its numbers, do not change. It is
// one switch in the one definition of the law, so the solve, the budget, the lake walk and the
// restart file cannot disagree about it.
extern bool g_plain_standing;
// TRIAL, OFF BY DEFAULT (WTM_SURFACE_TAPER=1, read in WTM.cpp; routing: in_solve only). THE LINEAR TAPER AT THE LAND
// SURFACE (Andy, 2026-12-24: "let's smooth the storage both below the surface and above the surface. There is some
// amount of roughness at the land surface"). The specific yield rises in a straight line from the porosity at one
// smoothing width e below the surface to 1 at e above it. So it has no jump at wtd = 0, where the law above goes from
// (1 + p)/2 to 1; and outside the band the stored water is exactly p wtd below and wtd above, the sharp law
// FillSpillMerge counts by. Within the band standing water of depth d holds less than d: standing_shortfall().
extern bool g_surface_taper;

// How much less than its depth the water standing d deep holds under the taper, per unit of (1 - porosity): d/2 -
// d^2/(4 e) up to the width e and e/4 beyond. storedVolume(d) - storedVolume(0) = d - (1 - porosity) x this. The lake
// walk sums it over a lake's grounds (lake_network.hpp), so the solve and the walk count a lake by one law.
inline double standing_shortfall(const double depth) {
  const double e = g_storativity_surface_smoothing_width;
  if (!g_surface_taper || !(depth > 0.0)) return 0.0;
  return depth < e ? depth * (0.5 - depth / (4.0 * e)) : 0.25 * e;
}
// Its slope in the depth: 1/2 at the surface, none beyond the width.
inline double standing_shortfall_slope(const double depth) {
  const double e = g_storativity_surface_smoothing_width;
  return g_surface_taper && depth >= 0.0 && depth < e ? 0.5 - depth / (2.0 * e) : 0.0;
}

// Stored water per unit area V(wtd) (smooth C-inf), its INVERSE, its derivative dV/dwtd (the TANGENT
// specific yield), and updateEffectiveStorativity, the SECANT of V (a 2-level backward-Euler
// construction). V and its tangent serve the BDF2-on-V storage discretization, which applies the
// 3-level BDF2 difference to V directly and uses the tangent as the operator diagonal. The inverse is
// the water-table depth whose stored water is `volume`, in closed form (V is monotone, with slope
// between porosity and 1); it is used where water counted some other way has to be written into the
// table without changing how much the solve finds there: FillSpillMerge under routing: impulse
// (WTM.cpp).
//
// DEFINED HERE, INLINE, since 2026-12-21. They are a few operations each and are called for every
// cell at every evaluation of the residual; as calls into update_effective_storativity.cpp they were
// 12 % of the instructions of a run (benchmark/red_lakes/results_profile.txt).

// Stored water per unit area V(wtd). Smooth (C-inf) blend: slope ~1 above the surface (surface
// water), ~porosity below (specific yield), over a g_storativity_surface_smoothing_width transition.
// Extended-soil: slope porosity everywhere (aquifer continues above the surface, no jump to 1).
inline double storedVolume(const double wtd, const double porosity) {
  if (g_extended_soil) return porosity * wtd;
  const double eps = g_storativity_surface_smoothing_width;
  if (g_surface_taper) {
    if (wtd >= eps) return wtd;
    if (wtd <= -eps) return porosity * wtd;
    return porosity * wtd + (1.0 - porosity) * (wtd + eps) * (wtd + eps) / (4.0 * eps);
  }
  if (g_plain_standing && wtd > 0.0) return 0.5 * eps * (1.0 - porosity) + wtd;   // full to the surface, plus the depth standing on it
  return 0.5 * (wtd * (1.0 + porosity) + std::sqrt(wtd * wtd + eps * eps) * (1.0 - porosity));
}

// Inverse of storedVolume. With a = (1+porosity)/2 and b = (1-porosity)/2, V = a w + b sqrt(w^2 + eps^2)
// rearranges to porosity w^2 - 2 a V w + V^2 - b^2 eps^2 = 0; the root with V - a w >= 0 is the one
// below. At eps = 0 it is V above the surface and V / porosity below it, the sharp corner.
inline double wtdFromStoredVolume(const double volume, const double porosity) {
  if (g_extended_soil) return volume / porosity;
  const double eps = g_storativity_surface_smoothing_width;
  if (g_surface_taper) {
    if (volume >= eps) return volume;
    if (volume <= -porosity * eps) return volume / porosity;
    // inside: with u = wtd + eps and k = (1 - porosity) / (4 eps), k u^2 + porosity u = volume + porosity eps
    const double k = (1.0 - porosity) / (4.0 * eps), r = volume + porosity * eps;
    return 2.0 * r / (porosity + std::sqrt(porosity * porosity + 4.0 * k * r)) - eps;
  }
  const double a   = 0.5 * (1.0 + porosity);
  const double b   = 0.5 * (1.0 - porosity);
  if (g_plain_standing && volume > b * eps) return volume - b * eps;
  return (a * volume - b * std::sqrt(volume * volume + porosity * eps * eps)) / porosity;
}

// THE ADAPTIVE ESTIMATE'S LINE, IN STORED WATER (benchmark/minneopa/results.txt, 61; Andy, 2026-12-26).
// The stored water on the straight line in time through two states, a and b, at s times the interval
// from a to b beyond a: V(a) + s (V(b) - V(a)). The estimate (transient_groundwater.cpp) extrapolates the
// start of the step and TR-BDF2's first stage to the end of the step with s = 1/gamma, and the history
// predictor of the other integrators the last two states with s = 1 + omega; it then measures the
// deviation from the solution in stored water. The line is drawn in the quantity it is measured in, and
// in the quantity the scheme itself steps (TR-BDF2's stages are written in V, tr_bdf2_coefficients.hpp).
// UNTIL THEN THE LINE WAS DRAWN IN HEAD. V bends at the surface over the smoothing width eps (slope
// (1+p)/2 at wtd = 0, p below), so a table leaving the surface with a smooth outflow is a straight line
// in water and a bent one in head, and the head line missed the end of the step by
// (1/gamma - 1)(1 - p) eps / 2 of water (2.652e-03 m at p = 0.25, eps = 0.01) at ANY step length: a
// floor under the estimate, not an error of the step, which no shrink could get under. The shipped
// default refused saturated starts on it (Corsica, tests/ghost_cell) and at error_tol 1e-3 sat on it.
inline double est_line_volume(const double wtd_a, const double wtd_b, const double s, const double porosity) {
  const double va = storedVolume(wtd_a, porosity);
  return va + s * (storedVolume(wtd_b, porosity) - va);
}

// Tangent specific yield dV/dwtd (the head-consistent coefficient for BDF2-on-V).
inline double specificYield(const double wtd, const double porosity) {
  if (g_extended_soil) return porosity;
  const double eps = g_storativity_surface_smoothing_width;
  if (g_surface_taper) {
    if (wtd >= eps) return 1.0;
    if (wtd <= -eps) return porosity;
    return porosity + (1.0 - porosity) * (wtd + eps) / (2.0 * eps);
  }
  if (g_plain_standing && wtd > 0.0) return 1.0;
  return 0.5 * ((1.0 + porosity) + wtd * (1.0 - porosity) / std::sqrt(wtd * wtd + eps * eps));
}

// Effective storativity = SECANT of V between my_original_wtd and my_new_wtd (a 2-level
// backward-Euler construction; exact volume change for BE). Near-equal wtds fall back to the
// tangent dV/dwtd to avoid 0/0.
inline double updateEffectiveStorativity(const double my_original_wtd, const double my_new_wtd, const double my_porosity) {
  if (g_extended_soil) return my_porosity;
  const double dwtd = my_new_wtd - my_original_wtd;
  if (std::abs(dwtd) > 1e-10) {
    return (storedVolume(my_new_wtd, my_porosity) - storedVolume(my_original_wtd, my_porosity)) / dwtd;
  }
  return specificYield(my_original_wtd, my_porosity);
}
