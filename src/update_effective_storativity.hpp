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
  if (g_plain_standing && wtd > 0.0) return 0.5 * eps * (1.0 - porosity) + wtd;   // full to the surface, plus the depth standing on it
  return 0.5 * (wtd * (1.0 + porosity) + std::sqrt(wtd * wtd + eps * eps) * (1.0 - porosity));
}

// Inverse of storedVolume. With a = (1+porosity)/2 and b = (1-porosity)/2, V = a w + b sqrt(w^2 + eps^2)
// rearranges to porosity w^2 - 2 a V w + V^2 - b^2 eps^2 = 0; the root with V - a w >= 0 is the one
// below. At eps = 0 it is V above the surface and V / porosity below it, the sharp corner.
inline double wtdFromStoredVolume(const double volume, const double porosity) {
  if (g_extended_soil) return volume / porosity;
  const double eps = g_storativity_surface_smoothing_width;
  const double a   = 0.5 * (1.0 + porosity);
  const double b   = 0.5 * (1.0 - porosity);
  if (g_plain_standing && volume > b * eps) return volume - b * eps;
  return (a * volume - b * std::sqrt(volume * volume + porosity * eps * eps)) / porosity;
}

// Tangent specific yield dV/dwtd (the head-consistent coefficient for BDF2-on-V).
inline double specificYield(const double wtd, const double porosity) {
  if (g_extended_soil) return porosity;
  const double eps = g_storativity_surface_smoothing_width;
  if (g_plain_standing && wtd > 0.0) return 1.0;
  return 0.5 * ((1.0 + porosity) + wtd * (1.0 - porosity) / std::sqrt(wtd * wtd + eps * eps));
}

// TRIAL (explain-far-stops-trial-scale, not for merge): the scale the residual is divided by, continuous at the
// land surface. Under g_plain_standing the tangent above jumps from (1 + porosity) / 2 to 1 at wtd = 0, so a cell
// at its surface is scaled by one or the other by one unit in the last place of its head. This is the smooth
// blend's tangent, which the law has below the surface and which runs on continuously above it. A positive scale
// leaves the residual's root where it is.
inline double residualScaleSy(const double wtd, const double porosity) {
  if (g_extended_soil) return porosity;
  const double eps = g_storativity_surface_smoothing_width;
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
