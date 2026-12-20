#ifndef WTM_EVAPORATION_PATH_HPP
#define WTM_EVAPORATION_PATH_HPP

// EVAPORATION ALONG THE PATH A CELL TAKES THROUGH A STAGE (dev.evaporation_path; EXPERIMENT of
// 2026-12-19; benchmark/marginal_lake_evaporation/crossing/README.md).
//
// A cell evaporates at the open-water rate while it holds standing water and at the land rate,
// reduced with the depth of its water table, otherwise. Decided from the state at one moment and
// charged for a whole step, that rule is wrong by the time the cell spent in the other state, and
// decided between coupling passes it is also a pass late. Andy, 2026-12-19: the rates are constant
// over a stage, so the moment at which the cell crosses the surface can be FOUND, and the stage's
// evaporation taken along the path instead of from either end.
//
// This is that calculation for one cell and one stage. Given where the cell starts, the inflow it
// receives (everything except evaporation, as a constant rate), and the stage's length, it
// follows the cell through three states and returns where it ends and what it evaporated:
//
//   standing water   stored water falls or rises at  inflow - open-water rate
//   at the surface   the cell SITS there when the inflow lies between the land rate and the
//                    open-water rate: as water it would dry, as land it would refill. It
//                    evaporates exactly its inflow.
//   below ground     stored water changes at  inflow - land rate x A(depth),  A the depth ramp
//
// The depth ramp and the crossing are therefore one function, and it is continuous in the inflow.
// The solve asks it, at every trial water table, "where would this inflow have taken the cell?"
// and the residual is the difference from the trial (transient_groundwater.cpp). Nothing is
// decided between passes.
//
// A cell that may not hold standing water (no lake stands on it: its ceiling is the land surface)
// has no switch: it evaporates at the land rate at and above the surface, and the active set
// sheds what would rise above it, as before.
//
// Pure function over plain numbers: no PETSc, no MPI. Stored water is the model's own
// storedVolume(wtd, porosity), so the surface is storedVolume(0, porosity).

#include "update_effective_storativity.hpp"

#include <algorithm>
#include <cmath>

namespace wtm {

struct EvapPath {
  double stored_end;    // stored water at the end of the stage (m), before any ceiling is applied
  double evaporated;    // evaporation over the stage (m of water)
  double at_surface = -1.0;   // when the cell first stood at or above the surface, from the start of the stage; -1: never
};

// stored0   stored water at the start of the stage, storedVolume(wtd, porosity) (m)
// inflow    everything the cell receives except evaporation, as a rate over the stage (m/s; may be negative)
// tau       length of the stage (s)
// open, land  evaporation rates (m/s): open water, and land at the surface
// ramp      A(wtd) in [0, 1], 1 at and above the surface
// pondable  may the cell hold standing water (does a lake stand on it)?
// nsub      sub-intervals for the part below ground, where the ramp makes the rate nonlinear
template <class Ramp>
inline EvapPath evaporation_path(const double stored0, const double inflow, const double tau, const double open,
                                 const double land, const double porosity, const bool pondable, Ramp&& ramp,
                                 const int nsub = 16) {
  const double surface = storedVolume(0.0, porosity);
  const double above   = pondable ? open : land;      // the rate while stored water is above the surface
  double S = stored0, E = 0.0, left = tau;
  double first = (stored0 >= surface) ? 0.0 : -1.0;
  const double h = tau / nsub;
  const auto below_rate = [&](const double s) {
    return inflow - land * ramp(std::min(0.0, wtdFromStoredVolume(s, porosity)));
  };
  for (int guard = 0; guard < 8 * nsub && left > 1e-12 * tau; guard++) {
    const double step = std::min(h, left);
    if (S > surface) {
      const double r = inflow - above;
      if (r >= 0.0 || S + r * step >= surface) { S += r * step; E += above * step; left -= step; }
      else { const double tc = (S - surface) / (-r); E += above * tc; S = surface; left -= tc; }   // reaches the surface
    } else if (S == surface && inflow >= land) {
      if (inflow > above)  { S += (inflow - above) * step; E += above * step; }   // rises off the surface
      else                 { E += inflow * step; }                                // sits at the surface
      left -= step;
    } else {
      // Below ground (or leaving the surface downward): classical Runge-Kutta on the stored water.
      const double k1 = below_rate(S), k2 = below_rate(S + 0.5 * step * k1), k3 = below_rate(S + 0.5 * step * k2),
                   k4 = below_rate(S + step * k3);
      const double Sn = S + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
      if (Sn > surface) {
        const double theta = (surface - S) / (Sn - S);   // the part of the sub-interval spent below ground
        E += inflow * theta * step - (surface - S);
        S = surface; left -= theta * step;
        if (first < 0.0) first = tau - left;
      } else {
        E += inflow * step - (Sn - S);
        S = Sn; left -= step;
      }
    }
  }
  return {S, E, first};
}

}  // namespace wtm

#endif
