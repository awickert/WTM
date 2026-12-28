#ifndef WTM_EVAPORATION_PATH_HPP
#define WTM_EVAPORATION_PATH_HPP

// EVAPORATION ALONG THE PATH A CELL TAKES THROUGH A STAGE (model: fully_coupled; built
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
//   below ground     stored water changes at  inflow - land_rate(land, precip).at(A(depth)),
//                    A the depth ramp: the land rate that precipitation meets at any depth, and
//                    the rest of it (the deficit) times A (land_rate below)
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
#include <type_traits>

namespace wtm {

// THE DEPTH RAMP AS A STRAIGHT LINE IN STORED WATER (Andy and Claude, 2026-12-21). Passed as the
// `ramp` of evaporation_path, it makes the path below ground EXACT.
//
// The ramp is the share of the land rate a cell below ground evaporates: 1 with its table at the
// surface, 0 at and below the extinction depth. As a line in stored water between those two,
//     A = (V - V_x) / (V_s - V_x),   V_s = storedVolume(0), V_x = storedVolume(-extinction_depth),
// the cell's stored water below ground obeys a linear equation, dV/dt = q - M - D A (M and D the met
// part of the land rate L and its deficit, land_rate below), whose solution is known: V goes to the
// level V_eq = V_x + (V_s - V_x) (q - M) / D, where evaporation equals the inflow q, as exp(-t / T)
// with T = (V_s - V_x) / D. The moment it reaches the surface (q > L) or the extinction depth
// (q < M) is one logarithm, and below the extinction depth it moves in a straight line at q - M.
// Where precipitation meets the whole land rate (D = 0) the ramp does nothing and the cell moves in
// a straight line at q - L everywhere below ground. So a path is at most three pieces, each written
// down: no steps, no error estimate, and no tolerance.
//
// Stored water below ground is the porosity times the depth except in the last centimeter under
// the surface (storativity_surface), so this is a straight line in DEPTH except there, where it
// bends as the storage law does: by at most V_s / (V_s - V_x) of the land rate, 0.2 % at a
// porosity of 0.25 and 8 m. The evaporation has the same value on both sides of each end of the
// line; only its slope changes there.
struct LineRamp {
  double extinction_depth;   // m, > 0
};

// THE LAND RATE BELOW GROUND: THE RAMP GATES ONLY THE DEFICIT (Andy, July 2026: awickert/WTM#4, commit 896ab5cb,
// benchmark/SURFACE_SINK_DESIGN.md sec 14e and 14f; restored in the fully coupled model 2026-12-26). The extinction
// depth was built for cells where evaporation exceeds precipitation. Evaporation that the cell's precipitation can
// meet is taken at any depth; only the rest, the deficit, needs the water table and tapers to nothing at the
// extinction depth:
//     rate = min(L, P) + (L - P)_+ x A
// with L the land rate, P the precipitation the land evaporation is met from (wtm::split_rain's `met`,
// src/runoff_split.hpp: under surface_water.runoff_ratio_of: precipitation the (1 - r) P that reaches the ground,
// decided 2026-12-26; under surplus all of P), and A the depth ramp. At and above the surface A = 1 and the rate is L, so the rate
// is continuous there whatever P is. From 2026-12-19 to 2026-12-26 the fully coupled model ramped ALL of L
// (dV/dt = q - L A), so a humid cell with its table below the extinction depth lost no evaporation and recharged all
// of P. Andy, 2026-12-26: "The 19th December version was never my intention."
// ONE DEFINITION: every consumer (the cell's path, the extended FSM's cells, steady_evaporation and the BVP, the
// books) takes the split from here.
//     met      the part precipitation meets, max(0, min(L, P)): taken at any depth. Never negative: a negative P
//              meets nothing, and a negative L (condensation) is all ramped, as before (my choice, to confirm).
//     deficit  L - met: the part the ramp gates. (L - P)_+ for L, P >= 0.
struct LandRate {
  double met;       // m/s
  double deficit;   // m/s
  double at(const double share) const { return met + deficit * share; }   // share = A, the depth ramp in [0, 1]
  // UNMET ET (2026-12-26, Andy: "yes record it"): the part of the land rate the ramp turns off, deficit x (1 - A).
  // Not water: demand that was not met, so it is in no balance. at(A) + unmet(A) is the land rate L at every A.
  double unmet(const double share) const { return deficit * (1.0 - share); }
};
inline LandRate land_rate(const double land, const double precip) {
  const double met = std::max(0.0, std::min(land, precip));
  return {met, land - met};
}

// THE PATH'S OWN RATE WHERE THE STORED WATER STANDS STILL (run.type: bvp, 2026-12-26;
// benchmark/BVP_DESIGN.md). On the line ramp the path below ground obeys dV/dt = q - E(V), E = M + D A(V)
// (land_rate), so a cell whose stored water does not move evaporates E(V) and no other amount, whatever the
// stage's length: the BVP's evaporation is this, and it is the path's, not a second rule. For a cell no lake stands
// on (the path's `pondable` false): the land rate at and above the surface, M at and below the extinction depth,
// and the line between. `slope` is d(rate)/d(stored water), 0 off the line.
// tests: "steady rate" in src/test_evaporation_path.cpp holds it to evaporation_path.
// Since 2026-12-26 the ramp gates only the deficit (land_rate above): at and below the extinction depth the cell
// evaporates the part precipitation meets, min(L, P), and the line runs from there to L at the surface.
struct SteadyEvaporation {
  double rate;    // m/s
  double slope;   // 1/s
  double unmet = 0.0;   // m/s: the land rate the ramp turns off there, LandRate::unmet (2026-12-26); rate + unmet = L
};
inline SteadyEvaporation steady_evaporation(const double stored, const double land, const double precip,
                                            const double porosity, const LineRamp ramp) {
  const double   surface = storedVolume(0.0, porosity);
  const double   dry     = storedVolume(-ramp.extinction_depth, porosity);
  const double   span    = surface - dry;
  const LandRate lr      = land_rate(land, precip);
  if (stored >= surface) return {land, 0.0, 0.0};
  if (stored <= dry) return {lr.met, 0.0, lr.unmet(0.0)};
  const double A = (stored - dry) / span;
  return {lr.at(A), lr.deficit / span, lr.unmet(A)};
}

struct EvapPath {
  double stored_end;    // stored water at the end of the stage (m), before any ceiling is applied
  double evaporated;    // evaporation over the stage (m of water)
  double at_surface = -1.0;   // when the cell first stood at or above the surface, from the start of the stage; -1: never
  // UNMET ET over the stage (m of water; 2026-12-26): the land rate the depth ramp turned off while the cell was below
  // ground, the integral of LandRate::unmet(A). Made piece by piece with `evaporated`, from the same pieces: on every
  // piece below ground it is the land rate times the piece's length less what the piece evaporated, and on every piece
  // at or above the surface it is nothing (the ramp is 1 there). So unmet + the evaporation below ground is the land
  // rate times the time below ground, exactly. NOT WATER: it is in no balance; the books report it beside the
  // evaporation (run log column total_et_not_applied_in_local_water_deficit).
  double unmet = 0.0;
};

// stored0   stored water at the start of the stage, storedVolume(wtd, porosity) (m)
// inflow    everything the cell receives except evaporation, as a rate over the stage (m/s; may be negative)
// tau       length of the stage (s)
// open, land  evaporation rates (m/s): open water, and land at the surface
// precip    the cell's precipitation rate as it reaches the ground (m/s): what of the land rate it meets is taken
//           at any depth, and only the rest is ramped (land_rate)
// ramp      A(wtd) in [0, 1], 1 at and above the surface
// pondable  may the cell hold standing water (does a lake stand on it)?
// pieces    the stage is cut into at least this many pieces before the error control below acts
//
// BELOW GROUND the ramp makes the rate depend on the stored water, smoothly. Each step there is a
// classical Runge-Kutta step taken once whole and once as two halves; it is accepted when the two
// agree to PATH_TOL and halved otherwise, so the accuracy is set by a bound and not by a count of
// sub-intervals. The moment the table reaches the surface inside a step is found by a bracketed
// search on the step's length.
//
// (The model's own runs pass wtm::LineRamp since 2026-12-21 and do not come here; this stepped path
// serves any other ramp, and the unit cases that check the written path against it.)
//
// PATH_TOL (my choice, to confirm), and what it costs. The hard place is the last centimeter below
// the surface, where the storage law turns from the porosity to 1 (storativity_surface). Measured
// over 97,443 paths that start within 3 m of the surface, inflow from far below to far above the
// land rate, against the answer at 1e-13 (benchmark/red_lakes/results_path_cost.txt):
//   16 fixed sub-intervals (the code until 2026-12-20)   34 rate evaluations a path, worst error 6.7e-04 m
//   64 fixed sub-intervals                              133                                    3.7e-06 m
//   PATH_TOL 1e-06                                      110                                    2.4e-05 m
//   PATH_TOL 1e-07                                      159                                    1.7e-06 m
//   PATH_TOL 1e-10 (first choice)                       521                                    3.4e-09 m
// Far from the surface one step does for a whole stage, which is why 1e-10 was cheap on Corsica
// (steep; tables deep or at the surface) and ruinous on flat, wet ground (tables IN that last
// centimeter: a 20-yr run of benchmark/red_lakes did not finish three steps in 25 minutes).
constexpr double PATH_TOL = 1.0e-7;   // m of stored water per step, plus the same fraction of the stored water

template <class Ramp>
inline EvapPath evaporation_path(const double stored0, const double inflow, const double tau, const double open,
                                 const double land, const double precip, const double porosity, const bool pondable,
                                 Ramp&& ramp, const int pieces = 1) {
  const double   surface = storedVolume(0.0, porosity);
  const double   above   = pondable ? open : land;      // the rate while stored water is above the surface
  const LandRate lr      = land_rate(land, precip);     // below ground: lr.met + lr.deficit x A
  double S = stored0, E = 0.0, U = 0.0, left = tau;   // U: unmet ET (EvapPath::unmet), on the pieces below ground
  double first = (stored0 >= surface) ? 0.0 : -1.0;
  if constexpr (std::is_same_v<std::decay_t<Ramp>, LineRamp>) {
    // THE EXACT PATH (LineRamp above). Each turn of the loop is one piece, ended on a switch or on
    // the end of the stage.
    (void)pieces;
    const double dry  = storedVolume(-ramp.extinction_depth, porosity);   // V_x
    const double span = surface - dry;
    for (int guard = 0; guard < 16 && left > 1e-12 * tau; guard++) {
      if (S > surface) {
        const double r = inflow - above;
        if (r >= 0.0 || S + r * left >= surface) { S += r * left; E += above * left; left = 0.0; }
        else { const double tc = (S - surface) / (-r); E += above * tc; S = surface; left -= tc; }   // reaches the surface
      } else if (S == surface && inflow >= land) {
        if (inflow > above)  { S += (inflow - above) * left; E += above * left; }   // rises off the surface
        else                 { E += inflow * left; }                                // sits at the surface
        left = 0.0;
      } else if (S < dry || (S == dry && inflow <= lr.met)) {
        // At and below the extinction depth only the met part evaporates: a straight line at inflow - met.
        const double r = inflow - lr.met;
        if (r <= 0.0 || S + r * left <= dry) { S += r * left; E += lr.met * left; U += land * left - lr.met * left; left = 0.0; }
        else { const double tc = (dry - S) / r; E += lr.met * tc; U += land * tc - lr.met * tc; S = dry; left -= tc; }   // rises to the extinction depth
      } else if (!(lr.deficit > 0.0)) {
        // Nothing for the ramp to gate (precipitation meets the land rate, or there is none): a straight line
        // at inflow - met, to either end of the ramp.
        const double r  = inflow - lr.met;
        const double to = r > 0.0 ? surface : dry;
        if (r == 0.0 || (r > 0.0 ? S + r * left <= to : S + r * left >= to)) { S += r * left; E += lr.met * left; U += land * left - lr.met * left; left = 0.0; }
        else {
          const double tc = (to - S) / r;
          E += lr.met * tc; U += land * tc - lr.met * tc; S = to; left -= tc;
          if (to == surface && first < 0.0) first = tau - left;
        }
      } else {
        // On the ramp: towards the level where evaporation equals the inflow, as exp(-t / T).
        const double T = span / lr.deficit, eq = dry + span * (inflow - lr.met) / lr.deficit;
        double       t_hit = -1.0, target = 0.0;
        if (eq > surface)  { target = surface; t_hit = T * std::log((eq - S) / (eq - surface)); }
        else if (eq < dry) { target = dry;     t_hit = T * std::log((S - eq) / (dry - eq)); }
        if (t_hit >= 0.0 && t_hit <= left) {
          const double e = inflow * t_hit - (target - S);
          E += e; U += land * t_hit - e;
          S = target; left -= t_hit;
          if (target == surface && first < 0.0) first = tau - left;
        } else {
          const double Sn = S - (eq - S) * std::expm1(-left / T);
          const double e  = inflow * left - (Sn - S);
          E += e; U += land * left - e;
          S = Sn; left = 0.0;
        }
      }
    }
    return {S, E, first, U};
  } else {
  const double h_max = tau / std::max(1, pieces), h_min = tau / 4096.0;
  const auto below_rate = [&](const double s) {
    return inflow - lr.at(ramp(std::min(0.0, wtdFromStoredVolume(s, porosity))));
  };
  const auto rk4 = [&](const double s, const double h) {
    const double k1 = below_rate(s), k2 = below_rate(s + 0.5 * h * k1), k3 = below_rate(s + 0.5 * h * k2),
                 k4 = below_rate(s + h * k3);
    return s + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
  };
  double h_try = h_max;
  for (int guard = 0; guard < 100000 && left > 1e-12 * tau; guard++) {
    if (S > surface) {
      const double r = inflow - above;
      if (r >= 0.0 || S + r * left >= surface) { S += r * left; E += above * left; left = 0.0; }
      else { const double tc = (S - surface) / (-r); E += above * tc; S = surface; left -= tc; }   // reaches the surface
    } else if (S == surface && inflow >= land) {
      if (inflow > above)  { S += (inflow - above) * left; E += above * left; }   // rises off the surface
      else                 { E += inflow * left; }                                // sits at the surface
      left = 0.0;
    } else {
      // Below ground (or leaving the surface downward).
      double h = std::min(h_try, left), Sn = S;
      for (;;) {
        const double whole = rk4(S, h), halves = rk4(rk4(S, 0.5 * h), 0.5 * h);
        Sn = halves + (halves - whole) / 15.0;
        if (std::fabs(halves - whole) <= PATH_TOL * (1.0 + std::fabs(S)) || h <= h_min) break;
        h *= 0.5;
      }
      if (Sn > surface) {
        // The table reaches the surface inside this step: find the part of it spent below ground.
        // False position with the Illinois correction: a bracket is always kept.
        const auto over = [&](const double th) { return rk4(rk4(S, 0.5 * th * h), 0.5 * th * h) - surface; };
        double lo = 0.0, hi = 1.0, flo = S - surface, fhi = over(1.0), theta = 1.0;
        if (fhi > 0.0) {
          for (int it = 0; it < 60 && hi - lo > 1e-15; it++) {
            theta = (lo * fhi - hi * flo) / (fhi - flo);
            const double ft = over(theta);
            if (std::fabs(ft) <= 1e-15 * (1.0 + std::fabs(surface))) break;
            if (ft > 0.0) { hi = theta; fhi = ft; flo *= 0.5; }
            else          { lo = theta; flo = ft; fhi *= 0.5; }
          }
        }
        const double e = inflow * theta * h - (surface - S);
        E += e; U += land * theta * h - e;
        S = surface; left -= theta * h;
        if (first < 0.0) first = tau - left;
      } else {
        const double e = inflow * h - (Sn - S);
        E += e; U += land * h - e;
        S = Sn; left -= h;
      }
      h_try = std::min(h_max, 2.0 * h);
    }
  }
  return {S, E, first, U};
  }
}

}  // namespace wtm

#endif
