#ifndef WTM_EXTENDED_FSM_ONE_LAKE_HPP
#define WTM_EXTENDED_FSM_ONE_LAKE_HPP

// A LAKE'S PATH THROUGH A STAGE: ONE LEVEL, FOLLOWED IN TIME (model: fully_coupled; built
// 2026-12-19/20; benchmark/marginal_lake_evaporation/path_in_solve/README.md).
//
// src/evaporation_path.hpp follows ONE cell through a stage. That is right for a cell on its own
// and wrong for a lake, because a lake has one level: its deep cells and its edge trade water at
// once, and in the first experiment they could trade it only through the routing, between
// coupling passes (at 5-yr steps the filling was worse than the lake equation's and 38 of 60
// steps ran to the pass cap).
//
// This follows a whole depression. The unknown is the lake's level. Cells are taken in order of
// ground elevation, cells of equal elevation as one group, and the stage is followed from event to
// event:
//
//   between events   the cells under water pool their inflow and pay the open-water rate; the
//                    cells above the level follow their own path (src/evaporation_path.hpp), and
//                    what they shed at the surface runs down to the lake
//   the level reaches the next group's ground    that group goes under water, or, if the lake
//                    cannot afford its open-water evaporation, THE LEVEL STAYS ON IT
//   the level falls to the top wet group's ground    that group comes out of the water, or, if
//                    the lake below would then rise again, the level stays on it
//   the level reaches the sill    the lake is full; the rest of its surplus overflows
//
// A level that stays on a group is the lake's own version of a cell sitting at the surface: the
// group evaporates exactly what reaches it, between the land rate and the open-water rate. That
// is the partial rate of src/lake_evaporation.hpp, which solves the same balance for the end of
// the step alone; here every crossing has its time. Between two events the pooled rates are
// constant, so the time of the next event is one division.
//
// WHICH CELLS ARE THE LAKE comes from the depression hierarchy: the cells of one leaf depression
// whose ground lies below its sill, in order of elevation. Within a leaf, every cell whose ground
// is below the level is under water (its way down to the pit is lower still). Reaching the sill
// is detected and reported; following the water over the sill into the neighbor or the parent
// inside the solve is the next step and is NOT done here (the overflow is shed, and the routing
// carries it between passes as before).
//
// Pure functions over plain arrays: no PETSc, no MPI. Unit tests: src/test_extended_fsm_one_lake.cpp.

#include "evaporation_path.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace wtm {

// One cell of a depression, as the lake path sees it. Rates are per unit time of `tau`.
struct LakePathCell {
  double z;         // ground elevation (m)
  double area;      // m^2
  double stored0;   // stored water at the start of the stage, storedVolume(wtd, porosity) (m)
  double inflow;    // everything the cell receives except evaporation and water from the lake (m per time)
  double open;      // open-water evaporation rate (m per time)
  double land;      // land evaporation rate at the surface (m per time)
  double porosity;
  double precip = 0.0;   // precipitation rate as it reaches the ground (m per time): wtm::land_rate. 0: all of land ramped
};

struct LakePathResult {
  std::vector<double> stored_end;   // per cell, stored water at the end of the stage (m)
  std::vector<double> evaporated;   // per cell, evaporation over the stage (m)
  std::vector<double> shed;         // per cell, water sent over the sill (m); zero unless the lake filled
  double level = std::numeric_limits<double>::quiet_NaN();   // the lake's level at the end; NaN if no lake
  int    wet_groups = 0;        // groups under water at the end
  int    events = 0;            // crossings and stops met on the way
  bool   stays_on_group = false;    // the level ended ON a group (a partial rate)
  bool   reached_sill = false;
  bool   active = false;        // was there a lake to follow at all
};

// `cell` must be sorted by z, ascending. `sill` is the elevation at which the depression overflows.
template <class Ramp>
inline LakePathResult lake_path(const std::vector<LakePathCell>& cell, const double sill, const double tau, Ramp&& ramp,
                                const double tie = 1.0e-9) {
  const std::size_t n = cell.size();
  LakePathResult res;
  res.stored_end.assign(n, 0.0);
  res.evaporated.assign(n, 0.0);
  res.shed.assign(n, 0.0);
  if (n == 0) return res;

  std::vector<double> surf(n);
  for (std::size_t c = 0; c < n; c++) surf[c] = storedVolume(0.0, cell[c].porosity);
  // Groups of equal ground elevation: they go under and come out together.
  std::vector<std::size_t> g0{0};
  for (std::size_t c = 1; c < n; c++)
    if (cell[c].z - cell[c - 1].z > tie) g0.push_back(c);
  g0.push_back(n);
  const std::size_t G = g0.size() - 1;
  const auto zg = [&](const std::size_t g) { return cell[g0[g]].z; };

  const auto standing = [&](const std::size_t c, const double h) {
    return h > cell[c].z ? storedVolume(h - cell[c].z, cell[c].porosity) - surf[c] : 0.0;
  };
  // Water standing on the lowest mg groups with the level at h (m^3).
  const auto volume_at = [&](const double h, const std::size_t mg) {
    double w = 0.0;
    for (std::size_t c = 0; c < g0[mg]; c++) w += cell[c].area * standing(c, h);
    return w;
  };
  const auto top_of = [&](const std::size_t mg) { return mg < G ? std::min(zg(mg), sill) : sill; };
  const auto level_from = [&](const double W, const std::size_t mg) {
    double lo = zg(mg - 1), hi = top_of(mg);
    for (int it = 0; it < 80; it++) {
      const double mid = 0.5 * (lo + hi);
      (volume_at(mid, mg) > W ? hi : lo) = mid;
    }
    return 0.5 * (lo + hi);
  };
  const auto own_path = [&](const std::size_t c, const double from, const double inflow, const double dur,
                            const bool pondable) {
    return evaporation_path(from, inflow, dur, cell[c].open, cell[c].land, cell[c].precip, cell[c].porosity, pondable, ramp);
  };

  // ---- the lake at the start: its standing water, leveled over the lowest groups ----
  double standing0 = 0.0;
  for (std::size_t c = 0; c < n; c++) standing0 += cell[c].area * std::max(0.0, cell[c].stored0 - surf[c]);
  std::size_t mg = 0;
  double      W  = 0.0, over0 = 0.0;
  if (standing0 > 0.0) {
    double deficit = 0.0;
    for (std::size_t g = 0; g < G; g++) {
      for (std::size_t c = g0[g]; c < g0[g + 1]; c++) deficit += cell[c].area * std::max(0.0, surf[c] - cell[c].stored0);
      const double w = standing0 - deficit;          // what is left once the pores under the lake are full
      if (w <= 0.0) break;                           // the ground takes it all
      mg = g + 1; W = w;
      if (w <= volume_at(top_of(g + 1), g + 1)) break;
    }
    if (mg > 0) {
      const double cap = volume_at(top_of(mg), mg);
      if (W > cap) { over0 = W - cap; W = cap; }       // more than the depression holds: over the sill at once
    }
  }

  // Per cell: stored water and evaporation up to `base_t`, and, for a cell above the level, the
  // plan for the rest of the stage (its own path, and what it sheds at the surface to the lake).
  std::vector<double> S(n), E(n, 0.0), base_t(n, 0.0), feed(n, 0.0), plan_S(n), plan_E(n, 0.0);
  std::vector<char>   wet(n, 0);
  for (std::size_t c = 0; c < n; c++) {
    S[c] = std::min(cell[c].stored0, surf[c]);        // standing water anywhere has been pooled into W
    if (c < g0[mg]) { wet[c] = 1; S[c] = surf[c]; }   // under water: its stored water is the level's
  }
  if (over0 > 0.0) {
    double awet = 0.0;
    for (std::size_t c = 0; c < g0[mg]; c++) awet += cell[c].area;
    for (std::size_t c = 0; c < g0[mg]; c++) res.shed[c] += over0 / awet;
    res.reached_sill = true;
  }
  double       t = 0.0;
  const auto plan = [&](const std::size_t c) {         // a dry cell's rest of the stage, from (S, base_t)
    const double dur = tau - base_t[c];
    if (dur <= 0.0) { plan_S[c] = S[c]; plan_E[c] = 0.0; feed[c] = 0.0; return; }
    const EvapPath p = own_path(c, S[c], cell[c].inflow, dur, false);
    plan_S[c] = std::min(p.stored_end, surf[c]);
    plan_E[c] = p.evaporated;
    feed[c]   = cell[c].area * std::max(0.0, p.stored_end - surf[c]) / dur;   // runs down to the lake
  };
  const auto settle = [&](const std::size_t c, const double to) {   // bring a dry cell to time `to`
    const double dur = to - base_t[c];
    if (dur > 0.0) {
      const EvapPath p = own_path(c, S[c], cell[c].inflow, dur, false);
      W   += cell[c].area * std::max(0.0, p.stored_end - surf[c]) - feed[c] * dur;   // what it really shed, against the plan
      S[c] = std::min(p.stored_end, surf[c]);
      E[c] += p.evaporated;
    }
    base_t[c] = to; feed[c] = 0.0;
  };
  for (std::size_t c = g0[mg]; c < n; c++) plan(c);

  // A depression with no standing water is followed all the same: its lake is EMPTY, with its
  // level on the lowest ground, and is born the moment what runs down to that ground exceeds
  // what the ground there can take. That is the first event of the loop below.
  res.active = true;

  const auto pooled_rate = [&]() {      // m^3 per time into the standing water
    double r = 0.0;
    for (std::size_t c = 0; c < n; c++)
      r += wet[c] ? cell[c].area * (cell[c].inflow - cell[c].open) : feed[c];
    return r;
  };
  const auto advance = [&](const double dt, const double rate) {
    for (std::size_t c = 0; c < n; c++)
      if (wet[c]) E[c] += cell[c].open * dt;
    W += rate * dt; t += dt;
  };
  // The level stays ON group g for the rest of the stage. `below` is the lake's own rate without
  // the group. The group shares what reaches it at one fraction between its land and open rates.
  const auto stay_on = [&](const std::size_t g, const double below) {
    const double rem = tau - t;
    double a = 0.0, aq = 0.0, aland = 0.0, aspan = 0.0;
    for (std::size_t c = g0[g]; c < g0[g + 1]; c++) {
      a += cell[c].area; aq += cell[c].area * cell[c].inflow;
      aland += cell[c].area * cell[c].land; aspan += cell[c].area * (cell[c].open - cell[c].land);
    }
    const double frac = aspan > 0.0 ? (aq + below - aland) / aspan : -1.0;
    for (std::size_t c = g0[g]; c < g0[g + 1]; c++) {
      wet[c] = 0; feed[c] = 0.0; base_t[c] = tau;
      if (frac >= 0.0) {
        const double f = std::min(1.0, frac);
        E[c] += (cell[c].land + f * (cell[c].open - cell[c].land)) * rem;
        S[c]  = surf[c];
      } else {
        // Not even the land rate is covered: the group's table falls, fed by the lake's surplus.
        const EvapPath p = own_path(c, surf[c], cell[c].inflow + below / a, rem, false);
        E[c] += p.evaporated; S[c] = std::min(p.stored_end, surf[c]);
      }
      plan_S[c] = S[c]; plan_E[c] = 0.0;
    }
    for (std::size_t c = 0; c < n; c++)
      if (wet[c]) E[c] += cell[c].open * rem;
    t = tau;
    res.stays_on_group = true;
  };

  for (int guard = 0; guard < static_cast<int>(8 * G + 16) && t < tau; guard++) {
    const double left = tau - t;
    const double R    = pooled_rate();
    if (R > 0.0) {
      const double Wtop = volume_at(top_of(mg), mg);
      const double dt   = (Wtop - W) / R;
      if (dt >= left) { advance(left, R); break; }
      advance(std::max(0.0, dt), R); W = Wtop; res.events++;
      if (mg == G || zg(mg) >= sill) {
        // FULL. The rest of the surplus goes over the sill, charged to the wet cells by area.
        const double over = R * (tau - t);
        double awet = 0.0;
        for (std::size_t c = 0; c < n; c++) if (wet[c]) awet += cell[c].area;
        for (std::size_t c = 0; c < n; c++) if (wet[c]) { res.shed[c] += over / awet; E[c] += cell[c].open * (tau - t); }
        t = tau; res.reached_sill = true;
        break;
      }
      // The level has reached group mg's ground. Bring its cells to now; the lake fills their pores first.
      double deficit = 0.0, join = 0.0;
      for (std::size_t c = g0[mg]; c < g0[mg + 1]; c++) {
        settle(c, t);
        deficit += cell[c].area * (surf[c] - S[c]);
        join    += cell[c].area * (cell[c].inflow - cell[c].open);
      }
      const double below = pooled_rate();   // the group's cells are settled: no feed from them
      if (deficit > 0.0) {
        // THE GROUND THERE IS NOT FULL. The level stays on the group while the lake's surplus and
        // the group's own inflow fill its pores; its cells evaporate as land meanwhile. With the
        // rates as they are now the filling takes fill_t. (The depth ramp is taken at its value
        // now for the whole filling: first order in that one term, and conserving.)
        double own = 0.0;
        for (std::size_t c = g0[mg]; c < g0[mg + 1]; c++) {
          const double e = land_rate(cell[c].land, cell[c].precip).at(ramp(std::min(0.0, wtdFromStoredVolume(S[c], cell[c].porosity))));
          own += cell[c].area * (cell[c].inflow - e);
        }
        const double rate   = below + own;
        const double rem    = tau - t;
        const double fill_t = rate > 0.0 ? deficit / rate : std::numeric_limits<double>::infinity();
        const double dt_f   = std::min(fill_t, rem);
        // The group as a whole gains rate*dt_f, shared among its cells by how much each still needs.
        for (std::size_t c = g0[mg]; c < g0[mg + 1]; c++) {
          const double e    = land_rate(cell[c].land, cell[c].precip).at(ramp(std::min(0.0, wtdFromStoredVolume(S[c], cell[c].porosity))));
          const double need = cell[c].area * (surf[c] - S[c]);
          E[c] += e * dt_f;
          S[c]  = (fill_t <= rem) ? surf[c] : S[c] + (rate * dt_f * need / deficit) / cell[c].area;
          base_t[c] = t + dt_f;
        }
        for (std::size_t c = 0; c < n; c++) if (wet[c]) E[c] += cell[c].open * dt_f;
        t += dt_f;
        if (fill_t <= rem) {
          for (std::size_t c = g0[mg]; c < g0[mg + 1]; c++) plan(c);
          continue;                       // the level is on full ground now; the next turn decides join or stay
        }
        for (std::size_t c = g0[mg]; c < g0[mg + 1]; c++) { plan_S[c] = S[c]; plan_E[c] = 0.0; feed[c] = 0.0; }
        res.stays_on_group = true;
        break;
      }
      if (below + join >= 0.0) {
        for (std::size_t c = g0[mg]; c < g0[mg + 1]; c++) wet[c] = 1;
        mg++;
      } else {
        stay_on(mg, below);
      }
    } else if (R < 0.0) {
      if (mg == 0) break;                              // an empty lake bed that nothing reaches: the plans stand
      const double Wbot = volume_at(zg(mg - 1), mg);   // level on the top wet group's ground
      const double dt   = (W - Wbot) / (-R);
      if (dt >= left) { advance(left, R); break; }
      advance(std::max(0.0, dt), R); W = Wbot; res.events++;
      const std::size_t g = mg - 1;
      for (std::size_t c = g0[g]; c < g0[g + 1]; c++) { wet[c] = 0; S[c] = surf[c]; base_t[c] = t; feed[c] = 0.0; }
      mg = g;
      const double below = pooled_rate();
      double shed_dry = 0.0;
      for (std::size_t c = g0[g]; c < g0[g + 1]; c++) { plan(c); shed_dry += feed[c]; }
      if (below + shed_dry > 0.0) {
        stay_on(g, below);      // out of the water, the lake below would rise again: the level stays here
      } else if (mg == 0) {
        break;                  // the lake is gone; its last cells follow their own plans
      }
    } else {
      advance(left, 0.0);
      break;
    }
  }
  if (t < tau) {                // guard ran out or the lake emptied: finish the wet cells' evaporation
    for (std::size_t c = 0; c < n; c++) if (wet[c]) E[c] += cell[c].open * (tau - t);
    W += pooled_rate() * (tau - t);
    t = tau;
  }

  res.wet_groups = static_cast<int>(mg);
  double h = std::numeric_limits<double>::quiet_NaN();
  if (mg > 0) { W = std::max(0.0, std::min(W, volume_at(top_of(mg), mg))); h = level_from(W, mg); }
  res.level = h;
  for (std::size_t c = 0; c < n; c++) {
    if (wet[c]) {
      res.stored_end[c] = surf[c] + standing(c, h);
      res.evaporated[c] = E[c];
    } else {
      res.stored_end[c] = plan_S[c];
      res.evaporated[c] = E[c] + plan_E[c];
    }
  }
  return res;
}

// THE LAKES OF A GRID, as the solve needs them: for each leaf depression of the hierarchy, its cells
// below the sill in order of ground elevation. Built once per hierarchy, on rank 0 (WTM.cpp).
struct LakeSet {
  struct Lake {
    std::vector<std::size_t> cells;   // row-major grid indices, ascending ground elevation
    double                   sill;
  };
  std::vector<Lake>   lakes;
  std::vector<double> z, area, porosity, open, land;   // per grid cell, row-major; rates per second
};

}  // namespace wtm

#endif
