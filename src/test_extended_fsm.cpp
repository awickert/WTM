// Unit tests for the lakes of a landscape followed together through a stage (src/extended_fsm.hpp).
//
// What it promises: water is conserved over the whole network; a single depression gives what
// src/extended_fsm_one_lake.hpp gives; a lake that fills sends its surplus into its neighbor from that moment
// on; two full neighbors become one lake and rise together; a merged lake that falls back to its
// saddle becomes two; and what goes over the last sill is counted as leaving. Each against a
// brute-force march in tiny steps that re-lays all standing water every step.
//
// Pure functions (no PETSc/MPI/IO) but for the case of the lakes on the ranks (ExtendedFsmParts), which reads tests/landscapes;
// compiled into test_dmda.x and run by tests/run_unit_tests.sh.

#include "network_of_cells.hpp"   // wtm::hierarchy_of_raster
#include "doctest.h"
#include "extended_fsm.hpp"
#include "extended_fsm_from_hierarchy.hpp"
#include "extended_fsm_parts.hpp"
#include "extended_fsm_one_lake.hpp"
#include "left_to_finish.hpp"
#include "solve_mark.hpp"
#include "test_shapes.hpp"
#include "tr_bdf2_coefficients.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
// EVERY CALL OF THE EXTENDED FSM IN THESE CASES IS HELD AGAINST THE FROZEN ONE OVER EVERY CELL
// (wtm::extended_fsm_beside; the margin version of the extended FSM, 2026-12-25): made twice, as the extended FSM is
// and as it was before the margin version (frozen), on arrays spoiled first, and compared to the last bit. A
// difference throws, and the case it happened in fails. The last case of this file says how many calls were held.
[[maybe_unused]] const bool calls_held_beside = [] {
  wtm::ExtendedFsmBeside& b = wtm::extended_fsm_beside();
  b.on = true; b.strict = true;
  return true;
}();
// PER-LAKE CLOCKS IN EVERY UNIT OF THESE CASES (wtm::ExtendedFsmClocks; 2026-12-26): the units of the cases are small,
// so with the model's threshold (dev.lake_clocks_from, 58 nodes) every one would run by turns. Here every unit runs with
// clocks, held to the frozen extended FSM by the tolerance, but where a case says otherwise (Turns, Clocks, below).
// WTM_TEST_CLOCKS_FROM in the environment sets another threshold for the whole file: a number above every unit's size
// runs every case by turns, held to the frozen extended FSM to the last bit.
[[maybe_unused]] const bool clocks_in_every_unit = [] {
  const char* e = std::getenv("WTM_TEST_CLOCKS_FROM");
  wtm::extended_fsm_clocks().from = e ? std::atol(e) : 1;
  return true;
}();
// ANOTHER THRESHOLD for one case, put back at its end (`from`: units of that many nodes or more run with clocks).
struct Clocks {
  long saved;
  explicit Clocks(const long from) : saved(wtm::extended_fsm_clocks().from) { wtm::extended_fsm_clocks().from = from; }
  ~Clocks() { wtm::extended_fsm_clocks().from = saved; }
};
// THE TURNS for one case: the cases whose subject is the turns' own machinery (the spills left standing between rounds,
// the quiet moments taken the short way) hold it there, where the identity check is to the last bit.
struct Turns : Clocks {
  Turns() : Clocks(std::numeric_limits<long>::max()) {}
};
const double OPEN = 2.0, LAND = 0.1, POR = 0.25, DEXT = 8.0;
const auto ramp = [](const double w) { return std::max(0.0, std::min(1.0, 1.0 + w / DEXT)); };
struct Sharp {
  double saved;
  Sharp() : saved(g_storativity_surface_smoothing_width) { g_storativity_surface_smoothing_width = 0.0; }
  ~Sharp() { g_storativity_surface_smoothing_width = saved; }
};

// Two basins A and B that share a saddle, inside one depression with its own sill to the ocean.
// Cells are numbered A first, then B; unit area.
struct Two {
  wtm::ExtendedFsm    net;
  std::vector<double> stored0, inflow;
  std::vector<std::size_t> a, b;
  double saddle, sill;
};
Two two_basins(const std::vector<double>& za, const std::vector<double>& zb, const double saddle, const double sill,
               const double ha, const double hb, const double qa, const double qb) {
  Two w;
  w.saddle = saddle; w.sill = sill;
  for (const double z : za) { w.a.push_back(w.net.z.size()); w.net.z.push_back(z); w.stored0.push_back(std::max(0.0, ha - z)); w.inflow.push_back(qa); }
  for (const double z : zb) { w.b.push_back(w.net.z.size()); w.net.z.push_back(z); w.stored0.push_back(std::max(0.0, hb - z)); w.inflow.push_back(qb); }
  const std::size_t n = w.net.z.size();
  w.net.area.assign(n, 1.0); w.net.porosity.assign(n, POR); w.net.open.assign(n, OPEN); w.net.land.assign(n, LAND); w.net.precip.assign(n, 0.0);
  w.net.nodes.resize(3);
  w.net.nodes[0].cells = w.a; w.net.nodes[0].sill = saddle; w.net.nodes[0].parent = 2; w.net.nodes[0].neighbor = 1; w.net.nodes[0].spill_leaf = 1;
  w.net.nodes[1].cells = w.b; w.net.nodes[1].sill = saddle; w.net.nodes[1].parent = 2; w.net.nodes[1].neighbor = 0; w.net.nodes[1].spill_leaf = 0;
  w.net.nodes[2].lchild = 0; w.net.nodes[2].rchild = 1; w.net.nodes[2].sill = sill; w.net.nodes[2].spill_leaf = -1;
  w.net.finish();
  return w;
}

// Lay W of standing water over `order` (ascending ground), filling pores first, up to `top`.
// Returns what does not fit.
double lay(const wtm::ExtendedFsm& net, const std::vector<std::size_t>& order, std::vector<double>& S, double W, const double top) {
  std::size_t m = 0;
  while (m < order.size() && net.z[order[m]] <= top) {   // ground AT the top is the lake's last ground
    double at_m = 0.0;
    for (std::size_t k = 0; k < m; k++) at_m += net.z[order[m]] - net.z[order[k]];
    if (W <= at_m) break;
    const double spare = W - at_m;
    if (S[order[m]] < 0.0) {
      const double x = std::min(-S[order[m]], spare);
      S[order[m]] += x; W -= x;
      if (S[order[m]] < 0.0) break;
    }
    m++;
  }
  if (m == 0) return W;
  double lvl = W; for (std::size_t k = 0; k < m; k++) lvl += net.z[order[k]];
  lvl /= static_cast<double>(m);
  double left = 0.0;
  if (lvl > top) { double cap = 0.0; for (std::size_t k = 0; k < m; k++) cap += top - net.z[order[k]]; left = W - cap; lvl = top; }
  for (std::size_t k = 0; k < m; k++) S[order[k]] = std::max(0.0, lvl - net.z[order[k]]);
  return left;
}
struct Brute { std::vector<double> S; double evap = 0.0, ocean = 0.0; };
Brute brute(const Two& w, const double tau, const int nstep = 400000) {
  const std::size_t n = w.net.z.size();
  Brute b; b.S = w.stored0;
  const double h = tau / nstep;
  std::vector<std::size_t> all = w.net.nodes[2].cells;
  const auto cap = [&](const std::vector<std::size_t>& o) { double c = 0.0; for (auto k : o) c += std::max(0.0, w.saddle - w.net.z[k]); return c; };
  const double capA = cap(w.a), capB = cap(w.b);
  for (int s = 0; s < nstep; s++) {
    for (std::size_t k = 0; k < n; k++) {
      double e;
      if (b.S[k] > 0.0) e = OPEN;
      else if (b.S[k] == 0.0 && w.inflow[k] >= LAND) e = LAND;
      else e = LAND * ramp(b.S[k] / POR);
      const double before = b.S[k];
      b.S[k] += h * (w.inflow[k] - e);
      if ((before > 0.0 && b.S[k] < 0.0) || (before < 0.0 && b.S[k] > 0.0)) b.S[k] = 0.0;
      b.evap += before + h * w.inflow[k] - b.S[k];
    }
    double WA = 0.0, WB = 0.0;
    for (auto k : w.a) if (b.S[k] > 0.0) { WA += b.S[k]; b.S[k] = 0.0; }
    for (auto k : w.b) if (b.S[k] > 0.0) { WB += b.S[k]; b.S[k] = 0.0; }
    double xa = lay(w.net, w.a, b.S, WA, w.saddle);            // what A cannot hold below the saddle
    double xb = lay(w.net, w.b, b.S, WB, w.saddle);
    if (xa > 0.0 && xb <= 0.0) { double WB2 = xa; for (auto k : w.b) if (b.S[k] > 0.0) { WB2 += b.S[k]; b.S[k] = 0.0; } xb = lay(w.net, w.b, b.S, WB2, w.saddle); xa = 0.0; }
    else if (xb > 0.0 && xa <= 0.0) { double WA2 = xb; for (auto k : w.a) if (b.S[k] > 0.0) { WA2 += b.S[k]; b.S[k] = 0.0; } xa = lay(w.net, w.a, b.S, WA2, w.saddle); xb = 0.0; }
    if (xa + xb > 0.0) {                                       // both full: one lake over all the cells
      double W = xa + xb;
      for (auto k : all) if (b.S[k] > 0.0) { W += b.S[k]; b.S[k] = 0.0; }
      b.ocean += lay(w.net, all, b.S, W, w.sill);
    }
    (void)capA; (void)capB;
  }
  return b;
}
double imbalance(const Two& w, const wtm::ExtendedFsmResult& r, const double tau) {
  double in = 0.0, out = 0.0;
  for (std::size_t k = 0; k < w.net.z.size(); k++) {
    in += w.stored0[k] + w.inflow[k] * tau;
    out += r.stored_end[k] + r.evaporated[k] + r.shed[k];
  }
  return in - out;
}
}  // namespace

TEST_CASE("lake network: one depression gives what the single-lake path gives") {
  Sharp sharp;
  for (const double h0 : {0.5, 1.6, 2.5})
    for (const double q : {0.05, 0.9, 2.6})
      for (const double tau : {1.0, 4.0}) {
        std::vector<wtm::LakePathCell> c;
        wtm::ExtendedFsm net;
        std::vector<double> s0, q0;
        for (const double z : {0.0, 1.0, 2.0, 3.0}) {
          c.push_back({z, 1.0, std::max(0.0, h0 - z), q, OPEN, LAND, POR});
          net.nodes.resize(1); net.nodes[0].cells.push_back(net.z.size()); net.nodes[0].sill = 4.0;
          net.z.push_back(z); net.area.push_back(1.0); net.porosity.push_back(POR); net.open.push_back(OPEN); net.land.push_back(LAND); net.precip.push_back(0.0);
          s0.push_back(std::max(0.0, h0 - z)); q0.push_back(q);
        }
        net.finish();
        const auto one = wtm::lake_path(c, 4.0, tau, ramp);
        const auto all = wtm::extended_fsm_stage(net, s0, q0, tau, ramp);
        CAPTURE(h0); CAPTURE(q); CAPTURE(tau);
        CHECK_FALSE(all.ran_out);
        for (std::size_t k = 0; k < 4; k++) {
          CHECK(all.stored_end[k] == doctest::Approx(one.stored_end[k]).epsilon(1e-7).scale(1.0));
          CHECK(all.evaporated[k] == doctest::Approx(one.evaporated[k]).epsilon(1e-7).scale(1.0));
        }
      }
}

TEST_CASE("lake network: spill, merge, split and the last sill, against a brute-force march") {
  Sharp sharp;
  struct Case { const char* what; double ha, hb, qa, qb, tau; };
  const std::vector<Case> cases{
      {"A fills and spills into B, which does not fill", 2.5, 0.8, 3.2, 0.3, 1.0},
      {"A spills into B, B fills, they merge and rise together", 2.5, 2.2, 3.4, 2.4, 2.0},
      {"both start above the saddle and fall back to it: one lake becomes two", 3.6, 3.6, 0.3, 1.2, 2.0},
      {"over the last sill to the ocean", 2.9, 2.9, 3.5, 3.5, 3.0},
      {"nothing anywhere at the start", -1.0, -1.0, 1.6, 0.4, 3.0},
      {"B starts over the saddle, A not full: B's lump, then two lakes that never rise together", 2.9, 3.6, 1.2415, 0.7, 1.0},
      {"one lake falls to its saddle; one part goes on spilling into the other", 3.6, 3.6, 0.2, 2.3, 3.0},
  };
  for (const auto& k : cases) {
    const Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, k.ha, k.hb, k.qa, k.qb);
    const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, k.tau, ramp);
    const auto b = brute(w, k.tau);
    CAPTURE(k.what);
    CHECK_FALSE(r.ran_out);
    CHECK(imbalance(w, r, k.tau) == doctest::Approx(0.0).epsilon(1e-8).scale(1.0));
    double evap = 0.0, ocean = 0.0;
    for (std::size_t i = 0; i < w.net.z.size(); i++) {
      CAPTURE(i);
      CHECK(r.stored_end[i] == doctest::Approx(b.S[i]).epsilon(5e-3).scale(1.0));
      evap += r.evaporated[i]; ocean += r.shed[i];
    }
    CHECK(evap == doctest::Approx(b.evap).epsilon(5e-3).scale(1.0));
    CHECK(ocean == doctest::Approx(b.ocean).epsilon(5e-3).scale(1.0));
  }
}

TEST_CASE("lake network: ground that starts below its surface sheds to the lake only once it has risen there") {
  // Every cell starts with its water table below ground, and A receives more than open water
  // takes: each cell's table rises to its surface PART WAY through the stage, and only from then
  // does the cell shed to its lake. The fixtures above start dry ground exactly at the surface, so
  // they could not see when shedding begins. With the surplus spread over the whole stage from its
  // start, the pit's own later surplus raised the lake to the pit's ground at once, found that
  // ground not yet full, and the extended FSM went round without end (34 of 932 calls on Corsica).
  Sharp sharp;
  struct Case { double deficit, qa, qb, tau; };
  for (const Case& k : {Case{0.3, 3.0, 0.7, 1.0}, Case{0.6, 2.6, 2.4, 2.0}, Case{0.1, 4.0, 0.05, 3.0}}) {
    Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, -1.0, -1.0, k.qa, k.qb);
    for (double& s : w.stored0) s = -k.deficit;
    const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, k.tau, ramp);
    const auto b = brute(w, k.tau);
    CAPTURE(k.deficit); CAPTURE(k.qa);
    CHECK_FALSE(r.ran_out);
    CHECK(r.events < 100);
    CHECK(imbalance(w, r, k.tau) == doctest::Approx(0.0).epsilon(1e-8).scale(1.0));
    double evap = 0.0;
    for (std::size_t i = 0; i < w.net.z.size(); i++) {
      CAPTURE(i);
      CHECK(r.stored_end[i] == doctest::Approx(b.S[i]).epsilon(5e-3).scale(1.0));
      evap += r.evaporated[i];
    }
    CHECK(evap == doctest::Approx(b.evap).epsilon(5e-3).scale(1.0));
  }
}

namespace { double ocean_of(const wtm::ExtendedFsmResult& r) { double o = 0.0; for (const double v : r.shed) o += v; return o; } }
TEST_CASE("lake network: ground at the sill of a full lake is wetted by the lake") {
  // Basin A has a cell whose ground is AT the saddle. It starts below ground and LOSES water (a
  // rim that drains outward, as at nine lakes on Corsica). A full lake fills its pores and holds
  // it at the surface with the lake's water, and only what is left over spills. With ground at
  // the sill counted out of the lake's reach it got nothing and went on draining. No water
  // STANDS on it, so it evaporates as land, which the brute-force march does too.
  Sharp sharp;
  struct Case { double ha, qa, drain, tau; };
  // The fourth case: the rim drains more than the lake has to spare, so the lake stands at its
  // sill without spilling and the rim takes all its surplus and still sinks.
  for (const Case& k : {Case{2.5, 3.2, -1.5, 1.0}, Case{2.9, 2.6, -0.6, 2.0}, Case{2.9, 3.6, -2.5, 2.0}, Case{2.9, 2.05, -6.0, 2.0}}) {
    Two w = two_basins({0.0, 1.0, 2.0, 3.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, k.ha, 0.8, k.qa, 0.3);
    const std::size_t rim = w.a[3];
    w.stored0[rim] = -0.4; w.inflow[rim] = k.drain;
    const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, k.tau, ramp);
    const auto b = brute(w, k.tau);
    CAPTURE(k.qa); CAPTURE(k.drain);
    CHECK_FALSE(r.ran_out);
    CHECK(imbalance(w, r, k.tau) == doctest::Approx(0.0).epsilon(1e-8).scale(1.0));
    if (k.drain > -6.0) CHECK(r.stored_end[rim] >= -1e-9);
    else { CHECK(r.stored_end[rim] < -0.1); CHECK(ocean_of(r) == 0.0); }   // at its surface, or under water once the two basins rise as one
    double evap = 0.0, ocean = 0.0;
    for (std::size_t i = 0; i < w.net.z.size(); i++) {
      CAPTURE(i);
      CHECK(r.stored_end[i] == doctest::Approx(b.S[i]).epsilon(1e-2).scale(1.0));
      evap += r.evaporated[i]; ocean += r.shed[i];
    }
    CHECK(evap == doctest::Approx(b.evap).epsilon(1e-2).scale(1.0));
    CHECK(ocean == doctest::Approx(b.ocean).epsilon(1e-2).scale(1.0));
  }
}

TEST_CASE("lake network: each cell's own path, brought in, gives the answer the extended FSM gives by itself") {
  // The model computes every cell's own path where the cell lives and hands them to the extended FSM. Both
  // use lake_cell_own_path, so the extended FSM with them and without them must give the same answer exactly.
  for (const double ha : {-1.0, 1.4, 2.9, 3.6})
    for (const double qa : {0.05, 1.6, 3.4}) {
      Two w = two_basins({0.0, 1.0, 2.0, 3.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, ha, 2.2, qa, 0.7);
      w.stored0[w.a[4]] = -0.3; w.stored0[w.b[3]] = -0.6;
      const std::size_t n = w.net.z.size();
      std::vector<double> end(n), evap(n), at(n), unmet(n);
      for (std::size_t c = 0; c < n; c++) {
        const wtm::EvapPath p = wtm::lake_cell_own_path(w.stored0[c], w.inflow[c], 2.0, OPEN, LAND, 0.0, POR, ramp);
        end[c] = p.stored_end; evap[c] = p.evaporated; at[c] = p.at_surface; unmet[c] = p.unmet;
      }
      const wtm::LakeOwnPaths own{&end, &evap, &at, &unmet};
      const auto a = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 2.0, ramp);
      const auto b = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 2.0, ramp, &own);
      CAPTURE(ha); CAPTURE(qa);
      CHECK(a.events == b.events);
      for (std::size_t c = 0; c < n; c++) {
        CHECK(a.stored_end[c] == b.stored_end[c]);
        CHECK(a.evaporated[c] == b.evaporated[c]);
        CHECK(a.shed[c] == b.shed[c]);
        CHECK(a.unmet[c] == b.unmet[c]);   // and the unmet ET beside the evaporation (EvapPath::unmet)
      }
    }
}

// UNMET ET IN THE LAKE NETWORK (2026-12-26). The extended FSM adds to a cell's unmet ET wherever it adds to its
// evaporation, from the same piece: on a piece below ground the land rate times its length less what it evaporated,
// on a piece at or above the surface nothing (LakeCellState::U). Each assertion with (1) the quantity the code touches,
// (2) the quantity the test reads, (3) whether they are one object:
//   BELOW   (1) U and E of a cell the lake gives to and that never reaches its surface; (2) the result's unmet and
//           evaporated; (3) yes: unmet + evaporated = L tau, over every piece the cell went through (the clock's included).
//   UNDER   (1) U of a cell under water all stage; (2) the result's unmet; (3) yes: 0.
//   AT      (1) U of a cell at its surface all stage, gaining; (2) the same; (3) yes: 0.
//   BOUNDS  every cell: 0 <= unmet <= L tau.
TEST_CASE("lake network: the unmet ET is made beside the evaporation, cell by cell, on the clock and off it") {
  Sharp sharp;
  // (a) The shared flat clock's fixture (the case of the flat on the line ramp, below), without precipitation: the
  //     clock evaporates the land rate times the ramp, the rule evaporation_path takes when nothing is met.
  {
    const std::size_t   flat = 40;
    std::vector<double> za{0.0};
    for (std::size_t i = 0; i < flat; i++) za.push_back(1.0);
    za.push_back(3.5); za.push_back(4.5);
    long below = 0, at = 0;
    for (const double tau : {1.0, 2.0, 4.0}) {
      Two w = two_basins(za, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 0.8, -1.0, 0.3, 0.3);
      w.inflow[w.a[0]] = 3.0;
      for (std::size_t i = 0; i < flat; i++) {
        const std::size_t c = w.a[1 + i];
        const double      n = static_cast<double>(1 + i);
        switch (i % 4) {
          case 0: w.stored0[c] = 0.0; w.inflow[c] = 0.5; break;
          case 1: w.stored0[c] = -0.02 * n; w.inflow[c] = 0.2; break;
          case 2: w.stored0[c] = -0.015 * n; w.inflow[c] = 0.05; break;
          default: w.stored0[c] = storedVolume(-DEXT, POR) - 0.01 * n; w.inflow[c] = 0.3; break;
        }
      }
      wtm::ExtendedFsmTiming seen;
      const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, wtm::LineRamp{DEXT}, nullptr, nullptr, false, nullptr, 0, nullptr, &seen);
      CAPTURE(tau);
      CHECK(seen.sheet_starts > 0);                          // guard: the clock carried the ground
      CHECK(r.unmet.size() == w.net.z.size());
      for (std::size_t c = 0; c < w.net.z.size(); c++) {
        CAPTURE(c);
        CHECK(r.unmet[c] >= -1e-12 * LAND * tau);
        CHECK(r.unmet[c] <= LAND * tau * (1.0 + 1e-12));
      }
      CHECK(r.lake[w.a[0]] >= 0);
      CHECK(r.unmet[w.a[0]] == 0.0);                         // UNDER: the pit
      for (std::size_t i = 0; i < flat; i++) {
        const std::size_t c = w.a[1 + i];
        CAPTURE(i);
        if (i % 4 == 0) { CHECK(r.unmet[c] == 0.0); at++; }  // AT
        else if (r.stored_end[c] < -1e-9 && r.lake[c] < 0) {   // BELOW: never reached its surface (the lake only rose)
          CHECK(r.unmet[c] + r.evaporated[c] == doctest::Approx(LAND * tau).epsilon(1e-12));
          CHECK(r.unmet[c] > 0.0);
          below++;
        }
      }
    }
    MESSAGE("unmet ET, flat on the clock: " << below << " cells below their surface all stage, " << at << " at it");
    CHECK(below > 20);                                       // guard: the identity was held on cells the clock carried
  }
  // (b) With precipitation that meets part of the land rate, on a ramp given as a function (the stepped path, no
  //     clock): the case of the ground whose pores are still filling, and every cell's own path brought in.
  for (const double tau : {0.5, 2.0}) {
    Two w = two_basins({0.0, 1.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 1.0, 0.8, 0.12, 0.3);
    w.stored0[w.a[1]] = -0.02; w.stored0[w.a[2]] = -0.6;
    w.inflow[w.a[0]] = 2.3;
    w.stored0[w.a[4]] = storedVolume(-3.0, POR); w.stored0[w.a[5]] = storedVolume(-9.0, POR);   // dry ground the lake never reaches
    w.inflow[w.a[4]] = 0.03; w.inflow[w.a[5]] = 0.03;
    w.net.precip.assign(w.net.z.size(), 0.04);               // meets 0.04 of the land rate 0.1
    const std::size_t   n = w.net.z.size();
    std::vector<double> end(n), evap(n), at(n), unmet(n);
    for (std::size_t c = 0; c < n; c++) {
      const wtm::EvapPath p = wtm::lake_cell_own_path(w.stored0[c], w.inflow[c], tau, OPEN, LAND, 0.04, POR, ramp);
      end[c] = p.stored_end; evap[c] = p.evaporated; at[c] = p.at_surface; unmet[c] = p.unmet;
    }
    const wtm::LakeOwnPaths own{&end, &evap, &at, &unmet};
    const auto a = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
    const auto b = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, &own);
    CAPTURE(tau);
    for (std::size_t c = 0; c < n; c++) CHECK(a.unmet[c] == b.unmet[c]);
    CHECK(a.unmet[w.a[0]] == 0.0);                           // UNDER
    for (const std::size_t c : {w.a[4], w.a[5]}) {           // BELOW, and its own path's to the last bit
      CHECK(a.lake[c] < 0);
      CHECK(a.unmet[c] == unmet[c]);
      CHECK(a.unmet[c] + a.evaporated[c] == doctest::Approx(LAND * tau).epsilon(1e-12));
    }
    // the deep one, below the extinction depth all stage: (L - P) tau
    CHECK(a.unmet[w.a[5]] == doctest::Approx((LAND - 0.04) * tau).epsilon(1e-12));
  }
}

TEST_CASE("lake network: water that runs off without entering the ground reaches the lake, and all of it is accounted for") {
  // The runoff split: part of what falls on a cell never enters its ground. Handed to the extended FSM as
  // `direct`, it must (1) all be found again in storage, evaporation or the ocean, and (2) do
  // exactly what the same water does when it is put into the inflow of cells that are under the
  // lake for the whole stage (there the two are the same thing).
  Sharp sharp;
  for (const double tau : {1.0, 3.0})
    for (const double dq : {0.2, 0.9}) {
      Two w = two_basins({0.0, 1.0, 2.0, 3.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 1.4, 2.0, 0.6, 0.3);
      const std::size_t n = w.net.z.size();
      std::vector<double> direct(n, dq);
      const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, &direct);
      CAPTURE(tau); CAPTURE(dq);
      CHECK_FALSE(r.ran_out);
      CHECK(imbalance(w, r, tau) + dq * tau * static_cast<double>(n) == doctest::Approx(0.0).epsilon(1e-8).scale(1.0));
      // (2) The deepest cell of each basin stays under water for the whole stage: give the basin's
      // direct water to that cell's inflow instead, and the extended FSM must give the same answer.
      Two v = w;
      v.inflow[w.a[0]] += dq * static_cast<double>(w.a.size());
      v.inflow[w.b[0]] += dq * static_cast<double>(w.b.size());
      const auto s2 = wtm::extended_fsm_stage(v.net, v.stored0, v.inflow, tau, ramp);
      for (std::size_t c = 0; c < n; c++) {
        CAPTURE(c);
        CHECK(r.stored_end[c] == doctest::Approx(s2.stored_end[c]).epsilon(1e-9).scale(1.0));
        CHECK(r.evaporated[c] == doctest::Approx(s2.evaporated[c]).epsilon(1e-9).scale(1.0));
      }
    }
}

TEST_CASE("lake network: a cell that has reached its surface is AT its surface when its lake next looks") {
  // Ground below its surface whose inflow lies between the land rate and the open-water rate rises
  // to the surface part way through the stage and sits there, shedding a little to its lake. The
  // extended FSM planned that moment; when the lake's own event falls on it, the cell must be found exactly
  // at its surface. Found by integrating its path again up to that moment, it came out a rounding
  // error short, its pores were "not yet full", and the extended FSM went round on the spot (12 of 2955
  // calls on Corsica at 10-yr steps, once the path's steps were sized by an error bound).
  // `others`: what the rest of basin A receives. Below the land rate they never reach their
  // surface, so at the moment the pit does, nothing else feeds the lake: the case that went round.
  for (const double qa : {0.5, 1.2, 1.7, 2.6, 4.0})
    for (const double others : {0.05, 1.0})
      for (const double deficit : {0.05, 0.3, 0.7})
        for (const double tau : {1.0, 3.0, 10.0}) {
        Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, -1.0, -1.0, qa, 0.9);
        for (double& s : w.stored0) s = storedVolume(0.0, POR) - deficit;
        for (std::size_t k = 1; k < w.a.size(); k++) w.inflow[w.a[k]] = others;
        const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
        CAPTURE(qa); CAPTURE(others); CAPTURE(deficit); CAPTURE(tau);
        CHECK_FALSE(r.ran_out);
        CHECK(r.events < 200);
        CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-8).scale(1.0));
      }
}

TEST_CASE("lake network: ground whose pores are still filling when the stage ends has every drop it was given") {
  // Two cells of one ground (the same elevation) start with different room in their pores. The
  // lake reaches them and feeds them, slowly, and the stage ends before they are full. Fed in
  // equal shares, the fuller cell reached its surface first and what it was given beyond that was
  // dropped (1.7e+05 m^3 in one step of tests/lake_in_solve with a runoff split, 7e-05 of the
  // step's recharge); the extended FSM only came out even if the filling finished within the stage.
  Sharp sharp;
  int unfinished = 0;
  for (const double qa : {0.12, 0.2, 0.35})
    for (const double tau : {0.5, 1.0, 2.0}) {
      Two w = two_basins({0.0, 1.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 1.0, 0.8, qa, 0.3);
      w.stored0[w.a[1]] = -0.02; w.stored0[w.a[2]] = -0.6;   // the two cells at 1.0: little room, much room
      w.inflow[w.a[0]] = 2.3;                                 // the lake has a small surplus to give them
      const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
      CAPTURE(qa); CAPTURE(tau);
      CHECK_FALSE(r.ran_out);
      unfinished += r.stored_end[w.a[2]] < -1e-3 ? 1 : 0;
      CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    }
  CHECK(unfinished >= 3);   // guard: in at least three of these the stage ends before the pores are full
}

TEST_CASE("lake network: run one unit at a time, upstream first, the lakes are the lakes of all the units run together") {
  // Lakes that can merge are a unit; between units water runs one way, over a sill into the next.
  // The extended FSM follows one unit at a time and hands the next what was sent and when. Here: a
  // two-basin unit (nodes 0, 1 under 2) and a single-basin unit (3) both run into a third (4),
  // which runs into a fourth (5), which runs to the ocean. Every lake in one call (`together`) is
  // the same computation done the old way, and the two must give the same lakes.
  Sharp sharp;
  const auto chain = [](const double q01, const double q3, const double q4, const double q5, const double h4) {
    wtm::ExtendedFsm net; std::vector<double> s0, q;
    const auto leaf = [&](const std::vector<double>& zs, const double h, const double inflow) {
      std::vector<std::size_t> cells;
      for (const double z : zs) {
        cells.push_back(net.z.size()); net.z.push_back(z); net.area.push_back(1.0); net.porosity.push_back(POR);
        net.open.push_back(OPEN); net.land.push_back(LAND); net.precip.push_back(0.0); s0.push_back(std::max(0.0, h - z)); q.push_back(inflow);
      }
      return cells;
    };
    net.nodes.resize(6);
    net.nodes[0].cells = leaf({10.0, 11.0, 12.0, 13.5}, 11.5, q01); net.nodes[1].cells = leaf({10.5, 11.5, 12.5}, 11.0, q01);
    net.nodes[0].sill = net.nodes[1].sill = 13.0; net.nodes[0].parent = net.nodes[1].parent = 2;
    net.nodes[0].neighbor = 1; net.nodes[1].neighbor = 0; net.nodes[0].spill_leaf = 1; net.nodes[1].spill_leaf = 0;
    net.nodes[2].lchild = 0; net.nodes[2].rchild = 1; net.nodes[2].sill = 14.0; net.nodes[2].spill_leaf = 4;
    net.nodes[3].cells = leaf({8.0, 8.6, 9.4}, 8.2, q3); net.nodes[3].sill = 9.0; net.nodes[3].spill_leaf = 4;
    net.nodes[4].cells = leaf({5.0, 5.5, 6.0, 6.5, 7.5}, h4, q4); net.nodes[4].sill = 7.0; net.nodes[4].spill_leaf = 5;
    net.nodes[5].cells = leaf({1.0, 2.0, 3.0, 4.5}, 1.5, q5); net.nodes[5].sill = 4.0; net.nodes[5].spill_leaf = -1;
    net.finish();
    return std::make_tuple(net, s0, q);
  };
  int spilled_between_units = 0;
  for (const double q01 : {0.3, 2.6, 4.0})
    for (const double q3 : {0.4, 3.0})
      for (const double q4 : {0.2, 2.2})
        for (const double h4 : {5.2, 6.8})
          for (const double tau : {1.0, 4.0}) {
            const auto [net, s0, q] = chain(q01, q3, q4, 0.6, h4);
            REQUIRE(net.units.size() == 4);
            REQUIRE(net.unit_of[4] > net.unit_of[2]); REQUIRE(net.unit_of[4] > net.unit_of[3]); REQUIRE(net.unit_of[5] > net.unit_of[4]);
            const auto a = wtm::extended_fsm_stage(net, s0, q, tau, ramp);
            const auto b = wtm::extended_fsm_stage(net, s0, q, tau, ramp, nullptr, nullptr, true);
            CAPTURE(q01); CAPTURE(q3); CAPTURE(q4); CAPTURE(h4); CAPTURE(tau);
            CHECK_FALSE(a.ran_out); CHECK_FALSE(b.ran_out);
            double in = 0.0, out = 0.0;
            for (std::size_t c = 0; c < net.z.size(); c++) {
              CAPTURE(c);
              CHECK(a.stored_end[c] == doctest::Approx(b.stored_end[c]).epsilon(1e-10).scale(1.0));
              CHECK(a.evaporated[c] == doctest::Approx(b.evaporated[c]).epsilon(1e-10).scale(1.0));
              CHECK(a.shed[c] == doctest::Approx(b.shed[c]).epsilon(1e-10).scale(1.0));
              in += s0[c] + q[c] * tau; out += a.stored_end[c] + a.evaporated[c] + a.shed[c];
            }
            CHECK(in - out == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
            // did water cross from one unit into another? (the lowest lake holds more than it could alone)
            double own5 = 0.0, has5 = 0.0;
            for (const std::size_t c : net.nodes[5].cells) { own5 += s0[c] + q[c] * tau; has5 += a.stored_end[c] + a.evaporated[c] + a.shed[c]; }
            spilled_between_units += has5 > own5 + 1e-6 ? 1 : 0;
          }
  CHECK(spilled_between_units >= 10);   // guard: in many of these, water did run from unit to unit
}

TEST_CASE("lake network: a landscape held in two parts, with the overflow handed across, is the landscape held in one") {
  // The same chain of four units as above, but cut in two as two MPI ranks would hold it: part P
  // has the two upstream units (nodes 0, 1, 2 and 3), part Q the two downstream (4 and 5). P's
  // overflow into leaf 4 is a far spill; the exchange below carries it from P to Q after each
  // level, by hand. The lakes must be the lakes of the landscape run as one network.
  //   PER-LAKE CLOCKS (wtm::ExtendedFsmClocks): with clocks in every unit (from = 1), and in the two-basin unit only
  // (from = 2), where Q's units run by turns on what P's clocks sent: the identity check hands Q's frozen extended FSM
  // the same records, so Q is held to the last bit (near is 0 throughout), and P's unit 3 too; P's records from the
  // clocked unit are held to the tolerance.
  Sharp sharp;
  int crossed = 0;
  for (const long from : {1L, 2L})
  for (const double q01 : {0.3, 2.6, 4.0})
    for (const double q3 : {0.4, 3.0})
      for (const double h4 : {5.2, 6.8})
        for (const double tau : {1.0, 4.0}) {
          Clocks clocks_from(from);
          wtm::ExtendedFsm whole, P, Q;
          std::vector<double> s0, q, s0P, qP, s0Q, qQ;
          std::vector<std::size_t> cellP, cellQ;   // each part's cells in the whole network's numbering
          const auto leaf = [&](wtm::ExtendedFsm& net, std::vector<double>& s, std::vector<double>& in, const std::vector<double>& zs,
                                const double h, const double inflow) {
            std::vector<std::size_t> cells;
            for (const double z : zs) {
              cells.push_back(net.z.size()); net.z.push_back(z); net.area.push_back(1.0); net.porosity.push_back(POR);
              net.open.push_back(OPEN); net.land.push_back(LAND); net.precip.push_back(0.0); s.push_back(std::max(0.0, h - z)); in.push_back(inflow);
            }
            return cells;
          };
          const std::vector<std::vector<double>> Z{{10.0, 11.0, 12.0, 13.5}, {10.5, 11.5, 12.5}, {}, {8.0, 8.6, 9.4}, {5.0, 5.5, 6.0, 6.5, 7.5}, {1.0, 2.0, 3.0, 4.5}};
          const std::vector<double> H{11.5, 11.0, 0.0, 8.2, h4, 1.5}, IN{q01, q01, 0.0, q3, 0.2, 0.6};
          whole.nodes.resize(6); P.nodes.resize(4); Q.nodes.resize(2);
          for (int k : {0, 1, 3, 4, 5}) whole.nodes[k].cells = leaf(whole, s0, q, Z[k], H[k], IN[k]);
          for (int k : {0, 1, 3}) { const std::size_t before = P.z.size(); P.nodes[k].cells = leaf(P, s0P, qP, Z[k], H[k], IN[k]);
            for (std::size_t c = before; c < P.z.size(); c++) cellP.push_back(whole.nodes[k].cells[c - before]); }
          for (int k : {4, 5}) { const std::size_t before = Q.z.size(); Q.nodes[k - 4].cells = leaf(Q, s0Q, qQ, Z[k], H[k], IN[k]);
            for (std::size_t c = before; c < Q.z.size(); c++) cellQ.push_back(whole.nodes[k].cells[c - before]); }
          const auto wire = [](wtm::ExtendedFsm& n, const int a, const int b, const int par) {
            n.nodes[a].sill = n.nodes[b].sill = 13.0; n.nodes[a].parent = n.nodes[b].parent = par;
            n.nodes[a].neighbor = b; n.nodes[b].neighbor = a; n.nodes[a].spill_leaf = b; n.nodes[b].spill_leaf = a;
            n.nodes[par].lchild = a; n.nodes[par].rchild = b; n.nodes[par].sill = 14.0;
          };
          wire(whole, 0, 1, 2); whole.nodes[2].spill_leaf = 4; whole.nodes[3].sill = 9.0; whole.nodes[3].spill_leaf = 4;
          whole.nodes[4].sill = 7.0; whole.nodes[4].spill_leaf = 5; whole.nodes[5].sill = 4.0;
          whole.finish();
          wire(P, 0, 1, 2); P.nodes[2].spill_far = 4; P.nodes[3].sill = 9.0; P.nodes[3].spill_far = 4;   // far leaf: the whole's node 4
          Q.nodes[0].sill = 7.0; Q.nodes[0].spill_leaf = 1; Q.nodes[1].sill = 4.0;
          for (int k = 0; k < 4; k++) P.nodes[k].level = whole.unit_level[whole.unit_of[k]];
          for (int k = 0; k < 2; k++) Q.nodes[k].level = whole.unit_level[whole.unit_of[k + 4]];
          P.finish(); Q.finish();
          const int levels = 1 + *std::max_element(whole.unit_level.begin(), whole.unit_level.end());
          // The exchange by hand: P is run through first and what it sent at each level is kept;
          // Q then gets, at each level, what P sent at that level (far leaf 4 is Q's node 0).
          std::vector<std::vector<wtm::LakeFar>> kept(levels);
          const wtm::LakeExchange fromP = [&](const int level, std::vector<wtm::LakeFar>& sent) {
            for (auto& a : sent) kept[level].push_back(std::move(a));
            return std::vector<wtm::LakeFar>{};
          };
          const wtm::LakeExchange toQ = [&](const int level, std::vector<wtm::LakeFar>& sent) {
            CHECK(sent.empty());
            std::vector<wtm::LakeFar> in;
            for (auto& a : kept[level]) { CHECK(a.to_leaf == 4); in.push_back({0, a.sent}); }
            return in;
          };
          const auto w = wtm::extended_fsm_stage(whole, s0, q, tau, ramp);
          const auto rp = wtm::extended_fsm_stage(P, s0P, qP, tau, ramp, nullptr, nullptr, false, &fromP, levels);
          const auto rq = wtm::extended_fsm_stage(Q, s0Q, qQ, tau, ramp, nullptr, nullptr, false, &toQ, levels);
          CAPTURE(from); CAPTURE(q01); CAPTURE(q3); CAPTURE(h4); CAPTURE(tau);
          CHECK_FALSE(rp.ran_out); CHECK_FALSE(rq.ran_out);
          REQUIRE(rp.near.size() == P.nodes.size());
          REQUIRE(rq.near.size() == Q.nodes.size());
          CHECK(rp.near[2] == 1); CHECK(rp.near[3] == (from == 1 ? 1 : 0));
          CHECK(rq.near[0] == (from == 1 ? 1 : 0)); CHECK(rq.near[1] == (from == 1 ? 1 : 0));
          for (std::size_t c = 0; c < cellP.size(); c++) {
            CHECK(rp.stored_end[c] == doctest::Approx(w.stored_end[cellP[c]]).epsilon(1e-12).scale(1.0));
            CHECK(rp.evaporated[c] == doctest::Approx(w.evaporated[cellP[c]]).epsilon(1e-12).scale(1.0));
          }
          for (std::size_t c = 0; c < cellQ.size(); c++) {
            CHECK(rq.stored_end[c] == doctest::Approx(w.stored_end[cellQ[c]]).epsilon(1e-12).scale(1.0));
            CHECK(rq.evaporated[c] == doctest::Approx(w.evaporated[cellQ[c]]).epsilon(1e-12).scale(1.0));
            CHECK(rq.shed[c] == doctest::Approx(w.shed[cellQ[c]]).epsilon(1e-12).scale(1.0));
          }
          for (const auto& lv : kept) crossed += lv.empty() ? 0 : 1;
        }
  CHECK(crossed >= 20);   // guard: in many of these, water did cross from one part to the other
}

TEST_CASE("lake network: standing water of a unit above level 0 crosses to another part at its own level, and all of it arrives") {
  // Three leaves in a chain, A -> B -> C -> ocean, each on a part of its own (P, Q, R), as three ranks hold them;
  // the levels count rank crossings, 0, 1 and 2. B starts with water above its sill: the extended FSM's first phase makes
  // it a lump for C, at t = 0, before any call of the exchange. The exchange is the level-by-level rule the model
  // had until 2026-12-25 (ExtendedFsmParts::exchange), by hand: each part's send_to built from the SENDER's level, so a
  // record handed to the call of another level has no place and is refused (place_of, below). The extended FSM hands it
  // through wtm::LakeLevelPipe, which must hand each record to its own level's call. Until 2026-12-24 every record was
  // handed to the first call made, and B's lump, at call 0 where Q has no link, was lost (Minneopa, 16 ranks:
  // 0.611 m3 over a run to equilibrium). What the parts hand over must be what arrives, and the lakes must be
  // the landscape's run as one network; a second call takes the standing water kept (LakeStandingMemo).
  Sharp sharp;
  const std::vector<std::vector<double>> Z{{8.0, 8.6, 9.4}, {5.0, 5.5, 6.5}, {1.0, 2.0, 3.0, 4.5}};
  const std::vector<double>              SILL{9.0, 6.0, 4.0};
  const std::vector<int>                 owner{0, 1, 2};   // the part of each leaf of the whole network
  const int                              levels = 3;
  // send_to[part][level], as ExtendedFsmParts::build made it: every node whose spill leaf is on another part, at the node's level
  // WHERE A RECORD GOES AT ONE LEVEL'S CALL: its place in `to`, or -1 when no link of that level leads to the part that
  // holds its leaf (ExtendedFsmParts::place_of until 2026-12-25)
  const auto place_of = [](const std::vector<int>& to, const std::vector<int>& owner_of_node, const long to_leaf) {
    const int  dest = (to_leaf >= 0 && to_leaf < static_cast<long>(owner_of_node.size())) ? owner_of_node[to_leaf] : -1;
    const auto at   = std::lower_bound(to.begin(), to.end(), dest);
    return (dest < 0 || at == to.end() || *at != dest) ? -1L : static_cast<long>(at - to.begin());
  };
  const std::vector<std::vector<std::vector<int>>> send_to{{{1}, {}, {}}, {{}, {2}, {}}, {{}, {}, {}}};
  int lumps_crossed = 0;
  for (const double hB : {6.4, 6.9})
    for (const double qA : {0.3, 3.0})
      for (const double tau : {1.0, 4.0}) {
        CAPTURE(hB); CAPTURE(qA); CAPTURE(tau);
        const std::vector<double> H{8.2, hB, 1.5}, IN{qA, 0.2, 0.6};
        wtm::ExtendedFsm whole;
        std::vector<wtm::ExtendedFsm> part(3);
        std::vector<double> s0, q;
        std::vector<std::vector<double>> s0p(3), qp(3);
        whole.nodes.resize(3);
        for (int k = 0; k < 3; k++) {
          part[k].nodes.resize(1);
          for (const double z : Z[k]) {
            for (wtm::ExtendedFsm* n : {&whole, &part[k]}) {
              (n == &whole ? whole.nodes[k] : part[k].nodes[0]).cells.push_back(n->z.size());
              n->z.push_back(z); n->area.push_back(1.0); n->porosity.push_back(POR); n->open.push_back(OPEN); n->land.push_back(LAND); n->precip.push_back(0.0);
            }
            s0.push_back(std::max(0.0, H[k] - z)); q.push_back(IN[k]);
            s0p[k].push_back(std::max(0.0, H[k] - z)); qp[k].push_back(IN[k]);
          }
          whole.nodes[k].sill = part[k].nodes[0].sill = SILL[k];
          whole.nodes[k].spill_leaf = k < 2 ? k + 1 : -1;
          if (k < 2) part[k].nodes[0].spill_far = k + 1;   // the whole network's leaf on the next part
          part[k].nodes[0].level = k;
          part[k].levels_given = true;
          part[k].finish();
        }
        whole.finish();
        REQUIRE(whole.unit_level == std::vector<int>{0, 1, 2});
        // B holds more than its sill at the start: its first phase sends a lump (the case this is for)
        double b0 = 0.0, b_cap = 0.0;
        for (std::size_t i = 0; i < Z[1].size(); i++) { b0 += s0p[1][i]; b_cap += std::max(0.0, SILL[1] - Z[1][i]); }
        REQUIRE(b0 > b_cap + 0.1);
        const auto w = wtm::extended_fsm_stage(whole, s0, q, tau, ramp);
        std::vector<wtm::LakeStandingMemo> memo(3);
        for (int call = 0; call < 2; call++) {
          CAPTURE(call);
          double sent = 0.0, received = 0.0, refused = 0.0;
          long   records_sent = 0, records_received = 0, records_refused = 0;
          std::vector<std::vector<std::vector<wtm::LakeFar>>> mail(3, std::vector<std::vector<wtm::LakeFar>>(levels));
          const auto exchange_of = [&](const int p) {
            return wtm::LakeExchange([&, p](const int level, std::vector<wtm::LakeFar>& going) {
              const std::vector<int>& to = send_to[p][level];
              for (wtm::LakeFar& g : going) {
                const double v = g.sent.volume(tau);
                sent += v; records_sent++;
                const long at = place_of(to, owner, g.to_leaf);
                if (at < 0) { refused += v; records_refused++; continue; }
                mail[to[static_cast<std::size_t>(at)]][level].push_back(std::move(g));
              }
              going.clear();
              std::vector<wtm::LakeFar> in;
              for (wtm::LakeFar& a : mail[p][level]) {
                received += a.sent.volume(tau); records_received++;
                in.push_back({0, std::move(a.sent)});   // each part's one leaf is its node 0
              }
              mail[p][level].clear();
              return in;
            });
          };
          std::vector<wtm::ExtendedFsmResult> r;
          for (int p = 0; p < 3; p++) {   // upstream first, as the ranks' calls follow one another level by level
            const wtm::LakeExchange ex = exchange_of(p);
            r.push_back(wtm::extended_fsm_stage(part[p], s0p[p], qp[p], tau, ramp, nullptr, nullptr, false, &ex, levels, &memo[p]));
            CHECK_FALSE(r.back().ran_out);
          }
          CHECK(memo[1].made == 1); CHECK(memo[1].taken == call);
          CHECK(records_refused == 0);
          CHECK(refused == 0.0);
          CHECK(records_received == records_sent);
          CHECK(received == doctest::Approx(sent).epsilon(1e-14).scale(1.0));
          for (int p = 0; p < 3; p++)
            for (std::size_t i = 0; i < Z[p].size(); i++) {
              CAPTURE(p); CAPTURE(i);
              const std::size_t c = whole.nodes[p].cells[i];
              CHECK(r[p].stored_end[i] == doctest::Approx(w.stored_end[c]).epsilon(1e-12).scale(1.0));
              CHECK(r[p].evaporated[i] == doctest::Approx(w.evaporated[c]).epsilon(1e-12).scale(1.0));
              CHECK(r[p].shed[i] == doctest::Approx(w.shed[c]).epsilon(1e-12).scale(1.0));
            }
          lumps_crossed += sent > 0.0 ? 1 : 0;
        }
      }
  CHECK(lumps_crossed == 16);   // guard: water crossed the links in every call
}

TEST_CASE("lake network: a part that holds no lake still makes every call of the exchange") {
  // In the model the exchange is a collective MPI call, so a rank with no unit must make it as
  // often as every other rank, or the others wait for ever.
  wtm::ExtendedFsm empty;
  empty.finish();
  std::vector<int> called;
  const wtm::LakeExchange count = [&](const int level, std::vector<wtm::LakeFar>&) { called.push_back(level); return std::vector<wtm::LakeFar>{}; };
  const auto r = wtm::extended_fsm_stage(empty, {}, {}, 1.0, ramp, nullptr, nullptr, false, &count, 5);
  CHECK(called == std::vector<int>{0, 1, 2, 3, 4});
  CHECK_FALSE(r.ran_out);
}

TEST_CASE("lake network: ground at the lake's level is groundwater, cell by cell; a gaining cell does not sink for a draining one") {
  // Andy, 2026-12-20: "lakes require surface water, and so are the portion of the depression with
  // surface water"; cells at the lake's level are treated "individually as long as it is
  // groundwater, and as a group once they join the lake". Two cells of one ground stand at their
  // surface at the lake's level. One gains water (its inflow is above the land rate); the other
  // drains hard, more than the lake and its neighbor together can make up. The gaining cell must
  // stay at its surface and shed to the lake; the lake gives all it has to the draining cell, which
  // sinks by its own path. Treated as one pool, the two sank together (on flat ground with
  // whole-meter elevations that left the solver chasing targets that moved with every neighbor).
  Sharp sharp;
  for (const double drain : {-1.0, -3.0, -8.0})
    for (const double tau : {0.5, 2.0}) {
      Two w = two_basins({0.0, 1.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 1.0, 0.8, 0.05, 0.3);
      const std::size_t gains = w.a[1], drains = w.a[2];
      w.inflow[w.a[0]] = 2.3;          // the lake's own cell: a small surplus over open-water evaporation
      w.inflow[gains] = 1.0;           // above the land rate (0.1), below the open-water rate (2.0)
      w.inflow[drains] = drain;
      const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
      CAPTURE(drain); CAPTURE(tau);
      CHECK_FALSE(r.ran_out);
      CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
      CHECK(r.stored_end[gains] >= 0.0);          // at its surface (or under the lake): it did not sink
      if (drain > -1.2) {
        // The lake and the gaining cell together make up what the draining cell lacks (1.2 against
        // 1.1): every cell of the ground is full, so the ground has JOINED the lake's edge, and as
        // a group it evaporates between the land rate and the open-water rate.
        CHECK(r.stored_end[drains] == 0.0);
        CHECK(r.evaporated[gains] > LAND * tau);
        CHECK(r.evaporated[gains] < OPEN * tau);
      } else {
        CHECK(r.stored_end[drains] < -1e-3);      // guard: the draining cell did sink
        // ...and the gaining cell evaporated as land at its surface for the whole stage
        CHECK(r.evaporated[gains] == doctest::Approx(LAND * tau).epsilon(1e-9));
      }
    }
}

TEST_CASE("lake network: a cell below its surface at the lake's level is given the sheet alone, so its own inflow moves it (the flat's rest is unique)") {
  // THE FLAT AT THE LAKE'S LEVEL (2026-12-28, branch flat-at-level; benchmark/bowl_spilling_diagnose). Until this rule a
  // losing cell below its surface was given what it lacked at its own head (land - inflow) beside the even sheet s, so
  // that its stored water moved by s alone, WHATEVER ITS INFLOW: at rest (s = 0) every head of the ground was a rest,
  // and the fully coupled model's equilibrium on bowl_spilling_flat_sill was a family (four starts 0.162 m apart). Now
  // such a cell is given s alone (wtm::lake_sheet_rate), and its own inflow, which the groundwater solve makes from its
  // head, moves it: one equation in its own head at rest.
  //   A pit's lake rises to a flat of 8 cells and gives to it for the rest of the stage. Half the flat loses 0.2 a unit
  // of time beyond its inflow, half 0.05; all start at the same stored water, below their surface, and stay there. Precipitation meets the
  // land rate (0.15 against 0.1), so a cell below ground evaporates the land rate at any depth (wtm::land_rate:
  // deficit 0, the case where the old rule was a family whatever the land rate).
  //   MOVES  (1) the quantity the rule touches: what the lake gives each cell of the flat, beside its own inflow;
  //          (2) the quantity read: each cell's change of stored water over the stage; (3) related by an IDENTITY:
  //          with the same sheet on both and the same evaporation, two cells' changes differ by their inflows times
  //          the whole stage, (q_a - q_b) tau. Under the old rule they differed only by (q_a - q_b) times the time
  //          before the lake reached the flat (0.1 of a stage of 2 or 4), because from then the lake made up the
  //          difference (the lake covers what the flat lacks, so the old rule gave each cell its lack and the sheet).
  //   guards the lake did reach the flat and give (both cells above their own paths), and no cell of the flat reached
  //          its surface (each was room for the whole stage), and the water is conserved.
  Sharp sharp;
  const std::size_t   flat = 8;
  std::vector<double> za{0.0};
  for (std::size_t i = 0; i < flat; i++) za.push_back(1.0);
  za.push_back(3.5); za.push_back(4.5);
  const double qa = 0.05, qb = -0.1, S0 = -1.0;   // what they lack, 0.05 and 0.2: 1.0 in all, which the lake covers (2.0)
  for (const int line : {0, 1})
  for (const double tau : {2.0, 4.0}) {
    Two w = two_basins(za, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 0.8, -1.0, 0.3, 0.3);
    w.net.precip.assign(w.net.z.size(), 0.15);
    w.inflow[w.a[0]] = 4.0;                                // the pit: its lake (level 0.8) gains 2.0 and rises to the flat at t = 0.1
    for (std::size_t i = 0; i < flat; i++) { const std::size_t c = w.a[1 + i]; w.stored0[c] = S0; w.inflow[c] = (i % 2) ? qb : qa; }
    const auto r = line ? wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, wtm::LineRamp{DEXT})
                        : wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
    CAPTURE(line); CAPTURE(tau);
    CHECK_FALSE(r.ran_out);
    CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    for (std::size_t i = 0; i + 1 < flat; i += 2) {
      const std::size_t a = w.a[1 + i], b = w.a[2 + i];
      CAPTURE(i);
      CHECK(r.stored_end[a] > S0 + (qa - LAND) * tau + 1e-3);   // guard: the lake gave to it
      CHECK(r.stored_end[b] > S0 + (qb - LAND) * tau + 1e-3);
      CHECK(r.stored_end[a] < 0.0);                            // guard: below its surface all stage
      CHECK(r.stored_end[b] < 0.0);
      CHECK((r.stored_end[a] - S0) - (r.stored_end[b] - S0) == doctest::Approx((qa - qb) * tau).epsilon(1e-9));   // MOVES
    }
  }
}

TEST_CASE("lake network: a cell a rounding error below its surface is full, and no water is left above a lake's top") {
  // A lake stands at the level of its sill ground with water to spare, and one cell of that ground
  // is 1e-17 m short of its surface (what a pro-rata fill leaves). Counted as having room, it was
  // given the lake's whole surplus, stood at its surface at once and shed the surplus back; the
  // lake then gained water it could not rise with, and the end of the stage dropped what stood
  // above its top (benchmark/red_lakes: 1.7e-04 of the recharge in 20 yr on one rank; found by an
  // agent with a ledger for each call). Such a cell is full. And the end of a stage reports any water it
  // finds above a lake's top, so that a call of the extended FSM cannot drop water in silence.
  Sharp sharp;
  for (const double short_by : {1e-17, 3e-16, 1e-13})
    for (const double tau : {0.5, 2.0}) {
      Two w = two_basins({0.0, 1.0, 2.0, 3.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 3.0, 0.8, 2.6, 0.3);
      const std::size_t rim = w.a[3];                       // ground at the saddle; A's lake stands at 3.0
      w.stored0[rim] = -short_by; w.inflow[rim] = 0.6;      // above the land rate: alone it would reach its surface at once
      const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
      CAPTURE(short_by); CAPTURE(tau);
      CHECK_FALSE(r.ran_out);
      CHECK(r.dropped == 0.0);
      CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    }
}

TEST_CASE("lake even sheet: a lump is the same depth on every cell with room, the cells with less room fill first, and all of it is given") {
  // Andy, 2026-12-26: "The lake needs a continuous even surface." Five cells of one ground with room 0.05, 0.1
  // (area 2), 0.4, 0.8 and none, handed 0.6 m^3: the first two fill (0.05 + 0.2), and the 0.35 left is the same
  // depth, 0.175, on the two that remain. Divided by need, as a lump was until 2026-12-26, the cell with room 0.8
  // took 0.6 x 0.8 / 1.45 and the cell with room 0.05 was not full.
  wtm::LakeEvenSheet sheet;
  const std::vector<double> room{0.4, 0.05, 0.8, 0.1, 0.0}, area{1.0, 1.0, 1.0, 2.0, 1.0};
  for (std::size_t c = 0; c < room.size(); c++) sheet.add(c, area[c], -room[c], 0.0);
  CHECK(sheet.rooms() == 4);                                  // the cell at its surface has no room
  CHECK(sheet.room_area() == 5.0);
  CHECK(sheet.rate(0.6) == 0.6 / 5.0);
  std::vector<double>      got(room.size(), -1.0);
  std::vector<std::size_t> order;
  std::vector<char>        full(room.size(), 0);
  const double left = sheet.lump(0.6, [&](const std::size_t c, const bool f, const double d) { order.push_back(c); full[c] = f; got[c] = f ? room[c] : d; });
  CHECK(left == 0.0);
  CHECK(order == std::vector<std::size_t>{1, 3, 0, 2});      // by room, least first
  CHECK(full[1] == 1); CHECK(full[3] == 1); CHECK(full[0] == 0); CHECK(full[2] == 0);
  CHECK(got[0] == doctest::Approx(0.175).epsilon(1e-15));
  CHECK(got[2] == got[0]);                                    // the same depth on every cell that is not full
  CHECK(got[4] == -1.0);                                      // a cell with no room is given nothing
  double given = 0.0;
  for (std::size_t c = 0; c < 4; c++) given += area[c] * got[c];
  CHECK(given == doctest::Approx(0.6).epsilon(1e-15));        // all of it is given
  // a lump that fills every cell: the rest is handed back
  wtm::LakeEvenSheet all;
  for (std::size_t c = 0; c < room.size(); c++) all.add(c, area[c], -room[c], 0.0);
  CHECK(all.lump(2.0, [](std::size_t, bool f, double) { CHECK(f); }) == doctest::Approx(2.0 - 1.45).epsilon(1e-14));
}

TEST_CASE("lake network: a lake that reaches a ground it cannot fill lays one even sheet on it, and no water is made or lost") {
  // Basin A: a pit at 0 holding 1 + `over` m of standing water, and a flat ground at 1 of five cells with room
  // 0.05, 0.1, 0.1, 0.4 and 0.8 (stored water below their surface). The lake rises to the flat at once with `over`
  // to spare, which cannot fill it. Over a stage too short for anything else to happen, the three cells with least
  // room are full and the other two have risen by the same depth (0.175 of 0.6): the even sheet. Divided by need,
  // the cell with room 0.4 rose by 0.1655 and the one with room 0.8 by 0.331. Over a long stage the lake goes on
  // giving the same depth per time to every cell with room, and the cells reach their surface in the order of
  // their room: at the end a cell that had less room never has less water than one that had more.
  Sharp sharp;
  const std::vector<double> room{0.05, 0.1, 0.4, 0.8, 0.1};
  for (const double over : {0.6, 0.1})
    for (const double tau : {1e-7, 0.5, 3.0}) {
      Two w = two_basins({0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 1.0 + over, 0.8, 0.02, 0.3);
      const std::size_t pit = w.a[0];
      w.inflow[pit] = 3.0;                                    // the lake gains 1.0 a unit of time over open water
      for (std::size_t i = 0; i < room.size(); i++) w.stored0[w.a[1 + i]] = -room[i];   // losing cells (0.02 < 0.1)
      const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
      CAPTURE(over); CAPTURE(tau);
      CHECK_FALSE(r.ran_out);
      CHECK(r.dropped == 0.0);
      CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-12).scale(1.0));
      if (over == 0.6 && tau < 1e-6) {
        for (const std::size_t i : {0, 1, 4}) CHECK(r.stored_end[w.a[1 + i]] == 0.0);   // full, at their surface
        CHECK(r.stored_end[w.a[3]] == doctest::Approx(-0.4 + 0.175).epsilon(1e-5).scale(1.0));
        CHECK(r.stored_end[w.a[4]] == doctest::Approx(-0.8 + 0.175).epsilon(1e-5).scale(1.0));
      }
      for (std::size_t i = 0; i < room.size(); i++)
        for (std::size_t j = 0; j < room.size(); j++)
          if (room[i] < room[j]) CHECK(r.stored_end[w.a[1 + i]] >= r.stored_end[w.a[1 + j]]);
    }
}

TEST_CASE("lake network: a lake is one object with a level and an area, named by its deepest leaf; cells are tagged by leaf") {
  // THE TAG ARRAY is the hierarchy's own: leaf_of[cell] is the leaf depression the cell lies in. A
  // cell's lake is not stored per cell; it is the lake that holds the cell's leaf, and a lake is
  // named by the leaf under it with the lowest pit, so merging relabels nothing. The extended FSM returns
  // each lake as an object (name, node, level, area, volume, evaporated) and each cell's lake.
  Sharp sharp;
  {
    const Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 2.5, 2.2, 1.9, 1.9);
    for (const std::size_t c : w.a) CHECK(w.net.leaf_of[c] == 0);
    for (const std::size_t c : w.b) CHECK(w.net.leaf_of[c] == 1);
    CHECK(w.net.nodes[0].deepest_leaf == 0); CHECK(w.net.nodes[1].deepest_leaf == 1);
    CHECK(w.net.nodes[2].deepest_leaf == 0);                 // A's pit (0.0) lies below B's (0.5)
    // each child's grounds lie where their elevation says among the parent's, and carry their areas there
    std::vector<double> area_from_children(w.net.nodes[2].ground_area.size(), 0.0);
    for (const int ch : {0, 1})
      for (std::size_t g = 0; g < w.net.nodes[ch].ground_in_parent.size(); g++) {
        const std::size_t gp = w.net.nodes[ch].ground_in_parent[g];
        CHECK(w.net.nodes[2].ground_z[gp] == w.net.nodes[ch].ground_z[g]);
        area_from_children[gp] += w.net.nodes[ch].ground_area[g];
      }
    for (std::size_t g = 0; g < area_from_children.size(); g++) CHECK(area_from_children[g] == w.net.nodes[2].ground_area[g]);

    // TWO LAKES, below their saddle, a short stage in which no ground goes under or comes out
    const double tau = 0.1;
    const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
    REQUIRE(r.lakes.size() == 2);
    for (const wtm::Lake& lake : r.lakes) {
      const bool isA = lake.name == 0;
      CHECK(lake.node == lake.name);                         // each is its own leaf
      const double level0 = isA ? 2.5 : 2.2;
      const std::vector<double> zs = isA ? std::vector<double>{0.0, 1.0, 2.0} : std::vector<double>{0.5, 1.5};
      const double n = static_cast<double>(zs.size());
      // The lake's rate: each cell under water gains 1.9 and loses OPEN; each of the basin's two
      // dry cells stands at its surface and sheds what it has over the land rate. Rate / area = rise.
      const double level = level0 + (n * (1.9 - OPEN) + 2.0 * (1.9 - LAND)) * tau / n;
      CHECK(lake.area == n);                                 // unit cells
      CHECK(lake.level == doctest::Approx(level).epsilon(1e-9));
      double depth = 0.0, evap = 0.0;
      for (const std::size_t c : isA ? w.a : w.b)
        if (r.lake[c] == lake.name) { depth += r.stored_end[c]; evap += r.evaporated[c]; CHECK(w.net.z[c] < lake.level); }
      CHECK(lake.volume == doctest::Approx(depth).epsilon(1e-9));          // one level over one area: the sum of depths
      CHECK(lake.volume == doctest::Approx(n * level - (isA ? 3.0 : 2.0)).epsilon(1e-9));   // area x level - sum of ground
      CHECK(lake.evaporated == doctest::Approx(evap).epsilon(1e-9));       // the lake's one total is its cells' sum
      CHECK(lake.evaporated == doctest::Approx(lake.area * OPEN * tau).epsilon(1e-9));
    }
    for (const std::size_t c : {w.a[3], w.a[4], w.b[2], w.b[3]}) CHECK(r.lake[c] == -1);     // dry ground is in no lake
  }
  {
    // ONE LAKE over both basins, above the saddle: named by its deepest leaf, and no cell was relabeled
    const Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 3.6, 3.6, 2.1, 2.1);
    const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.1, ramp);
    REQUIRE(r.lakes.size() == 1);
    CHECK(r.lakes[0].node == 2); CHECK(r.lakes[0].name == 0);
    CHECK(r.lakes[0].area == 7.0);                            // every cell whose ground lies below 3.6: 4 of A, 3 of B
    for (const std::size_t c : w.a) CHECK(w.net.leaf_of[c] == 0);
    for (const std::size_t c : w.b) CHECK(w.net.leaf_of[c] == 1);
    int tagged = 0;
    for (std::size_t c = 0; c < w.net.z.size(); c++) { if (r.lake[c] == 0) tagged++; else CHECK(r.lake[c] == -1); }
    CHECK(tagged == 7);
  }
}

TEST_CASE("lake network: the extended FSM always ends, and the end state does not jump as an inflow is turned") {
  // The solve asks the network where the lakes end at every trial water table, so the answer has to
  // move smoothly with the inflows. One basin's inflow is swept finely from starts on every side of
  // the saddle. Before the pair rule in the extended FSM was put right, two full neighbors of which one
  // gained and one lost merged and split without end (the guard ran out on 722 to 1200 of 9001
  // calls) and the end state jumped by up to 1.5 m between neighboring inflows.
  const double dq = 4.5 / 3000;
  for (const double ha : {-1.0, 1.4, 2.9, 3.6})
    for (const double hb : {-1.0, 2.0, 3.6})
      for (const double tau : {1.0, 5.0}) {
        std::vector<double> prev;
        double worst = 0.0; int ran_out = 0;
        for (int k = 0; k <= 3000; k++) {
          const Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, ha, hb, -0.5 + dq * k, 0.7);
          const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
          ran_out += r.ran_out ? 1 : 0;
          if (!prev.empty()) for (std::size_t c = 0; c < prev.size(); c++) worst = std::max(worst, std::fabs(r.stored_end[c] - prev[c]));
          prev = r.stored_end;
        }
        CAPTURE(ha); CAPTURE(hb); CAPTURE(tau);
        CHECK(ran_out == 0);
        // nine cells' inflow can gather on one: a change dq in each moves one cell by at most 9 * tau * dq
        CHECK(worst <= 9.0 * tau * dq * 1.01);
      }
}

TEST_CASE("lake network: a merged lake resting on its saddle does not jump as its rate turns through zero") {
  // WHAT A LAKE AT ITS SADDLE DOES, HELD (2026-12-22). Two basins start as one lake above their saddle;
  // basin A has a ground AT the saddle's elevation (3.0), which the fixture of the case above has not,
  // and A's inflow is swept so that the lake comes to rest on that ground with rates on both sides of
  // zero. It caught the first form of the saddle rule: a merged lake that cannot hold its saddle became
  // its two parts with the saddle ground still HELD, so that ground's cells belonged to no lake and to
  // no path. Their inflow went nowhere, basin A fell where it should have stayed full, and at the inflow
  // where A's rate without that ground turns through zero (1.525) basin B ended 0.30 m higher at
  // tau = 1 and 2.27 m at tau = 5. Letting the ground go before the split (as built) leaves 0.0016 m
  // between those two inflows. The extended FSM before the rule passed this case too; it failed the Minneopa
  // saddle below.
  const double dq = 3.0 / 3000;
  for (const double qb : {-0.6, -0.3, 0.1})
    for (const double tau : {1.0, 5.0}) {
      std::vector<double> prev;
      double worst = 0.0; int ran_out = 0, rested = 0;
      for (int k = 0; k <= 3000; k++) {
        const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 3.6, 3.6, -0.5 + dq * k, qb);
        const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
        ran_out += r.ran_out ? 1 : 0;
        rested += r.stays > 0 ? 1 : 0;
        if (!prev.empty()) for (std::size_t c = 0; c < prev.size(); c++) worst = std::max(worst, std::fabs(r.stored_end[c] - prev[c]));
        prev = r.stored_end;
      }
      CAPTURE(qb); CAPTURE(tau); CAPTURE(rested);
      CHECK(ran_out == 0);
      CHECK(rested > 0);                                   // guard: the lake did come to rest on a ground in some of the sweep
      CHECK(worst <= 9.0 * tau * dq * 1.01);               // the bound of the case above
    }
}

// THE MINNEOPA SADDLE (2026-12-22). One lake unit of the Minneopa Creek watershed at about 30 m cells, as the
// model handed it to the extended FSM at two successive iterations of a solve that did not converge
// (benchmark/minneopa/results.txt, sections 4 to 6): two leaf depressions of 14 and 16 cells that share a
// saddle, their cells' ground, area and rates, and, for each iteration, every cell's starting stored water
// and its inflow through the stage. Extracted by a scratch build of the model; nothing here is made up.
namespace minneopa_saddle {
const int    NA = 14, N = 30, SADDLE_CELL = 2;   // the first NA cells are one leaf; SADDLE_CELL is that leaf's sill ground
const double TAU = 715761.03578070842, SILL = 307.75424194335938, OUTER_SILL = 307.755859375;
const double Z[] = {307.65509033203125, 307.70877075195312, 307.75424194335938, 307.75787353515625, 307.78970336914062, 307.79302978515625, 307.79330444335938, 307.86279296875, 307.88619995117188, 307.90750122070312, 308.01821899414062, 308.04095458984375, 308.09423828125, 308.23733520507812, 307.71542358398438, 307.75082397460938, 307.754638671875, 307.81234741210938, 307.83184814453125, 307.86431884765625, 307.90106201171875, 307.92620849609375, 307.9473876953125, 307.9500732421875, 307.99349975585938, 307.99847412109375, 308.0302734375, 308.05575561523438, 308.07952880859375, 308.08438110351562};
const double AREA[] = {684.47615415486325, 684.47615415486325, 684.47937616267279, 684.47615415486325, 684.47293213096555, 684.47937616267279, 684.47293213096555, 684.47293213096555, 684.47937616267279, 684.47615415486325, 684.47293213096555, 684.47937616267279, 684.47615415486325, 684.47615415486325, 684.48582013002681, 684.48259815439394, 684.48582013002681, 684.48904208957106, 684.48259815439394, 684.48904208957106, 684.48904208957106, 684.48582013002681, 684.49226403302703, 684.49226403302703, 684.48259815439394, 684.49226403302703, 684.49226403302703, 684.49548596039415, 684.49548596039415, 684.49548596039415};
const double POROSITY[] = {0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25};
const double OPEN_RATE[] = {3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08, 3.0355784098912108e-08};
const double LAND_RATE[] = {2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08, 2.0317738957963942e-08};
const double STORED0_303[] = {0.10451904282021815, 0.050838623188756177, 0.0053674316394881315, -0.013007485134701902, -0.0019006455594522045, -0.007350787069033346, -0.019629395856218659, -0.004991447836751213, -0.024589812132424976, 0.00062717886588712236, -0.027048861831330498, -0.057297820229766219, -0.028401959685863572, -0.054641416371947832, 0.044185790962419563, 0.0087854003840311633, 0.0049707031282969182, 0.0037499999999289456, -0.019074565111438676, -0.017961511978009589, -0.028432580894033277, -0.054395662559742874, -0.015470237526452865, -0.013130481580134308, -0.07079835454831726, -0.033309445780523778, -0.05357381809889214, -0.037158668607704254, -0.033827649630843629, -0.040764893870513692};
const double INFLOW_303[] = {-2.3395683405938546e-08, 1.6004614079054758e-07, -4.0834122316132137e-08, 2.2585024565949323e-08, 1.1026794601477005e-08, 1.4056287414999983e-08, 1.8911080410291863e-08, 4.4047265418245307e-09, 1.2838228807507417e-08, -6.0304530248075226e-09, -8.3356708770184918e-10, 1.6391017629387226e-08, -9.5220337032120399e-09, -4.3738630762032787e-09, -2.3080207317363299e-08, -1.1872756931259829e-08, 3.8649260177625761e-08, 9.0934664723352031e-09, 1.5287771051172315e-08, 1.3162869758568024e-08, 2.224945487544969e-08, 3.7484598052744721e-08, 4.096439786456678e-09, 1.9945835452270752e-10, 3.3849882899890567e-08, 5.5611109600845889e-09, 1.3103739424238528e-08, 1.2103532538080757e-08, -2.3274554450460078e-09, 8.3154208521771175e-09};
const double STORED0_304[] = {0.10451904282021815, 0.050838623188756177, 0.0053674316394881315, -0.013007485134701902, -0.0019006455594522045, -0.007350787069033346, -0.019629395856218659, -0.004991447836751213, -0.024589812132424976, 0.00062717886588712236, -0.027048861831330498, -0.057297820229766219, -0.028401959685863572, -0.054641416371947832, 0.044185790962419563, 0.0087854003840311633, 0.0049707031282969182, 0.0037499999999289456, -0.019074565111438676, -0.017961511978009589, -0.028432580894033277, -0.054395662559742874, -0.015470237526452865, -0.013130481580134308, -0.07079835454831726, -0.033309445780523778, -0.05357381809889214, -0.037158668607704254, -0.033827649630843629, -0.040764893870513692};
const double INFLOW_304[] = {-2.2685994758603049e-08, 1.6015277246357492e-07, -4.433524193275916e-08, 2.2663987520569561e-08, 1.1039232495388533e-08, 1.4190459937570098e-08, 1.8937083892539418e-08, 4.4107803272590009e-09, 1.2889706723205898e-08, -6.0256977745843216e-09, -8.2938063350093058e-10, 1.6410777715086217e-08, -9.5178167227125556e-09, -4.3710453862709305e-09, -2.0419608653121669e-08, -1.1531099735009737e-08, 3.769578373249644e-08, 9.0684550389598875e-09, 1.5319497020912462e-08, 1.310189064225815e-08, 2.2240529733893684e-08, 3.7487285959883827e-08, 4.0904069104675451e-09, 1.8791662376896339e-10, 3.3871985672564084e-08, 5.5431184384330571e-09, 1.3087228476524662e-08, 1.2098472662679931e-08, -2.3352807170666295e-09, 8.3088250380252204e-09};

// s = 0 is iteration 303, s = 1 is iteration 304, and between them the two are blended.
wtm::ExtendedFsm network(const double s, std::vector<double>& stored0, std::vector<double>& inflow);
wtm::ExtendedFsmResult run(const double s) {
  std::vector<double> stored0, inflow;
  const wtm::ExtendedFsm net = network(s, stored0, inflow);
  return wtm::extended_fsm_stage(net, stored0, inflow, TAU, wtm::LineRamp{8.0});
}
wtm::ExtendedFsm network(const double s, std::vector<double>& stored0, std::vector<double>& inflow) {
  wtm::ExtendedFsm net;
  stored0.assign(N, 0.0); inflow.assign(N, 0.0);
  std::vector<std::size_t> a, b;
  for (int c = 0; c < N; c++) {
    (c < NA ? a : b).push_back(static_cast<std::size_t>(c));
    net.z.push_back(Z[c]); net.area.push_back(AREA[c]); net.porosity.push_back(POROSITY[c]);
    net.open.push_back(OPEN_RATE[c]); net.land.push_back(LAND_RATE[c]); net.precip.push_back(0.0);
    stored0[c] = (1.0 - s) * STORED0_303[c] + s * STORED0_304[c];
    inflow[c]  = (1.0 - s) * INFLOW_303[c] + s * INFLOW_304[c];
  }
  net.nodes.resize(3);
  net.nodes[0].cells = a; net.nodes[0].sill = SILL; net.nodes[0].parent = 2; net.nodes[0].neighbor = 1; net.nodes[0].spill_leaf = 1;
  net.nodes[1].cells = b; net.nodes[1].sill = SILL; net.nodes[1].parent = 2; net.nodes[1].neighbor = 0; net.nodes[1].spill_leaf = 0;
  net.nodes[2].lchild = 0; net.nodes[2].rchild = 1; net.nodes[2].sill = OUTER_SILL; net.nodes[2].spill_leaf = -1;
  net.finish();
  return net;
}
}  // namespace minneopa_saddle

TEST_CASE("lake network: the Minneopa saddle, as the model met it: the extended FSM's answer at two successive iterations") {
  // The model's own settings: the storage law with the surface taper, its thickness at its default.
  struct Taper { bool saved; Taper() : saved(g_surface_taper) { g_surface_taper = true; } ~Taper() { g_surface_taper = saved; } } taper;
  const auto r303 = minneopa_saddle::run(0.0), r304 = minneopa_saddle::run(1.0);
  CHECK_FALSE(r303.ran_out);
  CHECK_FALSE(r304.ran_out);
  // In the model, before the saddle rule, the saddle cell ended at 3.750000000e-03 m of stored water at
  // iteration 303 (under the full lake of its own leaf) and -3.408863500e-02 at iteration 304 (given a
  // trickle by the merged lake, sinking); the extended FSM alone on this fixture gave the same two numbers. With
  // the rule it ends at its surface at both.
  CHECK(r303.stored_end[minneopa_saddle::SADDLE_CELL] == doctest::Approx(3.750000000e-03).epsilon(1e-6));
  CHECK(r304.stored_end[minneopa_saddle::SADDLE_CELL] == doctest::Approx(3.750000000e-03).epsilon(1e-6));
}

TEST_CASE("lake network: the Minneopa saddle: the end state does not jump between the two iterations") {
  // Between the two iterations only the cells' inflows differ, by 3.5e-09 m/s at most. Blended from one
  // to the other in 1000 steps, the lakes' end state must move by small steps. Until 2026-12-22 it did
  // not: the merged lake comes to rest on its saddle with a rate that passes through zero, the extended FSM
  // treated it as one lake on one side and as two on the other, and the saddle cell's stored water
  // changed by 3.76e-02 m in one step (step 487). The solve that asked for these calls alternated across
  // that jump and did not converge. With the saddle rule (extended_fsm.hpp, "A MERGED LAKE THAT CANNOT
  // HOLD ITS SADDLE IS TWO LAKES") the largest step is 5.2e-07 m.
  struct Taper { bool saved; Taper() : saved(g_surface_taper) { g_surface_taper = true; } ~Taper() { g_surface_taper = saved; } } taper;
  const int steps = 1000;
  double dq = 0.0;
  for (int c = 0; c < minneopa_saddle::N; c++) dq = std::max(dq, std::fabs(minneopa_saddle::INFLOW_304[c] - minneopa_saddle::INFLOW_303[c]) / steps);
  std::vector<double> prev;
  double worst = 0.0; int at = -1, ran_out = 0;
  for (int k = 0; k <= steps; k++) {
    const auto r = minneopa_saddle::run(static_cast<double>(k) / steps);
    ran_out += r.ran_out ? 1 : 0;
    if (!prev.empty())
      for (std::size_t c = 0; c < prev.size(); c++)
        if (std::fabs(r.stored_end[c] - prev[c]) > worst) { worst = std::fabs(r.stored_end[c] - prev[c]); at = k; }
    prev = r.stored_end;
  }
  std::fprintf(stderr, "MINNEOPA SADDLE blend: largest change of any cell's stored water in one of %d steps: %.6e m, at step %d; bound %.6e\n",
               steps, worst, at, minneopa_saddle::N * minneopa_saddle::TAU * dq * 1.01);
  CHECK(ran_out == 0);
  // every cell's inflow can gather on one: a change dq in each moves one cell by at most N * tau * dq
  CHECK(worst <= minneopa_saddle::N * minneopa_saddle::TAU * dq * 1.01);
}

TEST_CASE("lake network: the standing lakes, kept from one call to the next, give what rebuilding them gives") {
  // wtm::LakeStandingMemo. The extended FSM settles the standing water in a first phase that looks at no inflow,
  // and a caller may keep what it leaves. AN IDENTITY: with the same starting water, a call that takes up the kept
  // lakes ends where a call that rebuilds them ends, in every cell and to the last bit, WHATEVER the inflows
  // of that call are (they were not the inflows the memo was made under). And with other starting water the
  // memo is not taken. On the Minneopa saddle (two leaves that start as one lake above their saddle, so the
  // phase has a lump and a merge to make) and on two basins with a ground at the saddle.
  struct Taper { bool saved; Taper() : saved(g_surface_taper) { g_surface_taper = true; } ~Taper() { g_surface_taper = saved; } } taper;
  const auto same = [](const wtm::ExtendedFsmResult& a, const wtm::ExtendedFsmResult& b) {
    bool ok = a.stored_end.size() == b.stored_end.size();
    for (std::size_t c = 0; ok && c < a.stored_end.size(); c++)
      ok = a.stored_end[c] == b.stored_end[c] && a.evaporated[c] == b.evaporated[c] && a.shed[c] == b.shed[c] && a.lake[c] == b.lake[c];
    return ok;
  };
  {
    std::vector<double> s0, q0, s1, q1;
    const wtm::ExtendedFsm net = minneopa_saddle::network(0.0, s0, q0);
    (void)minneopa_saddle::network(1.0, s1, q1);
    REQUIRE(s0 == s1);                                     // the two iterations share their starting water
    wtm::LakeStandingMemo memo;
    const auto made  = wtm::extended_fsm_stage(net, s0, q0, minneopa_saddle::TAU, wtm::LineRamp{8.0}, nullptr, nullptr, false, nullptr, 0, &memo);
    const auto taken = wtm::extended_fsm_stage(net, s0, q1, minneopa_saddle::TAU, wtm::LineRamp{8.0}, nullptr, nullptr, false, nullptr, 0, &memo);
    const auto plain0 = wtm::extended_fsm_stage(net, s0, q0, minneopa_saddle::TAU, wtm::LineRamp{8.0});
    const auto plain1 = wtm::extended_fsm_stage(net, s0, q1, minneopa_saddle::TAU, wtm::LineRamp{8.0});
    CHECK(memo.made == 1);
    CHECK(memo.taken == 1);
    CHECK(memo.merges >= 1);                               // guard: the phase had a merge to keep
    CHECK(same(made, plain0));
    CHECK(same(taken, plain1));                            // other inflows, the kept lakes: the same as rebuilding
    CHECK(taken.merges < plain1.merges);                   // and it did not rebuild them
    std::vector<double> wetter = s0;
    wetter[0] += 0.01;
    const auto other = wtm::extended_fsm_stage(net, wetter, q1, minneopa_saddle::TAU, wtm::LineRamp{8.0}, nullptr, nullptr, false, nullptr, 0, &memo);
    CHECK(memo.made == 2);                                 // other starting water: made again, not taken
    CHECK(same(other, wtm::extended_fsm_stage(net, wetter, q1, minneopa_saddle::TAU, wtm::LineRamp{8.0})));
  }
  for (const double qa : {-0.4, 0.3, 1.2, 1.525, 1.526, 2.4}) {
    const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 3.6, 3.6, 0.9, -0.6);
    wtm::LakeStandingMemo memo;
    (void)wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 1.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo);
    std::vector<double> inflow = w.inflow;
    for (const std::size_t c : w.a) inflow[c] = qa;
    CAPTURE(qa);
    CHECK(same(wtm::extended_fsm_stage(w.net, w.stored0, inflow, 1.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo),
               wtm::extended_fsm_stage(w.net, w.stored0, inflow, 1.0, ramp)));
    CHECK(memo.taken == 1);
  }
}

TEST_CASE("lake network: in the shedding order every node's cells are one range, and a child that only drains through lies outside its parent's") {
  // ExtendedFsm::shed_slot. Three leaves and a cell in no leaf: leaves 0 and 1 share a saddle under node 2;
  // node 4 holds node 2 and leaf 3, but leaf 3 only drains through it (not contained), so it is never part of
  // the lake of node 4. What is promised: the places of a node's cells are exactly [shed_lo, shed_hi), for
  // every node, so that a sum over a lake's cells is a sum over one range whichever lakes have merged.
  wtm::ExtendedFsm net;
  const auto leaf = [&](const std::vector<double>& zs) {
    std::vector<std::size_t> cells;
    for (const double z : zs) {
      cells.push_back(net.z.size()); net.z.push_back(z); net.area.push_back(1.0); net.porosity.push_back(POR);
      net.open.push_back(OPEN); net.land.push_back(LAND); net.precip.push_back(0.0);
    }
    return cells;
  };
  net.nodes.resize(5);
  net.nodes[3].cells = leaf({0.2, 1.2});                   // listed first, placed last: the order is the hierarchy's, not the cells'
  net.z.push_back(9.0); net.area.push_back(1.0); net.porosity.push_back(POR); net.open.push_back(OPEN); net.land.push_back(LAND); net.precip.push_back(0.0);   // in no leaf
  net.nodes[1].cells = leaf({0.5, 1.5, 2.5});
  net.nodes[0].cells = leaf({0.0, 1.0, 2.0, 2.2});
  net.nodes[0].sill = 3.0; net.nodes[0].parent = 2; net.nodes[0].neighbor = 1; net.nodes[0].spill_leaf = 1;
  net.nodes[1].sill = 3.0; net.nodes[1].parent = 2; net.nodes[1].neighbor = 0; net.nodes[1].spill_leaf = 0;
  net.nodes[2].lchild = 0; net.nodes[2].rchild = 1; net.nodes[2].sill = 4.0; net.nodes[2].parent = 4; net.nodes[2].spill_leaf = -1;
  net.nodes[3].sill = 3.5; net.nodes[3].parent = 4; net.nodes[3].contained = false; net.nodes[3].spill_leaf = 0;
  net.nodes[4].lchild = 2; net.nodes[4].rchild = 3; net.nodes[4].sill = 5.0; net.nodes[4].spill_leaf = -1;
  net.finish();
  CHECK(net.shed_slots == 9);
  CHECK(net.shed_slot[2] == wtm::ExtendedFsm::no_slot);    // the cell in no leaf
  for (std::size_t k = 0; k < net.nodes.size(); k++) {
    const wtm::LakeNode& nd = net.nodes[k];
    CAPTURE(k);
    CHECK(nd.shed_hi - nd.shed_lo == nd.cells.size());
    std::vector<char> in_range(net.shed_slots, 0);
    for (const std::size_t c : nd.cells) {
      REQUIRE(net.shed_slot[c] != wtm::ExtendedFsm::no_slot);
      CHECK(net.shed_slot[c] >= nd.shed_lo);
      CHECK(net.shed_slot[c] < nd.shed_hi);
      CHECK_FALSE(in_range[net.shed_slot[c]]);             // no two cells share a place
      in_range[net.shed_slot[c]] = 1;
    }
  }
  CHECK(net.nodes[4].cells.size() == 7);                   // guard: node 4's lake is leaves 0 and 1 without leaf 3
  CHECK((net.nodes[3].shed_hi <= net.nodes[4].shed_lo || net.nodes[3].shed_lo >= net.nodes[4].shed_hi));
  CHECK(net.nodes[2].shed_lo == net.nodes[4].shed_lo);
  CHECK(net.nodes[2].shed_hi == net.nodes[4].shed_hi);
}

TEST_CASE("lake shedding: the sums hold the present values only, and a cell planned again leaves nothing behind") {
  // wtm::LakeShedding by itself. Six cells in the order 3, 0, 5, 1, 4, 2, in two units. What it promises:
  // the sum over any range is the sum of what those cells shed NOW; a sum that held large numbers and
  // holds none reads EXACTLY nothing (the rules ask a lake's rate for its sign with no margin, so nothing
  // of what was once in a sum may stay in it); a cell that will arrive later sheds from that moment and
  // not before; and a cell planned again counts by its present arrival only.
  const std::vector<std::size_t> slot = {1, 3, 5, 0, 4, 2};
  const double never = std::numeric_limits<double>::infinity();
  wtm::LakeShedding shed;
  shed.begin(6);
  shed.set(0, 0, 0.1, 0.0, 0.0);                           // before the sums are made: only written
  shed.set(1, 0, 1.0e17, 0.0, 0.0);
  shed.set(2, 1, 0.3, 0.5, 0.0);                           // arrives at 0.5
  for (const std::size_t c : {3, 4, 5}) shed.set(c, 1, 0.0, never, 0.0);   // (every cell is set before the sums are made: begin() fills nothing)
  CHECK_FALSE(shed.made());
  shed.make(slot, 6, 2, 0.0, [](const std::size_t c) { return c < 2 ? std::size_t(0) : std::size_t(1); });
  CHECK(shed.rate(0, 6) == 0.1 + 1.0e17);
  CHECK(shed.rate(1, 2) == 0.1);                           // cell 0 alone
  CHECK(shed.now(2) == 0.0);
  CHECK(shed.next(0) == never);
  CHECK(shed.next(1) == 0.5);
  // the large one goes: what is left is the small one, to the last bit (0.1 + 1e17 - 1e17 is 0)
  CHECK(shed.set(1, 0, 0.0, never, 0.0));
  CHECK(shed.rate(0, 6) == 0.1);
  CHECK(shed.set(0, 0, 0.0, never, 0.0));
  CHECK(shed.rate(0, 6) == 0.0);
  CHECK_FALSE(shed.set(0, 0, 0.0, never, 0.0));            // nothing changed
  // cell 2 is planned again, to arrive later; cell 4 will arrive between the two
  CHECK_FALSE(shed.set(2, 1, 0.3, 0.8, 0.1));              // it shed nothing and still sheds nothing
  shed.set(4, 1, 0.2, 0.6, 0.1);
  CHECK(shed.next(1) == 0.6);                              // not 0.5: that entry names an arrival cell 2 no longer has
  std::vector<std::size_t> arrived;
  shed.advance(1, 0.7, [&](const std::size_t c) { arrived.push_back(c); });
  CHECK(arrived == std::vector<std::size_t>{4});
  CHECK(shed.rate(0, 6) == 0.2);
  CHECK(shed.next(1) == 0.8);
  shed.advance(1, 0.8, [&](const std::size_t c) { arrived.push_back(c); });
  CHECK(arrived == std::vector<std::size_t>{4, 2});
  CHECK(shed.rate(0, 6) == 0.2 + 0.3);
  CHECK(shed.rate(4, 6) == 0.2 + 0.3);                     // cells 4 and 2 lie in the places 4 and 5
  CHECK(shed.rate(0, 4) == 0.0);
  CHECK(shed.next(1) == never);
}

TEST_CASE("lake network: a lake that gives to a flat ground reads its rate once a sharing out, and each cell waits once") {
  // WETTING A FLAT (2026-12-26, benchmark/minneopa/results.txt, section 94). Basin A's pit holds a lake that rises to a
  // ground of 40 cells at one level, as a flat of the DEM: half stand at their surface and gain (they shed to the lake),
  // half lie below their surface by different amounts (the lake gives to them, and they reach their surface one after
  // another). Every cell that arrives changes the lake's rate, and the lake shares out to the whole ground again: each
  // cell is brought to now (it sheds nothing) and planned again (it sheds on its new plan). On the Minneopa DEM
  // watershed from 2 m below ground that was 535 sharings a call over a flat of 3,519 cells. What it promises:
  //   (1) the lake's rate is read again ONCE for a sharing out, not once for every cell written in it: fewer reads of
  //       a rate than cells' shedding changed (one at a time, every change read the rate again);
  //   (2) a cell planned again keeps ONE entry among the cells waiting to arrive: the entries never outnumber the
  //       cells (left behind, they grew by the ground's room cells at every sharing out).
  // The answer is held against the frozen extended FSM to the last bit (calls_held_beside), and the lake's water
  // balance closes.
  Sharp sharp;
  const std::size_t   flat = 40;
  std::vector<double> za{0.0};
  for (std::size_t i = 0; i < flat; i++) za.push_back(1.0);
  za.push_back(3.5); za.push_back(4.5);
  for (const double tau : {1.0, 2.0}) {
    Two w = two_basins(za, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 0.8, -1.0, 0.3, 0.3);
    w.inflow[w.a[0]] = 3.0;                                // the pit: its lake rises to the flat
    for (std::size_t i = 0; i < flat; i++) {
      const std::size_t c = w.a[1 + i];
      if (i % 2 == 0) { w.stored0[c] = 0.0; w.inflow[c] = 0.5; }                        // at its surface, gaining: it sheds
      else { w.stored0[c] = -0.02 * static_cast<double>(1 + i); w.inflow[c] = 0.2; }   // below its surface: room
    }
    wtm::ExtendedFsmTiming seen;
    const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &seen);
    CAPTURE(tau);
    std::fprintf(stderr, "LAKE FLAT tau %.1f: %ld cells' shedding changed, %ld rate reads, %ld arrivals, at most %ld entries waiting (%zu cells)\n",
                 tau, seen.shed_writes, seen.rate_reads, seen.shed_arrivals, seen.shed_waiting_most, w.net.z.size());
    CHECK_FALSE(r.ran_out);
    CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    CHECK(seen.shed_arrivals >= static_cast<long>(flat / 4));   // guard: the room cells did arrive one after another
    CHECK(seen.shed_writes >= static_cast<long>(flat));         // guard: the shedding cells were written at the sharings
    CHECK(seen.rate_reads < seen.shed_writes);                  // (1)
    CHECK(seen.shed_waiting_most <= static_cast<long>(w.net.z.size()));   // (2)
  }
}

TEST_CASE("lake network: a lake giving to a flat on the line ramp: the shared flat clock arrives where planning every cell again does, and writes only the next arrival") {
  // THE SHARED FLAT CLOCK (2026-12-26, wtm::LakeSheetClock). The flat of the case above, on the line ramp (the model's),
  // with four kinds of cell: at their surface and gaining, below it and gaining, below it and losing (the lake makes up
  // what they lack), and below the extinction depth (they rise to it on a straight line and then on the ramp). The
  // lake covers what the losing cells lack, so the clock carries the cells with room: a sharing out moves two common
  // numbers and writes the next arrival, and plans no cell. What it promises:
  //   (1) the answer is the frozen extended FSM's, which plans every cell again at every sharing out, to rounding
  //       (calls_held_beside: every call; the unit the clock ran in is held to the tolerance, ExtendedFsmBeside::close);
  //   (2) a sharing out writes the shedding of the cells that arrive next, not of every cell: the cells' shedding
  //       changes a few times an arrival (planned again, it changed for every cell with room at every arrival).
  Sharp sharp;
  wtm::ExtendedFsmBeside& b = wtm::extended_fsm_beside();
  const long         near0 = b.n.near_calls;
  const std::size_t   flat = 40;
  std::vector<double> za{0.0};
  for (std::size_t i = 0; i < flat; i++) za.push_back(1.0);
  za.push_back(3.5); za.push_back(4.5);
  for (const double tau : {1.0, 2.0, 4.0}) {
    Two w = two_basins(za, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 0.8, -1.0, 0.3, 0.3);
    w.inflow[w.a[0]] = 3.0;                                // the pit: its lake rises to the flat
    for (std::size_t i = 0; i < flat; i++) {
      const std::size_t c = w.a[1 + i];
      const double      n = static_cast<double>(1 + i);
      switch (i % 4) {
        case 0: w.stored0[c] = 0.0; w.inflow[c] = 0.5; break;              // at its surface, gaining: it sheds
        case 1: w.stored0[c] = -0.02 * n; w.inflow[c] = 0.2; break;        // room, gaining
        case 2: w.stored0[c] = -0.015 * n; w.inflow[c] = 0.05; break;      // room, losing (the land rate is 0.1)
        default: w.stored0[c] = storedVolume(-DEXT, POR) - 0.01 * n; w.inflow[c] = 0.3; break;   // below the extinction depth
      }
    }
    wtm::ExtendedFsmTiming seen;
    const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, wtm::LineRamp{DEXT}, nullptr, nullptr, false, nullptr, 0, nullptr, &seen);
    CAPTURE(tau);
    std::fprintf(stderr, "SHEET CLOCK tau %.1f: %ld starts, %ld sharings by the clock, %ld declined; %ld cells' shedding changed, %ld arrivals (%zu cells)\n",
                 tau, seen.sheet_starts, seen.sheet_steps, seen.sheet_declined, seen.shed_writes, seen.shed_arrivals, w.net.z.size());
    CHECK_FALSE(r.ran_out);
    CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    CHECK(seen.sheet_starts > 0);                          // guards: the clock carried the ground,
    CHECK(r.sheet_steps > 0);
    CHECK(seen.shed_arrivals >= static_cast<long>(flat / 8));   // and cells with room arrived one after another
    CHECK(seen.shed_writes < static_cast<long>(6 * flat));      // (2)
  }
  CHECK(b.n.near_calls > near0);                           // (1): the calls were held, to the tolerance
}

TEST_CASE("lake network: the shared flat clock evaporates by the July rule: precipitation met at any depth, the deficit tapered") {
  // THE CLOCK WITH PRECIPITATION (2026-12-26, branch clock-july). The flat of the case above, every cell given the
  // precipitation 0.04 a unit of time against the land rate 0.1, so that below ground a cell evaporates
  // min(L, P) + (L - P)_+ A (wtm::land_rate): 0.04 at and below the extinction depth, rising to 0.1 at the surface.
  // Until this case the clock evaporated L A whatever the precipitation (the rule of 2026-12-19), and nothing below the
  // extinction depth; every case of this file set the precipitation to 0, where the two rules are one. Besides the
  // four kinds of cell above, every fifth cell of the flat starts 30 m down and stays below the extinction depth all
  // stage. Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) one object?
  //   DEEP    (1) the clock's evaporation of a cell below the extinction depth (x' = Q + s - met); (2) the result's
  //           evaporated and unmet of the deep cells; (3) yes: met tau and (L - met) tau, met = land_rate(L, P).met.
  //   ADDS    (1) the clock's U beside its E; (2) unmet + evaporated of every cell below its surface all stage; (3) yes: L tau.
  //   FROZEN  (1) every cell's evaporation and stored water; (2) the identity check against the frozen extended FSM,
  //           which plans every cell with evaporation_path; (3) yes: no call differs (strict: a difference throws).
  //   guard   the clock carried the ground in every call (sheet starts), and with the precipitation on.
  //   And with precipitation 0.15, above the land rate: nothing to taper, every cell below ground on a straight line at
  //   (Q - L) + s to its surface (evaporation_path's branch for no deficit), and the deep cells evaporating L.
  Sharp sharp;
  wtm::ExtendedFsmBeside& b = wtm::extended_fsm_beside();
  const long              differ0 = b.n.differ, near0 = b.n.near_calls;
  const std::size_t       flat = 50;
  std::vector<double>     za{0.0};
  for (std::size_t i = 0; i < flat; i++) za.push_back(1.0);
  za.push_back(3.5); za.push_back(4.5);
  long deep = 0, below = 0;
  for (const double P : {0.04, 0.15})
  for (const double tau : {1.0, 2.0, 4.0}) {
    const double met = wtm::land_rate(LAND, P).met;
    Two w = two_basins(za, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 0.8, -1.0, 0.3, 0.3);
    w.inflow[w.a[0]] = 3.0;
    for (std::size_t i = 0; i < flat; i++) {
      const std::size_t c = w.a[1 + i];
      const double      n = static_cast<double>(1 + i);
      if (i % 5 == 4) { w.stored0[c] = storedVolume(-30.0, POR); w.inflow[c] = 0.01; continue; }   // deep, losing
      switch (i % 4) {
        case 0: w.stored0[c] = 0.0; w.inflow[c] = 0.5; break;
        case 1: w.stored0[c] = -0.02 * n; w.inflow[c] = 0.2; break;
        case 2: w.stored0[c] = -0.015 * n; w.inflow[c] = 0.05; break;
        default: w.stored0[c] = storedVolume(-DEXT, POR) - 0.01 * n; w.inflow[c] = 0.3; break;
      }
    }
    w.net.precip.assign(w.net.z.size(), P);
    wtm::ExtendedFsmTiming seen;
    const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, wtm::LineRamp{DEXT}, nullptr, nullptr, false, nullptr, 0, nullptr, &seen);
    CAPTURE(P); CAPTURE(tau);
    CHECK_FALSE(r.ran_out);
    CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    CHECK(seen.sheet_starts > 0);                            // guard
    CHECK(r.sheet_steps > 0);
    for (std::size_t i = 0; i < flat; i++) {
      const std::size_t c = w.a[1 + i];
      CAPTURE(i);
      if (i % 5 == 4) {                                      // DEEP
        CHECK(r.stored_end[c] < storedVolume(-DEXT, POR));   // guard: below the extinction depth at the end
        CHECK(r.evaporated[c] == doctest::Approx(met * tau).epsilon(1e-12));
        CHECK(r.unmet[c] == doctest::Approx((LAND - met) * tau).epsilon(1e-12));
        deep++;
      }
      if (i % 4 != 0 && r.stored_end[c] < -1e-9 && r.lake[c] < 0) {   // ADDS: below its surface all stage (the lake only rose)
        CHECK(r.unmet[c] + r.evaporated[c] == doctest::Approx(LAND * tau).epsilon(1e-12));
        below++;
      }
    }
  }
  CHECK(deep == 60);
  CHECK(below > 80);
  CHECK(b.n.differ == differ0);                              // FROZEN
  CHECK(b.n.near_calls > near0);                             // (held, to the tolerance, in the units the clock ran in)
}

TEST_CASE("lake network: the shared flat clock does not carry a losing cell on the ramp that would sink below the extinction depth") {
  // LakeSheetClock::holds (2026-12-28, branch flat-at-level). Since the lake gives a cell below its surface the sheet
  // alone, a losing cell of the flat keeps its own inflow, and on the ramp it can sink to the extinction depth, below
  // which its path goes on in a straight line that the clock's closed forms do not follow. The clock must then not
  // carry the ground (it declines, or stops, and the sharing goes on cell by cell).
  //   FROZEN (1) every cell's stored water and evaporation; (2) the identity check against the frozen extended FSM,
  //          which plans every cell with evaporation_path; (3) yes: a call that differs throws (strict).
  //   guards the clock declined; a losing cell did cross the extinction depth during the stage; the water is conserved.
  Sharp sharp;
  wtm::ExtendedFsmBeside& b = wtm::extended_fsm_beside();
  const long              differ0 = b.n.differ;
  const std::size_t       flat = 20;
  std::vector<double>     za{0.0};
  for (std::size_t i = 0; i < flat; i++) za.push_back(1.0);
  za.push_back(3.5); za.push_back(4.5);
  for (const double tau : {2.0, 4.0}) {
    Two w = two_basins(za, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 0.8, -1.0, 0.3, 0.3);
    w.net.precip.assign(w.net.z.size(), 0.04);             // under the land rate 0.1: the ramp gates the deficit
    w.inflow[w.a[0]] = 3.0;                                // the pit's lake reaches the flat at t = 0.2
    for (std::size_t i = 0; i < flat; i++) {
      const std::size_t c = w.a[1 + i];
      if (i % 2) { w.stored0[c] = storedVolume(-DEXT + 1.0, POR); w.inflow[c] = -0.5; }   // on the ramp, losing hard
      else       { w.stored0[c] = -0.1; w.inflow[c] = 0.2; }                              // room, gaining
    }
    const auto r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, wtm::LineRamp{DEXT});
    CAPTURE(tau);
    CHECK_FALSE(r.ran_out);
    CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    CHECK(r.sheet_declined > 0);                           // guard: the clock did not carry the ground
    CHECK(r.stored_end[w.a[2]] < storedVolume(-DEXT, POR));   // guard: a losing cell crossed the extinction depth
  }
  CHECK(b.n.differ == differ0);                            // FROZEN
}

TEST_CASE("identity check: a count that differs by one stay is logged in a call held to the tolerance, and still differs in an unclocked call") {
  // THE STAYS (the coordinator, 2026-12-26; wtm::ExtendedFsmBeside::counts_held). In a call with a unit any clock ran in,
  // the events, spills and stays are logged and counted, not held; in a call whose units all ran by turns every count is
  // held exactly. Two answers alike but for one stay more: held where the call is near, not held where it is exact; and
  // one merge more is not held either way.
  wtm::ExtendedFsmResult a, b;
  a.events = b.events = 40; a.merges = b.merges = 3; a.spills = b.spills = 2; a.stays = 7; b.stays = 6;
  bool events_same = true;
  CHECK_FALSE(wtm::ExtendedFsmBeside::counts_held(a, b, true, events_same));    // unclocked: one stay more differs
  CHECK_FALSE(events_same);
  CHECK(wtm::ExtendedFsmBeside::counts_held(a, b, false, events_same));         // a clock ran: logged and counted
  CHECK_FALSE(events_same);
  b.stays = 7; b.merges = 4;
  CHECK_FALSE(wtm::ExtendedFsmBeside::counts_held(a, b, false, events_same));   // a merge is held either way
  CHECK(events_same);
}

TEST_CASE("lake network: what a lake's dry cells shed, kept up to date, is what summing its cells again gives") {
  // AN IDENTITY (wtm::ExtendedFsmCheck). The extended FSM keeps each lake's dry rate as one number and brings it up
  // to date at the event that changes it: a cell's shedding written, a cell arriving at its surface, lakes
  // merging or splitting. Before that it summed the lake's dry cells again whenever one had changed. Here
  // the extended FSM does both at EVERY moment a lake's rate is asked for, and at every moment it asks when the
  // next cell arrives, and the two must agree: the rates to rounding (they are the same numbers summed in
  // another order; where nothing sheds, both exactly nothing), the moments to the last bit. Calls with
  // merges, splits, lakes resting on a ground, ground that the lake gives to, cells that arrive part way
  // through the stage, every lake in one call, and kept standing lakes; the guards say each was there.
  struct Taper { bool saved; Taper() : saved(g_surface_taper) { g_surface_taper = true; } ~Taper() { g_surface_taper = saved; } };
  wtm::ExtendedFsmCheck check;
  wtm::ExtendedFsmTiming    seen;
  long merges = 0, splits = 0, stays = 0, ran_out = 0, taken = 0;
  const auto count = [&](const wtm::ExtendedFsmResult& r) { merges += r.merges; splits += r.splits; stays += r.stays; ran_out += r.ran_out ? 1 : 0; };
  {
    Taper taper;                                           // the Minneopa saddle, blended between its two iterations
    for (int k = 0; k <= 200; k++) {
      std::vector<double> stored0, inflow;
      const wtm::ExtendedFsm net = minneopa_saddle::network(k / 200.0, stored0, inflow);
      count(wtm::extended_fsm_stage(net, stored0, inflow, minneopa_saddle::TAU, wtm::LineRamp{8.0}, nullptr, nullptr, false, nullptr, 0, nullptr, &seen, &check));
      if (k % 50 == 0) {                                   // and taking up the standing lakes a call before it kept
        wtm::LakeStandingMemo memo;
        (void)wtm::extended_fsm_stage(net, stored0, inflow, minneopa_saddle::TAU, wtm::LineRamp{8.0}, nullptr, nullptr, false, nullptr, 0, &memo);
        count(wtm::extended_fsm_stage(net, stored0, inflow, minneopa_saddle::TAU, wtm::LineRamp{8.0}, nullptr, nullptr, false, nullptr, 0, &memo, nullptr, &check));
        taken += memo.taken;
      }
    }
  }
  const long rates_saddle = check.rates;
  CHECK(rates_saddle > 0);
  // two basins with a ground at the saddle, from starts on every side of it, one basin's inflow swept
  for (const double ha : {-1.0, 1.4, 2.9, 3.6})
    for (const double hb : {-1.0, 2.0, 3.6})
      for (const double tau : {1.0, 5.0})
        for (int k = 0; k <= 300; k++) {
          const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, ha, hb, -0.5 + 0.015 * k, k % 2 ? 0.7 : -0.6);
          count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &seen, &check));
        }
  {
    Sharp sharp;                                           // every cell starts below its surface and arrives part way through
    for (const double deficit : {0.1, 0.3, 0.6})
      for (int k = 0; k <= 100; k++) {
        Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, -1.0, -1.0, 0.5 + 0.04 * k, 0.05 + 0.03 * k);
        for (double& s : w.stored0) s = -deficit;
        count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 2.0, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &seen, &check));
        count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 2.0, ramp, nullptr, nullptr, true, nullptr, 0, nullptr, nullptr, &check));
      }
  }
  std::fprintf(stderr, "LAKE SHEDDING identity: %ld rates and %ld next arrivals held against the cells; worst rate difference %.3e of the feeds in it; "
               "next arrivals that differ %ld | the calls had %ld merges, %ld splits, %ld stays, %ld cells' shedding changed, %ld arrivals\n",
               check.rates, check.nexts, check.worst, check.nexts_differ, merges, splits, stays, seen.shed_writes, seen.shed_arrivals);
  CHECK(ran_out == 0);
  CHECK(taken == 5);                                       // guards: the calls did hold what the sums must follow
  CHECK(merges > 0);
  CHECK(splits > 0);
  CHECK(stays > 0);
  CHECK(seen.shed_writes > 0);
  CHECK(seen.shed_arrivals > 0);
  CHECK(check.rates > rates_saddle);
  CHECK(check.nexts > 0);
  CHECK(check.worst <= 1e-13);
  CHECK(check.nexts_differ == 0);
}

TEST_CASE("lake network: the list of a unit's active lakes is its nodes that hold a lake, in the unit's order, at every sweep") {
  // AN IDENTITY (wtm::ExtendedFsmCheck). Every sweep of a turn goes over a kept list of the unit's active lakes
  // and no longer over all its nodes. The list is changed at the event that makes a node a lake or ends it
  // (a merge, a split), and a node that is no lake holds what the sweeps used to write to it every round.
  // Here the extended FSM also makes the list from the unit's nodes, before and after every round of the rules
  // and before and after the events of every turn, and the kept one must be that one, lake for lake. Calls with
  // merges (in the standing water, and later by rate) and splits (at an event, and by the saddle rule), in
  // units and with every lake in one call; the guards say they were there.
  struct Taper { bool saved; Taper() : saved(g_surface_taper) { g_surface_taper = true; } ~Taper() { g_surface_taper = saved; } };
  wtm::ExtendedFsmCheck check;
  long merges = 0, splits = 0, ran_out = 0;
  const auto count = [&](const wtm::ExtendedFsmResult& r) { merges += r.merges; splits += r.splits; ran_out += r.ran_out ? 1 : 0; };
  {
    Taper taper;
    for (int k = 0; k <= 200; k++) {
      std::vector<double> stored0, inflow;
      const wtm::ExtendedFsm net = minneopa_saddle::network(k / 200.0, stored0, inflow);
      count(wtm::extended_fsm_stage(net, stored0, inflow, minneopa_saddle::TAU, wtm::LineRamp{8.0}, nullptr, nullptr, false, nullptr, 0, nullptr, nullptr, &check));
    }
  }
  const long lists_saddle = check.lists, splits_saddle = splits;
  CHECK(lists_saddle > 0);
  for (const double ha : {-1.0, 1.4, 2.9, 3.6})
    for (const double hb : {-1.0, 2.0, 3.6})
      for (const double tau : {1.0, 5.0})
        for (int k = 0; k <= 300; k++) {
          const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, ha, hb, -0.5 + 0.015 * k, k % 2 ? 0.7 : -0.6);
          count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, k % 3 == 0, nullptr, 0, nullptr, nullptr, &check));
        }
  std::fprintf(stderr, "LAKE ACTIVE LIST identity: %ld lists held against the unit's nodes; lists that differ %ld | the calls had %ld merges and %ld splits (%ld of them on the Minneopa saddle)\n",
               check.lists, check.lists_differ, merges, splits, splits_saddle);
  CHECK(ran_out == 0);
  CHECK(merges > 0);                                       // guards: the list did have to change
  CHECK(splits > splits_saddle);
  CHECK(splits_saddle > 0);
  CHECK(check.lists > lists_saddle);
  CHECK(check.lists_differ == 0);
}

namespace {
// Three lakes in a row, each over its sill into the next and the last to the ocean, every one a unit of its
// own: x and y stand above their sills from the start and stay full, z rises. x's surplus is 1e-13 of y's.
// Run all together, the passes of the spills end with y's spill changed in the last pass by less than their
// tolerance, so z is sent y's spill as it was a pass before; and z's upper cells start below their surface
// and reach it part way through the stage, each at a quiet moment, which works out what z is sent again.
// `y_dry` (below zero): y also has a cell above its sill, which starts that far below its surface and, once
// it has risen there, sheds to y: a full lake's dry rate changes part way through the stage.
struct Row { wtm::ExtendedFsm net; std::vector<double> stored0, inflow; };
Row three_in_a_row(const double y_dry = 0.0) {
  Row w;
  const auto leaf = [&](const std::vector<double>& zs, const std::vector<double>& s0, const double q) {
    std::vector<std::size_t> cells;
    for (std::size_t i = 0; i < zs.size(); i++) {
      cells.push_back(w.net.z.size()); w.net.z.push_back(zs[i]); w.net.area.push_back(1.0); w.net.porosity.push_back(POR);
      w.net.open.push_back(OPEN); w.net.land.push_back(LAND); w.net.precip.push_back(0.0); w.stored0.push_back(s0[i]); w.inflow.push_back(q);
    }
    return cells;
  };
  w.net.nodes.resize(3);
  w.net.nodes[0].cells = leaf({8.0, 8.5}, {1.5, 1.0}, OPEN + 5.0e-14); w.net.nodes[0].sill = 9.0; w.net.nodes[0].spill_leaf = 1;
  w.net.nodes[1].cells = y_dry < 0.0 ? leaf({5.0, 5.5, 6.5}, {1.5, 1.0, y_dry}, OPEN + 0.5) : leaf({5.0, 5.5}, {1.5, 1.0}, OPEN + 0.5);
  w.net.nodes[1].sill = 6.0; w.net.nodes[1].spill_leaf = 2;
  w.net.nodes[2].cells = leaf({1.0, 1.5, 2.0, 2.6, 3.1, 3.7}, {0.2, 0.0, -0.05, -0.2, -0.3, -0.4}, 0.9); w.net.nodes[2].sill = 4.0; w.net.nodes[2].spill_leaf = -1;
  w.net.finish();
  return w;
}
// Four units: a two-basin unit (nodes 0, 1 under 2) and a single basin (3) both run into a third (4), which
// runs into a fourth (5), which runs to the ocean.
struct Chain { wtm::ExtendedFsm net; std::vector<double> stored0, inflow; };
Chain chain_of_units(const double q01, const double q3, const double q4, const double q5, const double h4) {
  Chain w;
  const auto leaf = [&](const std::vector<double>& zs, const double h, const double inflow) {
    std::vector<std::size_t> cells;
    for (const double z : zs) {
      cells.push_back(w.net.z.size()); w.net.z.push_back(z); w.net.area.push_back(1.0); w.net.porosity.push_back(POR);
      w.net.open.push_back(OPEN); w.net.land.push_back(LAND); w.net.precip.push_back(0.0); w.stored0.push_back(std::max(0.0, h - z)); w.inflow.push_back(inflow);
    }
    return cells;
  };
  wtm::ExtendedFsm& net = w.net;
  net.nodes.resize(6);
  net.nodes[0].cells = leaf({10.0, 11.0, 12.0, 13.5}, 11.5, q01); net.nodes[1].cells = leaf({10.5, 11.5, 12.5}, 11.0, q01);
  net.nodes[0].sill = net.nodes[1].sill = 13.0; net.nodes[0].parent = net.nodes[1].parent = 2;
  net.nodes[0].neighbor = 1; net.nodes[1].neighbor = 0; net.nodes[0].spill_leaf = 1; net.nodes[1].spill_leaf = 0;
  net.nodes[2].lchild = 0; net.nodes[2].rchild = 1; net.nodes[2].sill = 14.0; net.nodes[2].spill_leaf = 4;
  net.nodes[3].cells = leaf({8.0, 8.6, 9.4}, 8.2, q3); net.nodes[3].sill = 9.0; net.nodes[3].spill_leaf = 4;
  net.nodes[4].cells = leaf({5.0, 5.5, 6.0, 6.5, 7.5}, h4, q4); net.nodes[4].sill = 7.0; net.nodes[4].spill_leaf = 5;
  net.nodes[5].cells = leaf({1.0, 2.0, 3.0, 4.5}, 1.5, q5); net.nodes[5].sill = 4.0; net.nodes[5].spill_leaf = -1;
  net.finish();
  return w;
}
}  // namespace

TEST_CASE("lake network: per-lake clocks in the big units only, by turns in the others, in one network") {
  // A UNIT OF `from` NODES OR MORE RUNS WITH PER-LAKE CLOCKS, A SMALLER ONE BY TURNS (wtm::ExtendedFsmClocks;
  // dev.lake_clocks_from). The chain of four units, with from = 2: the two-basin unit (nodes 0, 1, 2) runs with
  // clocks, the three units of one node by turns. Held, at every call:
  //   the choice       one unit with clocks and three by turns (ExtendedFsmTiming::clock_units, turn_units)
  //   the clocked unit what it answers for is what the same unit answers with clocks everywhere, to the last bit (the
  //                    same code on the same inputs: nothing upstream of it)
  //   unit 3           runs by turns and takes in nothing from a unit with clocks: what it answers for is what the
  //                    turns everywhere give, to the last bit, and the identity check holds it so (near is 0 there)
  //   units 4 and 5    run by turns on what the clocks sent them: the identity check holds them to the tolerance
  //                    (near is 1), and they are within it of the turns everywhere
  // and the identity check holds every call (strict in this file). Two parts as well: the clocked unit on one, the
  // rest on the other, with the overflow handed across.
  Sharp sharp;
  wtm::ExtendedFsmBeside& B = wtm::extended_fsm_beside();
  REQUIRE(B.on);
  const auto in_unit = [](const wtm::ExtendedFsm& net, const int k) { return net.units[static_cast<std::size_t>(net.unit_of[k])]; };
  long apart = 0;                                          // calls in which the clocked unit's answer is not the turns' to the last bit
  for (const double q01 : {0.3, 2.6, 4.0})
    for (const double q3 : {0.4, 3.0})
      for (const double h4 : {5.2, 6.8})
        for (const double tau : {1.0, 4.0}) {
          const Chain w = chain_of_units(q01, q3, 2.2, 0.6, h4);
          REQUIRE(w.net.units.size() == 4);
          REQUIRE(in_unit(w.net, 2).size() == 3);
          REQUIRE(in_unit(w.net, 3).size() == 1);
          wtm::ExtendedFsmResult mixed, turns, clocks;
          wtm::ExtendedFsmTiming seen;
          {
            Clocks c(2);
            mixed = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &seen);
          }
          { Clocks c(std::numeric_limits<long>::max()); turns = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp); }
          { Clocks c(1); clocks = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp); }
          CAPTURE(q01); CAPTURE(q3); CAPTURE(h4); CAPTURE(tau);
          CHECK_FALSE(mixed.ran_out);
          CHECK(seen.clock_units == 1);
          CHECK(seen.turn_units == 3);
          REQUIRE(mixed.near.size() == w.net.nodes.size());
          CHECK(mixed.near[0] == 1); CHECK(mixed.near[1] == 1); CHECK(mixed.near[2] == 1);
          CHECK(mixed.near[3] == 0);
          CHECK(mixed.near[4] == 1); CHECK(mixed.near[5] == 1);
          for (const int k : {0, 1, 3})
            for (const std::size_t c : w.net.nodes[static_cast<std::size_t>(k)].cells) {
              CAPTURE(k); CAPTURE(c);
              const wtm::ExtendedFsmResult& want = k == 3 ? turns : clocks;
              CHECK(wtm::lake_same_bits(mixed.stored_end[c], want.stored_end[c]));
              CHECK(wtm::lake_same_bits(mixed.evaporated[c], want.evaporated[c]));
              CHECK(wtm::lake_same_bits(mixed.shed[c], want.shed[c]));
              CHECK(mixed.lake[c] == want.lake[c]);
            }
          bool differs = false;
          for (std::size_t c = 0; c < w.net.z.size(); c++) {
            CAPTURE(c);
            CHECK(wtm::ExtendedFsmBeside::close(mixed.stored_end[c], turns.stored_end[c], false));
            CHECK(wtm::ExtendedFsmBeside::close(mixed.evaporated[c], turns.evaporated[c], false));
            CHECK(wtm::ExtendedFsmBeside::close(mixed.shed[c], turns.shed[c], false));
            differs = differs || !wtm::lake_same_bits(clocks.stored_end[c], turns.stored_end[c]) || !wtm::lake_same_bits(clocks.evaporated[c], turns.evaporated[c]);
          }
          apart += differs ? 1 : 0;
        }
  MESSAGE("calls in which the clocks' answer is not the turns' to the last bit: " << apart << " of 24");
  // (In two parts, with the clocks in one unit only: "a landscape held in two parts", which runs at from = 1 and 2.)
}

namespace {
// THE CALLS THE TWO IDENTITIES OF THE RULES ARE HELD ON (wtm::LakeRulesDue): the Minneopa saddle blended between
// its two iterations; two basins with a ground at their saddle, from starts on every side of it, in units and
// with every lake in one call; the same with every cell starting below its surface and arriving part way
// through; the four units, unit by unit and all together; the row of three, likewise. `after`: called when
// each of the five is done, so that a case can say that each gave it something to hold.
struct RuleCalls { long merges = 0, splits = 0, ran_out = 0; };
template <class After>
RuleCalls rule_calls(wtm::ExtendedFsmCheck& check, wtm::ExtendedFsmTiming& seen, After&& after) {
  struct Taper { bool saved; Taper() : saved(g_surface_taper) { g_surface_taper = true; } ~Taper() { g_surface_taper = saved; } };
  RuleCalls n;
  const auto count = [&](const wtm::ExtendedFsmResult& r) { n.merges += r.merges; n.splits += r.splits; n.ran_out += r.ran_out ? 1 : 0; };
  {
    Taper taper;
    for (int k = 0; k <= 200; k++) {
      std::vector<double> stored0, inflow;
      const wtm::ExtendedFsm net = minneopa_saddle::network(k / 200.0, stored0, inflow);
      count(wtm::extended_fsm_stage(net, stored0, inflow, minneopa_saddle::TAU, wtm::LineRamp{8.0}, nullptr, nullptr, false, nullptr, 0, nullptr, &seen, &check));
    }
  }
  after();
  for (const double ha : {-1.0, 1.4, 2.9, 3.6})
    for (const double hb : {-1.0, 2.0, 3.6})
      for (const double tau : {1.0, 5.0})
        for (int k = 0; k <= 300; k++) {
          const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, ha, hb, -0.5 + 0.015 * k, k % 2 ? 0.7 : -0.6);
          count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, k % 3 == 0, nullptr, 0, nullptr, &seen, &check));
        }
  after();
  {
    Sharp sharp;                                           // every cell starts below its surface and arrives part way through
    for (const double deficit : {0.1, 0.3, 0.6})
      for (int k = 0; k <= 100; k++) {
        Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, -1.0, -1.0, 0.5 + 0.04 * k, 0.05 + 0.03 * k);
        for (double& s : w.stored0) s = -deficit;
        count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 2.0, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &seen, &check));
        count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 2.0, ramp, nullptr, nullptr, true, nullptr, 0, nullptr, &seen, &check));
      }
  }
  after();
  {
    Sharp sharp;                                           // the four units, run unit by unit and all together
    for (const double q01 : {0.3, 2.6, 4.0})
      for (const double q3 : {0.4, 3.0})
        for (const double q4 : {0.2, 2.2})
          for (const double h4 : {5.2, 6.8})
            for (const double tau : {1.0, 4.0})
              for (const bool together : {false, true}) {
                const Chain w = chain_of_units(q01, q3, q4, 0.6, h4);
                count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, together, nullptr, 0, nullptr, &seen, &check));
              }
  }
  after();
  {
    Sharp sharp;                                           // the row of three, all together (the passes stop early) and unit by unit
    for (int k = 0; k <= 40; k++) {                        // (k = 0: without y's dry cell; then with it, arriving later and later)
      const Row w = three_in_a_row(-0.04 * k);
      for (const double tau : {0.2, 0.5, 1.0})
        for (const bool together : {true, false})
          count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, together, nullptr, 0, nullptr, &seen, &check));
    }
  }
  after();
  return n;
}
}  // namespace

TEST_CASE("lake network: the unit's spills, left standing until an event changes what they are made from, are what making them again gives") {
  // AN IDENTITY (wtm::ExtendedFsmCheck). Where each lake's overflow goes and what each full lake sends on were
  // made again at every round of the rules. They are now left standing until an event changes what they are
  // made from: a node becoming a lake or ending as one, a lake becoming full or ceasing to be, a full lake's
  // dry rate changing, the clock reaching the moment another unit sends something else, a quiet moment
  // writing another number into them (wtm::LakeRulesDue). Here, at every round in which they stand, the extended
  // FSM also makes them again, and what stood must be that to the last bit. Calls with merges and splits, cells
  // that arrive at a full lake, units that send to units at rates that change during the stage, full lakes
  // that spill into lakes of their own call, and the row of three in which the passes stop early.
  Turns                  turns;                          // (the rounds of the rules are the turns')
  wtm::ExtendedFsmCheck  check;
  wtm::ExtendedFsmTiming seen;
  std::vector<long>   held;
  const RuleCalls n = rule_calls(check, seen, [&]() { held.push_back(check.spills_held); });
  std::fprintf(stderr, "LAKE SPILLS identity: %ld rounds in which the spills stood, held against making them again; rounds that differ %ld | of %ld rounds the spills "
               "were made in %ld | the calls had %ld merges, %ld splits, %ld arrivals\n",
               check.spills_held, check.spills_differ, seen.rule_rounds, seen.rule_spills_made, n.merges, n.splits, seen.shed_arrivals);
  CHECK(n.ran_out == 0);
  CHECK(n.merges > 0);                                     // guards: the calls did hold what ends a standing
  CHECK(n.splits > 0);
  CHECK(seen.shed_arrivals > 0);
  REQUIRE(held.size() == 5);
  CHECK(held[0] > 0);                                      // and each kind of call had rounds in which the spills stood
  for (std::size_t i = 1; i < held.size(); i++) CHECK(held[i] > held[i - 1]);
  CHECK(seen.rule_spills_made > 0);
  CHECK(seen.rule_spills_made < seen.rule_rounds);
  CHECK(check.spills_differ == 0);
}

TEST_CASE("lake network: a call on arrays kept from the call before gives what a call on its own arrays gives") {
  // AN IDENTITY (wtm::ExtendedFsmSpace). A call of the extended FSM made every one of its arrays and gave them up
  // at its end; the caller now keeps them and hands them to the next call, which fills them as it filled its
  // own. So a call on kept arrays must give, to the last bit and in every cell, what the same call gives on
  // arrays of its own, whatever the call before left in them. Here one ExtendedFsmSpace goes through calls of different
  // landscapes in turn, of different sizes, wet and dry, with merges, splits, lakes resting on a ground and
  // giving to one, cells that arrive part way through, a cell that lies in no lake's leaf, kept standing
  // lakes, every lake in one call; sometimes the result's arrays are handed back and sometimes not. Before
  // each call the kept arrays that the call does not fill are spoiled (not-a-number in every entry): they
  // are not filled because the extended FSM writes an entry before it reads it, and one read too early would show.
  struct Taper { bool saved; Taper() : saved(g_surface_taper) { g_surface_taper = true; } ~Taper() { g_surface_taper = saved; } };
  wtm::ExtendedFsmSpace space;
  long calls = 0, differ = 0, merges = 0, splits = 0, stays = 0, wet_cells = 0, in_no_leaf = 0, handed_back = 0;
  const auto same_bits = [](const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
  };
  const auto hold = [&](wtm::ExtendedFsmResult& kept, const wtm::ExtendedFsmResult& own) {
    bool same = same_bits(kept.stored_end, own.stored_end) && same_bits(kept.evaporated, own.evaporated) && same_bits(kept.shed, own.shed) &&
                kept.lake == own.lake && kept.lakes.size() == own.lakes.size() && kept.events == own.events && kept.merges == own.merges &&
                kept.splits == own.splits && kept.spills == own.spills && kept.stays == own.stays && kept.ran_out == own.ran_out && kept.dropped == own.dropped;
    for (std::size_t i = 0; same && i < kept.lakes.size(); i++)
      same = kept.lakes[i].name == own.lakes[i].name && kept.lakes[i].node == own.lakes[i].node && kept.lakes[i].level == own.lakes[i].level &&
             kept.lakes[i].area == own.lakes[i].area && kept.lakes[i].volume == own.lakes[i].volume && kept.lakes[i].evaporated == own.lakes[i].evaporated;
    calls++; differ += same ? 0 : 1;
    merges += own.merges; splits += own.splits; stays += own.stays;
    for (const int l : own.lake) wet_cells += l >= 0 ? 1 : 0;
    for (const double v : own.stored_end) in_no_leaf += std::isnan(v) ? 1 : 0;
    CHECK_FALSE(own.ran_out);
    if (calls % 4 != 0) { space.take_back(kept); handed_back++; }   // (three calls in four hand the result's arrays back)
  };
  for (int k = 0; k <= 120; k++) {
    {                                                      // a ground of three cells at the lake's level: one gains, one loses and is held
      Sharp sharp;                                         // at its surface by the lake (pinned), one is below its surface and is given to
      Two w = two_basins({0.0, 1.0, 1.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 1.0, 0.8, 0.05, 0.3);
      w.inflow[w.a[0]] = 2.3; w.inflow[w.a[1]] = 1.0; w.inflow[w.a[2]] = 0.0; w.stored0[w.a[3]] = -0.2 - 0.001 * k;
      Two dry = w;                                         // the same ground with no water anywhere: no lake reaches a cell
      for (double& v : dry.stored0) v = -0.5;
      for (double& v : dry.inflow) v = 0.05;
      for (const int which : {0, 1, 2}) {                  // (the short call ends while the cell is still pinned; the dry one follows it)
        const Two& u = which == 1 ? dry : w;
        const double tau = which == 0 ? 0.05 : which == 1 ? 0.3 : 2.0;
        space.spoil();
        wtm::ExtendedFsmResult a = wtm::extended_fsm_stage(u.net, u.stored0, u.inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, nullptr, nullptr, &space);
        hold(a, wtm::extended_fsm_stage(u.net, u.stored0, u.inflow, tau, ramp));
      }
    }
    {                                                      // the Minneopa saddle, 30 cells
      Taper taper;
      std::vector<double> stored0, inflow;
      const wtm::ExtendedFsm net = minneopa_saddle::network(k / 120.0, stored0, inflow);
      space.spoil();
      wtm::ExtendedFsmResult a = wtm::extended_fsm_stage(net, stored0, inflow, minneopa_saddle::TAU, wtm::LineRamp{8.0}, nullptr, nullptr, false, nullptr, 0, nullptr, nullptr, nullptr, &space);
      hold(a, wtm::extended_fsm_stage(net, stored0, inflow, minneopa_saddle::TAU, wtm::LineRamp{8.0}));
    }
    {                                                      // two basins, 9 cells, from starts on every side of the saddle
      const double ha = (k % 4 == 0) ? -1.0 : (k % 4 == 1) ? 1.4 : (k % 4 == 2) ? 2.9 : 3.6, hb = (k % 3 == 0) ? 3.6 : (k % 3 == 1) ? -1.0 : 2.0;
      const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, ha, hb, -0.5 + 0.035 * k, k % 2 ? 0.7 : -0.6);
      // first the same landscape with one more cell, which lies in no lake's leaf: it must come back as NaN, 0,
      // 0, -1, whatever the larger landscape before it left at its place
      Two x = w;
      x.net.z.push_back(9.0); x.net.area.push_back(1.0); x.net.porosity.push_back(POR); x.net.open.push_back(OPEN); x.net.land.push_back(LAND); x.net.precip.push_back(0.0);
      x.stored0.push_back(0.3); x.inflow.push_back(1.0);
      x.net.finish();
      space.spoil();
      wtm::ExtendedFsmResult a = wtm::extended_fsm_stage(x.net, x.stored0, x.inflow, 5.0, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, nullptr, nullptr, &space);
      hold(a, wtm::extended_fsm_stage(x.net, x.stored0, x.inflow, 5.0, ramp));
      for (const bool together : {false, true}) {
        space.spoil();
        wtm::ExtendedFsmResult b = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 5.0, ramp, nullptr, nullptr, together, nullptr, 0, nullptr, nullptr, nullptr, &space);
        hold(b, wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 5.0, ramp, nullptr, nullptr, together));
      }
    }
    {                                                      // every cell starts below its surface and arrives part way through
      Sharp sharp;
      Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, -1.0, -1.0, 0.5 + 0.035 * k, 0.05 + 0.025 * k);
      for (double& s : w.stored0) s = -0.1 - 0.004 * k;
      space.spoil();
      wtm::ExtendedFsmResult a = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 2.0, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, nullptr, nullptr, &space);
      hold(a, wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 2.0, ramp));
    }
    {                                                      // the four units, 23 cells; and taking up standing lakes a call before it kept
      Sharp sharp;
      const Chain w = chain_of_units(0.3 + 0.03 * k, k % 2 ? 0.4 : 3.0, k % 3 ? 0.2 : 2.2, 0.6, k % 5 ? 5.2 : 6.8);
      space.spoil();
      wtm::ExtendedFsmResult a = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 4.0, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, nullptr, nullptr, &space);
      hold(a, wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 4.0, ramp));
      wtm::LakeStandingMemo memo_kept, memo_own;
      (void)wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 4.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo_kept);
      (void)wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 4.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo_own);
      space.spoil();
      wtm::ExtendedFsmResult b = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 4.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo_kept, nullptr, nullptr, &space);
      hold(b, wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 4.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo_own));
      CHECK(memo_kept.taken == 1);
    }
  }
  std::fprintf(stderr, "EXTENDED FSM SPACE identity: %ld calls on kept arrays held against the same calls on their own; calls that differ in any bit %ld | the calls had %ld merges, "
               "%ld splits, %ld stays, %ld cells under a lake at their end, %ld cells in no leaf; the result's arrays were handed back after %ld\n",
               calls, differ, merges, splits, stays, wet_cells, in_no_leaf, handed_back);
  CHECK(calls > 1200);
  CHECK(merges > 0);                                       // guards: the calls did leave something in the arrays
  CHECK(splits > 0);
  CHECK(stays > 0);
  CHECK(wet_cells > 0);
  CHECK(in_no_leaf == 121);
  CHECK(handed_back > 0);
  CHECK(handed_back < calls);
  CHECK(differ == 0);
}

namespace {
// THE FOOT OF A CHAIN. Three lakes in a row, each a unit of its own, each standing above its sill from the start
// and full throughout: A over its sill into B, B into C, C to the ocean. A has twelve cells above its sill that
// start below their surface and reach it one after another, so what A sends changes twelve times, and each
// change comes down through B to C as a moment of its own, at which nothing else happens. C loses by itself
// and is kept full by what it is sent; it has one dry cell of its own, which arrives part way through.
// `shift` moves the arrivals.
struct Foot { wtm::ExtendedFsm net; std::vector<double> stored0, inflow; };
Foot foot_of_a_chain(const double shift) {
  Foot w;
  const auto leaf = [&](const std::vector<double>& zs, const std::vector<double>& s0, const double q) {
    std::vector<std::size_t> cells;
    for (std::size_t i = 0; i < zs.size(); i++) {
      cells.push_back(w.net.z.size()); w.net.z.push_back(zs[i]); w.net.area.push_back(1.0); w.net.porosity.push_back(POR);
      w.net.open.push_back(OPEN); w.net.land.push_back(LAND); w.net.precip.push_back(0.0); w.stored0.push_back(s0[i]); w.inflow.push_back(q);
    }
    return cells;
  };
  std::vector<double> za = {8.0, 8.5}, sa = {1.5, 1.0};
  for (int i = 0; i < 12; i++) { za.push_back(9.5 + 0.1 * i); sa.push_back(-0.03 * (i + 1) * (1.0 + shift)); }
  w.net.nodes.resize(3);
  w.net.nodes[0].cells = leaf(za, sa, OPEN + 0.3);                          w.net.nodes[0].sill = 9.0; w.net.nodes[0].spill_leaf = 1;
  w.net.nodes[1].cells = leaf({5.0, 5.5}, {1.5, 1.0}, OPEN + 0.1);          w.net.nodes[1].sill = 6.0; w.net.nodes[1].spill_leaf = 2;
  w.net.nodes[2].cells = leaf({1.0, 1.5, 2.5}, {1.5, 1.0, -0.1 - 0.2 * shift}, OPEN - 0.2); w.net.nodes[2].sill = 2.0; w.net.nodes[2].spill_leaf = -1;
  w.net.finish();
  return w;
}
// One full lake that loses by itself (1 m3 a unit of time) and is kept full by what another part of the
// landscape sends it: 2 from the start, 1.5 from t = 0.1, then 0.5 from t = 0.2, when it can no longer stay
// full. Nothing else happens in its unit. `gain`: what each of its two cells gains over open-water evaporation
// (above zero, the lake stays full by itself whatever it is sent).
struct Lone { wtm::ExtendedFsm net; std::vector<double> stored0, inflow; };
Lone kept_full_from_outside(const double gain = -0.5) {
  Lone w;
  for (const double z : {0.0, 1.0}) {
    w.net.z.push_back(z); w.net.area.push_back(1.0); w.net.porosity.push_back(POR); w.net.open.push_back(OPEN); w.net.land.push_back(LAND); w.net.precip.push_back(0.0);
    w.stored0.push_back(2.3 - z); w.inflow.push_back(OPEN + gain);
  }
  w.net.nodes.resize(1);
  w.net.nodes[0].cells = {0, 1}; w.net.nodes[0].sill = 2.0; w.net.nodes[0].spill_leaf = -1; w.net.nodes[0].level = 1;
  w.net.levels_given = true;
  w.net.finish();
  return w;
}
}  // namespace

TEST_CASE("lake network: a quiet moment taken the short way, for a unit whose one lake is full, is the moment taken in full") {
  // AN IDENTITY (wtm::ExtendedFsmCheck). A unit at the foot of a chain is one full lake, and what happens to it is
  // that the rate it is sent changes; such a moment is taken the short way (plain_moments in extended_fsm_stage).
  // Here every moment taken the short way is put back and taken in full from the same state, and the two must
  // leave the same numbers to the last bit: the clock, the lake's time under water, what it sent to the ocean,
  // what it is sent, its rate, what it sends on, the place in every rate sent in, what the unit sends, whether
  // the rules must take the moment, whether the spills still stand. Calls in which a lake at the foot of a
  // chain passes on a dozen changes, sends to the ocean and to another unit, has a cell of its own arrive (not
  // plain), is sent too little to stay full (the rules), is handed a lump part way through, and is sent a rate
  // that only begins part way through.
  // (The check is told `moments`: the extended FSM then takes no windows, and every plain moment is one by itself.)
  Sharp sharp;
  Turns turns;                                             // (the quiet moments are the turns')
  wtm::ExtendedFsmCheck  check;
  check.moments = true;
  wtm::ExtendedFsmTiming seen;
  long ran_out = 0;
  std::vector<long> held;
  const auto count = [&](const wtm::ExtendedFsmResult& r) { ran_out += r.ran_out ? 1 : 0; };
  for (int k = 0; k <= 40; k++) {                          // the foot of a chain
    const Foot w = foot_of_a_chain(0.05 * k);
    for (const double tau : {0.3, 1.0})
      count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &seen, &check));
  }
  held.push_back(check.plain_held);
  for (const double q01 : {0.3, 2.6, 4.0})                 // the four units
    for (const double q3 : {0.4, 3.0})
      for (const double q4 : {0.2, 2.2})
        for (const double h4 : {5.2, 6.8}) {
          const Chain w = chain_of_units(q01, q3, q4, 0.6, h4);
          count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 4.0, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &seen, &check));
        }
  held.push_back(check.plain_held);
  long spills_lone = 0;
  {                                                        // a full lake that another part of the landscape stops keeping full
    const Lone w = kept_full_from_outside();
    const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> coming;
      if (level == 0) { coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.0, 2.0}, {0.1, 1.5}, {0.2, 0.5}}; }
      return coming;
    };
    const wtm::ExtendedFsmResult r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check);
    count(r);
    spills_lone = r.spills;
    CHECK(r.stored_end[1] < 1.0);                          // it did fall from its sill (2.0 over a cell at 1.0)
  }
  held.push_back(check.plain_held);
  {                                                        // the same lake kept full throughout, and handed a lump part way through
    const Lone w = kept_full_from_outside();
    for (const double lump_t : {0.07, 0.1, 0.23}) {        // (between two changes of the rate, at one, and after the last)
      const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
        std::vector<wtm::LakeFar> coming;
        if (level == 0) {
          coming.emplace_back(); coming.back().to_leaf = 0;
          coming.back().sent.rate = {{0.0, 2.0}, {0.05, 1.8}, {0.1, 1.5}, {0.15, 1.7}, {0.2, 1.6}, {0.3, 1.9}};
          coming.back().sent.lump = {{lump_t, 0.4}};
        }
        return coming;
      };
      count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check));
    }
  }
  held.push_back(check.plain_held);
  {                                                        // a lake that is full by itself, sent a rate that begins part way through
    const Lone w = kept_full_from_outside(0.2);
    const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> coming;
      if (level == 0) { coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.05, 1.0}, {0.12, 0.7}, {0.2, 1.3}}; }
      return coming;
    };
    count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check));
  }
  held.push_back(check.plain_held);
  std::fprintf(stderr, "LAKE PLAIN MOMENT identity: %ld moments taken the short way held against the same moment in full; moments that differ %ld | of %ld quiet moments "
               "%ld were taken the short way (counted twice where held)\n", check.plain_held, check.plain_differ, seen.quiet_moments, seen.quiet_plain);
  (void)spills_lone;
  CHECK(ran_out == 0);
  REQUIRE(held.size() == 5);
  CHECK(held[0] > 500);                                    // guards: each kind of call had moments taken the short way
  for (std::size_t i = 1; i < held.size(); i++) CHECK(held[i] > held[i - 1]);
  CHECK(seen.quiet_plain > 0);
  CHECK(check.plain_differ == 0);
  CHECK(seen.quiet_windows == 0);                          // guard: no window was taken in these calls
}

TEST_CASE("lake series: read change by change, its integral and its least are those of the entries it shows") {
  // AN IDENTITY OF THE TYPE (wtm::LakeSeries). A series is pieces that show entries written once, with an offset.
  // Here series are built the way the extended FSM builds them: entries of their own, windows on a feed's entries (some
  // with an offset below nothing, so that the piece sends nothing somewhere), and windows on windows. What is
  // held, against the entries themselves gone over one by one:
  //   (1) each_change, plain(), and the reader's place (settle, now, next) give the same changes, to the last bit;
  //   (3) the least of every stretch is the least of its changes, to the last bit; first() finds the same change;
  //   (2) the integral of every stretch is the sum of amount times time over its changes, to rounding. Where
  //       the entries are gone over, the largest difference is printed as a share of the sizes of the stretch's
  //       steps. Where it is looked up it is a difference of two running sums over all the entries the piece
  //       stands on and rounds as they do, so there the share is of the sizes of the steps summed up to the
  //       stretch's end (and, printed beside it, of the stretch's own, which this fixture also keeps small);
  //   both ways of each reader are taken (LakeEntries::scan_integral, scan_least: the counts are guards), which
  //       is why every fourth feed is long;
  //   a window on a window shows value_of(own + offset, entry) at the entries of the lower one.
  unsigned long long seed = 20261223ULL;
  const auto rnd = [&]() { seed = seed * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<double>(seed >> 11) / 9007199254740992.0; };
  const double inf = std::numeric_limits<double>::infinity();
  long   stretches = 0, sum_looked_up = 0, sum_gone_over = 0, least_looked_up = 0, least_gone_over = 0, cut_off = 0, changes = 0, places = 0, windows = 0,
         on_windows = 0, differ = 0;
  double worst_integral = 0.0, worst_looked_up = 0.0, worst_looked_up_of_own = 0.0, worst_whole = 0.0;
  long   wholes = 0;
  for (int round = 0; round < 300; round++) {
    // a feed: entries of its own, some at one and the same moment
    wtm::LakeSeries feed;
    double t = 0.01 * rnd();
    const int n = 3 + static_cast<int>((round % 4 == 0 ? 360.0 : 90.0) * rnd());
    for (int i = 0; i < n; i++) { feed.note(t, 3.0 * rnd()); if (i % 7 != 3) t += 0.001 + 0.02 * rnd(); }
    const double t_end = t;
    // a series of windows on it, each up to a bound, with an entry of its own at the bound; and what it must show
    wtm::LakeSeries       mid;
    std::vector<wtm::LakeFlow> expect;
    std::vector<double>   bounds;
    const int n_bounds = 1 + static_cast<int>(5.0 * rnd());
    for (int b = 0; b < n_bounds; b++) bounds.push_back(t_end * rnd());
    std::sort(bounds.begin(), bounds.end());
    bounds.push_back(inf);
    feed.rewind();
    double now = -1.0;
    for (const double bound : bounds) {
      const double off = 2.5 * rnd() - 1.5;
      wtm::LakeSeries::Stretch s;
      while (feed.ahead(now, bound, s)) {
        mid.window(feed, s, off);
        for (std::size_t e = s.lo; e < s.hi; e++) expect.push_back({feed.on(s)->at[e].t, std::max(0.0, off + feed.on(s)->at[e].amount)});
        feed.take(s, s.hi - 1);
        now = feed.time(s, s.hi - 1);
        windows++;
      }
      if (bound < inf) { const double v = 3.0 * rnd(); mid.note(bound, v); expect.push_back({bound, v}); now = bound; }
    }
    // (1) change by change
    std::vector<wtm::LakeFlow> read, written;
    mid.each_change([&](const double at, const double amount) { read.push_back({at, amount}); });
    mid.plain().each_change([&](const double at, const double amount) { written.push_back({at, amount}); });
    bool same = read.size() == expect.size() && written.size() == expect.size() && mid.changes() == expect.size() && mid.plain().windows() == 0;
    for (std::size_t i = 0; same && i < expect.size(); i++)
      same = read[i].t == expect[i].t && read[i].amount == expect[i].amount && written[i].t == expect[i].t && written[i].amount == expect[i].amount;
    if (!same) differ++;
    changes += static_cast<long>(expect.size());
    for (std::size_t i = 0; i + 1 < expect.size(); i++) if (!(expect[i].t <= expect[i + 1].t)) differ++;   // (the fixture: in order of time)
    // (2) over the whole series (integral_to, what the report of water between ranks reads): each change's value
    // until the next change, the last until the end, summed change by change; and LakeSent::volume adds the lumps
    {
      const double end = t_end + 0.25;                       // (no draw: the rest of the fixture stays as it was)
      double sum = 0.0, size = 0.0;
      for (std::size_t i = 0; i < expect.size(); i++) {
        const double step = expect[i].amount * ((i + 1 < expect.size() ? expect[i + 1].t : end) - expect[i].t);
        sum += step; size += std::fabs(step);
      }
      worst_whole = std::max(worst_whole, std::fabs(mid.integral_to(end) - sum) / std::max(size, 1e-300));
      wtm::LakeSent sent;
      sent.rate = mid; sent.lump = {{0.0, 0.25}, {end, 0.5}};
      if (sent.volume(end) != mid.integral_to(end) + 0.25 + 0.5) differ++;
      if (sum > 0.0) wholes++;
    }
    mid.rewind();
    std::vector<double> probes{-0.5};
    for (std::size_t i = 0; i < expect.size(); i++) { probes.push_back(expect[i].t); if (i + 1 < expect.size()) probes.push_back(0.5 * (expect[i].t + expect[i + 1].t)); }
    probes.push_back(t_end + 1.0);
    std::sort(probes.begin(), probes.end());
    for (const double at : probes) {
      double sends = 0.0, then = inf;
      for (const wtm::LakeFlow& f : expect) { if (f.t <= at) sends = f.amount; else { then = f.t; break; } }
      mid.settle(at);
      if (mid.now(at) != sends || mid.next(at) != then || mid.begun(at) != (expect.front().t <= at)) differ++;
      places++;
    }
    // (2), (3) by stretch; and a window on each stretch that is not cut off at nothing
    mid.rewind();
    wtm::LakeSeries below;
    std::vector<wtm::LakeFlow> expect_below;
    std::size_t at_change = 0;
    now = -1.0;
    std::vector<double> ends;
    const int n_ends = static_cast<int>(4.0 * rnd());
    for (int b = 0; b < n_ends; b++) ends.push_back(t_end * rnd());
    std::sort(ends.begin(), ends.end());
    ends.push_back(inf);
    for (const double bound : ends) {
      const double own = 1.0 - 2.0 * rnd();
      wtm::LakeSeries::Stretch s;
      while (mid.ahead(now, bound, s)) {
        const std::size_t len = s.hi - s.lo;
        double least = inf, sum = 0.0, size = 0.0;
        for (std::size_t i = 0; i < len; i++) {
          const wtm::LakeFlow& f = expect[at_change + i];
          if (mid.time(s, s.lo + i) != f.t || mid.value(s, s.lo + i) != f.amount) differ++;
          least = std::min(least, f.amount);
          if (i + 1 < len) { sum += f.amount * (expect[at_change + i + 1].t - f.t); size += std::fabs(f.amount * (expect[at_change + i + 1].t - f.t)); }
        }
        if (mid.least(s) != least) differ++;
        const double middle = 0.5 * (least + expect[at_change].amount);
        std::size_t first = len;
        for (std::size_t i = 0; i < len; i++) if (expect[at_change + i].amount <= middle) { first = i; break; }
        if (mid.first(s, [&](const double sent) { return sent <= middle; }) != s.lo + first) differ++;
        const double integral = mid.integral(s);
        const bool nothing_somewhere = mid.offset(s) + mid.low(s) < 0.0;
        // which way each reader went (a piece that sends nothing somewhere is always summed entry by entry)
        const bool looked_up = !nothing_somewhere && len - 1 > wtm::LakeEntries::scan_integral;
        if (!nothing_somewhere) (looked_up ? sum_looked_up : sum_gone_over)++;
        (len > wtm::LakeEntries::scan_least ? least_looked_up : least_gone_over)++;
        if (integral != sum) {
          if (!(size > 0.0)) differ++;
          else if (!looked_up) worst_integral = std::max(worst_integral, std::fabs(integral - sum) / size);
          else {
            const std::vector<wtm::LakeFlow>& at = mid.on(s)->at;
            double run_size = std::fabs(mid.offset(s) * (at[s.hi - 1].t - at[s.lo].t));
            for (std::size_t i = 0; i + 1 < s.hi; i++) run_size += std::fabs(at[i].amount * (at[i + 1].t - at[i].t));
            worst_looked_up = std::max(worst_looked_up, std::fabs(integral - sum) / run_size);
            worst_looked_up_of_own = std::max(worst_looked_up_of_own, std::fabs(integral - sum) / size);
          }
        }
        if (nothing_somewhere) cut_off++;
        else {
          below.window(mid, s, own + mid.offset(s));
          for (std::size_t e = s.lo; e < s.hi; e++) expect_below.push_back({mid.time(s, e), std::max(0.0, (own + mid.offset(s)) + mid.on(s)->at[e].amount)});
          on_windows++;
        }
        stretches++;
        mid.take(s, s.hi - 1);
        now = mid.time(s, s.hi - 1);
        at_change += len;
      }
    }
    if (at_change != expect.size()) differ++;
    std::vector<wtm::LakeFlow> read_below;
    below.each_change([&](const double at, const double amount) { read_below.push_back({at, amount}); });
    bool same_below = read_below.size() == expect_below.size();
    for (std::size_t i = 0; same_below && i < expect_below.size(); i++) same_below = read_below[i].t == expect_below[i].t && read_below[i].amount == expect_below[i].amount;
    if (!same_below) differ++;
  }
  std::fprintf(stderr, "LAKE SERIES identity: %ld changes in %ld windows read change by change, %ld places of the reader, %ld stretches (%ld cut off at nothing "
               "somewhere; the integral gone over in %ld and looked up in %ld, at more than %zu steps; the least gone over in %ld and looked up in %ld, at more "
               "than %zu changes), %ld windows on windows; held against the entries one by one: differ %ld; worst integral difference %.3e of the size of its "
               "steps where gone over, %.3e of the size of the steps of the running sums where looked up (%.3e of its own steps)\n",
               changes, windows, places, stretches, cut_off, sum_gone_over, sum_looked_up, static_cast<std::size_t>(wtm::LakeEntries::scan_integral), least_gone_over,
               least_looked_up, static_cast<std::size_t>(wtm::LakeEntries::scan_least), on_windows, differ, worst_integral, worst_looked_up, worst_looked_up_of_own);
  CHECK(changes > 5000);                                   // guards: the series had all of it
  CHECK(windows > 600);
  CHECK(sum_gone_over > 20);                               // and each reader went both ways
  CHECK(sum_looked_up > 20);
  CHECK(least_gone_over > 20);
  CHECK(least_looked_up > 20);
  CHECK(cut_off > 50);
  CHECK(on_windows > 300);
  CHECK(differ == 0);
  CHECK(worst_integral <= 1e-13);
  CHECK(worst_looked_up <= 1e-13);
  CHECK(worst_looked_up_of_own <= 1e-13);                  // (so in this fixture, 4.188e-15; the way of summing promises the one above only)
  std::fprintf(stderr, "LAKE SERIES whole: %ld series integrated to a stage end (integral_to); worst difference from the changes summed one by one "
               "%.3e of the size of their steps\n", wholes, worst_whole);
  CHECK(wholes > 250);                                     // guard: the series sent something
  CHECK(worst_whole <= 1e-13);                             // a proposal: the bound held on each stretch above
}

namespace {
// A CONFLUENCE ABOVE A CHAIN. Six lakes, each a unit of its own, each standing above its sill from the start and
// full throughout. A1 and A2 both run into B; B into C, C into D, D into E, E to the ocean. A1 has thirty cells
// above its sill that reach their surface one after another and A2 eight, so what each sends changes that many
// times, and every change comes down through B, C, D and E. B is sent TWO rates. B, C and E each have a dry
// cell of their own that arrives part way through (an event of the lake's own, between changes of what it is
// sent); C, D and E lose by themselves and are kept full by what they are sent. `shift` moves the arrivals.
// `part`: 0 the whole landscape; 1 its upper part (A1, A2, B, C, with C's overflow crossing to leaf 4 of the
// whole); 2 its lower part (D, E), as two MPI ranks would hold it.
struct Confluence { wtm::ExtendedFsm net; std::vector<double> stored0, inflow; std::vector<std::size_t> cell_in_whole; };
Confluence confluence_above_a_chain(const double shift, const int part) {
  Confluence w;
  std::size_t in_whole = 0;
  const auto leaf = [&](const bool here, const std::vector<double>& zs, const std::vector<double>& s0, const double q) {
    std::vector<std::size_t> cells;
    for (std::size_t i = 0; i < zs.size(); i++, in_whole++) {
      if (!here) continue;
      cells.push_back(w.net.z.size()); w.net.z.push_back(zs[i]); w.net.area.push_back(1.0); w.net.porosity.push_back(POR);
      w.net.open.push_back(OPEN); w.net.land.push_back(LAND); w.net.precip.push_back(0.0); w.stored0.push_back(s0[i]); w.inflow.push_back(q);
      w.cell_in_whole.push_back(in_whole);
    }
    return cells;
  };
  std::vector<double> za = {18.0, 18.5}, sa = {1.5, 1.0}, zb = {14.0, 14.5}, sb = {1.5, 1.0};
  for (int i = 0; i < 30; i++) { za.push_back(19.5 + 0.1 * i); sa.push_back(-0.012 * (i + 1) * (1.0 + shift)); }
  for (int i = 0; i < 8; i++) { zb.push_back(15.5 + 0.1 * i); sb.push_back(-0.045 * (i + 1) * (1.0 + shift)); }
  const bool up = part != 2, down = part != 1;
  const std::vector<std::size_t> a1 = leaf(up, za, sa, OPEN + 0.3), a2 = leaf(up, zb, sb, OPEN + 0.25);
  const std::vector<std::size_t> b = leaf(up, {10.0, 10.5, 11.5}, {1.5, 1.0, -0.15 - 0.1 * shift}, OPEN + 0.1);
  const std::vector<std::size_t> c = leaf(up, {7.0, 7.5, 8.5}, {1.5, 1.0, -0.1 - 0.2 * shift}, OPEN - 0.2);
  const std::vector<std::size_t> d = leaf(down, {4.0, 4.5}, {1.5, 1.0}, OPEN - 0.1);
  const std::vector<std::size_t> e = leaf(down, {1.0, 1.5, 2.5}, {1.5, 1.0, -0.25 - 0.15 * shift}, OPEN - 0.2);
  if (part == 2) {
    w.net.nodes.resize(2);
    w.net.nodes[0].cells = d; w.net.nodes[0].sill = 5.0; w.net.nodes[0].spill_leaf = 1; w.net.nodes[0].level = 3;
    w.net.nodes[1].cells = e; w.net.nodes[1].sill = 2.0; w.net.nodes[1].spill_leaf = -1; w.net.nodes[1].level = 4;
  } else {
    w.net.nodes.resize(part == 0 ? 6 : 4);
    w.net.nodes[0].cells = a1; w.net.nodes[0].sill = 19.0; w.net.nodes[0].spill_leaf = 2;
    w.net.nodes[1].cells = a2; w.net.nodes[1].sill = 15.0; w.net.nodes[1].spill_leaf = 2;
    w.net.nodes[2].cells = b;  w.net.nodes[2].sill = 11.0; w.net.nodes[2].spill_leaf = 3; w.net.nodes[2].level = 1;
    w.net.nodes[3].cells = c;  w.net.nodes[3].sill = 8.0;  w.net.nodes[3].level = 2;
    if (part == 0) {
      w.net.nodes[3].spill_leaf = 4;
      w.net.nodes[4].cells = d; w.net.nodes[4].sill = 5.0; w.net.nodes[4].spill_leaf = 5; w.net.nodes[4].level = 3;
      w.net.nodes[5].cells = e; w.net.nodes[5].sill = 2.0; w.net.nodes[5].spill_leaf = -1; w.net.nodes[5].level = 4;
    } else {
      w.net.nodes[3].spill_far = 4;
    }
  }
  w.net.finish();
  return w;
}
// The largest difference between two calls' answers at any cell, as a share of the larger of the two numbers, or
// of one where both are smaller (as the calls in parts are held against the whole above); cells where both are
// not-a-number count as the same.
double calls_apart(const wtm::ExtendedFsmResult& a, const std::vector<std::size_t>& cells_a, const wtm::ExtendedFsmResult& b) {
  double worst = 0.0;
  const auto apart = [&](const double x, const double y) {
    if (x == y || (x != x && y != y)) return;
    const double d = std::fabs(x - y) / std::max({1.0, std::fabs(x), std::fabs(y)});
    worst = (d == d) ? std::max(worst, d) : std::numeric_limits<double>::infinity();
  };
  for (std::size_t i = 0; i < cells_a.size(); i++) {
    const std::size_t c = cells_a[i];
    apart(a.stored_end[i], b.stored_end[c]); apart(a.evaporated[i], b.evaporated[c]); apart(a.shed[i], b.shed[c]);
  }
  return worst;
}
}  // namespace

TEST_CASE("lake network: a run of plain moments taken at once, with what the lake sends on as a window on what it is sent, is the run taken moment by moment") {
  // AN IDENTITY (wtm::ExtendedFsmCheck, held_stretch in extended_fsm_stage). A full lake takes a run of plain moments
  // at once (a window): its time under water is the length of the run, what it sent to the ocean an integral,
  // whether it would fall the least of what it is sent, and what it sends on is the entries it is sent, shown
  // with its own rate added (wtm::LakeSeries). Here every plain stretch of every call is taken moment by moment
  // first (plain_moments, the extended FSM as it was), put back, and taken with windows from the same state. The two
  // must leave the same to the last bit: the moment, what the lake is sent, its rate, the place in every rate
  // sent in, whether the rules must take the next moment, whether the spills stand. By rounding they may
  // differ in the lake's time under water, what it sent to the ocean, and what it sends, read change by change;
  // the largest such difference is printed and bounded as the dry rates' is (1e-13 of the size of what was
  // added). The calls: the foot of a chain; the four units; a lake that another part stops keeping full (it
  // falls: the window ends before that change); the same with two rates sent in (their sum written down), which
  // change at moments of their own, at the same moments, and at the same moment and then one alone; a
  // lump handed over part way; a rate that begins part way; and a confluence above a chain, as one landscape
  // and in two parts with the series crossing from one to the other.
  Sharp sharp;
  wtm::ExtendedFsmCheck  check;
  wtm::ExtendedFsmTiming seen;
  long ran_out = 0;
  std::vector<long> held;
  const auto count = [&](const wtm::ExtendedFsmResult& r) { ran_out += r.ran_out ? 1 : 0; };
  for (int k = 0; k <= 40; k++) {                          // the foot of a chain
    const Foot w = foot_of_a_chain(0.05 * k);
    for (const double tau : {0.3, 1.0})
      count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &seen, &check));
  }
  held.push_back(check.windows_held);
  for (const double q01 : {0.3, 2.6, 4.0})                 // the four units
    for (const double q3 : {0.4, 3.0})
      for (const double q4 : {0.2, 2.2})
        for (const double h4 : {5.2, 6.8}) {
          const Chain w = chain_of_units(q01, q3, q4, 0.6, h4);
          count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 4.0, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &seen, &check));
        }
  held.push_back(check.windows_held);
  long fell = 0;
  {                                                        // a full lake that another part of the landscape stops keeping full
    const Lone w = kept_full_from_outside();
    const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> coming;
      if (level == 0) { coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.0, 2.0}, {0.1, 1.5}, {0.2, 0.5}}; }
      return coming;
    };
    const wtm::ExtendedFsmResult r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check);
    count(r);
    if (r.stored_end[1] < 1.0) fell++;                     // it did fall from its sill (2.0 over a cell at 1.0)
  }
  held.push_back(check.windows_held);
  const long merged_before_two = seen.quiet_merged;
  {                                                        // the same, kept full by two rates until their sum is too little
    const Lone w = kept_full_from_outside();
    const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> coming;
      if (level == 0) {
        coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.0, 1.2}, {0.1, 1.0}, {0.2, 0.2}};
        coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.0, 0.8}, {0.05, 0.9}, {0.15, 0.6}, {0.25, 0.1}};
      }
      return coming;
    };
    const wtm::ExtendedFsmResult r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check);
    count(r);
    if (r.stored_end[1] < 1.0) fell++;
  }
  const long merged_two = seen.quiet_merged - merged_before_two;
  {                                                        // and by two rates that change at the same moments
    const Lone w = kept_full_from_outside();
    const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> coming;
      if (level == 0) {
        coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.0, 1.2}, {0.1, 1.0}, {0.2, 0.3}};
        coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.0, 0.8}, {0.1, 0.7}, {0.2, 0.4}};
      }
      return coming;
    };
    const wtm::ExtendedFsmResult r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check);
    count(r);
    if (r.stored_end[1] < 1.0) fell++;
  }
  const long merged_at_once = seen.quiet_merged - merged_before_two - merged_two;
  bool fell_shared_then_alone = true;
  {                                                        // and by two rates that change at one moment, and then one of them alone
    // After a change the two share, what each then sends is read again: at the next change of one alone, the
    // other's amount is the one it took at the shared moment. Here the second rate CHANGES at each shared
    // moment (0.8 to 0.7 at 0.1, to 0.9 at 0.2) and the change after each is of one rate alone, so the sum made
    // there holds the new amount or it is wrong: 2.0, then 1.7 (both), 1.6 (the first alone), 2.0 (both), 1.6
    // (the second alone), 1.5 (the first alone). The lake stays full, so all five are taken on the sum.
    const Lone w = kept_full_from_outside();
    const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> coming;
      if (level == 0) {
        coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.0, 1.2}, {0.1, 1.0}, {0.15, 0.9}, {0.2, 1.1}, {0.3, 1.0}};
        coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.0, 0.8}, {0.1, 0.7}, {0.2, 0.9}, {0.25, 0.5}};
      }
      return coming;
    };
    const wtm::ExtendedFsmResult r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check);
    count(r);
    fell_shared_then_alone = r.stored_end[1] < 1.0;
  }
  const long merged_shared_then_alone = seen.quiet_merged - merged_before_two - merged_two - merged_at_once;
  held.push_back(check.windows_held);
  {                                                        // the lake kept full throughout, and handed a lump part way through
    const Lone w = kept_full_from_outside();
    for (const double lump_t : {0.07, 0.1, 0.23}) {        // (between two changes of the rate, at one, and after the last)
      const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
        std::vector<wtm::LakeFar> coming;
        if (level == 0) {
          coming.emplace_back(); coming.back().to_leaf = 0;
          coming.back().sent.rate = {{0.0, 2.0}, {0.05, 1.8}, {0.1, 1.5}, {0.15, 1.7}, {0.2, 1.6}, {0.3, 1.9}};
          coming.back().sent.lump = {{lump_t, 0.4}};
        }
        return coming;
      };
      count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check));
    }
  }
  held.push_back(check.windows_held);
  {                                                        // a lake that is full by itself, sent a rate that begins part way through
    const Lone w = kept_full_from_outside(0.2);
    const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> coming;
      if (level == 0) { coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.rate = {{0.05, 1.0}, {0.12, 0.7}, {0.2, 1.3}}; }
      return coming;
    };
    count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check));
  }
  held.push_back(check.windows_held);
  // THE LEAST OF A STRETCH, AND A PIECE THAT SENDS NOTHING SOMEWHERE. One lake with one feed, sent a series built
  // here by hand, entry by entry with its offset, as the type allows. Two things are held that the calls above
  // cannot show. Which least is asked (the stretch's own, not the smallest amount of all the entries) decides
  // only how many changes are taken in windows, never the answer: (a) and (b) hold the count. And the extended FSM's
  // own lakes do not leave an entry below nothing INSIDE a piece they write (each takes a stretch only as far
  // as its own rate stays above nothing; a rounding tie apart), so no call made of them reaches the refusal:
  // (c) hands the lake such a piece.
  //   (a) a small amount OUTSIDE the stretch. The lake is full by itself. Its feed's first piece shows 2.0, 1.8,
  //       1.5 under an offset of -1 (it sends 1.0, 0.8, 0.5); the second 0.1, 0.6 under none. The smallest
  //       amount of all the entries (0.1) would put the first piece below nothing, the stretch's own (1.5) does
  //       not: the lake stands on both pieces, all four changes, and refuses none.
  //   (b) the same for the lake's fall. The lake loses 1 by itself. First piece 2.0, 1.8, 1.5 under no offset,
  //       second 1.4, 0.3 under 0.2 (it sends 1.6, 0.5). By the smallest amount of all (0.3) the lake would fall
  //       in the first stretch; by the stretch's own it does not, and the windows go on into the second piece
  //       up to the change it does fall at: three changes in windows, the fourth left to the rules.
  //   (c) a small amount INSIDE the stretch. The lake is full by itself. One piece, 2.0, 1.8, 0.5, 0.3 under -1:
  //       it sends 1.0, 0.8, 0, 0. A window on it would send on the lake's rate less 0.5 and less 0.7 where the
  //       lake sends its own rate; the lake does not stand on it, and the moments take the changes.
  struct Entry { double t, amount, offset; };
  const auto one_feed = [&](const double gain, const std::vector<Entry>& entries) {
    const Lone w = kept_full_from_outside(gain);
    const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> coming;
      if (level == 0) {
        coming.emplace_back(); coming.back().to_leaf = 0;
        for (const Entry& e : entries) coming.back().sent.rate.note(e.t, e.amount, e.offset);
      }
      return coming;
    };
    const wtm::ExtendedFsmResult r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp, nullptr, nullptr, false, &from_another_part, 1, nullptr, &seen, &check);
    count(r);
    return r.stored_end[1] < 1.0;                          // whether it fell
  };
  long viewed_before = seen.quiet_viewed, refused_before = seen.quiet_refused;
  const bool fell_a = one_feed(0.2, {{0.0, 2.0, -1.0}, {0.05, 1.8, -1.0}, {0.1, 1.5, -1.0}, {0.15, 0.1, 0.0}, {0.2, 0.6, 0.0}});
  const long viewed_a = seen.quiet_viewed - viewed_before, refused_a = seen.quiet_refused - refused_before;
  viewed_before = seen.quiet_viewed; refused_before = seen.quiet_refused;
  const bool fell_b = one_feed(-0.5, {{0.0, 2.0, 0.0}, {0.05, 1.8, 0.0}, {0.1, 1.5, 0.0}, {0.15, 1.4, 0.2}, {0.2, 0.3, 0.2}});
  const long viewed_b = seen.quiet_viewed - viewed_before, refused_b = seen.quiet_refused - refused_before;
  viewed_before = seen.quiet_viewed; refused_before = seen.quiet_refused;
  const bool fell_c = one_feed(0.2, {{0.0, 2.0, -1.0}, {0.05, 1.8, -1.0}, {0.1, 0.5, -1.0}, {0.15, 0.3, -1.0}});
  const long viewed_c = seen.quiet_viewed - viewed_before, refused_c = seen.quiet_refused - refused_before;
  // THE CONFLUENCE ABOVE A CHAIN, with counts of its own (`fix`): as one landscape with every stretch held; the
  // same call with no check (the extended FSM as the model makes it) against the call moment by moment, cell by cell;
  // and in two parts, the upper part's series crossing to the lower through an exchange by hand.
  wtm::ExtendedFsmTiming fix, fix_upper, fix_lower;
  wtm::ExtendedFsmCheck  by_moments;
  by_moments.moments = true;
  long   fix_calls = 0, crossed = 0, crossed_changes = 0, crossed_windows = 0;
  double worst_against_moments = 0.0, worst_parts = 0.0;
  for (int k = 0; k <= 20; k++) {
    const Confluence w = confluence_above_a_chain(0.1 * k, 0), P = confluence_above_a_chain(0.1 * k, 1), Q = confluence_above_a_chain(0.1 * k, 2);
    std::vector<std::size_t> every(w.net.z.size());
    std::iota(every.begin(), every.end(), std::size_t(0));
    for (const double tau : {0.3, 1.0}) {
      count(wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, &fix, &check));
      fix_calls++;
      const wtm::ExtendedFsmResult with_windows = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp);
      const wtm::ExtendedFsmResult moment_by_moment = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, nullptr, &by_moments);
      count(with_windows); count(moment_by_moment);
      worst_against_moments = std::max(worst_against_moments, calls_apart(with_windows, every, moment_by_moment));
      const int levels = 5;
      std::vector<std::vector<wtm::LakeFar>> kept(levels);
      const wtm::LakeExchange from_P = [&](const int level, std::vector<wtm::LakeFar>& sent) {
        for (auto& a : sent) {                               // (C's lump from the standing water goes first, with no rate; then its rate)
          if (!a.sent.rate.empty()) crossed++;
          crossed_changes += static_cast<long>(a.sent.rate.changes()); crossed_windows += static_cast<long>(a.sent.rate.windows());
          kept[level].push_back(std::move(a));
        }
        return std::vector<wtm::LakeFar>{};
      };
      const wtm::LakeExchange to_Q = [&](const int level, std::vector<wtm::LakeFar>&) {
        std::vector<wtm::LakeFar> in;
        for (auto& a : kept[level]) { CHECK(a.to_leaf == 4); in.push_back({0, a.sent}); }
        return in;
      };
      const wtm::ExtendedFsmResult rp = wtm::extended_fsm_stage(P.net, P.stored0, P.inflow, tau, ramp, nullptr, nullptr, false, &from_P, levels, nullptr, &fix_upper, &check);
      const wtm::ExtendedFsmResult rq = wtm::extended_fsm_stage(Q.net, Q.stored0, Q.inflow, tau, ramp, nullptr, nullptr, false, &to_Q, levels, nullptr, &fix_lower, &check);
      count(rp); count(rq);
      worst_parts = std::max({worst_parts, calls_apart(rp, P.cell_in_whole, with_windows), calls_apart(rq, Q.cell_in_whole, with_windows)});
    }
  }
  held.push_back(check.windows_held);
  std::fprintf(stderr, "LAKE WINDOW identity: %ld plain stretches held, with windows against moment by moment (a window taken in %ld); stretches in which what must be the same "
               "was not: %ld | %ld changes of what a unit sends compared; worst difference by rounding %.3e of the size of what was added, %.3e of the number itself | "
               "the calls took %ld windows over %ld changes on one feed and %ld on several, and %ld plain moments one by one (those of the calls moment by moment "
               "among them); a lake did not stand on a feed's piece that sends nothing somewhere %ld times\n",
               check.windows_held, check.windows_taken, check.windows_differ, check.window_changes, check.window_worst, check.window_worst_of_value,
               seen.quiet_windows + fix.quiet_windows + fix_upper.quiet_windows + fix_lower.quiet_windows,
               seen.quiet_viewed + fix.quiet_viewed + fix_upper.quiet_viewed + fix_lower.quiet_viewed,
               seen.quiet_merged + fix.quiet_merged + fix_upper.quiet_merged + fix_lower.quiet_merged,
               seen.quiet_plain + fix.quiet_plain + fix_upper.quiet_plain + fix_lower.quiet_plain,
               seen.quiet_refused + fix.quiet_refused + fix_upper.quiet_refused + fix_lower.quiet_refused);
  std::fprintf(stderr, "LAKE WINDOW identity, the confluence above a chain: %ld calls as one landscape took %ld windows over %ld changes on one feed and %ld on several, "
               "%ld cells arrived | the call with windows against the call moment by moment, any cell: worst %.3e of the number (of 1 where it is smaller) | in two parts: %ld series crossed, of %ld changes, "
               "written out (windows left in them: %ld); the parts against the whole, any cell: worst %.3e | lakes that fell: %ld; changes taken on two rates before a lake fell: %ld, and where the two change at the same moments: %ld\n",
               fix_calls, fix.quiet_windows, fix.quiet_viewed, fix.quiet_merged, fix.shed_arrivals, worst_against_moments, crossed, crossed_changes, crossed_windows, worst_parts,
               fell, merged_two, merged_at_once);
  std::fprintf(stderr, "LAKE WINDOW identity, the least of a stretch: two rates that change at one moment and then one alone: %ld changes taken on their sum, fell %d | "
               "one feed, a small amount outside the stretch: %ld changes in windows, refused %ld, fell %d | the same for the fall: %ld changes in windows, refused %ld, "
               "fell %d | a piece that sends nothing inside the stretch: %ld changes in windows, refused %ld, fell %d\n",
               merged_shared_then_alone, fell_shared_then_alone ? 1 : 0, viewed_a, refused_a, fell_a ? 1 : 0, viewed_b, refused_b, fell_b ? 1 : 0, viewed_c, refused_c, fell_c ? 1 : 0);
  CHECK(ran_out == 0);
  REQUIRE(held.size() == 7);
  CHECK(held[0] > 80);                                     // guards: each kind of call had stretches held
  for (std::size_t i = 1; i < held.size(); i++) CHECK(held[i] > held[i - 1]);
  CHECK(check.windows_taken > 300);
  CHECK(fell == 3);                                        // the three lakes that are sent too little did fall
  CHECK(merged_two > 0);                                   // and those with two rates took changes on their sum first
  CHECK(merged_at_once > 0);
  CHECK(merged_shared_then_alone == 5);                    // every change, shared and alone, was taken on the sum
  CHECK(!fell_shared_then_alone);
  CHECK(viewed_a == 4);                                    // (a) stood on both pieces
  CHECK(refused_a == 0);
  CHECK(!fell_a);
  CHECK(viewed_b == 3);                                    // (b) the windows went on to the change it falls at
  CHECK(refused_b == 0);
  CHECK(fell_b);
  CHECK(viewed_c == 0);                                    // (c) did not stand on the piece
  CHECK(refused_c > 0);
  CHECK(!fell_c);
  // the confluence: rates that CHANGE inside windows (more than three changes a window), on one feed and on
  // several; a lake's own event ending a window (more windows a call than the four lakes that pass on: one of
  // them took two, and only an event of its own lies between two windows of one lake); a rank crossing, by a
  // series that the lake above made of windows (the upper part's lakes took windows on one feed, and only C
  // has one feed and sends across), written out; and the lower part's lakes stand on the entries that came
  // across (D is handed C's lump first, with no rate, and then C's rate: one feed with a rate)
  CHECK(fix.quiet_viewed > 3 * fix.quiet_windows);
  CHECK(fix.quiet_merged > 10 * fix_calls);
  CHECK(fix.quiet_windows > 4 * fix_calls);
  CHECK(fix.shed_arrivals > 0);
  CHECK(crossed == 2 * 21);
  CHECK(crossed_changes > 10 * crossed);
  CHECK(crossed_windows == 0);
  CHECK(fix_upper.quiet_viewed > 0);
  CHECK(fix_lower.quiet_viewed > 10 * crossed);
  CHECK(fix_lower.quiet_merged == 0);
  CHECK(check.window_changes > 2000);
  CHECK(check.windows_differ == 0);
  CHECK(check.window_worst <= 1e-13);
  CHECK(worst_against_moments <= 1e-12);
  CHECK(worst_parts <= 1e-12);
}

TEST_CASE("lake network: a lake that splits within a TR-BDF2 step: each part ends where one call over the step puts it") {
  // WHERE THE SPLIT FAULT ACTED (2026-12-24; found by tests/lake_in_solve_evaporation). In the
  // fully coupled model a step is two calls of the extended FSM: stage 1 through gamma dt, and stage 2 through
  // (1 - gamma) dt from where stage 1 left each cell, with each cell's inflow to it made of what stage 2 carries
  // over from stage 1 (trbdf2::lake_stage2_carried) and the stage's own source. With every rate constant, one call through the
  // whole step is the exact line (the extended FSM is exact between events, and the events are its own), and so is the
  // two-stage step: carried over is C2 x what each cell took in itself, and C2 gamma + C3 = 1 - gamma, so stage 2
  // hands each cell its own rate again. THE IDENTITY: each part's water at the end of the step, after a split
  // inside it, is what one call over the step leaves it, which is the part's volume at its sill at the split
  // plus its own budget since. Carried over as the cell's change of stored water, the moves the merged lake
  // made between the parts in stage 1 reached stage 2 as the parts' own inflow after they were two lakes: A
  // ends higher and B lower, by C2 x the move (on the model, 1.05e-03 and 1.72e-03 m at 0.25-yr steps).
  //   Two steps: the split inside stage 2 (dt 0.8) and inside stage 1 (dt 1.6). Guards: the split happens in
  // the stage it is meant to; the merged lake moved water from B to A in stage 1, so that the fixture can see
  // the fault; and B ends below its saddle, a lake of its own.
  Sharp sharp;
  for (const double dt : {0.8, 1.6}) {
    const Two w = two_basins({0.0, 1.0, 2.0, 3.5, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 3.6, 3.6, 0.3, 1.2);
    const std::size_t n = w.net.z.size();
    const double tau1 = trbdf2::GAMMA * dt, tau2 = (1.0 - trbdf2::GAMMA) * dt;
    const auto one = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, dt, ramp);
    const auto s1  = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau1, ramp);
    std::vector<double> q2(n);
    for (std::size_t c = 0; c < n; c++) {
      const trbdf2::LakeCellStage1 st{w.stored0[c], s1.stored_end[c], s1.evaporated[c], w.inflow[c], s1.shed[c]};
      q2[c] = (trbdf2::lake_stage2_carried(st, tau1) + trbdf2::stage2_source(w.inflow[c] * dt, 0.0)) / tau2;
    }
    double moved_into_a = 0.0;                             // what the stage-1 call moved into A's cells from B's
    for (const std::size_t c : w.a) moved_into_a += s1.stored_end[c] - w.stored0[c] + s1.evaporated[c] + s1.shed[c] - w.inflow[c] * tau1;
    const auto s2 = wtm::extended_fsm_stage(w.net, s1.stored_end, q2, tau2, ramp);
    double a_two = 0.0, a_one = 0.0, b_two = 0.0, b_one = 0.0, worst = 0.0;
    for (const std::size_t c : w.a) { a_two += s2.stored_end[c]; a_one += one.stored_end[c]; }
    for (const std::size_t c : w.b) { b_two += s2.stored_end[c]; b_one += one.stored_end[c]; }
    for (std::size_t c = 0; c < n; c++) worst = std::max(worst, std::fabs(s2.stored_end[c] - one.stored_end[c]));
    double level_b = -1.0;
    for (const auto& lk : one.lakes) if (lk.node == 1) level_b = lk.level;
    CAPTURE(dt); CAPTURE(moved_into_a); CAPTURE(a_two - a_one); CAPTURE(b_two - b_one); CAPTURE(worst);
    std::fprintf(stderr, "LAKE SPLIT IN A TR-BDF2 STEP dt %.1f: splits stage 1 %ld, stage 2 %ld, one call %ld; moved into A in stage 1 %.6e; "
                 "part A two stages - one call %.3e, part B %.3e; worst cell %.3e\n",
                 dt, s1.splits, s2.splits, one.splits, moved_into_a, a_two - a_one, b_two - b_one, worst);
    CHECK_FALSE(one.ran_out); CHECK_FALSE(s1.ran_out); CHECK_FALSE(s2.ran_out);
    CHECK(one.splits == 1);                                // guard: the step holds one split ...
    CHECK(s1.splits == (dt > 1.0 ? 1 : 0));                // ... in stage 1 at dt 1.6, in stage 2 at dt 0.8
    CHECK(s2.splits == (dt > 1.0 ? 0 : 1));
    CHECK(moved_into_a > 0.01);                            // guard: the merged lake moved water between the parts
    CHECK(level_b > 0.0); CHECK(level_b < w.saddle);       // guard: B ends a lake of its own, below the saddle
    CHECK(std::fabs(a_two - a_one) <= 1e-10);
    CHECK(std::fabs(b_two - b_one) <= 1e-10);
    CHECK(worst <= 1e-10);
  }
}

TEST_CASE("lake network: standing lakes kept by the caller's mark of its starting water, and a mark that stood while the water changed is found (F1)") {
  // THE STAGE MARK (wtm::LakeStandingMemo::mark; the margin version of the extended FSM, 2026-12-25). A caller that
  // knows when its starting water changes says so with a mark, and the standing lakes kept from the call before are
  // taken up while the mark stands, without comparing the water cell by cell. (1) The mark moves with the water: each
  // call gives the frozen extended FSM's answer over every cell (held beside), the lakes are made when the mark moves
  // and taken up while it stands. (2) THE BITE: the
  // mark stands while the water changes. The extended FSM then takes up lakes made for other water, and the identity
  // check, which compares the water, counts it (F1) and finds the call differs; that call differs on purpose, and
  // the check's counts are put back after it.
  wtm::ExtendedFsmBeside& b = wtm::extended_fsm_beside();
  REQUIRE(b.on);
  Sharp sharp;
  const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 3.6, 2.0, 0.7, -0.6);   // A above its saddle: it spills at the start
  std::vector<double> q1 = w.inflow, wetter = w.stored0;
  for (double& v : q1) v *= 0.5;
  for (double& v : wetter) v += 0.3;
  wtm::LakeStandingMemo memo;
  const auto run = [&](const std::vector<double>& s0, const std::vector<double>& q) {
    return wtm::extended_fsm_stage(w.net, s0, q, 1.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo);
  };
  memo.mark = 1;
  (void)run(w.stored0, w.inflow);
  (void)run(w.stored0, q1);
  memo.mark = 2;
  (void)run(wetter, q1);
  (void)run(wetter, w.inflow);
  CHECK(memo.made == 2);
  CHECK(memo.taken == 2);
  CHECK(memo.standing_cells > 0);                         // guard: the lakes kept hold cells under water, kept by their flags
  const wtm::ExtendedFsmBeside::Counts before = b.n;
  b.strict = false;
  std::fprintf(stderr, "EXTENDED FSM BESIDE: the next call differs ON PURPOSE (the bite of F1: a stage mark that stands while the starting water changes)\n");
  (void)run(w.stored0, w.inflow);                         // the water of the first calls, the mark of the wetter
  b.strict = true;
  const long f1 = b.n.f1 - before.f1, differ = b.n.differ - before.differ, cells_differ = b.n.cells_differ - before.cells_differ;
  b.n = before;
  CHECK(memo.taken == 3);                                 // the call took up the lakes kept for the wetter water
  CHECK(f1 == 1);
  CHECK(differ == 1);
  CHECK(cells_differ > 0);                                // and its answer is not the frozen extended FSM's
}

TEST_CASE("lake network: a mark that moves while the water stands makes the standing lakes again, and the identity check holds that call too") {
  // THE MARK MOVED, THE WATER DID NOT (2026-12-26; the model's solve's mark, src/solve_mark.hpp). A new solve moves
  // the mark, and the extended FSM makes the standing lakes again; the frozen extended FSM compares the water, and
  // where it is the same to the last bit it would take its own up. On the Minneopa watershed at one rank that happened
  // at two calls (3073 and 3217, job 11247438), with every cell the same and the counts and the taking up not. The
  // identity check then has the frozen one make them again too (remade_by_mark), and holds everything else.
  // (1) The mark moves and the water stands: the call is held and does not differ, and it is counted.
  // (2) THE BITE: the standing lakes made again while the mark STANDS (the memo spoiled, so that the extended FSM
  // cannot take them up; the frozen one can) is still a difference, in the taking up (memo_differ). (3) A mark that
  // moves with the water is not counted: the frozen one makes its lakes again by its own rule.
  wtm::ExtendedFsmBeside& b = wtm::extended_fsm_beside();
  REQUIRE(b.on);
  REQUIRE(b.strict);
  Sharp sharp;
  const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, 3.6, 2.0, 0.7, -0.6);   // A above its saddle: it spills at the start
  std::vector<double> q1 = w.inflow;
  for (double& v : q1) v *= 0.5;
  wtm::LakeStandingMemo memo;
  const auto run = [&](const std::vector<double>& q) {
    return wtm::extended_fsm_stage(w.net, w.stored0, q, 1.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo);
  };
  const wtm::ExtendedFsmBeside::Counts start = b.n;
  memo.mark = 1;
  (void)run(w.inflow);                                    // made
  (void)run(q1);                                          // taken up: the mark stands
  memo.mark = 2;                                          // a new solve; the same starting water
  (void)run(q1);                                          // made again (the frozen one, by its own rule, would take its own up)
  (void)run(w.inflow);                                    // taken up
  CHECK(memo.made == 2);
  CHECK(memo.taken == 2);
  CHECK(memo.standing_cells > 0);                         // guard: the lakes kept hold cells under water
  CHECK(b.n.remade_by_mark - start.remade_by_mark == 1);
  CHECK(b.n.differ == start.differ);
  CHECK(b.n.memo_differ == start.memo_differ);
  // (2) the bite
  const wtm::ExtendedFsmBeside::Counts before = b.n;
  memo.together = !memo.together;                         // spoiled: the extended FSM cannot take the lakes up
  b.strict = false;
  std::fprintf(stderr, "EXTENDED FSM BESIDE: the next call differs ON PURPOSE (the bite of remade_by_mark: the standing lakes made again while the mark stands)\n");
  (void)run(q1);
  b.strict = true;
  const long differ = b.n.differ - before.differ, memo_differ = b.n.memo_differ - before.memo_differ, remade = b.n.remade_by_mark - before.remade_by_mark;
  const long cells_differ = b.n.cells_differ - before.cells_differ;
  b.n = before;
  CHECK(memo.made == 3);                                  // made again, with the mark standing
  CHECK(remade == 0);                                     // not counted as the mark's
  CHECK(memo_differ == 1);                                // and the taking up differs from the frozen one's
  CHECK(differ == 1);
  CHECK(cells_differ == 0);                               // (the answer is the same: the memo is exact)
  // (3) a mark that moves with the water: the frozen one makes its lakes again by its own rule, and it is not counted
  std::vector<double> wetter = w.stored0;
  for (double& v : wetter) v += 0.3;
  memo.mark = 3;
  const wtm::ExtendedFsmBeside::Counts at3 = b.n;
  (void)wtm::extended_fsm_stage(w.net, wetter, q1, 1.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo);
  CHECK(memo.made == 4);
  CHECK(b.n.remade_by_mark == at3.remade_by_mark);
  CHECK(b.n.differ == at3.differ);
}

namespace {
// One lake over a cell at 0, 0.8 deep, and one cell at 1 at its surface, both gaining 1.5; the lake comes to rest on the
// second cell at t = 0.2 / 0.9 (the case below says why).
Two lake_on_a_ground() {
  Two w;
  for (const double z : {0.0, 1.0}) {
    w.net.z.push_back(z); w.net.area.push_back(1.0); w.net.porosity.push_back(POR); w.net.open.push_back(OPEN); w.net.land.push_back(LAND); w.net.precip.push_back(0.0);
    w.inflow.push_back(1.5);
  }
  w.stored0 = {0.8, 0.0};
  w.net.nodes.resize(1);
  w.net.nodes[0].cells = {0, 1}; w.net.nodes[0].sill = 4.0; w.net.nodes[0].spill_leaf = -1; w.net.nodes[0].level = 1;
  w.net.levels_given = true;
  w.net.finish();
  return w;
}
}  // namespace

TEST_CASE("lake network: a lake resting on a ground is handed water part way through, and the ground's inflow is counted once") {
  // THE GROUND A LAKE RESTS ON (2026-12-24; benchmark/minneopa/results.txt, section 75). While a lake stays at the
  // level of a ground, that ground's inflow is the lake's, and its evaporation is booked as the time goes. A lump that
  // comes in then takes the lake over the ground, and the ground is brought to that moment. It was brought there along
  // its own path from when the rest began, which counted its inflow over the rest a second time.
  //   One lake over a cell at 0, 0.8 deep, and one cell at 1, both gaining 1.5. It rises at 1.5 - OPEN + (1.5 - LAND)
  // = 0.9 and is at the second cell at t = 0.2 / 0.9. There it stays: that cell under water would lose more than the
  // lake has, and dry it sheds more than the lake loses. The lump comes later, or not at all.
  //   The quantity read is the balance of the extended FSM, which is what the ground's second inflow breaks. The
  // extended FSM before the margin version (frozen) had the defect until 2026-12-26 and is asked too: it made water, as
  // much as the ground took in from the start of the rest to the lump, and the identity check was off for these calls.
  // It carries the repair now (margin_frozen_check.py, RULE_BOOKS, a67ca570), its balance is held as well, and the
  // identity check holds every call here, to the last bit. (Without the repair in the frozen copy this case fails on
  // `made_before`.)
  Sharp sharp;
  const Two w = lake_on_a_ground();
  const double at_ground = 0.2 / 0.9, tau = 1.0;
  for (const double lump : {0.0, 0.3})
    for (const double lump_t : {0.25, 0.4, 0.9}) {
      const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
        std::vector<wtm::LakeFar> coming;
        if (level == 0 && lump > 0.0) { coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.lump = {{lump_t, lump}}; }
        return coming;
      };
      const wtm::ExtendedFsmResult r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, &from_another_part, 1);
      const wtm::ExtendedFsmResult o = wtm::all_cells::extended_fsm_stage_all_cells(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, &from_another_part, 1);
      const double made = -(imbalance(w, r, tau) + lump), made_before = -(imbalance(w, o, tau) + lump);
      std::fprintf(stderr, "LAKE AT REST, lump %.2f at %.2f: water made by the extended FSM %.6e, by the frozen extended FSM %.6e, inflow of the ground over the rest %.6e\n",
                   lump, lump_t, made, made_before, 1.5 * (lump_t - at_ground));
      CAPTURE(lump); CAPTURE(lump_t);
      CHECK_FALSE(r.ran_out);
      CHECK(r.stays > 0);                                    // guard: the lake did rest on the ground
      CHECK(made == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
      CHECK(made_before == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    }
}

TEST_CASE("lake network: a lake resting on a ground that is handed too little to rise goes on resting") {
  // The lake of the case above, handed a lump smaller than the extended FSM tells from nothing (relevel: 1e-12 of volume), such as
  // the rounding a full lake above sends on. It stays on its ground. It was set moving instead, with its ground still
  // held: by itself, without that ground, the lake loses, so it fell, and the ground's inflow and evaporation went to no
  // books from then on. The frozen extended FSM carries the repair since 2026-12-26 (margin_frozen_check.py,
  // RULE_BOOKS, 53e23a75): its balance is held too, and the identity check holds every call here. (Without the repair in
  // the frozen copy this case fails on its balance.)
  Sharp sharp;
  const Two w = lake_on_a_ground();
  const double tau = 1.0, lump_t = 0.4;
  for (const double lump : {1e-15, 1e-13}) {
    const wtm::LakeExchange from_another_part = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> coming;
      if (level == 0) { coming.emplace_back(); coming.back().to_leaf = 0; coming.back().sent.lump = {{lump_t, lump}}; }
      return coming;
    };
    const wtm::ExtendedFsmResult r = wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, &from_another_part, 1);
    const wtm::ExtendedFsmResult o = wtm::all_cells::extended_fsm_stage_all_cells(w.net, w.stored0, w.inflow, tau, ramp, nullptr, nullptr, false, &from_another_part, 1);
    std::fprintf(stderr, "LAKE AT REST, lump %.0e at %.2f: water lost by the extended FSM %.6e, by the frozen extended FSM %.6e; ends at %.6f and %.6f\n",
                 lump, lump_t, imbalance(w, r, tau), imbalance(w, o, tau), r.stored_end[0], o.stored_end[0]);
    CAPTURE(lump);
    CHECK(r.stays > 0);                                    // guard: the lake did rest on the ground
    CHECK(imbalance(w, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    CHECK(imbalance(w, o, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    CHECK(r.stored_end[0] == doctest::Approx(1.0).epsilon(1e-9));
  }
}

// ---- THE LAKES OF A LANDSCAPE ON THE RANKS, WHATEVER CELLS EACH RANK HOLDS (wtm::ExtendedFsmParts; 2026-12-25) ----
//
// The landscapes of tests/landscapes, with their own depression hierarchies, cut among the ranks of this run by an
// owner map: at saddles, along the drainage, through a lake, a lake group among three regions, cell by cell,
// and with ranks that hold no cell. ExtendedFsmParts::build is the model's own, and so are the scatter and the exchange.
namespace {
namespace regions {

const std::vector<std::string> NAMES = {"round", "valley", "crescent", "one_cell", "coast", "merging", "nested", "chain", "no_lake",
                                        "minneopa8", "minneopa16", "corsica4", "sines_low", "sines_mid", "sines_high"};

// The ranks' cells by a map of regions: region r is rank r mod the ranks of the run, and a cell outside the mask (-1)
// is nobody's. The layout is the model's own.
struct Owners {
  std::vector<int>  rank_of;    // by natural number
  wtm::Layout       layout;
  std::vector<long> own;        // this rank's cells, by natural number, in the layout's order
  static std::vector<int> dealt(const std::vector<std::int32_t>& region) {
    int nranks;
    MPI_Comm_size(PETSC_COMM_WORLD, &nranks);
    std::vector<int> out(region.size(), -1);
    for (std::size_t c = 0; c < region.size(); c++) if (region[c] >= 0) out[c] = region[c] % nranks;
    return out;
  }
  Owners(const test_shapes::Shape& s, const std::vector<std::int32_t>& region)
      : rank_of(dealt(region)), layout(PETSC_COMM_WORLD, s.rows(), s.cols(), rank_of.data(), mask_of(s).data()) {
    for (int q = 0; q < layout.own(); q++) own.push_back(static_cast<long>(layout.natural_of(wtm::OwnCell{q}).v));
  }
  static std::vector<int> mask_of(const test_shapes::Shape& s) {
    std::vector<int> mask;
    for (int j = 0; j < s.rows(); j++) for (int i = 0; i < s.cols(); i++) mask.push_back(s.land(j, i) ? 1 : 0);
    return mask;
  }
  template <class Of>
  Vec field(Of&& of) const {
    Vec        v = layout.make_vector();
    const auto a = layout.write_own(v);
    for (int q = 0; q < layout.own(); q++) a[wtm::OwnCell{q}] = of(own[static_cast<std::size_t>(q)]);
    return v;
  }
  std::vector<double> values(Vec v) const {   // at `own`, in its order
    const auto          a = layout.read_own(v);
    std::vector<double> out;
    for (int q = 0; q < layout.own(); q++) out.push_back(a[wtm::OwnCell{q}]);
    return out;
  }
};

// The lake network of a landscape, made from its depression hierarchy as the model makes it (lakes_from_hierarchy).
wtm::ExtendedFsm network_of(const test_shapes::Shape& s) {
  namespace rd = richdem;
  namespace dh = richdem::dephier;
  const int                   nx = s.cols(), ny = s.rows();
  const std::size_t           n = static_cast<std::size_t>(nx) * ny;
  rd::Array2D<float>          topo(nx, ny, 0.0f);
  rd::Array2D<dh::dh_label_t> label(nx, ny, dh::NO_DEP), final_label(nx, ny, dh::NO_DEP);
  rd::Array2D<rd::flowdir_t>  flowdirs(nx, ny, rd::NO_FLOW);
  for (int j = 0; j < ny; j++)
    for (int i = 0; i < nx; i++) {
      if (s.land(j, i)) topo(i, j) = static_cast<float>(test_shapes::ground(s, j, i));
      else { label(i, j) = dh::OCEAN; final_label(i, j) = dh::OCEAN; }
    }
  const std::vector<double> cell_area(static_cast<std::size_t>(ny), 1.0);
  const auto hierarchy = wtm::hierarchy_of_raster(topo, cell_area, label, final_label, flowdirs);
  wtm::ExtendedFsm net;
  net.z.resize(n); net.area.assign(n, 1.0); net.porosity.assign(n, POR); net.open.assign(n, OPEN); net.land.assign(n, LAND); net.precip.assign(n, 0.0);
  for (std::size_t c = 0; c < n; c++) net.z[c] = topo.data()[c];
  wtm::lakes_from_hierarchy(
      hierarchy.deps, hierarchy.filling_order, label.data(),
      [&](const std::size_t c) { return s.land(static_cast<int>(c) / nx, static_cast<int>(c) % nx); }, net);
  return net;
}

bool is_leaf(const wtm::LakeNode& nd) { return nd.lchild < 0 && nd.rchild < 0; }
std::vector<std::vector<std::size_t>> cells_by_unit(const wtm::ExtendedFsm& net) {
  std::vector<std::vector<std::size_t>> cells(net.units.size());
  for (std::size_t u = 0; u < net.units.size(); u++)
    for (const int k : net.units[u])
      if (is_leaf(net.nodes[k])) cells[u].insert(cells[u].end(), net.nodes[k].cells.begin(), net.nodes[k].cells.end());
  return cells;
}

// ONE GROUND IS THE CELLS WHOSE ELEVATIONS ARE EQUAL AS NUMBERS (wtm::FillingRule; 2026-12-29). Until then the network
// had a tolerance of 1e-9 m, and made one ground of the cells at 1 m and at 1 m + 5e-10 m below. (1) what the code
// touches: each node's ground_start and a merged node's order of cells; (2) what is read: those; (3) the same.
TEST_CASE("lake network: cells are one ground only where their elevations are equal as numbers, in a leaf and in a merged lake") {
  const double near = 1.0 + 5.0e-10;
  REQUIRE(near > 1.0);            // GUARD: two numbers,
  REQUIRE(near - 1.0 < 1.0e-9);   // closer than the tolerance was
  // Basin A is cells 0 to 3, basin B cells 4 to 6.
  const Two w = two_basins({1.0, 1.0, near, 2.0}, {1.0, near, 3.0}, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0);
  using At = std::vector<std::size_t>;
  CHECK(w.net.nodes[0].cells == At{0, 1, 2, 3});
  CHECK(w.net.nodes[0].ground_start == At{0, 2, 3, 4});
  CHECK(w.net.nodes[1].ground_start == At{0, 1, 2, 3});
  // The merged lake: its children's cells by elevation, and those of one elevation by cell number, whichever leaf each
  // is in (the depression hierarchy's filling order, which has no list for a merged depression).
  CHECK(w.net.nodes[2].cells == At{0, 1, 4, 2, 5, 3, 6});
  CHECK(w.net.nodes[2].ground_start == At{0, 3, 5, 6, 7});
  // Each ground of a child lies in the parent's ground of the same elevation.
  CHECK(w.net.nodes[0].ground_in_parent == At{0, 1, 2});
  CHECK(w.net.nodes[1].ground_in_parent == At{0, 1, 3});

  // A list that is not from the lowest ground up is refused.
  wtm::ExtendedFsm bad;
  bad.z = {2.0, 1.0}; bad.area.assign(2, 1.0); bad.porosity.assign(2, POR); bad.open.assign(2, OPEN); bad.land.assign(2, LAND); bad.precip.assign(2, 0.0);
  bad.nodes.resize(1);
  bad.nodes[0].cells = {0, 1};
  CHECK_THROWS_AS(bad.finish(), std::logic_error);
}

// THE HIERARCHY'S LEVELS ARE THE LAKE'S GROUNDS (lakes_from_hierarchy). A bowl with a floor of three cells at 1 m and a
// bench of six at 2 m, inside a rim at 10 m that drains to the sea around it. The hierarchy lists the nine cells of the
// bowl, the lowest first, and marks where a level begins; the network's grounds are those levels, and a network whose
// ground is not the hierarchy's is refused. (1) the leaf's cells and ground_start; (2) those, beside the hierarchy's
// filling order; (3) the same objects.
TEST_CASE("lake network: a leaf's grounds are the hierarchy's levels, and a network on another ground than the hierarchy's is refused") {
  namespace rd = richdem;
  namespace dh = richdem::dephier;
  const int                   nx = 7, ny = 7;
  const std::size_t           n = static_cast<std::size_t>(nx) * ny;
  rd::Array2D<float>          topo(nx, ny, 0.0f);
  rd::Array2D<dh::dh_label_t> label(nx, ny, dh::NO_DEP), final_label(nx, ny, dh::NO_DEP);
  rd::Array2D<rd::flowdir_t>  flowdirs(nx, ny, rd::NO_FLOW);
  for (int j = 0; j < ny; j++)
    for (int i = 0; i < nx; i++) {
      const bool sea = i == 0 || j == 0 || i == nx - 1 || j == ny - 1;
      const bool rim = !sea && (i == 1 || j == 1 || i == nx - 2 || j == ny - 2);
      if (sea) { label(i, j) = dh::OCEAN; final_label(i, j) = dh::OCEAN; }
      else topo(i, j) = rim ? 10.0f : j == 2 ? 1.0f : 2.0f;
    }
  const std::vector<double> cell_area(static_cast<std::size_t>(ny), 1.0);
  const auto                hierarchy = wtm::hierarchy_of_raster(topo, cell_area, label, final_label, flowdirs);
  REQUIRE(hierarchy.deps.size() == 2);   // the sea and the bowl
  const auto& order = hierarchy.filling_order;
  const auto  at    = [&](const int i, const int j) { return static_cast<std::uint32_t>(j * nx + i); };
  // GUARD: the fixture has what the case is for, two levels of several cells each.
  REQUIRE(order.cell == std::vector<std::uint32_t>{at(2, 2), at(3, 2), at(4, 2), at(2, 3), at(3, 3), at(4, 3), at(2, 4), at(3, 4), at(4, 4)});
  REQUIRE(order.new_level == std::vector<std::uint8_t>{1, 0, 0, 1, 0, 0, 0, 0, 0});

  const auto made_on = [&](const std::size_t lifted, const double by) {
    wtm::ExtendedFsm net;
    net.z.resize(n); net.area.assign(n, 1.0); net.porosity.assign(n, POR); net.open.assign(n, OPEN); net.land.assign(n, LAND); net.precip.assign(n, 0.0);
    for (std::size_t c = 0; c < n; c++) net.z[c] = topo.data()[c];
    net.z[lifted] += by;
    wtm::lakes_from_hierarchy(hierarchy.deps, order, label.data(), [&](const std::size_t c) { return topo.data()[c] > 0.0f; }, net);
    return net;
  };
  const wtm::ExtendedFsm net = made_on(0, 0.0);
  CHECK(net.nodes[1].cells == std::vector<std::size_t>(order.cell.begin(), order.cell.end()));
  CHECK(net.nodes[1].ground_start == std::vector<std::size_t>{0, 3, 9});
  CHECK(net.nodes[1].grounds_to_sill == 2);
  // A network on another ground than the hierarchy's is refused, and by lakes_from_hierarchy itself: the refusal is
  // read by its own words, because ExtendedFsm::finish refuses a list that does not rise, with other words, and the
  // first two grounds below do rise. (As first written, on 2026-12-29, this case passed with the refusal taken out:
  // its two grounds did not rise, and finish refused them. Agate job 11559758.)
  const auto refusal = [&](const std::size_t lifted, const double by) -> std::string {
    try { made_on(lifted, by); } catch (const std::logic_error& e) { return e.what(); }
    return "taken";
  };
  const auto refused_here = [](const std::string& said) { return said.rfind("lakes_from_hierarchy:", 0) == 0; };
  // the last floor cell a hair higher: the list still rises, and has three levels where the hierarchy has two
  CHECK_MESSAGE(refused_here(refusal(at(4, 2), 1.0e-12)), refusal(at(4, 2), 1.0e-12));
  // the first bench cell at the floor's elevation: the list still rises, and has one level where the hierarchy has two
  CHECK_MESSAGE(refused_here(refusal(at(2, 3), -1.0)), refusal(at(2, 3), -1.0));
  // the middle floor cell a hair higher: another order
  CHECK_MESSAGE(refused_here(refusal(at(3, 2), 1.0e-12)), refusal(at(3, 2), 1.0e-12));
}

struct Cut { std::string name; std::vector<std::int32_t> region; bool at_saddles; };

std::vector<Cut> cuts(const std::string& name, const test_shapes::Shape& s, const wtm::ExtendedFsm& net, const int nranks) {
  const auto       cells = cells_by_unit(net);
  std::vector<Cut> all;
  // Every unit whole, with the region that holds most of it: the region's edges then lie on saddles.
  const auto at_saddles = [&](std::vector<std::int32_t> region) {
    for (const auto& unit : cells) {
      std::vector<long> count(64, 0);
      for (const std::size_t c : unit) count[region[c]]++;
      const auto r = static_cast<std::int32_t>(std::max_element(count.begin(), count.end()) - count.begin());
      for (const std::size_t c : unit) region[c] = r;
    }
    return region;
  };
  const auto over_land = [&](auto&& of) {
    std::vector<std::int32_t> region(net.z.size(), -1);
    for (int j = 0; j < s.rows(); j++)
      for (int i = 0; i < s.cols(); i++) if (s.land(j, i)) region[static_cast<std::size_t>(j) * s.cols() + i] = of(j, i);
    return region;
  };
  // 2, 4 and 16 regions along the drainage. As they are committed a unit too big for one region is split
  // (partition.py --split 0.5), which on ground this small is nearly every one.
  for (const int K : {2, 4, 16}) {
    const auto region = test_shapes::landscape_owners(name, K);
    all.push_back({"drainage, " + std::to_string(K), region, false});
    all.push_back({"at saddles, " + std::to_string(K), at_saddles(region), true});
  }
  // The units dealt to the ranks one by one: the most links that cuts at saddles can make cross.
  std::vector<std::int32_t> dealt = over_land([](int, int) { return 0; });
  for (std::size_t u = 0; u < cells.size(); u++) for (const std::size_t c : cells[u]) dealt[c] = static_cast<std::int32_t>(u) % nranks;
  all.push_back({"at saddles, dealt", dealt, true});
  // Through the middle of a lake: north to south, where half the ground the largest unit can flood lies to each side.
  if (!cells.empty()) {
    std::size_t big = 0;
    for (std::size_t u = 0; u < cells.size(); u++) if (cells[u].size() > cells[big].size()) big = u;
    double sill = -1.0e30;
    for (const int k : net.units[big]) if (net.nodes[k].parent < 0) sill = std::max(sill, net.nodes[k].sill);
    std::vector<int> columns;
    for (const std::size_t c : cells[big]) if (net.z[c] <= sill) columns.push_back(static_cast<int>(c) % s.cols());
    std::sort(columns.begin(), columns.end());
    const int at = columns[columns.size() / 2];
    all.push_back({"through a lake", over_land([&](int, const int i) { return i >= at ? 1 : 0; }), false});
    all.push_back({"through a lake, the other rank first", over_land([&](int, const int i) { return i >= at ? 0 : 1; }), false});
  }
  // A lake group among three regions: the leaves of each unit dealt to three, each pit whole.
  std::vector<std::int32_t> three = over_land([](int, int) { return 0; });
  for (const auto& unit : net.units) {
    int at = 0;
    for (const int k : unit) if (is_leaf(net.nodes[k])) { for (const std::size_t c : net.nodes[k].cells) three[c] = at % 3; at++; }
  }
  all.push_back({"a lake group among three", three, false});
  int next = 0;
  all.push_back({"cell by cell", over_land([&](int, int) { return next++ % nranks; }), false});
  // A rank that holds no cell: the first, which holds the whole network, and the last; and one rank that holds all.
  const auto drainage = at_saddles(test_shapes::landscape_owners(name, 16));
  if (nranks > 1) {
    auto first = drainage, last = drainage;
    for (std::size_t c = 0; c < drainage.size(); c++) if (drainage[c] >= 0) { first[c] = 1 + drainage[c] % (nranks - 1); last[c] = drainage[c] % (nranks - 1); }
    all.push_back({"at saddles, the first rank without a cell", first, true});
    all.push_back({"at saddles, the last rank without a cell", last, true});
  }
  all.push_back({"all on the last rank", over_land([&](int, int) { return nranks - 1; }), true});
  return all;
}

// Water at the start and arriving, no two cells alike. `wet`: standing over much of the ground, so that lakes overflow
// at the first instant (lumps); if not, dry ground that the inflow fills, so that they overflow later (rates).
struct Water { std::vector<double> stored0, inflow; };
Water water(const std::size_t n, const bool wet) {
  Water w;
  for (std::size_t c = 0; c < n; c++) {
    const double x = 12.9898 * static_cast<double>(c), h = 0.5 + 0.5 * std::sin(1.0 + x), g = 0.5 + 0.5 * std::sin(2.0 + 1.7 * x);
    w.stored0.push_back(wet ? 7.0 * h - 1.0 : -1.5 * h);
    w.inflow.push_back(wet ? 4.0 * g - 1.0 : 9.0 * g);
  }
  return w;
}
constexpr double TAU = 2.0;

std::vector<double> from_all(const std::vector<double>& mine) {   // every rank's numbers, on every rank
  int nranks;
  MPI_Comm_size(PETSC_COMM_WORLD, &nranks);
  const int        n = static_cast<int>(mine.size());
  std::vector<int> count(nranks), at(nranks, 0);
  MPI_Allgather(&n, 1, MPI_INT, count.data(), 1, MPI_INT, PETSC_COMM_WORLD);
  std::partial_sum(count.begin(), count.end() - 1, at.begin() + 1);
  std::vector<double> all(static_cast<std::size_t>(at.back() + count.back()));
  MPI_Allgatherv(mine.data(), n, MPI_DOUBLE, all.data(), count.data(), at.data(), MPI_DOUBLE, PETSC_COMM_WORLD);
  return all;
}
// A record as either end reads it: level, the leaf it is for (by the whole network), changes, lumps, water.
using Record = std::array<double, 5>;
std::vector<Record> sorted_records(const std::vector<double>& flat) {
  std::vector<Record> r(flat.size() / 5);
  for (std::size_t q = 0; q < r.size(); q++) std::copy_n(flat.begin() + 5 * static_cast<long>(q), 5, r[q].begin());
  std::sort(r.begin(), r.end());
  return r;
}

}  // namespace regions
}  // namespace

TEST_CASE("lake parts: whatever cells the ranks hold, each lake unit is run once, and the extended FSM is the extended FSM on one rank") {
  Sharp sharp;
  int   rank, nranks;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank); MPI_Comm_size(PETSC_COMM_WORLD, &nranks);
  long   cuts_made = 0, calls = 0, split = 0, on_three = 0, crossed = 0, lumps = 0, changes = 0, late = 0, lake_across_a_cut = 0, empty_ranks = 0;
  long   saddle_links = 0, compared = 0, to_the_bit = 0;
  double largest = 0.0;
  for (const std::string& name : regions::NAMES) {
    CAPTURE(name);
    const auto             shape = test_shapes::landscape(name);
    const wtm::ExtendedFsm whole = regions::network_of(shape);
    const std::size_t      n     = whole.z.size();
    const auto             cells = regions::cells_by_unit(whole);
    std::vector<regions::Water>          given;
    std::vector<wtm::ExtendedFsmResult> one;                 // the extended FSM on one rank
    for (const bool wet : {true, false}) {
      given.push_back(regions::water(n, wet));
      one.push_back(wtm::extended_fsm_stage(whole, given.back().stored0, given.back().inflow, regions::TAU, ramp));
      CHECK_FALSE(one.back().ran_out);
    }
    for (const regions::Cut& cut : regions::cuts(name, shape, whole, nranks))
      for (const bool by_catchment : {false, true}) {
        CAPTURE(cut.name); CAPTURE(by_catchment);
        const regions::Owners grid(shape, cut.region);
        cuts_made++;
        // a field whose value names its cell
        Vec number = grid.field([](const long c) { return 1.0 + static_cast<double>(c); });
        wtm::ExtendedFsmParts parts;
        parts.build(grid.layout, number, rank == 0 ? &whole : nullptr, by_catchment);   // the network is on rank 0 alone, as in the model

        // EACH UNIT ON ONE RANK, and that rank, by the owner rule `cells`, the one with most of its cells.
        long units = parts.units_mine;
        MPI_Allreduce(MPI_IN_PLACE, &units, 1, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
        CHECK(units == static_cast<long>(whole.units.size()));
        CHECK(parts.units_all == static_cast<long>(whole.units.size()));
        std::vector<int> times(n, 0), run_by(n, 0);          // by cell: the ranks that run it, and which
        for (const PetscInt c : parts.needed) { times[c]++; run_by[c] += rank; }
        MPI_Allreduce(MPI_IN_PLACE, times.data(), static_cast<int>(n), MPI_INT, MPI_SUM, PETSC_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, run_by.data(), static_cast<int>(n), MPI_INT, MPI_SUM, PETSC_COMM_WORLD);
        long wrong_times = 0, wrong_rank = 0, away = 0, units_cut = 0;
        for (std::size_t c = 0; c < n; c++) wrong_times += times[c] != (whole.leaf_of[c] >= 0 ? 1 : 0);
        for (std::size_t u = 0; u < cells.size(); u++) {
          std::vector<long> held(nranks, 0);
          for (const std::size_t c : cells[u]) held[grid.rank_of[c]]++;
          const int  most = static_cast<int>(std::max_element(held.begin(), held.end()) - held.begin());
          const long on   = std::count_if(held.begin(), held.end(), [](const long v) { return v > 0; });
          units_cut += on > 1;
          on_three += on == 3;
          for (const std::size_t c : cells[u]) {
            wrong_rank += run_by[c] != (by_catchment ? run_by[cells[u].front()] : most);
            away += run_by[c] != grid.rank_of[c];
          }
        }
        CHECK(wrong_times == 0);
        CHECK(wrong_rank == 0);
        CHECK(parts.units_split == units_cut);
        long home = parts.cells_at_home, lake_cells = static_cast<long>(parts.needed.size());
        MPI_Allreduce(MPI_IN_PLACE, &home, 1, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &lake_cells, 1, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
        CHECK(lake_cells - home == away);
        if (cut.at_saddles) CHECK(units_cut == 0);
        if (cut.at_saddles && !by_catchment) CHECK(away == 0);   // only what spills travels
        split += units_cut;
        empty_ranks += grid.own.empty() && !by_catchment;

        // EACH CELL'S VALUE REACHES THE RANK THAT RUNS IT, AND COMES BACK TO THE CELL. Every other cell gets `elsewhere`.
        std::vector<double> there;
        parts.to_local(number, there);
        long lost = 0;
        for (std::size_t q = 0; q < there.size(); q++) lost += there[q] != 1.0 + static_cast<double>(parts.needed[q]);
        CHECK(lost == 0);
        for (double& v : there) v = 2.0 * v + rank;
        Vec back;
        VecDuplicate(number, &back);
        parts.from_local(there, back, -7.0);
        const auto returned = grid.values(back);
        lost = 0;
        for (std::size_t q = 0; q < returned.size(); q++) {
          const std::size_t c = static_cast<std::size_t>(grid.own[q]);
          lost += returned[q] != (whole.leaf_of[c] >= 0 ? 2.0 * (1.0 + static_cast<double>(c)) + run_by[c] : -7.0);
        }
        CHECK(lost == 0);

        // THE LINKS THAT CROSS, from the network and who runs what.
        std::vector<long> links_to(whole.nodes.size(), 0);   // by leaf: the lakes on other ranks that spill into it
        long              crossing = 0;
        for (std::size_t k = 0; k < whole.nodes.size(); k++) {
          const int l = whole.nodes[k].spill_leaf;
          if (l < 0 || whole.unit_of[k] < 0 || whole.unit_of[l] < 0) continue;
          if (run_by[cells[whole.unit_of[k]].front()] != run_by[cells[whole.unit_of[l]].front()]) { links_to[l]++; crossing++; }
        }
        CHECK(parts.links_crossing == crossing);
        if (cut.at_saddles) saddle_links += crossing;

        // THE EXTENDED FSM, as the model makes it.
        std::vector<int> whole_node(parts.local.nodes.size(), -1);
        for (std::size_t k = 0; k < parts.to_local_node.size(); k++) if (parts.to_local_node[k] >= 0) whole_node[parts.to_local_node[k]] = static_cast<int>(k);
        for (std::size_t w = 0; w < given.size(); w++) {
          CAPTURE(w);
          calls++;
          Vec s0 = grid.field([&](const long c) { return given[w].stored0[c]; }), q0 = grid.field([&](const long c) { return given[w].inflow[c]; });
          std::vector<double> stored0, inflow, sent, received;
          parts.to_local(s0, stored0);
          parts.to_local(q0, inflow);
          long refused_records = 0;
          const auto note = [&](std::vector<double>& in, const int level, const long leaf, const wtm::LakeFar& a) {
            // Its water change by change, as it travels: the sender's series stands in pieces on others, and the same
            // water summed piece by piece rounds otherwise.
            auto plain = a.sent;
            plain.rate = a.sent.rate.plain();
            in.insert(in.end(), {static_cast<double>(level), static_cast<double>(leaf), static_cast<double>(a.sent.rate.changes()),
                                 static_cast<double>(a.sent.lump.size()), plain.volume(regions::TAU)});
          };
          // The model's pipe (wtm::ExtendedFsmPartsPipe), with what goes into it and comes out of it noted, at the level of
          // the node that sent it.
          struct Noting : wtm::ExtendedFsmPartsPipe {
            using wtm::ExtendedFsmPartsPipe::ExtendedFsmPartsPipe;
            std::function<void(const wtm::LakeFar&)> on_send, on_take;
            void send(const std::vector<int>& unit, std::vector<wtm::LakeFar>& going) override {
              for (const wtm::LakeFar& g : going) on_send(g);
              wtm::ExtendedFsmPartsPipe::send(unit, going);
            }
            std::vector<wtm::LakeFar> take(const int level, const std::vector<int>& nodes) override {
              auto coming = wtm::ExtendedFsmPartsPipe::take(level, nodes);
              for (const wtm::LakeFar& a : coming) on_take(a);
              return coming;
            }
          };
          Noting between_ranks(parts, regions::TAU);
          between_ranks.on_send = [&](const wtm::LakeFar& g) { note(sent, g.level, g.to_leaf, g); };
          between_ranks.on_take = [&](const wtm::LakeFar& a) { note(received, a.level, whole_node[a.to_leaf], a); };
          wtm::ExtendedFsmResult r;
          try {
            r = wtm::extended_fsm_stage(parts.local, stored0, inflow, regions::TAU, ramp, nullptr, nullptr, false, nullptr, parts.levels, nullptr, nullptr,
                                       nullptr, nullptr, &between_ranks);
            refused_records = between_ranks.refused_records;
          } catch (const std::exception& e) {                // said here: a case that ended on one rank would leave the others waiting
            FAIL_CHECK(e.what());
            r.stored_end.assign(parts.needed.size(), NAN); r.evaporated = r.shed = r.stored_end; r.lake.assign(parts.needed.size(), -1);
          }
          CHECK_FALSE(r.ran_out);
          CHECK(refused_records == 0);

          // EACH RECORD SENT ONCE AND RECEIVED ONCE, WITH THE SAME WATER, and no more of them than links.
          const auto out = regions::sorted_records(regions::from_all(sent)), in = regions::sorted_records(regions::from_all(received));
          CHECK(out == in);
          std::vector<long> records_to(whole.nodes.size(), 0);
          for (const auto& a : out) {
            records_to[static_cast<std::size_t>(a[1])]++;
            crossed++; late += a[0] > 0.0; changes += a[2] > 0.0; lumps += a[3] > 0.0;
          }
          long too_many = 0;
          for (std::size_t l = 0; l < links_to.size(); l++) too_many += records_to[l] > links_to[l];
          CHECK(too_many == 0);

          // THE ANSWER IS THE EXTENDED FSM ON ONE RANK, at every cell: its water, what it evaporated and shed, and its lake.
          std::vector<double> lake(r.lake.size());
          for (std::size_t c = 0; c < lake.size(); c++) lake[c] = r.lake[c] < 0 ? -1.0 : static_cast<double>(whole_node[r.lake[c]]);
          const std::vector<double>* mine[4] = {&r.stored_end, &r.evaporated, &r.shed, &lake};
          long far_off = 0;
          for (int f = 0; f < 4; f++) {
            parts.from_local(*mine[f], back, -7.0);
            const auto got = grid.values(back);
            for (std::size_t q = 0; q < got.size(); q++) {
              const std::size_t c = static_cast<std::size_t>(grid.own[q]);
              if (whole.leaf_of[c] < 0) { far_off += got[q] != -7.0; continue; }
              const double want = f == 0 ? one[w].stored_end[c] : f == 1 ? one[w].evaporated[c] : f == 2 ? one[w].shed[c] : one[w].lake[c];
              const double by   = std::fabs(got[q] - want);
              far_off += !(by <= (f == 3 ? 0.0 : 1.0e-12 * std::max(1.0, std::fabs(want))));
              if (f < 3) { compared++; to_the_bit += by == 0.0; largest = std::max(largest, by); }
            }
          }
          CHECK(far_off == 0);
          // (a guard) a lake that stands on both sides of a cut
          std::vector<int> side(whole.nodes.size(), -1);
          std::vector<char> both(whole.nodes.size(), 0);
          for (std::size_t c = 0; c < n; c++) {
            const int l = one[w].lake[c];
            if (l < 0) continue;
            if (side[l] >= 0 && side[l] != grid.rank_of[c]) both[l] = 1;
            side[l] = grid.rank_of[c];
          }
          lake_across_a_cut += std::count(both.begin(), both.end(), 1);
          VecDestroy(&s0); VecDestroy(&q0);
        }
        VecDestroy(&number); VecDestroy(&back);
      }
  }
  // Guards: the cuts did what they are for, and water crossed them both ways a lake can send it.
  MPI_Allreduce(MPI_IN_PLACE, &empty_ranks, 1, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &compared, 1, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &to_the_bit, 1, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
  if (rank == 0)
    std::fprintf(stderr, "LAKE PARTS, %d ranks: %ld cuts, %ld calls | units cut %ld, among three ranks %ld, lakes standing across a cut %ld, ranks "
                 "without a cell %ld | links crossing at saddles %ld | records sent %ld, with a rate %ld, with a lump %ld, above level 0 %ld | "
                 "values compared %ld, the same to the last bit %ld, the largest difference %.3g m\n",
                 nranks, cuts_made, calls, split, on_three, lake_across_a_cut, empty_ranks, saddle_links, crossed, changes, lumps, late, compared, to_the_bit, largest);
  if (nranks > 1) {
    CHECK(split > 0); CHECK(lake_across_a_cut > 0); CHECK(empty_ranks > 0); CHECK(saddle_links > 0);
    CHECK(crossed > 0); CHECK(changes > 0); CHECK(lumps > 0); CHECK(late > 0);
  }
  if (nranks > 2) CHECK(on_three > 0);
}

namespace {
// A PIPE WHOSE RECORDS COME ON A TIMETABLE (for the order of the units, 2026-12-26). Every node in `link_node` is sent one
// record by another part; they come one at a time, one at each poll() (and wait() polls), in the order `comes`.
// missing() counts what has not come, and how often it was asked (`asked`). The records carry no water.
struct Timetable : wtm::LakePipe {
  std::vector<int>  link_node, comes;
  std::vector<char> in;
  std::vector<int>  came;
  std::size_t       next = 0;
  long              asked = 0;
  int  levels() const override { return 1; }
  void send(const std::vector<int>&, std::vector<wtm::LakeFar>& going) override { going.clear(); }
  void poll() override {
    if (next >= comes.size()) return;
    const int i = comes[next++];
    in[static_cast<std::size_t>(i)] = 1;
    came.push_back(link_node[static_cast<std::size_t>(i)]);
  }
  void wait() override { poll(); }
  long missing(const std::vector<int>& nodes) override {
    asked++;
    long m = 0;
    for (const int k : nodes)
      for (std::size_t i = 0; i < link_node.size(); i++) m += link_node[i] == k && !in[i] ? 1 : 0;
    return m;
  }
  void arrived(std::vector<int>& nodes) override { nodes.insert(nodes.end(), came.begin(), came.end()); came.clear(); }
  std::vector<wtm::LakeFar> take(const int, const std::vector<int>&) override { return {}; }
  void finish() override {}
};
}  // namespace

TEST_CASE("lake network: the units are run in the order of the scan, from a heap of the ready units, and what each lacks is asked once a call") {
  // THE UNITS' ORDER (2026-12-26). A unit can be run when what other parts send to its leaves has come; of those that
  // can, the one of highest priority, and the first in the list among equals. Until the heap of ready units every unit
  // was asked what it lacked at every turn (LakePipe::missing), which cost O(units^2) a call. Here: twelve lakes, each a
  // unit of its own, with priorities that tie; six are sent one record each by another part, the records coming one a
  // poll in a scrambled order, and six can be run from the start, so that several units are ready together and the
  // rule among equals decides (a guard: the order the rule gives is not the order the reversed rule gives). The order
  // is held against the old rule worked out here by hand, and against the scan, which the extended FSM keeps beside the
  // heap when it is handed an ExtendedFsmCheck (units_differ); and, without the check, missing() is asked once for each
  // unit and no more.
  Sharp sharp;
  const std::vector<long> priority = {3, 1, 3, 2, 1, 3, 0, 2, 3, 1, 2, 3};
  const std::size_t       N        = priority.size();
  wtm::ExtendedFsm        net;
  std::vector<double>     stored0, inflow;
  net.nodes.resize(N);
  for (std::size_t k = 0; k < N; k++) {
    for (const double z : {0.0, 1.0}) {
      net.nodes[k].cells.push_back(net.z.size());
      net.z.push_back(z); stored0.push_back(z == 0.0 ? 0.3 : 0.0); inflow.push_back(0.1 * static_cast<double>(k % 3));
    }
    net.nodes[k].sill = 2.0; net.nodes[k].priority = priority[k];
  }
  const std::size_t n = net.z.size();
  net.area.assign(n, 1.0); net.porosity.assign(n, POR); net.open.assign(n, OPEN); net.land.assign(n, LAND); net.precip.assign(n, 0.0);
  net.finish();
  REQUIRE(net.units.size() == N);
  // the records: one into each of six lakes' leaves (link_node), coming in this order (link by link)
  const std::vector<int> link_node = {7, 2, 11, 5, 9, 3};
  const std::vector<int> comes     = {2, 0, 5, 1, 4, 3};
  const auto timetable = [&] {
    Timetable p;
    p.link_node = link_node; p.in.assign(link_node.size(), 0); p.comes = comes;
    return p;
  };
  // the old rule, worked out by hand: at every turn a poll, then of the units whose records have come and that have
  // not run, the highest priority, the first in the list among equals (`last`: the last, the rule turned round);
  // none: a wait (one more poll), and again
  const auto by_hand = [&](const bool last) {
    std::vector<long> order;
    std::vector<char> in(N, 1), run(N, 0);
    for (const int k : link_node) in[static_cast<std::size_t>(k)] = 0;
    std::size_t next = 0;
    const auto poll = [&] { if (next < comes.size()) in[static_cast<std::size_t>(link_node[static_cast<std::size_t>(comes[next++])])] = 1; };
    for (std::size_t step = 0; step < N; step++)
      for (;;) {
        poll();
        std::size_t best = N;
        for (std::size_t u = 0; u < N; u++) {
          const int k = net.units[u].front();
          if (run[u] || !in[static_cast<std::size_t>(k)]) continue;
          if (best == N || net.unit_priority[u] > net.unit_priority[best] || (last && net.unit_priority[u] == net.unit_priority[best])) best = u;
        }
        if (best != N) { run[best] = 1; order.push_back(static_cast<long>(best)); break; }
        poll();
      }
    return order;
  };
  const std::vector<long> want = by_hand(false);
  CHECK(want != by_hand(true));                            // (a guard: the rule among equals decides here)
  {
    Timetable             p = timetable();
    wtm::ExtendedFsmCheck check;
    const auto r = wtm::extended_fsm_stage(net, stored0, inflow, 1.0, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, nullptr, &check, nullptr, &p);
    CHECK_FALSE(r.ran_out);
    CHECK(check.unit_order == want);
    CHECK(check.units_held >= static_cast<long>(N));       // (a guard: the scan was held at every turn)
    CHECK(check.units_differ == 0);
  }
  {
    wtm::ExtendedFsmBeside& b = wtm::extended_fsm_beside();
    const bool              was = b.on;
    b.on = false;                                          // (the identity check scans too: off, the call alone is counted)
    Timetable p = timetable();
    (void)wtm::extended_fsm_stage(net, stored0, inflow, 1.0, ramp, nullptr, nullptr, false, nullptr, 0, nullptr, nullptr, nullptr, nullptr, &p);
    b.on = was;
    CHECK(p.asked == static_cast<long>(N));                // once a unit, at the start of the call
    CHECK(p.next == comes.size());                         // (a guard: every record came)
  }
}

TEST_CASE("lake network: what the cells a lake reached evaporated and shed, left to the caller's finish, is what the call finished at once gives") {
  // THE END'S FINISH (wtm::LakeEndPending, 2026-12-26). The model reads what the cells a lake reached evaporated and
  // shed only after a solve, so its calls leave that to a finish (ExtendedFsmSpace::defer_end, extended_fsm_finish),
  // made once on the state the last call left. A call so made answers for the stored water and the lakes at once, and
  // the finish gives every cell's evaporation and shedding as a call that finishes at its end gives them, to the last
  // bit; and it finishes once. Held over the cases of the identity check: merges and splits, standing lakes kept from
  // the call before, and units run one after another. (The identity check, on in every case of this file, also holds
  // each such call finished at once on copies against the frozen extended FSM, and the finish against that.)
  Sharp sharp;
  long calls = 0, left = 0;
  const auto held = [&](const wtm::ExtendedFsm& net, const std::vector<double>& stored0, const std::vector<double>& inflow, const double tau,
                        wtm::LakeStandingMemo* memo_at_once, wtm::LakeStandingMemo* memo_left) {
    const wtm::ExtendedFsmResult at_once = wtm::extended_fsm_stage(net, stored0, inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, memo_at_once);
    wtm::ExtendedFsmSpace sp;
    sp.defer_end = true;
    wtm::ExtendedFsmResult r = wtm::extended_fsm_stage(net, stored0, inflow, tau, ramp, nullptr, nullptr, false, nullptr, 0, memo_left, nullptr, nullptr, &sp);
    CHECK(sp.end.on);
    CHECK(wtm::lake_same_bits(r.stored_end, at_once.stored_end));
    CHECK(r.lake == at_once.lake);
    left += !(wtm::lake_same_bits(r.evaporated, at_once.evaporated) && wtm::lake_same_bits(r.shed, at_once.shed));
    sp.take_back(r);
    CHECK(wtm::extended_fsm_finish(net, sp));
    CHECK_FALSE(sp.end.on);
    CHECK(wtm::lake_same_bits(sp.evaporated, at_once.evaporated));
    CHECK(wtm::lake_same_bits(sp.shed_out, at_once.shed));
    CHECK_FALSE(wtm::extended_fsm_finish(net, sp));      // once
    calls++;
  };
  for (const double ha : {-1.0, 1.4, 2.9, 3.6})
    for (const double hb : {-1.0, 2.0, 3.6})
      for (int k = 0; k <= 20; k += 4) {
        const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, ha, hb, -0.5 + 0.2 * k, k % 2 ? 0.7 : -0.6);
        held(w.net, w.stored0, w.inflow, 5.0, nullptr, nullptr);
        wtm::LakeStandingMemo memo_at_once, memo_left;     // the standing lakes kept, and taken up by the second call
        for (const double q : {0.3, 1.1}) {
          std::vector<double> inflow = w.inflow;
          for (double& v : inflow) v *= q;
          held(w.net, w.stored0, inflow, 1.0, &memo_at_once, &memo_left);
        }
        CHECK(memo_left.taken == 1);
      }
  for (const double q01 : {0.3, 2.6, 4.0}) {
    const Chain w = chain_of_units(q01, 3.0, 2.2, 0.6, 6.8);
    held(w.net, w.stored0, w.inflow, 4.0, nullptr, nullptr);
  }
  CHECK(calls > 50);
  CHECK(left > 0);                                         // (a guard: the calls left something to the finish)
}

TEST_CASE("lake fields left to the finish: a read after an evaluation and before the finish throws") {
  wtm::LeftToFinish f;
  CHECK_NOTHROW(f.read("before any evaluation"));
  f.left();
  CHECK(f.is_left());
  CHECK_THROWS_AS(f.read("between an evaluation and the finish"), std::logic_error);
  f.done();
  CHECK_NOTHROW(f.read("after the finish"));
}

TEST_CASE("the starting water is gathered once a solve: when the solve's mark moves, and kept while it stands") {
  // THE SOLVE'S MARK (src/solve_mark.hpp, 2026-12-26). The model moves the mark at every SNESSolve and asks for the
  // lake cells' starting water at every evaluation; it is gathered at the first evaluation of each solve only.
  // Here: three solves of 4, 1 and 3 evaluations, and the field changes between the solves alone.
  wtm::GatheredOnce   kept;
  long                gathered = 0;
  double              field = 1.0;
  std::vector<double> seen;
  long                mark = 0;
  for (const int evaluations : {4, 1, 3}) {
    mark++;                                                // SNESSolve
    field *= 2.0;                                          // the stage's starting water is another
    for (int e = 0; e < evaluations; e++) {
      kept.refresh(mark, [&](std::vector<double>& v) { v.assign(3, field); gathered++; });
      seen.push_back(kept.values().at(1));
    }
  }
  CHECK(gathered == 3);
  CHECK(kept.gathers() == 3);
  CHECK(seen == std::vector<double>{2, 2, 2, 2, 4, 8, 8, 8});
}

TEST_CASE("lake network: the margin version is the extended FSM of every cell, to the last bit, at every call of these cases") {
  // AN IDENTITY (wtm::extended_fsm_beside; the margin version of the extended FSM, 2026-12-25). Every call of the
  // extended FSM in every case of this file has been made twice: as the extended FSM is, on arrays spoiled to
  // not-a-number first, and as it was before the margin version (src/extended_fsm_all_cells.hpp, frozen), and held
  // against it to the last bit: every cell's stored water, evaporation, shedding and lake; every lake; the counts
  // and the water dropped; whether the standing lakes kept were taken up; and every record handed to another part.
  // And the margin version's own objects: every cell the extended FSM did not make has its own answer, in the
  // frozen extended FSM too; every cell the frozen extended FSM changed from its start, the extended FSM made; and a
  // lake's cells under water are its first grounds. A difference throws in the case it happens in.
  // This case runs the extended FSM on the landscapes once more, so that it holds by itself, among them with the
  // standing lakes kept from a call before and in two parts with the overflow handed across, and says what was held.
  wtm::ExtendedFsmBeside& b = wtm::extended_fsm_beside();
  REQUIRE(b.on);
  REQUIRE(b.strict);
  const long calls0 = b.n.calls;
  Sharp sharp;
  for (const double ha : {-1.0, 1.4, 2.9, 3.6})
    for (const double hb : {-1.0, 2.0, 3.6})
      for (int k = 0; k <= 20; k++) {
        const Two w = two_basins({0.0, 1.0, 2.0, 3.0, 4.5}, {0.5, 1.5, 2.5, 4.0}, 3.0, 5.0, ha, hb, -0.5 + 0.2 * k, k % 2 ? 0.7 : -0.6);
        for (const bool together : {false, true}) (void)wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 5.0, ramp, nullptr, nullptr, together);
        wtm::LakeStandingMemo memo;                         // the standing lakes kept, and taken up by the second call
        for (const double q : {0.3, 1.1}) {
          std::vector<double> inflow = w.inflow;
          for (double& v : inflow) v *= q;
          (void)wtm::extended_fsm_stage(w.net, w.stored0, inflow, 1.0, ramp, nullptr, nullptr, false, nullptr, 0, &memo);
        }
        CHECK(memo.taken == 1);
      }
  for (int k = 0; k <= 40; k++) {
    std::vector<double> stored0, inflow;
    const wtm::ExtendedFsm net = minneopa_saddle::network(k / 40.0, stored0, inflow);
    (void)wtm::extended_fsm_stage(net, stored0, inflow, minneopa_saddle::TAU, wtm::LineRamp{8.0});
  }
  for (const double q01 : {0.3, 2.6, 4.0})
    for (const bool together : {false, true}) {
      const Chain w = chain_of_units(q01, 3.0, 2.2, 0.6, 6.8);
      (void)wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 4.0, ramp, nullptr, nullptr, together);
    }
  for (int k = 0; k <= 10; k++) {
    const Row w = three_in_a_row(-0.04 * k);
    (void)wtm::extended_fsm_stage(w.net, w.stored0, w.inflow, 0.5, ramp);
    const Foot f = foot_of_a_chain(0.1 * k);
    (void)wtm::extended_fsm_stage(f.net, f.stored0, f.inflow, 1.0, ramp);
    const Confluence P = confluence_above_a_chain(0.1 * k, 1), Q = confluence_above_a_chain(0.1 * k, 2);
    const int levels = 5;
    std::vector<std::vector<wtm::LakeFar>> kept(levels);
    const wtm::LakeExchange from_P = [&](const int level, std::vector<wtm::LakeFar>& sent) {
      for (auto& a : sent) kept[level].push_back(std::move(a));
      return std::vector<wtm::LakeFar>{};
    };
    const wtm::LakeExchange to_Q = [&](const int level, std::vector<wtm::LakeFar>&) {
      std::vector<wtm::LakeFar> in;
      for (auto& a : kept[level]) in.push_back({0, a.sent});
      return in;
    };
    (void)wtm::extended_fsm_stage(P.net, P.stored0, P.inflow, 1.0, ramp, nullptr, nullptr, false, &from_P, levels);
    (void)wtm::extended_fsm_stage(Q.net, Q.stored0, Q.inflow, 1.0, ramp, nullptr, nullptr, false, &to_Q, levels);
  }
  b.report(stderr);
  CHECK(b.n.calls - calls0 > 1000);
  CHECK(b.n.differ == 0);
  CHECK(b.n.cells_differ == 0);
  CHECK(b.n.sends_differ == 0);
  CHECK(b.n.own_differ == 0);                              // every cell the extended FSM did not make has its own answer, in the frozen one too
  CHECK(b.n.changed_unmade == 0);                          // and every cell the frozen extended FSM changed, the extended FSM made
  CHECK(b.n.outside_prefix == 0);                          // a lake's cells under water are its first grounds (F4)
  CHECK(b.n.f1 == 0);                                      // no stage mark stood while the starting water changed (F1)
  CHECK(b.n.standing_unlike == 0);                         // every cell under the standing water is as its flag makes it
  CHECK(b.n.opened > 0);                                   // guards: the calls made cells, and left cells unmade; standing lakes were taken up
  CHECK(b.n.opened < b.n.cells);
  CHECK(b.n.wet > 0);
  CHECK(b.n.taken > 0);
}
