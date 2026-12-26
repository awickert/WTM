// Unit tests for stage 0 of the extended FillSpillMerge (src/fsm_on_cells.hpp;
// benchmark/EXTENDED_FSM_DESIGN.md, sections 8 and 9).
//
// A. THE SUBSET TEST. With every vertical term zero and all the water arriving at once, the
//    extended algorithm must write the table the current dh::FillSpillMerge writes, cell by cell,
//    and send the same water to the ocean. Checked on hand-made profiles (one pit; two pits; a
//    chain of three basins; nested basins) and on random rough terrain with random water, standing
//    water and empty pore space.
// B. THE TREE WITH LOSSES, on profiles small enough to work by hand: fill, spill, a neighbor fed by
//    overflow, merge, a lake that stays split, a chain of three lakes, and a chain that stalls
//    because the middle lake evaporates all it receives. Each closes its books.
// C. THE WALK STILL FINISHES IN ONE PASS WITH LOSSES. The design note left this unverified. On
//    random terrain with losses: every node is evaluated once, every lake's books close, more water
//    never lowers a water table, and the result, with its losses taken out, is a state the current
//    FillSpillMerge leaves as it is.
// Also: the node solve without a sill gives what src/lake_evaporation.hpp's solve_lake_level gives.
//
// Pure serial logic; compiled into test_dmda.x. doctest's main lives in test_dmda_gather.cpp.

#include "doctest.h"

#include "ArrayPack.hpp"
#include "raster_arrays.hpp"
#include "fsm_on_cells.hpp"
#include "fill_spill_merge.hpp"
#include "lake_evaporation.hpp"
#include "parameters.hpp"

#include <cstdio>
#include <random>
#include <memory>
#include <set>
#include <vector>

namespace rd   = richdem;
namespace dh   = richdem::dephier;
namespace xfsm = wtm::xfsm;

namespace {

// A grid with the current FillSpillMerge's arrays and the extended algorithm's plain ones side by
// side. Column x = 0 is ocean unless `ring` is set, in which case the whole border is.
struct Grid {
  int                                W, H;
  Parameters                         params;
  std::unique_ptr<ArrayPack>         pack;
  std::unique_ptr<wtm::RasterArrays> rasters;
  wtm::RasterArrays&                 arp;   // the pack's fields, by (x, y)
  dh::DepressionHierarchy<float>     deps;
  std::vector<double>                z, area, por, w0, arriving, evap_wet, evap_dry, to_ground;

  static std::unique_ptr<ArrayPack> make_pack(const int W, const int H, const double cell_area) {
    auto p                 = std::make_unique<ArrayPack>();
    p->frame.columns       = W;
    p->frame.rows          = H;
    p->topo                = rd::Array2D<float>(W, H, 0.0f);
    p->porosity            = rd::Array2D<float>(W, H, 0.25f);
    p->wtd                 = rd::Array2D<double>(W, H, 0.0);
    p->runoff              = rd::Array2D<double>(W, H, 0.0);
    p->infiltration_array  = rd::Array2D<double>(W, H, 0.0);
    p->label               = rd::Array2D<dh::dh_label_t>(W, H, dh::NO_DEP);
    p->final_label         = rd::Array2D<dh::dh_label_t>(W, H, dh::NO_DEP);
    p->flowdirs            = rd::Array2D<rd::flowdir_t>(W, H, rd::NO_FLOW);
    p->cell_area           = std::vector<double>(H, cell_area);
    p->cellsize_e_w_metres = std::vector<double>(H, 1000.0);
    return p;
  }

  Grid(const int W_, const int H_, const double cell_area, const bool ring = false)
      : W(W_), H(H_), pack(make_pack(W_, H_, cell_area)), rasters(std::make_unique<wtm::RasterArrays>(*pack)), arp(*rasters) {
    params.infiltration_on     = false;
    params.cellsize_n_s_metres = 1000.0;
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++)
        if (x == 0 || (ring && (x == W - 1 || y == 0 || y == H - 1))) {
          arp.label(x, y) = dh::OCEAN;
          arp.topo(x, y)  = -10.0f;
        }
    const std::size_t n = static_cast<std::size_t>(W) * H;
    z.assign(n, 0.0); area.assign(n, cell_area); por.assign(n, 0.25);
    w0.assign(n, 0.0); arriving.assign(n, 0.0);
    evap_wet.assign(n, 0.0); evap_dry.assign(n, 0.0); to_ground.assign(n, 0.0);
  }

  std::size_t idx(const int x, const int y) const { return static_cast<std::size_t>(y) * W + x; }

  // Build the hierarchy from arp.topo, arp.porosity and arp.cell_area, and copy them to the plain
  // arrays exactly as FillSpillMerge will read them.
  void build() {
    deps = dh::GetDepressionHierarchy<float, rd::Topology::D8>(
        arp.topo, arp.cell_area, arp.label, arp.final_label, arp.flowdirs);
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        z[idx(x, y)]    = static_cast<double>(arp.topo(x, y));
        por[idx(x, y)]  = static_cast<double>(arp.porosity(x, y));
        area[idx(x, y)] = arp.cell_area[y];
      }
  }

  xfsm::CellInputs inputs(const bool losses) const {
    xfsm::CellInputs in;
    in.n = z.size();
    in.z = z.data(); in.area = area.data(); in.porosity = por.data();
    in.w = w0.data(); in.arriving = arriving.data();
    if (losses) { in.evap_wet = evap_wet.data(); in.evap_dry = evap_dry.data(); in.to_ground = to_ground.data(); }
    return in;
  }

  // The current FillSpillMerge on a given table and runoff. Returns the table; `ocean` is what it
  // sent to the sea.
  std::vector<double> reference(const std::vector<double>& w, const std::vector<double>& runoff, double& ocean) {
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        arp.wtd(x, y)    = w[idx(x, y)];
        arp.runoff(x, y) = runoff[idx(x, y)];
      }
    arp.total_loss_to_ocean = 0.0;
    dh::FillSpillMerge(params, deps, arp);
    ocean = arp.total_loss_to_ocean;
    std::vector<double> out(z.size());
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) out[idx(x, y)] = arp.wtd(x, y);
    return out;
  }

  // Water in the sharp count, summed over the grid (m^3).
  double volume(const std::vector<double>& w) const {
    double v = 0.0;
    for (std::size_t k = 0; k < w.size(); k++) v += (w[k] > 0.0 ? w[k] : por[k] * w[k]) * area[k];
    return v;
  }
};

struct Gap {
  double table = 0.0;   // largest |difference| in the water table over all cells (m)
  double ocean = 0.0;   // |difference| in the ocean loss, relative to the water handed in
};

// Run both algorithms with zero losses on g's w0 and arriving, and return how far apart they are.
Gap subset_gap(Grid& g) {
  const auto   res = xfsm::extended_fill_spill_merge(g.deps, g.inputs(false));
  double       ocean_ref = 0.0;
  const auto   ref = g.reference(g.w0, g.arriving, ocean_ref);
  Gap          gap;
  double       handed = 0.0;
  for (std::size_t k = 0; k < ref.size(); k++) {
    gap.table = std::max(gap.table, std::abs(res.w[k] - ref[k]));
    handed   += (std::max(g.w0[k], 0.0) + g.arriving[k]) * g.area[k];
  }
  gap.ocean = std::abs(res.ocean - ocean_ref) / std::max(handed, 1.0);
  return gap;
}

// A profile along x, tilted slightly along y so that no two cells share an elevation (the current
// FillSpillMerge fills pore space of equal-elevation cells one at a time in its traversal order,
// which no other algorithm can be asked to reproduce; see the "ties" test).
Grid tilted_profile(const std::vector<double>& prof, const int H = 4, const double cell_area = 1.0e6) {
  Grid g(static_cast<int>(prof.size()), H, cell_area);
  for (int y = 0; y < H; y++)
    for (int x = 1; x < g.W; x++) g.arp.topo(x, y) = static_cast<float>(prof[x] + 0.01 * y);
  return g;
}

// The same profile with every row alike and no pore space to fill: numbers one can work by hand.
// Two rows of half-unit cells, so that each column has unit area.
Grid flat_profile(const std::vector<double>& prof) {
  Grid g(static_cast<int>(prof.size()), 2, 0.5);
  for (int y = 0; y < 2; y++)
    for (int x = 1; x < g.W; x++) g.arp.topo(x, y) = static_cast<float>(prof[x]);
  g.build();
  return g;
}

// Set a per-column value on both rows.
void set_column(const Grid& g, std::vector<double>& field, const int x, const double value) {
  for (int y = 0; y < g.H; y++) field[g.idx(x, y)] = value;
}

// Hand water to a column: `volume` m^3 in all, spread over its cells.
void pour(Grid& g, const int x, const double volume) {
  for (int y = 0; y < g.H; y++) g.arriving[g.idx(x, y)] += volume / g.H / g.area[g.idx(x, y)];
}

// The lake a cell is in: the depression whose books cover it.
const xfsm::DepressionBooks* lake_at(const Grid& g, const xfsm::Result& res, const int x) {
  // The leaf the column's cell drains to, then up while merged.
  dh::dh_label_t d = dh::OCEAN;
  for (std::size_t dd = 1; dd < g.deps.size(); dd++)
    for (const auto c : g.deps[dd].my_cells)
      if (c == g.idx(x, 0)) d = static_cast<dh::dh_label_t>(dd);
  REQUIRE(d != dh::OCEAN);
  while (res.dep[d].state == xfsm::NodeState::MERGED_INTO_PARENT) d = g.deps[d].parent;
  return &res.dep[d];
}

double books_gap(const xfsm::DepressionBooks& b) {
  return b.inflow + b.from_upstream - (b.held + b.soaked + b.up + b.down + b.overflow);
}

// Every lake's books, and the grid's: what arrived and what stood at the start equals what stands
// and is soaked at the end plus what went up, down and to the ocean. Returns the largest gap,
// relative to the water handed in.
double worst_books_gap(const Grid& g, const xfsm::Result& res) {
  double handed = 0.0, up = 0.0, down = 0.0, worst = 0.0;
  for (std::size_t k = 0; k < g.z.size(); k++) handed += (std::max(g.w0[k], 0.0) + g.arriving[k]) * g.area[k];
  const double scale = std::max(handed, 1.0);
  for (const auto& b : res.dep) {
    if (b.state == xfsm::NodeState::UNUSED || b.state == xfsm::NodeState::MERGED_INTO_PARENT) continue;
    worst = std::max(worst, std::abs(books_gap(b)) / scale);
    up += b.up; down += b.down;
  }
  // The grid: the change in the table (sharp count) is what arrived less ocean, up and down.
  double arrived = 0.0, placed = 0.0;
  for (std::size_t k = 0; k < g.z.size(); k++) {
    arrived += g.arriving[k] * g.area[k];
    placed  += res.placed[k] * g.area[k];
  }
  worst = std::max(worst, std::abs(placed - (arrived - res.ocean - up - down)) / scale);
  worst = std::max(worst, std::abs((g.volume(res.w) - g.volume(g.w0)) - placed) / scale);
  return worst;
}

// Profiles. x = 0 is the ocean.
//   ONE_PIT:   a pit at x=3 (2 m) behind a rim at x=2 (5 m); ground rising to the east.
//   TWO_PITS:  pits at x=3 (2 m) and x=5 (1.5 m), a sill between them at x=4 (4 m), the rim to the
//              ocean at x=2 (6 m).
//   STAIRCASE: three basins stepping down to the ocean. A at x=7 (8 m) spills over x=6 (10 m) into
//              B at x=5 (5 m), which spills over x=4 (7 m) into C at x=3 (2 m), which spills over
//              x=2 (4 m) into the ocean.
//   NESTED:    two pairs of pits (sills at 4 m and 5 m) joined over a sill at 6 m, behind a rim at 9 m.
const std::vector<double> ONE_PIT   = {-10, 1, 5, 2, 3, 6, 7, 8, 9};
const std::vector<double> TWO_PITS  = {-10, 1, 6, 2, 4, 1.5, 7, 8, 9};
const std::vector<double> STAIRCASE = {-10, 1, 4, 2, 7, 5, 10, 8, 12, 13};
const std::vector<double> NESTED    = {-10, 1, 9, 2, 4, 3, 6, 1.5, 5, 2.5, 8, 10};

// Largest gaps seen by the subset tests, printed once at the end for the record.
double g_worst_table = 0.0, g_worst_ocean = 0.0;
int    g_cases = 0, g_grids = 0;

void record(const Gap& gap) {
  g_worst_table = std::max(g_worst_table, gap.table);
  g_worst_ocean = std::max(g_worst_ocean, gap.ocean);
  g_cases++;
}

// The bound of the subset test, from running it: the largest difference seen is of the order of
// 1e-14 m on tables of a few meters, which is round-off in "level = volume / area". The bound sits
// well above that and far below anything a different algorithm would give.
constexpr double TABLE_TOL = 1.0e-11;   // m
constexpr double OCEAN_TOL = 1.0e-13;   // relative to the water handed in

// Dry out the ground in a fixed pattern so that pore space has to be filled on the way.
void unsaturate(Grid& g, const double depth) {
  for (int y = 0; y < g.H; y++)
    for (int x = 1; x < g.W; x++) g.w0[g.idx(x, y)] = -depth * ((x * 7 + y * 3) % 5) / 4.0;
}

void subset_on_profile(const std::vector<double>& prof, const char* name) {
  // From a trickle to far more than the terrain holds; on saturated and on dry ground; arriving
  // on the eastern slope, and as standing water left all over the grid.
  for (const double dry : {0.0, 1.5})
    for (const double amount : {0.05, 0.4, 1.0, 2.5, 6.0, 15.0, 40.0, 120.0}) {
      Grid g = tilted_profile(prof);
      g.build();
      unsaturate(g, dry);
      for (int y = 0; y < g.H; y++) {
        g.arriving[g.idx(g.W - 1, y)] = amount;
        g.arriving[g.idx(g.W - 2, y)] = 0.3 * amount;
        g.w0[g.idx(3, y)]             = 0.1 * amount;   // standing water in the western pit
        if (g.W > 7) g.w0[g.idx(7, y)] = 0.2 * amount;
      }
      const Gap gap = subset_gap(g);
      record(gap);
      INFO(name << " dry=" << dry << " amount=" << amount);
      CHECK(gap.table <= TABLE_TOL);
      CHECK(gap.ocean <= OCEAN_TOL);
    }
  g_grids++;
}

// Random rough terrain inside a ring of ocean, with no two cells at the same elevation.
Grid random_terrain(std::mt19937_64& rng, const int W, const int H, const bool smooth) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  Grid g(W, H, 1.0e6, true);
  // Row areas differ, as on a latitude-longitude grid.
  for (int y = 0; y < H; y++) g.arp.cell_area[y] = 1.0e6 * (1.0 + 0.04 * y);
  const double kx = 2.0 * M_PI * (1.0 + 2.0 * U(rng)) / W, ky = 2.0 * M_PI * (1.0 + 2.0 * U(rng)) / H;
  const double px = 6.0 * U(rng), py = 6.0 * U(rng);
  std::set<float> used;
  for (int y = 1; y < H - 1; y++)
    for (int x = 1; x < W - 1; x++) {
      float v;
      do {
        double e = 10.0 * U(rng);
        if (smooth) e = 5.0 + 3.0 * std::sin(kx * x + px) * std::sin(ky * y + py) + 1.5 * U(rng);
        v = static_cast<float>(e);
      } while (!used.insert(v).second);
      g.arp.topo(x, y)     = v;
      g.arp.porosity(x, y) = static_cast<float>(0.1 + 0.4 * U(rng));
    }
  g.build();
  return g;
}

// Random water: standing water on some cells, empty pore space under others, runoff arriving on
// half of them. `scale` sets how wet the case is.
void random_water(Grid& g, std::mt19937_64& rng, const double scale) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  for (std::size_t k = 0; k < g.z.size(); k++) {
    const double r = U(rng);
    g.w0[k]        = r < 0.2 ? scale * U(rng) : (r < 0.6 ? -2.0 * U(rng) : 0.0);
    g.arriving[k]  = U(rng) < 0.5 ? scale * U(rng) : 0.0;
  }
}

// Random losses: evaporation under water and dry, and a downward term on some cells.
void random_losses(Grid& g, std::mt19937_64& rng, const double scale) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  for (std::size_t k = 0; k < g.z.size(); k++) {
    g.evap_wet[k]  = scale * (0.2 + U(rng));
    g.evap_dry[k]  = 0.1 * scale * U(rng);
    g.to_ground[k] = U(rng) < 0.3 ? scale * U(rng) : 0.0;
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// The node solve
// ---------------------------------------------------------------------------------------------

TEST_CASE("node solve: without a sill it is solve_lake_level") {
  // Random lakes, with ties in elevation and with pore space. The lake equation charges the land
  // rate to the lake on every cell; the node solve is given the same as its `dry` loss.
  std::mt19937_64                        rng(20261218);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int                                    compared = 0, short_of_dry = 0;
  double                                 worst = 0.0;
  for (int trial = 0; trial < 2000; trial++) {
    const int                   n = 1 + static_cast<int>(8 * U(rng));
    std::vector<wtm::LakeCell>  lake;
    std::vector<xfsm::NodeCell> node;
    double                      budget = 0.0;
    for (int c = 0; c < n; c++) {
      const double z    = std::floor(6.0 * U(rng)) * 0.5;   // steps of half a meter: ties are common
      const double a    = 0.5 + U(rng);
      const double land = 0.2 * U(rng);
      const double open = land + 0.1 + U(rng);
      const double b    = 3.0 * U(rng);
      const double def  = U(rng) < 0.4 ? 0.5 * U(rng) : 0.0;
      lake.push_back({static_cast<std::size_t>(c), z, a, open, land, b, def});
      node.push_back({static_cast<std::size_t>(c), z, a, open, land, def});
      budget += b * a;
    }
    std::vector<double> rate, wet_frac, pore_frac;
    std::vector<char>   state;
    const auto lsol = wtm::solve_lake_level(lake, rate, state);
    const auto nsol = xfsm::solve_node_level(node, budget, std::numeric_limits<double>::infinity(), wet_frac, pore_frac);
    // Compare by cell id: the two sorts may order equal elevations differently.
    std::vector<double> lrate(n), nrate(n);
    for (int c = 0; c < n; c++) {
      lrate[lake[c].k] = rate[c];
      nrate[node[c].k] = node[c].dry + wet_frac[c] * (node[c].wet - node[c].dry);
    }
    for (int c = 0; c < n; c++) worst = std::max(worst, std::abs(lrate[c] - nrate[c]));
    if (lsol.n_wet + lsol.n_partial > 0) {
      worst = std::max(worst, std::abs(lsol.level - nsol.level));
      CHECK(nsol.n_wet == lsol.n_wet);
    }
    compared++;
    // The node solve's own books: budget = held + soaked + loss. A lake that is charged more for
    // its dry cells than it has water cannot close them (neither solve can), so those are counted.
    double dry_all = 0.0;
    for (const auto& c : node) dry_all += c.dry * c.area;
    if (budget >= dry_all) CHECK(nsol.held + nsol.soaked + nsol.loss == doctest::Approx(budget).epsilon(1e-12));
    else short_of_dry++;
  }
  CHECK(compared == 2000);
  CHECK(short_of_dry < 20);
  CHECK(worst <= 1.0e-12);
}

TEST_CASE("node solve: a sill caps the level and returns the overflow") {
  // Three unit cells at 0, 1 and 2 m; wet loss 0.5 each; sill at 3 m. Full: standing 3+2+1 = 6,
  // loss 1.5, so a full node takes 7.5. Budget 10 -> level 3, overflow 2.5.
  std::vector<xfsm::NodeCell> cells;
  for (int k = 0; k < 3; k++) cells.push_back({static_cast<std::size_t>(k), static_cast<double>(k), 1.0, 0.5, 0.0, 0.0});
  std::vector<double> wf, pf;
  auto sol = xfsm::solve_node_level(cells, 10.0, 3.0, wf, pf);
  CHECK(sol.at_sill);
  CHECK(sol.level == doctest::Approx(3.0));
  CHECK(sol.overflow == doctest::Approx(2.5));
  CHECK(sol.held == doctest::Approx(6.0));
  CHECK(sol.loss == doctest::Approx(1.5));
  // Budget 7.0, just short of full: 3h - 3 + 1.5 = 7 -> h = 2.8333, nothing leaves.
  sol = xfsm::solve_node_level(cells, 7.0, 3.0, wf, pf);
  CHECK_FALSE(sol.at_sill);
  CHECK(sol.overflow == 0.0);
  CHECK(sol.level == doctest::Approx(8.5 / 3.0));
  // A cell above the sill can never be under water, however much arrives: sill at 1.5 m, so the
  // top cell stays dry. Full: standing 1.5 + 0.5 = 2, loss 1.0 -> takes 3; budget 10 -> overflow 7.
  sol = xfsm::solve_node_level(cells, 10.0, 1.5, wf, pf);
  CHECK(sol.at_sill);
  CHECK(sol.n_wet == 2);
  CHECK(sol.overflow == doctest::Approx(7.0));
  CHECK(wf[2] == 0.0);
}

TEST_CASE("node solve: pore space is filled only where the level reaches, and in part on the last cell") {
  // Cells at 0, 1 and 2 m, unit area, no losses. Empty pore space 0.4 m of water under each.
  // Budget 0.3: not enough for the bottom cell's pore space. Level ON it, 0.75 of its space filled.
  std::vector<xfsm::NodeCell> cells;
  for (int k = 0; k < 3; k++) cells.push_back({static_cast<std::size_t>(k), static_cast<double>(k), 1.0, 0.0, 0.0, 0.4});
  std::vector<double> wf, pf;
  auto sol = xfsm::solve_node_level(cells, 0.3, 1.0e30, wf, pf);
  CHECK(sol.level == doctest::Approx(0.0));
  CHECK(sol.n_wet == 0);
  CHECK(pf[0] == doctest::Approx(0.75));
  CHECK(pf[1] == 0.0);
  CHECK(sol.soaked == doctest::Approx(0.3));
  // Budget 1.6: bottom pore space 0.4, 1 m of standing water up to the second cell, and 0.2 of the
  // second cell's 0.4. Level ON the second cell; the third is untouched.
  sol = xfsm::solve_node_level(cells, 1.6, 1.0e30, wf, pf);
  CHECK(sol.level == doctest::Approx(1.0));
  CHECK(sol.n_wet == 1);
  CHECK(pf[0] == 1.0);
  CHECK(pf[1] == doctest::Approx(0.5));
  CHECK(pf[2] == 0.0);
  CHECK(sol.held == doctest::Approx(1.0));
  CHECK(sol.soaked == doctest::Approx(0.6));
  // Budget 2.4: both lower pore spaces (0.8) and 1.6 standing on two cells: 2h - 1 = 1.6, h = 1.3.
  sol = xfsm::solve_node_level(cells, 2.4, 1.0e30, wf, pf);
  CHECK(sol.level == doctest::Approx(1.3));
  CHECK(sol.n_wet == 2);
  CHECK(sol.soaked == doctest::Approx(0.8));
}

// ---------------------------------------------------------------------------------------------
// A. The subset test
// ---------------------------------------------------------------------------------------------

TEST_CASE("subset: one pit") { subset_on_profile(ONE_PIT, "one pit"); }

TEST_CASE("subset: two pits, from a dry sill to one merged lake to the ocean") {
  subset_on_profile(TWO_PITS, "two pits");
  // The three regimes the name promises are really met.
  int split = 0, merged = 0, spilled = 0;
  for (const double amount : {0.05, 0.4, 1.0, 2.5, 6.0, 15.0, 40.0, 120.0}) {
    Grid g = tilted_profile(TWO_PITS);
    g.build();
    for (int y = 0; y < g.H; y++) g.arriving[g.idx(g.W - 1, y)] = amount;
    const auto res = xfsm::extended_fill_spill_merge(g.deps, g.inputs(false));
    bool       any_merged = false;
    for (const auto& b : res.dep) any_merged = any_merged || b.state == xfsm::NodeState::MERGED_INTO_PARENT;
    if (any_merged) merged++; else split++;
    if (res.ocean > 0.0) spilled++;
  }
  CHECK(split > 0);
  CHECK(merged > 0);
  CHECK(spilled > 0);
}

TEST_CASE("subset: rows alike, so that whole columns tie in elevation, on saturated ground") {
  // With no pore space to fill, cells at the same elevation cannot differ, and the two algorithms
  // must agree here too. (With pore space they differ by choice: see the "ties" test.) Flats also
  // make dephier list a cell more than once in a leaf, which the extended algorithm has to ignore.
  for (const auto* prof : {&ONE_PIT, &TWO_PITS, &STAIRCASE, &NESTED})
    for (const double amount : {0.05, 0.4, 1.0, 2.5, 6.0, 15.0, 40.0, 120.0}) {
      Grid g(static_cast<int>(prof->size()), 4, 1.0e6);
      for (int y = 0; y < g.H; y++)
        for (int x = 1; x < g.W; x++) g.arp.topo(x, y) = static_cast<float>((*prof)[x]);
      g.build();
      for (int y = 0; y < g.H; y++) {
        g.arriving[g.idx(g.W - 1, y)] = amount;
        g.w0[g.idx(3, y)]             = 0.1 * amount;
      }
      const Gap gap = subset_gap(g);
      record(gap);
      INFO("profile of " << prof->size() << " columns, amount=" << amount);
      CHECK(gap.table <= TABLE_TOL);
      CHECK(gap.ocean <= OCEAN_TOL);
    }
  g_grids += 4;

  // The reason each cell is taken once: in a flat, dephier lists a cell in my_cells more than once.
  Grid g(static_cast<int>(ONE_PIT.size()), 4, 1.0e6);
  for (int y = 0; y < g.H; y++)
    for (int x = 1; x < g.W; x++) g.arp.topo(x, y) = static_cast<float>(ONE_PIT[x]);
  g.build();
  std::size_t listed = 0;
  std::set<dh::flat_c_idx> distinct;
  for (std::size_t d = 1; d < g.deps.size(); d++)
    for (const auto c : g.deps[d].my_cells) { listed++; distinct.insert(c); }
  CHECK(listed > distinct.size());
}

TEST_CASE("subset: a chain of three basins that spills down to the ocean") { subset_on_profile(STAIRCASE, "staircase"); }

TEST_CASE("subset: nested depressions") { subset_on_profile(NESTED, "nested"); }

TEST_CASE("subset: random rough terrain with random water") {
  std::mt19937_64 rng(4701);
  int             with_merge = 0, with_ocean = 0, with_soak = 0;
  for (int t = 0; t < 60; t++) {
    Grid g = random_terrain(rng, 14 + t % 9, 11 + t % 7, t % 2 == 1);
    for (const double scale : {0.02, 0.2, 1.0, 4.0}) {
      random_water(g, rng, scale);
      const Gap gap = subset_gap(g);
      record(gap);
      INFO("terrain " << t << " scale " << scale);
      CHECK(gap.table <= TABLE_TOL);
      CHECK(gap.ocean <= OCEAN_TOL);
      const auto res = xfsm::extended_fill_spill_merge(g.deps, g.inputs(false));
      for (const auto& b : res.dep) {
        if (b.state == xfsm::NodeState::MERGED_INTO_PARENT) { with_merge++; break; }
      }
      for (const auto& b : res.dep) {
        if (b.soaked > 0.0) { with_soak++; break; }
      }
      if (res.ocean > 0.0) with_ocean++;
      CHECK(worst_books_gap(g, res) <= 1.0e-12);
    }
    g_grids++;
  }
  // The cases really cover merging, spilling to the ocean and filling pore space.
  CHECK(with_merge > 20);
  CHECK(with_ocean > 20);
  CHECK(with_soak > 20);
  std::printf("[fsm_on_cells] subset test: %d cases on %d grids; largest table difference %.3e m; "
              "largest ocean difference %.3e of the water handed in\n",
              g_cases, g_grids, g_worst_table, g_worst_ocean);
}

TEST_CASE("subset: ties. Pore space at equal elevation is shared, where FillSpillMerge fills one cell at a time") {
  // The one place where the two differ, by choice. Five cells of a trench at the same elevation,
  // 4 m of dry ground under each, and half the water needed to saturate them. The current
  // FillSpillMerge saturates cells one at a time in its traversal order, so some end at the
  // surface and some untouched (src/test_fsm_water_ledger.cpp records this as behavior, "not
  // endorsed"). The node solve has no order among equal cells: each gets the same share.
  // Both conserve the water.
  Grid g(9, 5, 1.0e6);
  const double prof[9] = {-10.0, 1.0, 5.0, 2.0, 6.0, 7.0, 8.0, 9.0, 10.0};
  for (int y = 0; y < 5; y++)
    for (int x = 1; x < 9; x++) g.arp.topo(x, y) = static_cast<float>(prof[x]);
  g.build();
  for (int y = 0; y < 5; y++) g.w0[g.idx(3, y)] = -4.0;
  g.arriving[g.idx(7, 2)] = 2.5;   // half of the trench's 5 x (4 m x 0.25) of pore space
  const auto res = xfsm::extended_fill_spill_merge(g.deps, g.inputs(false));
  double     ocean = 0.0;
  const auto ref   = g.reference(g.w0, g.arriving, ocean);
  for (int y = 0; y < 5; y++) CHECK(res.w[g.idx(3, y)] == doctest::Approx(-2.0));
  CHECK(g.volume(res.w) == doctest::Approx(g.volume(ref)).epsilon(1e-12));
  int at_surface = 0;
  for (int y = 0; y < 5; y++) at_surface += ref[g.idx(3, y)] == doctest::Approx(0.0) ? 1 : 0;
  CHECK(at_surface > 0);   // the reference really did fill cell by cell
}

// ---------------------------------------------------------------------------------------------
// B. The tree with losses, by hand
// ---------------------------------------------------------------------------------------------

TEST_CASE("losses: fill. A level between two elevations, and a level that sits on one") {
  // ONE_PIT. Below the sill at 5 m the basin has two columns of unit area: x=3 at 2 m and x=4 at 3 m.
  // Under water a column loses 0.5 over the step; dry, 0.1 (reported only, not the lake's).
  Grid g = flat_profile(ONE_PIT);
  for (int x = 1; x < g.W; x++) { set_column(g, g.evap_wet, x, 0.5); set_column(g, g.evap_dry, x, 0.1); }

  // 3.0 m^3 arrive. Both columns wet: (h-2) + (h-3) + 2 x 0.5 = 3 -> h = 3.5.
  pour(g, 6, 3.0);
  auto res = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
  const auto* lake = lake_at(g, res, 3);
  CHECK(lake->state == xfsm::NodeState::PARTLY_FULL);
  CHECK(lake->level == doctest::Approx(3.5));
  CHECK(lake->held == doctest::Approx(2.0));
  CHECK(lake->up == doctest::Approx(1.0));
  CHECK(lake->overflow == 0.0);
  CHECK(res.w[g.idx(3, 0)] == doctest::Approx(1.5));
  CHECK(res.w[g.idx(4, 1)] == doctest::Approx(0.5));
  CHECK(res.evap[g.idx(4, 0)] == doctest::Approx(0.5));
  CHECK(res.evap[g.idx(6, 0)] == doctest::Approx(0.1));   // a dry cell keeps the dry rate
  CHECK(std::abs(books_gap(*lake)) <= 1e-12);
  CHECK(worst_books_gap(g, res) <= 1e-12);

  // 1.8 m^3 arrive. With x=4 wet: 2h - 5 + 1 = 1.8 -> h = 2.9, below x=4. With it dry:
  // (h-2) + 0.5 = 1.8 -> h = 3.3, above it. So the level sits ON x=4 at 3 m: 1.0 standing on x=3,
  // 0.5 evaporated there, and the remaining 0.3 is what x=4 can evaporate as open water: 0.6 of
  // the step. Its evaporation is 0.6 x 0.5 + 0.4 x 0.1 = 0.34.
  std::fill(g.arriving.begin(), g.arriving.end(), 0.0);
  pour(g, 6, 1.8);
  res  = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
  lake = lake_at(g, res, 3);
  CHECK(lake->level == doctest::Approx(3.0));
  CHECK(lake->held == doctest::Approx(1.0));
  CHECK(lake->up == doctest::Approx(0.8));
  CHECK(res.w[g.idx(4, 0)] == doctest::Approx(0.0));
  CHECK(res.evap[g.idx(4, 0)] == doctest::Approx(0.34));
  CHECK(res.evap[g.idx(3, 0)] == doctest::Approx(0.5));
  CHECK(std::abs(books_gap(*lake)) <= 1e-12);
  CHECK(worst_books_gap(g, res) <= 1e-12);
}

TEST_CASE("losses: spill. A full lake keeps what a full lake holds and loses; the rest goes on") {
  // ONE_PIT, 10 m^3. Full: standing (5-2) + (5-3) = 5, losses 2 x 0.5 = 1. The other 4 cross the
  // sill at 5 m into the ocean.
  Grid g = flat_profile(ONE_PIT);
  for (int x = 1; x < g.W; x++) set_column(g, g.evap_wet, x, 0.5);
  pour(g, 6, 10.0);
  const auto  res  = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
  const auto* lake = lake_at(g, res, 3);
  CHECK(lake->state == xfsm::NodeState::AT_SILL);
  CHECK(lake->level == doctest::Approx(5.0));
  CHECK(lake->inflow == doctest::Approx(10.0));
  CHECK(lake->held == doctest::Approx(5.0));
  CHECK(lake->up == doctest::Approx(1.0));
  CHECK(lake->overflow == doctest::Approx(4.0));
  CHECK(lake->overflow_to == dh::OCEAN);
  CHECK(res.ocean == doctest::Approx(4.0));
  CHECK(std::abs(books_gap(*lake)) <= 1e-12);
  CHECK(worst_books_gap(g, res) <= 1e-12);
}

TEST_CASE("losses: two pits. Split, one feeding the other, and merged") {
  // TWO_PITS. West pit x=3 (2 m), east pit x=5 (1.5 m), the sill between them x=4 (4 m, a cell of
  // the east pit), the rim to the ocean at 6 m. Under water a column loses 0.5: 0.3 up, 0.2 down.
  // A full west pit takes (4-2) + 0.5 = 2.5; a full east pit (4-1.5) + 2 x 0.5 = 3.5.
  Grid g = flat_profile(TWO_PITS);
  for (int x = 1; x < g.W; x++) { set_column(g, g.evap_wet, x, 0.3); set_column(g, g.to_ground, x, 0.2); }

  SUBCASE("a lake that stays split: two levels") {
    // West 1.5: (h-2) + 0.5 = 1.5 -> 3.0. East 2.6: (h-1.5) + 0.5 = 2.6 -> 3.6. Both below 4 m.
    pour(g, 3, 1.5);
    pour(g, 6, 2.6);
    const auto  res  = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
    const auto* west = lake_at(g, res, 3);
    const auto* east = lake_at(g, res, 5);
    CHECK(west != east);
    CHECK(west->level == doctest::Approx(3.0));
    CHECK(east->level == doctest::Approx(3.6));
    CHECK(west->up == doctest::Approx(0.3));
    CHECK(west->down == doctest::Approx(0.2));
    CHECK(res.to_ground[g.idx(5, 0)] == doctest::Approx(0.2));
    CHECK(res.w[g.idx(4, 0)] == doctest::Approx(0.0));   // the sill stays dry
    CHECK(west->overflow == 0.0);
    CHECK(std::abs(books_gap(*west)) <= 1e-12);
    CHECK(std::abs(books_gap(*east)) <= 1e-12);
    CHECK(worst_books_gap(g, res) <= 1e-12);
  }
  SUBCASE("the west pit fills and feeds the east pit, which does not fill") {
    // West 4.0: takes 2.5, sends 1.5 over the sill. East 0.4 of its own + 1.5:
    // (h-1.5) + 0.5 = 1.9 -> 2.9, below the sill, so the two do not merge.
    pour(g, 3, 4.0);
    pour(g, 6, 0.4);
    const auto  res  = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
    const auto* west = lake_at(g, res, 3);
    const auto* east = lake_at(g, res, 5);
    CHECK(west->state == xfsm::NodeState::AT_SILL);
    CHECK(west->level == doctest::Approx(4.0));
    CHECK(west->overflow == doctest::Approx(1.5));
    CHECK(east->state == xfsm::NodeState::PARTLY_FULL);
    CHECK(east->from_upstream == doctest::Approx(1.5));
    CHECK(east->inflow == doctest::Approx(0.4));
    CHECK(east->level == doctest::Approx(2.9));
    CHECK(res.ocean == 0.0);
    CHECK(std::abs(books_gap(*west)) <= 1e-12);
    CHECK(std::abs(books_gap(*east)) <= 1e-12);
    CHECK(worst_books_gap(g, res) <= 1e-12);
  }
  SUBCASE("merge: both full, one lake with one level") {
    // West 4, east 6: 10 in all, more than the 2.5 + 3.5 the two take when full. One lake on three
    // columns: (h-2) + (h-4) + (h-1.5) + 3 x 0.5 = 10 -> h = 16/3, below the rim at 6 m.
    pour(g, 3, 4.0);
    pour(g, 6, 6.0);
    const auto  res  = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
    const auto* west = lake_at(g, res, 3);
    const auto* east = lake_at(g, res, 5);
    CHECK(west == east);
    CHECK(west->state == xfsm::NodeState::PARTLY_FULL);
    CHECK(west->level == doctest::Approx(16.0 / 3.0));
    CHECK(west->inflow == doctest::Approx(10.0));
    CHECK(west->from_upstream == 0.0);   // the crossing of the inner sill is inside the lake
    CHECK(west->up == doctest::Approx(0.9));
    CHECK(west->down == doctest::Approx(0.6));
    CHECK(res.w[g.idx(4, 0)] == doctest::Approx(16.0 / 3.0 - 4.0));
    CHECK(res.w[g.idx(3, 1)] == doctest::Approx(16.0 / 3.0 - 2.0));
    CHECK(std::abs(books_gap(*west)) <= 1e-12);
    CHECK(worst_books_gap(g, res) <= 1e-12);
  }
}

TEST_CASE("losses: a chain of three lakes, each overflowing into the next, in one call") {
  // STAIRCASE. Each basin is one column of unit area below its sill and 2 m deep there; under
  // water a column loses 0.5. A full basin takes 2.5. 12 m^3 arrive at the top:
  // A keeps 2.5 and passes 9.5; B passes 7; C passes 4.5 to the ocean.
  Grid g = flat_profile(STAIRCASE);
  for (int x = 1; x < g.W; x++) set_column(g, g.evap_wet, x, 0.5);
  pour(g, 9, 12.0);
  const auto  res = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
  const auto* A   = lake_at(g, res, 7);
  const auto* B   = lake_at(g, res, 5);
  const auto* C   = lake_at(g, res, 3);
  CHECK(A->level == doctest::Approx(10.0));
  CHECK(B->level == doctest::Approx(7.0));
  CHECK(C->level == doctest::Approx(4.0));
  CHECK(A->overflow == doctest::Approx(9.5));
  CHECK(B->from_upstream == doctest::Approx(9.5));
  CHECK(B->overflow == doctest::Approx(7.0));
  CHECK(C->from_upstream == doctest::Approx(7.0));
  CHECK(C->overflow == doctest::Approx(4.5));
  CHECK(res.ocean == doctest::Approx(4.5));
  for (const auto* L : {A, B, C}) {
    CHECK(L->state == xfsm::NodeState::AT_SILL);
    CHECK(L->held == doctest::Approx(2.0));
    CHECK(L->up == doctest::Approx(0.5));
    CHECK(std::abs(books_gap(*L)) <= 1e-12);
  }
  CHECK(worst_books_gap(g, res) <= 1e-12);
}

TEST_CASE("losses: a chain that stalls. The middle lake evaporates all it receives") {
  // STAIRCASE, but the middle basin B loses 8 over the step while under water. 6 m^3 arrive at the
  // top: A keeps 2.5 and passes 3.5. A full B would take 2 + 8 = 10, so B never reaches its sill.
  // It cannot even stay wet for the step: the level sits ON its floor at 5 m and the 3.5 it
  // received is what it evaporates, 3.5 / 8 of the step under water. C gets nothing, nor the ocean.
  Grid g = flat_profile(STAIRCASE);
  for (int x = 1; x < g.W; x++) set_column(g, g.evap_wet, x, 0.5);
  set_column(g, g.evap_wet, 5, 8.0);
  pour(g, 9, 6.0);
  const auto  res = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
  const auto* A   = lake_at(g, res, 7);
  const auto* B   = lake_at(g, res, 5);
  const auto* C   = lake_at(g, res, 3);
  CHECK(A->state == xfsm::NodeState::AT_SILL);
  CHECK(A->overflow == doctest::Approx(3.5));
  CHECK(B->state == xfsm::NodeState::PARTLY_FULL);
  CHECK(B->from_upstream == doctest::Approx(3.5));
  CHECK(B->level == doctest::Approx(5.0));
  CHECK(B->held == doctest::Approx(0.0));
  CHECK(B->up == doctest::Approx(3.5));
  CHECK(B->overflow == 0.0);
  CHECK(res.evap[g.idx(5, 0)] == doctest::Approx(3.5));
  CHECK(res.w[g.idx(5, 0)] == doctest::Approx(0.0));
  CHECK(C->state == xfsm::NodeState::DRY);
  CHECK(C->from_upstream == 0.0);
  CHECK(res.w[g.idx(3, 0)] == 0.0);
  CHECK(res.ocean == 0.0);
  CHECK(std::abs(books_gap(*B)) <= 1e-12);
  CHECK(worst_books_gap(g, res) <= 1e-12);

  // The same water without B's thirst reaches C: A passes 3.5, B keeps 2.5 and passes 1.0.
  set_column(g, g.evap_wet, 5, 0.5);
  const auto res2 = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
  CHECK(lake_at(g, res2, 3)->from_upstream == doctest::Approx(1.0));
}

// ---------------------------------------------------------------------------------------------
// C. One pass is still enough with losses
// ---------------------------------------------------------------------------------------------

TEST_CASE("losses on random terrain: one pass, closed books, monotone, and settled for the current FillSpillMerge") {
  std::mt19937_64 rng(8701);
  long            lakes = 0, at_sill = 0, partial_edge = 0, worst_steps_num = 0, worst_steps_den = 1;
  double          worst_books = 0.0, worst_settled = 0.0;
  for (int t = 0; t < 60; t++) {
    Grid g = random_terrain(rng, 14 + t % 9, 11 + t % 7, t % 2 == 1);
    const long nd = static_cast<long>(g.deps.size());
    for (const double scale : {0.05, 0.5, 2.0, 6.0}) {
      random_water(g, rng, scale);
      random_losses(g, rng, 0.3 * scale);
      const auto res = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
      INFO("terrain " << t << " scale " << scale);

      // (1) ONE PASS. Every node is evaluated exactly once, no lake is solved twice, and passing
      // overflow on takes a bounded number of steps.
      CHECK(res.node_visits == nd - 1);
      CHECK(res.node_solves <= nd - 1);
      CHECK(res.overflow_steps <= nd * nd);
      if (res.overflow_steps * worst_steps_den > worst_steps_num * nd) { worst_steps_num = res.overflow_steps; worst_steps_den = nd; }

      // (2) BOOKS. Each lake closes, and the grid closes.
      const double gap = worst_books_gap(g, res);
      worst_books = std::max(worst_books, gap);
      CHECK(gap <= 1.0e-12);
      for (std::size_t d = 1; d < res.dep.size(); d++) {
        const auto& b = res.dep[d];
        if (b.state == xfsm::NodeState::PARTLY_FULL) {
          lakes++;
          CHECK(b.overflow == 0.0);                                         // below its sill: nothing leaves
          CHECK(b.level <= static_cast<double>(g.deps[d].out_elev));
        }
        if (b.state == xfsm::NodeState::AT_SILL) { lakes++; at_sill++; }
      }
      // A cell is charged between its dry and its wet rate, and the wet rate wherever water stands.
      for (std::size_t k = 0; k < g.z.size(); k++) {
        CHECK(res.evap[k] >= std::min(g.evap_dry[k], g.evap_wet[k]) - 1e-15);
        CHECK(res.evap[k] <= g.evap_wet[k] + 1e-15);
        if (res.w[k] > 0.0) CHECK(res.evap[k] == g.evap_wet[k]);
        if (res.evap[k] > g.evap_dry[k] && res.evap[k] < g.evap_wet[k]) partial_edge++;
      }

      // (3) SETTLED. Take the losses out: what is left is each cell's water at the end. Handed to
      // the current FillSpillMerge with nothing arriving, it must come back unchanged, with nothing
      // sent to the ocean. This is the reference implementation saying that every lake is level,
      // that no lake stands above its sill, and that no two lakes that should be one are apart.
      std::vector<double> nothing(g.z.size(), 0.0);
      double              ocean = 0.0;
      const auto          again = g.reference(res.w, nothing, ocean);
      double              moved = 0.0;
      for (std::size_t k = 0; k < again.size(); k++) moved = std::max(moved, std::abs(again[k] - res.w[k]));
      worst_settled = std::max(worst_settled, moved);
      CHECK(moved <= 1.0e-9);
      CHECK(ocean <= 1.0e-3);   // m^3, on cells of 1e6 m^2

      // (4) MONOTONE. Half as much water again, same losses: no water table is lower.
      std::vector<double> keep = g.arriving;
      for (auto& a : g.arriving) a *= 1.5;
      const auto more = xfsm::extended_fill_spill_merge(g.deps, g.inputs(true));
      double     fell = 0.0;
      for (std::size_t k = 0; k < g.z.size(); k++) fell = std::max(fell, res.w[k] - more.w[k]);
      CHECK(fell <= 1.0e-11);
      CHECK(more.ocean >= res.ocean - 1.0e-9 * std::max(res.ocean, 1.0));
      g.arriving = keep;
    }
  }
  CHECK(lakes > 500);
  CHECK(at_sill > 50);
  CHECK(partial_edge > 20);
  std::printf("[fsm_on_cells] losses on random terrain: %ld lakes (%ld at their sill), %ld cells at a partial rate; "
              "books close to %.2e; current FillSpillMerge moves the result by at most %.2e m; "
              "most overflow steps in a call: %ld for %ld depressions\n",
              lakes, at_sill, partial_edge, worst_books, worst_settled, worst_steps_num, worst_steps_den);
}
