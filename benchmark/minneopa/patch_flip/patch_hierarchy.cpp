// WHICH WAY ONE CELL'S DEPRESSION SPILLS, AND THE OUTLETS IT COULD HAVE TAKEN (2026-12-26; the 76-cell patch that the
// box decides, 2026-12-26). Outside the model: nothing in src/ is changed.
//
// The network and the hierarchy are made as watershed_of_outlet.x makes them (benchmark/region_partition): every cell of
// the raster land, one OUTLET, the border a COAST. The flood of the vendored hierarchy (src/dephier/network_hierarchy.hpp,
// GetNetworkDepressionHierarchy, which wtm::hierarchy_of_network calls) is copied here, line for line, only to keep the
// table of crossings that it hands to ConstructHierarchy; the copy's hierarchy is checked against the model's own,
// depression by depression (IDENTITY line).
//
// For the query cell it prints the chain of depressions from its leaf up, and for each the crossings in the table that
// leave the leaves under it at or within TOL above its spill level, in the order ConstructHierarchy sorts them (the sill:
// its elevation, the ground beyond, its cell; then the pit cells), with each one's elevation as float bits.
//
// With query row -1, a CENSUS instead: every depression of the box whose spill ties, bit for bit in elevation, with a
// crossing that leads another way, and the cells that drain into it. Since the vendored copy (2026-12-26) such a tie is
// decided by the ground beyond the sill, then by cell number, and no longer by the order of a hash table: each line says
// the ground beyond of the crossing taken and of the one passed over.
//
// Usage: patch_hierarchy.x <topography.tif> <outlet row> <outlet column> <query row> <query column> [TOL m, default 1e-3]

#include "../../../src/network_hierarchy.hpp"
#include "../../../src/network_of_study_area.hpp"
#include "../../../src/study_area.hpp"

#include <richdem/common/array2d.hpp>
#include <richdem/io/raster.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <iostream>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace rd = richdem;
namespace dh = richdem::dephier;

static std::uint32_t bits(const float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "Syntax: " << argv[0] << " <topography.tif> <outlet row> <outlet column> <query row> <query column> [TOL]\n";
    return 2;
  }
  const rd::Array2D<float> topo = rd::read_raster<float>(argv[1]).grid;
  const int oy = std::stoi(argv[2]), ox = std::stoi(argv[3]), qy = std::stoi(argv[4]), qx = std::stoi(argv[5]);
  const double TOL = argc > 6 ? std::stod(argv[6]) : 1e-3;
  const int nx = topo.width(), ny = topo.height();
  const std::size_t n = static_cast<std::size_t>(nx) * ny;
  constexpr double UNDEF = -1.0e7;
  std::vector<std::uint8_t> none(n, 0);
  for (std::size_t k = 0; k < n; k++) {
    const float z = topo.data()[k];
    if (!(z > UNDEF) || topo.is_no_data_value(z)) none[k] = 1;
  }
  const std::int64_t outlet = static_cast<std::int64_t>(oy) * nx + ox;
  const auto cover = [&](const std::int64_t k) {
    return k == outlet ? wtm::OUTLET_COVER : none[static_cast<std::size_t>(k)] ? wtm::SEA : wtm::LAND;
  };
  ArrayPack geometry;
  geometry.cell_area.assign(static_cast<std::size_t>(ny), 1.0);
  geometry.geom_ew.assign(static_cast<std::size_t>(ny), 1.0);
  geometry.geom_jp1.assign(static_cast<std::size_t>(ny), 1.0);
  geometry.geom_jm1.assign(static_cast<std::size_t>(ny), 1.0);
  const wtm::CellList list = wtm::CellList::from_raster(ny, nx, cover, wtm::RowGeometry(geometry), wtm::Across::COAST,
                                                        [&](const std::int64_t k) -> double { return topo.data()[k]; });
  const std::vector<float> ground = list.take_from(topo.data(), nx);
  const wtm::SurfaceNetwork net = wtm::network_of_list(list, ground);
  const wtm::NetworkHierarchy h = wtm::hierarchy_of_network(net);
  const std::vector<wtm::ExitKind> by = wtm::cells_leave_by(h);
  const std::size_t nc = net.cells();
  const auto rc = [&](const std::size_t c) {
    if (c >= nc) return std::string("-");
    const auto p = list.place(static_cast<std::int64_t>(c));
    return "r" + std::to_string(p.y) + " c" + std::to_string(p.x);
  };
  std::printf("raster %d x %d (nx ny); list %zu cells; outlet r%d c%d ground %.9g\n", nx, ny, nc, oy, ox,
              static_cast<double>(topo.data()[outlet]));

  // ---- the flood, copied from GetNetworkDepressionHierarchy (src/dephier/network_hierarchy.hpp:175-292 at 114326d), to keep the
  //      crossings ----
  const auto&                 z = net.elevation;
  wtm::Depressions            deps;
  std::vector<dh::dh_label_t> label(nc, dh::NO_DEP);
  std::vector<dh::NetworkCell> receiver(nc, dh::NO_RECEIVER);
  std::vector<dh::exit_kind_t> leaves_by(nc, dh::NO_EXIT);
  for (std::size_t c = 0; c < nc; c++)
    if (net.ocean[c]) { label[c] = dh::OCEAN; leaves_by[c] = net.ocean_kind; }
  dh::PriorityQueue<float> pq;
  using Place = dh::FloodPlace<float>;
  std::size_t pits = 0;
  for (std::size_t c = 0; c < nc; c++) {
    if (!net.ocean[c]) continue;
    for (const auto b : net.neighbors_of(c))
      if (!net.ocean[b]) { pq.emplace(z[c], Place::ocean_cell(c, z[c])); break; }
  }
  for (std::size_t c = 0; c < nc; c++) {
    if (net.ocean[c]) continue;
    bool has_lower = net.exit_kind[c] != dh::NO_EXIT && net.exit_level[c] <= z[c];
    for (const auto b : net.neighbors_of(c)) has_lower = has_lower || z[b] < z[c];
    if (has_lower) continue;
    pq.emplace(z[c], Place::unreached_pit(c, z[c]));
    pits++;
  }
  for (std::size_t c = 0; c < nc; c++)
    if (!net.ocean[c] && net.exit_kind[c] != dh::NO_EXIT) pq.emplace(net.exit_level[c], Place::exit_at(c, net.exit_level[c]));
  {
    auto& ocean = deps.emplace_back();
    ocean.pit_elev = -std::numeric_limits<float>::infinity();
    ocean.dep_label = dh::OCEAN;
  }
  using Sill = dh::Sill<float, dh::NetworkCell>;
  struct Crossing {
    Sill            sill;
    dh::exit_kind_t leaves_by;
    bool operator<(const Crossing& o) const {
      if (sill < o.sill) return true;
      if (o.sill < sill) return false;
      return leaves_by < o.leaves_by;
    }
  };
  std::unordered_map<dh::OutletLink, Crossing, dh::OutletHash<float>> crossings;
  crossings.reserve(3 * (pits + 1));
  const auto onward = [&](const dh::NetworkCell c) {
    if (receiver[c] == dh::DRAINS_OUT) return net.exit_level[c];
    if (receiver[c] == dh::NO_RECEIVER) return z[c];
    return z[receiver[c]];
  };
  while (!pq.empty()) {
    const Place taken = pq.top_value();
    const float level = pq.top_key();
    pq.pop();
    const auto c = static_cast<dh::NetworkCell>(taken.cell);
    if (taken.kind == Place::Kind::EXIT) {
      if (label[c] == dh::NO_DEP) { label[c] = dh::OCEAN; receiver[c] = dh::DRAINS_OUT; leaves_by[c] = net.exit_kind[c]; pq.emplace(z[c], Place::reached(c, level)); }
      else if (label[c] != dh::OCEAN)
        dh::KeepLowestSill(crossings, dh::OutletLink{label[c], dh::OCEAN}, Crossing{dh::SillAtExit(z[c], c, level), net.exit_kind[c]});
      continue;
    }
    if (label[c] == dh::NO_DEP) {
      label[c] = static_cast<dh::dh_label_t>(deps.size());
      auto& dep = deps.emplace_back();
      dep.pit_cell = c;
      dep.pit_elev = level;
      dep.dep_label = label[c];
    }
    for (const auto b : net.neighbors_of(c)) {
      if (label[b] == dh::NO_DEP) { label[b] = label[c]; receiver[b] = c; leaves_by[b] = leaves_by[c]; pq.emplace(z[b], Place::reached(b, level)); }
      else if (label[b] != label[c] && label[c] != dh::OCEAN)
        dh::KeepLowestSill(crossings, dh::OutletLink{label[c], label[b]},
                           Crossing{dh::SillCrossed(level, c, z[b], b, onward(b)), leaves_by[b]});
    }
  }
  // The order ConstructHierarchy sorts them in (src/dephier/dephier.hpp:679-687).
  struct Seen { dh::dh_label_t from, to; Crossing crossing; };
  std::vector<Seen> order;
  for (const auto& [link, crossing] : crossings) order.push_back({link.from, link.to, crossing});
  std::sort(order.begin(), order.end(), [&](const Seen& a, const Seen& b) {
    if (a.crossing.sill < b.crossing.sill) return true;
    if (b.crossing.sill < a.crossing.sill) return false;
    const auto ka = std::minmax(deps[a.from].pit_cell, deps[a.to].pit_cell);
    const auto kb = std::minmax(deps[b.from].pit_cell, deps[b.to].pit_cell);
    if (ka.first != kb.first) return ka.first < kb.first;
    if (ka.second != kb.second) return ka.second < kb.second;
    return deps[a.from].pit_cell < deps[b.from].pit_cell;
  });
  std::vector<dh::Outlet<float>> outlets;
  for (const auto& [link, crossing] : crossings) outlets.emplace_back(link.from, link.to, crossing.sill);
  const std::size_t table_size = crossings.size();
  dh::ConstructHierarchy(deps, outlets);
  std::size_t same = deps.size() == h.deps.size() ? 1 : 0, differ = 0;
  for (std::size_t d = 0; same && d < deps.size(); d++)
    differ += deps[d].out_cell != h.deps[d].out_cell || bits(deps[d].out_elev) != bits(h.deps[d].out_elev) ||
              deps[d].parent != h.deps[d].parent || deps[d].pit_cell != h.deps[d].pit_cell;
  std::printf("IDENTITY: the copy's hierarchy against hierarchy_of_network: %zu and %zu depressions, %zu differ in pit, "
              "spill cell, spill level bits or parent\n", deps.size(), h.deps.size(), differ);
  std::printf("crossings: %zu, one for each pair of depressions and direction (%zu pits)\n", table_size, pits);

  if (qy < 0) {
    // CENSUS (query row -1): every depression D that spills straight to the outside (ocean_parent) at level E, and a link
    // in the table at E bit for bit from a leaf under D to a cell not under D whose pit's water leaves another way than
    // D's. Had that link been visited first, D would have spilled there. A candidate, not a certainty: the other side's
    // own way out is read from the finished hierarchy.
    std::vector<std::vector<dh::dh_label_t>> up(h.deps.size());   // a leaf's chain: itself, then the depressions it merges into
    for (std::size_t l = 1; l < h.deps.size(); l++) {
      if (h.deps[l].lchild != dh::NO_VALUE || h.deps[l].rchild != dh::NO_VALUE) continue;
      dh::dh_label_t a = static_cast<dh::dh_label_t>(l);
      for (int g = 0; g < 4096; g++) {
        up[l].push_back(a);
        if (h.deps[a].ocean_parent || h.deps[a].parent == dh::NO_PARENT || h.deps[a].parent == dh::OCEAN) break;
        a = h.deps[a].parent;
      }
    }
    std::vector<std::size_t> cells_of(h.deps.size(), 0);   // cells whose leaf is l
    for (std::size_t c = 0; c < nc; c++)
      if (h.label[c] != dh::OCEAN && h.label[c] != dh::NO_DEP) cells_of[h.label[c]]++;
    std::vector<std::size_t> catchment(h.deps.size(), 0);
    for (std::size_t l = 1; l < h.deps.size(); l++)
      for (const auto a : up[l]) catchment[a] += cells_of[l];
    const auto fate_of = [&](dh::dh_label_t d) { return d == dh::OCEAN ? -1 : static_cast<int>(by[h.deps[d].pit_cell]); };
    // D -> (other fate, out cell, ground beyond); and the ground beyond of the crossing D took
    std::map<dh::dh_label_t, std::set<std::tuple<int, std::size_t, float>>> alt;
    std::map<dh::dh_label_t, float>                                         took_beyond;
    for (const auto& o : order) {
      const dh::dh_label_t a = o.from, b = o.to;   // a crossing has a direction: the water of a crosses to b
      for (const auto A : up[a]) {
        if (bits(h.deps[A].out_elev) != bits(o.crossing.sill.out_elev)) continue;
        if (!h.deps[A].ocean_parent) continue;
        bool under = false;
        if (b != dh::OCEAN) for (const auto B : up[b]) under = under || B == A;
        if (under) continue;
        const int f = b == dh::OCEAN ? static_cast<int>(wtm::kind_of(o.crossing.leaves_by)) : fate_of(b);
        if (o.crossing.sill.out_cell == h.deps[A].out_cell && f == fate_of(A) && !took_beyond.count(A))
          took_beyond[A] = o.crossing.sill.beyond_elev;
        if (f != fate_of(A)) alt[A].insert({f, static_cast<std::size_t>(o.crossing.sill.out_cell), o.crossing.sill.beyond_elev});
      }
    }
    std::size_t at_stake = 0, to_outlet = 0;
    for (const auto& [A, s] : alt) {
      const auto& D = h.deps[A];
      at_stake += catchment[A];
      bool outlet_involved = fate_of(A) == 3;
      for (const auto& [f, cell, below] : s) outlet_involved = outlet_involved || f == 3;
      if (outlet_involved) to_outlet += catchment[A];
      const double beyond = took_beyond.count(A) ? static_cast<double>(took_beyond[A]) : std::nan("");
      std::printf("CENSUS dep %u: pit %s; spill %s level %.9g (%08x), ground beyond %.9g; catchment %zu cells; leaves by %d; "
                  "tied crossing(s) to",
                  A, rc(D.pit_cell).c_str(), rc(D.out_cell).c_str(), static_cast<double>(D.out_elev), bits(D.out_elev), beyond,
                  catchment[A], fate_of(A));
      for (const auto& [f, cell, below] : s)
        std::printf(" [%s ground beyond %.9g leaves by %d]", rc(cell).c_str(), static_cast<double>(below), f);
      std::printf("%s\n", outlet_involved ? "  OUTLET" : "");
    }
    std::printf("CENSUS: %zu depressions spill to the outside with a tied crossing that leads another way; %zu cells drain into "
                "them, %zu of those where one of the ways is the outlet\n", alt.size(), at_stake, to_outlet);
    return 0;
  }
  const auto qi = list.at(qx, qy);
  if (qi < 0) { std::cerr << "the query cell is not on the list\n"; return 2; }
  const auto q = static_cast<std::size_t>(qi);
  std::printf("QUERY r%d c%d: cell %zu, ground %.9g (bits %08x), leaf %u, final %u, leaves by %d (1 coast, 3 outlet)\n", qy, qx, q,
              static_cast<double>(z[q]), bits(z[q]), h.label[q], h.final_label[q], static_cast<int>(by[q]));
  // the leaves under a depression
  const std::function<void(dh::dh_label_t, std::set<dh::dh_label_t>&)> leaves = [&](dh::dh_label_t d, std::set<dh::dh_label_t>& s) {
    const auto& D = h.deps[d];
    if (D.lchild == dh::NO_VALUE && D.rchild == dh::NO_VALUE) { s.insert(d); return; }
    if (D.lchild != dh::NO_VALUE) leaves(D.lchild, s);
    if (D.rchild != dh::NO_VALUE) leaves(D.rchild, s);
  };
  const auto fate = [&](dh::dh_label_t d) -> int {   // how what spills from (or stands in) depression d leaves, as its pit's water
    if (d == dh::OCEAN) return -1;
    return static_cast<int>(by[h.deps[d].pit_cell]);
  };
  dh::dh_label_t d = h.label[q];
  int guard = 0;
  while (d != dh::OCEAN && d != dh::NO_PARENT && guard++ < 64) {
    const auto& D = h.deps[d];
    std::set<dh::dh_label_t> s;
    leaves(d, s);
    std::printf("\nDEPRESSION %u: pit %s ground %.9g; spill cell %s level %.9g (bits %08x); parent %u ocean_parent %d odep %u "
                "geolink %u; spill leaves by %d; leaves under it %zu; cells %u\n",
                d, rc(D.pit_cell).c_str(), static_cast<double>(D.pit_elev), rc(D.out_cell).c_str(),
                static_cast<double>(D.out_elev), bits(D.out_elev), D.parent, D.ocean_parent ? 1 : 0, D.odep, D.geolink,
                static_cast<int>(wtm::kind_of(h.spill_leaves_by[d])), s.size(), D.cell_count);
    int shown = 0;
    for (std::size_t k = 0; k < order.size() && shown < 40; k++) {
      const auto& o = order[k];
      if (!s.count(o.from) || s.count(o.to)) continue;   // a crossing out of d, not inside it or into it
      const auto& sill = o.crossing.sill;
      if (!(static_cast<double>(sill.out_elev) <= static_cast<double>(D.out_elev) + TOL)) continue;
      if (static_cast<double>(sill.out_elev) < static_cast<double>(D.out_elev) - TOL) continue;
      std::printf("  sorted %zu: crossing %u -> %u at %s level %.9g (bits %08x, %+.3e m from the spill), ground beyond %.9g; "
                  "the other side's pit's water leaves by %d%s\n",
                  k, o.from, o.to, rc(sill.out_cell).c_str(), static_cast<double>(sill.out_elev), bits(sill.out_elev),
                  static_cast<double>(sill.out_elev) - static_cast<double>(D.out_elev), static_cast<double>(sill.beyond_elev),
                  o.to == dh::OCEAN ? static_cast<int>(wtm::kind_of(o.crossing.leaves_by)) : fate(o.to),
                  sill.out_cell == D.out_cell ? "  <- TAKEN" : "");
      shown++;
    }
    if (D.ocean_parent) break;
    d = D.parent;
  }
  return 0;
}
