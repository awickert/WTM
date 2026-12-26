// WHICH WAY ONE CELL'S DEPRESSION SPILLS, AND THE OUTLETS IT COULD HAVE TAKEN (2026-12-26; the 76-cell patch that the
// box decides, 2026-12-26). Outside the model: nothing in src/ is changed.
//
// The network and the hierarchy are made as watershed_of_outlet.x makes them (benchmark/region_partition): every cell of
// the raster land, one OUTLET, the border a COAST. The flood of wtm::hierarchy_of_network (src/network_hierarchy.hpp) is
// copied here, line for line, only to keep the table of outlets that BuildHierarchyFromOutlets reads and empties; the
// copy's hierarchy is checked against the model's own, depression by depression (IDENTITY line).
//
// For the query cell it prints the chain of depressions from its leaf up, and for each the outlets in the table that
// touch the leaves under it at or within TOL above its spill level, in the order BuildHierarchyFromOutlets visits them
// (the table read out, then std::sort on the elevation alone), with each one's elevation as float bits.
//
// Usage: patch_hierarchy.x <topography.tif> <outlet row> <outlet column> <query row> <query column> [TOL m, default 1e-3]

#include "../../../src/dephier.hpp"
#include "../../../src/network_hierarchy.hpp"
#include "../../../src/network_of_study_area.hpp"
#include "../../../src/study_area.hpp"

#include <richdem/common/Array2D.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <iostream>
#include <set>
#include <string>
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
  const rd::Array2D<float> topo(argv[1]);
  const int oy = std::stoi(argv[2]), ox = std::stoi(argv[3]), qy = std::stoi(argv[4]), qx = std::stoi(argv[5]);
  const double TOL = argc > 6 ? std::stod(argv[6]) : 1e-3;
  const int nx = topo.width(), ny = topo.height();
  const std::size_t n = static_cast<std::size_t>(nx) * ny;
  constexpr double UNDEF = -1.0e7;
  const float no_data = topo.noData();
  std::vector<std::uint8_t> none(n, 0);
  for (std::size_t k = 0; k < n; k++) {
    const float z = topo.data()[k];
    if (!(z > UNDEF) || z == no_data) none[k] = 1;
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

  // ---- the flood, copied from hierarchy_of_network (src/network_hierarchy.hpp:101-222), to keep the outlet table ----
  const auto& z = net.elevation;
  dh::DepressionHierarchy<float> deps;
  std::vector<dh::dh_label_t> label(nc);
  for (std::size_t c = 0; c < nc; c++) label[c] = net.ocean[c] ? dh::OCEAN : dh::NO_DEP;
  dh::PriorityQueue<float> pq;
  std::size_t pits = 0;
  for (std::size_t c = 0; c < nc; c++) {
    if (!net.ocean[c]) continue;
    for (const auto b : net.neighbors_of(c))
      if (!net.ocean[b]) { pq.emplace(z[c], c); break; }
  }
  for (std::size_t c = 0; c < nc; c++) {
    if (net.ocean[c]) continue;
    bool has_lower = net.exit_kind[c] != wtm::ExitKind::NONE && net.exit_level[c] <= z[c];
    for (const auto b : net.neighbors_of(c)) has_lower = has_lower || z[b] < z[c];
    if (has_lower) continue;
    pq.emplace(z[c], c);
    pits++;
  }
  for (std::size_t c = 0; c < nc; c++)
    if (!net.ocean[c] && net.exit_kind[c] != wtm::ExitKind::NONE) pq.emplace(net.exit_level[c], nc + c);
  {
    auto& ocean = deps.emplace_back();
    ocean.pit_elev = -std::numeric_limits<float>::infinity();
    ocean.pit_cell = dh::NO_VALUE;
    ocean.dep_label = dh::OCEAN;
  }
  dh::OutletDatabase<float> outlets;
  outlets.reserve(3 * (pits + 1));
  const auto meet = [&](const dh::dh_label_t mine, const dh::dh_label_t theirs, const wtm::NetworkCell cell, const float level) {
    const dh::OutletLink link(mine, theirs);
    const auto known = outlets.find(link);
    if (known == outlets.end()) outlets[link] = dh::Outlet<float>(mine, theirs, cell, level);
    else if (known->second.out_elev > level) { known->second.out_cell = cell; known->second.out_elev = level; }
  };
  while (!pq.empty()) {
    const std::uint64_t taken = pq.top_value();
    const float level = pq.top_key();
    pq.pop();
    if (taken >= nc) {
      const auto c = static_cast<wtm::NetworkCell>(taken - nc);
      if (label[c] == dh::NO_DEP) { label[c] = dh::OCEAN; pq.emplace(z[c], c); }
      else if (label[c] != dh::OCEAN) meet(dh::OCEAN, label[c], c, std::max(z[c], level));
      continue;
    }
    const auto c = static_cast<wtm::NetworkCell>(taken);
    if (label[c] == dh::NO_DEP) {
      label[c] = static_cast<dh::dh_label_t>(deps.size());
      auto& dep = deps.emplace_back();
      dep.pit_cell = c;
      dep.pit_elev = level;
      dep.dep_label = label[c];
    }
    for (const auto b : net.neighbors_of(c)) {
      if (label[b] == dh::NO_DEP) { label[b] = label[c]; pq.emplace(z[b], b); }
      else if (label[b] != label[c]) {
        if (z[b] > level) meet(label[c], label[b], b, z[b]);
        else meet(label[c], label[b], c, level);
      }
    }
  }
  // The order BuildHierarchyFromOutlets visits them in (src/dephier.hpp:334-350): the table read out, then std::sort on
  // out_elev alone. The same calls on the same table give the same order.
  std::vector<dh::Outlet<float>> order;
  std::vector<std::size_t> read_at;   // where each stood in the table's read-out, before the sort
  for (const auto& o : outlets) order.push_back(o.second);
  {
    std::vector<dh::Outlet<float>> copy = order;
    std::sort(order.begin(), order.end(), [](const dh::Outlet<float>& a, const dh::Outlet<float>& b) { return a.out_elev < b.out_elev; });
    for (const auto& o : order) {
      std::size_t k = 0;
      while (!(copy[k].depa == o.depa && copy[k].depb == o.depb)) k++;
      read_at.push_back(k);
    }
  }
  const std::size_t table_buckets = outlets.bucket_count(), table_size = outlets.size();
  dh::BuildHierarchyFromOutlets(deps, outlets);
  std::size_t same = deps.size() == h.deps.size() ? 1 : 0, differ = 0;
  for (std::size_t d = 0; same && d < deps.size(); d++)
    differ += deps[d].out_cell != h.deps[d].out_cell || bits(deps[d].out_elev) != bits(h.deps[d].out_elev) ||
              deps[d].parent != h.deps[d].parent || deps[d].pit_cell != h.deps[d].pit_cell;
  std::printf("IDENTITY: the copy's hierarchy against hierarchy_of_network: %zu and %zu depressions, %zu differ in pit, "
              "spill cell, spill level bits or parent\n", deps.size(), h.deps.size(), differ);
  std::printf("outlet table: %zu links, %zu buckets (reserved for 3 * (%zu pits + 1))\n", table_size, table_buckets, pits);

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
                static_cast<int>(h.spill_leaves_by[d]), s.size(), D.cell_count);
    int shown = 0;
    for (std::size_t k = 0; k < order.size() && shown < 40; k++) {
      const auto& o = order[k];
      if (!(s.count(o.depa) ^ s.count(o.depb))) continue;   // a link out of d, not inside it
      if (!(static_cast<double>(o.out_elev) <= static_cast<double>(D.out_elev) + TOL)) continue;
      if (static_cast<double>(o.out_elev) < static_cast<double>(D.out_elev) - TOL) continue;
      const dh::dh_label_t other = s.count(o.depa) ? o.depb : o.depa;
      std::printf("  visit %zu (table read-out %zu): link %u-%u at %s level %.9g (bits %08x, %+.3e m from the spill); "
                  "the other side %u, whose pit's water leaves by %d%s\n",
                  k, read_at[k], o.depa, o.depb, rc(o.out_cell).c_str(), static_cast<double>(o.out_elev), bits(o.out_elev),
                  static_cast<double>(o.out_elev) - static_cast<double>(D.out_elev), other, fate(other),
                  o.out_cell == D.out_cell ? "  <- TAKEN" : "");
      shown++;
    }
    if (D.ocean_parent) break;
    d = D.parent;
  }
  return 0;
}
