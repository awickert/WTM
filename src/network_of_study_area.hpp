// THE SURFACE NETWORK OF THE INTEGRATED MODEL'S CELLS: each with its eight neighbors, and with an exit where surface water
// leaves the model. The depressions, the way the water runs, and how it leaves all follow from it (hierarchy_of_network).
// It has the model's own cell numbers, whichever of its two forms the model runs in: a list of land cells, or a full
// raster.
//
// THE KIND OF EDGE IS THE ONE THE GROUNDWATER HAS (across.hpp), so that both are cut off by the same outline:
//   COAST               an exit to the sea, at sea level;
//   OUTLET              an exit through the outlet, at the outlet's own ground;
//   CATCHMENT_BOUNDARY  an exit over the boundary, at the cell's own ground; but NONE where the study area has an outlet:
//                       its outline is then closed to surface water as it is to groundwater, but at the outlets and the
//                       coast, and water stands against it until it spills towards an outlet;
//   EDGE_TOPOSLOPE      no exit: the ground goes on rising beyond the edge.
// No PETSc and no MPI in this file.
#pragma once

#include "across.hpp"
#include "cell_list.hpp"
#include "network_of_cells.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wtm {

// The sea stands at head 0 in the groundwater's equation, and the ocean cells of a map are put at elevation 0 when it is read.
inline constexpr float SEA_LEVEL = 0.0f;   // m

// `level`: an OUTLET's. `closed`: whether the study area has an outlet, which closes its catchment boundary.
inline Exit exit_across(const Across kind, const float ground, const double level, const bool closed) {
  if (kind == Across::COAST) return coast(SEA_LEVEL);
  if (kind == Across::OUTLET) return outlet(static_cast<float>(level));
  if (kind == Across::CATCHMENT_BOUNDARY && !closed) return catchment_boundary(ground);
  return {};
}

// A LIST OF CELLS. `ground`: each cell's elevation, in the list's order.
//
// The list knows what lies across the four sides of a cell. A place at its CORNER, where there is no cell either, is one
// that the two cells beside both look at: the kind and level are the ones that a listed cell of these two has for its side
// towards it. Where neither is listed, this cell has an edge on both of those sides, and its exits are taken from them.
inline SurfaceNetwork network_of_list(const CellList& cells, std::vector<float> ground) {
  const auto                n = static_cast<std::size_t>(cells.cells());
  const CellList::Parts     parts = cells.parts();
  std::vector<double>       area(n);
  for (std::size_t c = 0; c < n; c++) area[c] = cells.area(static_cast<std::int64_t>(c));

  bool closed = false;   // an outlet anywhere closes the catchment boundary
  for (const CellList::Edges& e : parts.edges)
    for (const Across kind : e.kind) closed = closed || kind == Across::OUTLET;
  // What lies on cell c's side towards (dx, dy), one of WAYS, and the exit there from a cell whose ground is `z_c`.
  const auto side = [&](const std::int64_t c, const int dx, const int dy, const float z_c) {
    const auto e = std::lower_bound(parts.edges.begin(), parts.edges.end(), c,
                                    [](const CellList::Edges& a, const std::int64_t cell) { return a.cell < cell; });
    for (std::size_t k = 0; k < WAYS.size(); k++)
      if (WAYS[k].dx == dx && WAYS[k].dy == dy) return exit_across(e->kind[k], z_c, e->level[k], closed);
    return Exit{};
  };
  const std::vector<float> z = ground;
  return network_of_places(
      std::move(ground), std::move(area), std::vector<std::uint8_t>(n, 0),
      [&](const std::size_t c) {
        const auto p = cells.place(static_cast<std::int64_t>(c));
        return std::pair<int, int>{p.x, p.y};
      },
      [&](const int x, const int y) { return cells.at(x, y); },
      [&](const std::size_t c, const int x, const int y) {
        const auto cell = static_cast<std::int64_t>(c);
        const auto p    = cells.place(cell);
        const int  dx = x - p.x, dy = y - p.y;
        if (dx == 0 || dy == 0) return side(cell, dx, dy, z[c]);
        if (const auto beside = cells.at(x, p.y); beside >= 0) return side(beside, 0, dy, z[c]);
        if (const auto beside = cells.at(p.x, y); beside >= 0) return side(beside, dx, 0, z[c]);
        return Exit{};
      });
}

// A FULL RASTER, numbered row by row, its ocean cells with it. `cover(cell)` is LAND, SEA, OUTSIDE or OUTLET_COVER
// (across.hpp). A cell outside the study area keeps its number and nothing else: no water runs to it or from it, and the
// land beside it has a catchment boundary there. An outlet is outside too, and the land beside it has an exit there at the
// outlet's ground; with one in the map, the catchment boundary is closed, the map's border included. `border` is the kind of the map's own border (boundaries.land). Surface water leaves over it
// where it is a catchment boundary, as it does on a list. Where it is COAST no surface water leaves there, though on a list
// it would: the map's border has always been closed to surface water, and opening it changes the answer of any map whose
// land reaches it.
template <class Cover>
SurfaceNetwork network_of_map(const int nx, const int ny, const float* ground, const std::vector<double>& row_area,
                              const Cover& cover, const Across border) {
  const std::size_t         n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
  std::vector<double>       area(n);
  std::vector<std::uint8_t> ocean(n);
  for (std::size_t c = 0; c < n; c++) {
    area[c]  = row_area.at(c / static_cast<std::size_t>(nx));
    ocean[c] = is_land(cover(c)) ? 0 : 1;
  }
  const auto number = [&](const int x, const int y) { return static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(x); };
  const auto on_map = [&](const int x, const int y) { return x >= 0 && x < nx && y >= 0 && y < ny; };
  bool       closed = false;   // an outlet anywhere closes the catchment boundary
  for (std::size_t c = 0; c < n && !closed; c++) closed = is_outlet(cover(c));
  return network_of_places(
      std::vector<float>(ground, ground + n), std::move(area), std::move(ocean),
      [&](const std::size_t c) {
        return std::pair{static_cast<int>(c % static_cast<std::size_t>(nx)), static_cast<int>(c / static_cast<std::size_t>(nx))};
      },
      [&](const int x, const int y) -> std::int64_t {
        return on_map(x, y) && !is_outside(cover(number(x, y))) ? static_cast<std::int64_t>(number(x, y)) : -1;
      },
      [&](const std::size_t c, const int x, const int y) {
        if (!is_land(cover(c)) || (!on_map(x, y) && border != Across::CATCHMENT_BOUNDARY)) return Exit{};
        if (on_map(x, y) && is_outlet(cover(number(x, y)))) return exit_across(Across::OUTLET, ground[c], ground[number(x, y)], closed);
        return exit_across(Across::CATCHMENT_BOUNDARY, ground[c], 0.0, closed);
      });
}

// HOW WATER THAT RUNS OFF EACH CELL LEAVES THE MODEL, once the depressions on its way are full: a fixed property of the
// cell while the hierarchy stands. NONE never comes back for a land cell: every depression spills, in the end, outside.
inline std::vector<ExitKind> cells_leave_by(const NetworkHierarchy& h) {
  namespace dh = richdem::dephier;
  std::vector<ExitKind> of_depression(h.deps.size(), ExitKind::NONE);
  const auto find = [&](dh::dh_label_t d) {
    std::vector<dh::dh_label_t> passed;
    ExitKind                    kind = ExitKind::COAST;
    while (d != dh::OCEAN) {
      if (of_depression[d] != ExitKind::NONE) { kind = of_depression[d]; break; }
      passed.push_back(d);
      const auto& dep = h.deps[d];
      if (h.spill_leaves_by[d] != ExitKind::NONE) { kind = h.spill_leaves_by[d]; break; }
      // Full, a depression is part of its parent, or drains through the parent on its way out.
      d = dep.parent;
      if (d == dh::NO_PARENT || passed.size() > h.deps.size())
        throw std::runtime_error("depression hierarchy: depression " + std::to_string(passed.back()) + " spills nowhere");
    }
    for (const auto p : passed) of_depression[p] = kind;
    return kind;
  };
  std::vector<ExitKind> by = h.cell_leaves_by;
  for (std::size_t c = 0; c < by.size(); c++)
    if (by[c] == ExitKind::NONE && h.label[c] != dh::OCEAN && h.label[c] != dh::NO_DEP) by[c] = find(h.label[c]);
  return by;
}

}  // namespace wtm
