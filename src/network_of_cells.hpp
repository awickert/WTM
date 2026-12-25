// THE SURFACE NETWORK OF RECTANGULAR CELLS IN A LIST. Each cell has a column x and a row y, and the box around them need
// not be full: ocean, land outside the study area and holes are places with no cell, and take no memory. A cell's
// neighbors are those of its eight that are in the list, in the order the raster code visits them. A full raster is the
// list that holds every cell.
//
// What lies at a place with no cell (the sea, land beyond the study area, a wall) is said by the caller, as an exit of
// some kind at some level, or none (src/network_hierarchy.hpp).
#pragma once

#include "network_hierarchy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace wtm {

struct ListedCells {
  std::vector<int>          x, y;        // in the raster's order: row by row, and along each row by column
  std::vector<float>        elevation;   // m
  std::vector<double>       area;        // m2
  std::vector<std::uint8_t> ocean;       // 1: an ocean cell. All 0 where the ocean is not in the list.
};

struct Exit {
  ExitKind kind  = ExitKind::NONE;
  float    level = 0.0f;   // m
};
inline Exit coast(const float sea_level) { return {ExitKind::COAST, sea_level}; }
inline Exit catchment_boundary(const float ground) { return {ExitKind::CATCHMENT_BOUNDARY, ground}; }
inline Exit outlet(const float level) { return {ExitKind::OUTLET, level}; }

// THE NEIGHBORS AND EXITS OF RECTANGULAR CELLS, however they are numbered: cell c is at place(c) (its column and row), and
// at(x, y) is the number of the cell at a place, or -1 where the network has none. A cell whose own place at() does not know
// is not part of the network: it has no neighbors and no exit, and `ocean` must be 1 there, so that nothing asks it for
// a way out.
//
// `outside(c, x, y)` is the exit from cell c towards the place (x, y), where there is no cell. A cell beside several such
// places has one exit, the lowest, and of equals the coast: a cell that touches both the sea and the edge of the study
// area, and stands above the sea, drains to the sea.
template <class PlaceOf, class CellAt, class Outside>
SurfaceNetwork network_of_places(std::vector<float> elevation, std::vector<double> area, std::vector<std::uint8_t> ocean,
                                 const PlaceOf& place, const CellAt& at, const Outside& outside) {
  constexpr auto    dx = richdem::get_dx_for_topology<richdem::Topology::D8>();   // 1 to 8: the raster code's order
  constexpr auto    dy = richdem::get_dy_for_topology<richdem::Topology::D8>();
  const std::size_t n  = elevation.size();
  if (area.size() != n || ocean.size() != n) throw std::runtime_error("network of cells: the lists differ in length");
  SurfaceNetwork net;
  net.exit_kind.assign(n, ExitKind::NONE);
  net.exit_level.assign(n, 0.0f);
  net.first.reserve(n + 1);
  net.first.push_back(0);
  for (std::size_t c = 0; c < n; c++) {
    const auto [x, y] = place(c);
    const bool member = at(x, y) == static_cast<std::int64_t>(c);
    if (!member && !ocean[c]) throw std::runtime_error("network of cells: a land cell has no place in the network");
    for (std::size_t k = 1; member && k <= 8; k++) {
      const int          column = x + dx[k], row = y + dy[k];
      const std::int64_t b = at(column, row);
      if (b >= 0) {
        net.neighbor.push_back(static_cast<NetworkCell>(b));
        continue;
      }
      const Exit there = outside(c, column, row);
      if (there.kind == ExitKind::NONE) continue;
      if (net.exit_kind[c] == ExitKind::NONE || there.level < net.exit_level[c] ||
          (there.level == net.exit_level[c] && there.kind == ExitKind::COAST)) {
        net.exit_kind[c]  = there.kind;
        net.exit_level[c] = there.level;
      }
    }
    net.first.push_back(net.neighbor.size());
  }
  net.elevation = std::move(elevation);
  net.area      = std::move(area);
  net.ocean     = std::move(ocean);
  return net;
}

// The same of a list in the raster's order. `outside(x, y, ground)`: the exit from a listed cell, whose ground is given,
// towards a place that is not in the list.
template <class Outside>
SurfaceNetwork network_of_cells(ListedCells cells, const Outside& outside) {
  const auto&       x  = cells.x;
  const auto&       y  = cells.y;
  const std::size_t n  = x.size();
  if (y.size() != n || cells.elevation.size() != n || cells.area.size() != n || cells.ocean.size() != n)
    throw std::runtime_error("network of cells: the lists differ in length");
  for (std::size_t c = 1; c < n; c++)
    if (!(y[c - 1] < y[c] || (y[c - 1] == y[c] && x[c - 1] < x[c])))
      throw std::runtime_error("network of cells: the cells are not in the raster's order, or one is listed twice");

  // Where each row starts in the list, so that a cell is looked for in its own row.
  const int                top = n ? y.front() : 0, rows = n ? y.back() - top + 1 : 0;
  std::vector<std::size_t> row_first(static_cast<std::size_t>(rows) + 1, 0);
  for (std::size_t c = 0; c < n; c++) row_first[static_cast<std::size_t>(y[c] - top) + 1]++;
  for (std::size_t r = 1; r < row_first.size(); r++) row_first[r] += row_first[r - 1];
  const auto cell_at = [&](const int column, const int row) -> std::int64_t {
    if (row < top || row >= top + rows) return -1;
    const auto r    = static_cast<std::size_t>(row - top);
    const auto from = x.begin() + static_cast<std::ptrdiff_t>(row_first[r]);
    const auto to   = x.begin() + static_cast<std::ptrdiff_t>(row_first[r + 1]);
    const auto at   = std::lower_bound(from, to, column);
    return at != to && *at == column ? at - x.begin() : -1;
  };

  const std::vector<float> ground = cells.elevation;
  return network_of_places(
      std::move(cells.elevation), std::move(cells.area), std::move(cells.ocean),
      [&](const std::size_t c) { return std::pair{x[c], y[c]}; }, cell_at,
      [&](const std::size_t c, const int column, const int row) { return outside(column, row, ground[c]); });
}

// Every cell of a raster, row-major, its ocean cells with it, and nothing beyond the map's edge: water does not leave
// there. This is the form that is meant to give the raster hierarchy to the last bit. `row_area` is a cell's area by row.
template <class IsOcean>
SurfaceNetwork network_of_raster(const int nx, const int ny, const float* elevation, const std::vector<double>& row_area,
                                 const IsOcean& is_ocean) {
  ListedCells cells;
  std::size_t c = 0;
  for (int j = 0; j < ny; j++)
    for (int i = 0; i < nx; i++, c++) {
      cells.x.push_back(i);
      cells.y.push_back(j);
      cells.elevation.push_back(elevation[c]);
      cells.area.push_back(row_area.at(static_cast<std::size_t>(j)));
      cells.ocean.push_back(is_ocean(c) ? 1 : 0);
    }
  return network_of_cells(std::move(cells), [](int, int, float) { return Exit{}; });
}

}  // namespace wtm
