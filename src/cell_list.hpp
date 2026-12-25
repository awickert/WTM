// THE CELLS OF A STUDY AREA, AS A LIST: rectangular cells 0 .. n - 1, each with its column x and row y, as a supply of
// cells (cell_supply.hpp). There is no cell for the sea, nor for what lies outside the study area: such places take no
// memory, on rank 0 or on any other, and the box around the cells need not be filled. Every cell of a list is land.
//
// x and y serve to find a cell's neighbors, to look up its row's lengths and area, and to read and write files. A field of
// the list is one number a cell, in the list's order.
//
// AN EDGE is a side of a cell with no cell across it, and a CORNER a diagonal neighbor's place with no cell there. Each has a kind, given when the list is made: COAST (the sea, head 0),
// CATCHMENT_BOUNDARY (no groundwater crosses), or OUTLET (a fixed head at the edge's level, the ground of the outlet cell
// of the mask there). Where the study area reaches the border of the raster it was read from, the kind is
// boundaries.land's. A run takes CATCHMENT_BOUNDARY there and no other (parameters.cpp).
//
// THE GROUND HAS FOUR FACES, THE SURFACE EIGHT WAYS. Groundwater crosses the four sides of a cell alone (faces()). Surface
// water runs to any of the eight neighbors (network_of_study_area.hpp), so the list keeps what lies at its corners as well:
// an outlet that touches a cell at a corner only is an exit for its surface water there, as it is on the full raster.
//
// WHAT IT HOLDS, the same on every rank (share_cell_list.hpp): the cells as RUNS, stretches of a row whose numbers go up
// with x, and a record for each cell with an edge. So its size goes with the outline and the rows, not with the area.
// No PETSc and no MPI in this file: src/test_cell_list.cpp holds it.
#pragma once

#include "across.hpp"
#include "cell_supply.hpp"
#include "raster_faces.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wtm {

// What lies beyond an edge: its kind, and at an OUTLET the fixed head there (m). A kind alone is one at level 0.
struct EdgeAcross {
  Across kind  = Across::CATCHMENT_BOUNDARY;
  double level = 0.0;
  EdgeAcross(const Across k, const double l = 0.0) : kind(k), level(l) {}   // NOLINT: an Across is an edge at level 0
};

class CellList : public CellSupply {
 public:
  struct Place {
    std::int32_t x, y;
  };
  // Cells first .. first + length - 1 lie in row y, at columns x, x + 1, ...
  struct Run {
    std::int64_t first, length;
    std::int32_t x, y;
  };
  // A cell with an edge or a corner, and the kind of each of its edges, by its way out (WAYS), and of each corner (CORNERS).
  // Across::CELL: a cell is there. level: an OUTLET's fixed head (m), 0 at the others.
  struct Edges {
    std::int64_t          cell;
    std::array<Across, 4> kind;
    std::array<double, 4> level;
    std::array<Across, 4> corner_kind;
    std::array<double, 4> corner_level;
  };
  // The four diagonal neighbors, (dx, dy).
  static constexpr std::array<std::array<int, 2>, 4> CORNERS = {{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};
  // All that the list holds, to be sent from rank to rank.
  struct Parts {
    std::vector<Run>   runs;    // in the order of the cells
    std::vector<Edges> edges;   // in the order of the cells
  };

  // Cell n is at places[n]. `edge(x, y)`: the kind of the edge towards a place that is not in the list, an Across or an
  // EdgeAcross; it is asked of the places beside a cell and at its corners only. The rows of `by_row` are the raster's that y counts.
  template <class EdgeKind>
  CellList(const std::vector<Place>& places, RowGeometry by_row, const EdgeKind& edge) : by_row_(std::move(by_row)) {
    for (std::size_t n = 0; n < places.size(); n++) {
      const Place p = places[n];
      if (p.y < 0 || p.y >= by_row_.rows())
        throw std::invalid_argument("CellList: cell " + std::to_string(n) + " is in row " + std::to_string(p.y) +
                                    ", and there are lengths and areas for rows 0 to " + std::to_string(by_row_.rows() - 1));
      if (!runs_.empty() && runs_.back().y == p.y && runs_.back().x + runs_.back().length == p.x) runs_.back().length++;
      else runs_.push_back({static_cast<std::int64_t>(n), 1, p.x, p.y});
    }
    sort_places();
    for (std::int64_t cell = 0; cell < cells_; cell++) {
      const Place p = place(cell);
      Edges       e{cell, {}, {}, {}, {}};
      bool        any = false;
      for (std::size_t k = 0; k < WAYS.size(); k++) {
        e.kind[k] = Across::CELL;
        if (across(p, WAYS[k]) >= 0) continue;
        any       = true;
        const EdgeAcross beyond = edge(p.x + WAYS[k].dx, p.y + WAYS[k].dy);
        e.kind[k]               = beyond.kind;
        e.level[k]              = beyond.kind == Across::OUTLET ? beyond.level : 0.0;
        if (has_cell(e.kind[k]))
          throw std::invalid_argument("CellList: the edge of the cell at " + name(cell) + " was given a kind that has a cell across it");
        // The rise is taken from the cell opposite the edge (cell_supply.hpp).
        if (e.kind[k] == Across::EDGE_TOPOSLOPE && across(p, WAYS[k ^ 1]) < 0)
          throw std::invalid_argument(
              "CellList: the cell at " + name(cell) +
              " is at the border of the raster, where under boundaries.land: neumann_toposlope the ground goes on with the slope "
              "between it and the cell opposite, and the list has no cell opposite");
      }
      for (std::size_t k = 0; k < CORNERS.size(); k++) {
        e.corner_kind[k] = Across::CELL;
        if (at(p.x + CORNERS[k][0], p.y + CORNERS[k][1]) >= 0) continue;
        any                     = true;
        const EdgeAcross beyond = edge(p.x + CORNERS[k][0], p.y + CORNERS[k][1]);
        e.corner_kind[k]        = beyond.kind;
        e.corner_level[k]       = beyond.kind == Across::OUTLET ? beyond.level : 0.0;
      }
      if (any) edges_.push_back(e);
    }
  }

  // What lies at a place beside cell `cell` that has no cell, its side or its corner towards (dx, dy): the kind and, at an
  // OUTLET, the level. Asked of a cell that has a record (an edge or a corner) only.
  EdgeAcross beyond(const std::int64_t cell, const int dx, const int dy) const {
    const auto e = std::lower_bound(edges_.begin(), edges_.end(), cell, [](const Edges& a, const std::int64_t c) { return a.cell < c; });
    if (e == edges_.end() || e->cell != cell) throw std::logic_error("CellList: the cell at " + name(cell) + " has no edge or corner");
    for (std::size_t k = 0; k < WAYS.size(); k++)
      if (WAYS[k].dx == dx && WAYS[k].dy == dy) return {e->kind[k], e->level[k]};
    for (std::size_t k = 0; k < CORNERS.size(); k++)
      if (CORNERS[k][0] == dx && CORNERS[k][1] == dy) return {e->corner_kind[k], e->corner_level[k]};
    throw std::logic_error("CellList: no side or corner of a cell towards (" + std::to_string(dx) + ", " + std::to_string(dy) + ")");
  }

  // The land cells of a raster in the raster's own order, row by row, so that a sum over them keeps its order.
  // cover(row * cols + column) is LAND, SEA, OUTSIDE or OUTLET_COVER (across.hpp). `border`: the kind of an edge at the
  // raster's border, as RasterFaces has it. ground(row * cols + column): an outlet's ground, the level of the edges towards
  // it, asked of outlets alone; a raster with an outlet and no ground for it is refused.
  template <class Cover>
  static CellList from_raster(const int rows, const int cols, const Cover& cover, RowGeometry by_row, const Across border) {
    return from_raster(rows, cols, cover, std::move(by_row), border, [](const std::int64_t) -> double {
      throw std::invalid_argument("CellList: the raster has an outlet, and no ground was given for it");
    });
  }
  template <class Cover, class Ground>
  static CellList from_raster(const int rows, const int cols, const Cover& cover, RowGeometry by_row, const Across border,
                              const Ground& ground) {
    std::vector<Place> places;
    for (std::int32_t y = 0; y < rows; y++)
      for (std::int32_t x = 0; x < cols; x++)
        if (is_land(cover(static_cast<std::int64_t>(y) * cols + x))) places.push_back({x, y});
    return CellList(places, std::move(by_row), [&](const std::int32_t x, const std::int32_t y) -> EdgeAcross {
      if (x < 0 || x >= cols || y < 0 || y >= rows) return border;
      const std::int64_t k = static_cast<std::int64_t>(y) * cols + x;
      if (is_outlet(cover(k))) return {Across::OUTLET, ground(k)};
      return is_outside(cover(k)) ? Across::CATCHMENT_BOUNDARY : Across::COAST;
    });
  }

  // From the parts of a list that was made and checked elsewhere.
  CellList(Parts parts, RowGeometry by_row)
      : runs_(std::move(parts.runs)), edges_(std::move(parts.edges)), by_row_(std::move(by_row)) {
    sort_places();
  }
  Parts parts() const { return {runs_, edges_}; }

  // ---- places ----
  Place place(const std::int64_t cell) const {
    const auto after = std::upper_bound(runs_.begin(), runs_.end(), cell, [](const std::int64_t c, const Run& r) { return c < r.first; });
    if (cell < 0 || cell >= cells_) throw std::out_of_range("CellList: there is no cell " + std::to_string(cell));
    const Run& run = *(after - 1);
    return {run.x + static_cast<std::int32_t>(cell - run.first), run.y};
  }
  // The cell at a place, or -1 where the list has none.
  std::int64_t at(const std::int32_t x, const std::int32_t y) const {
    const auto after = std::upper_bound(by_place_.begin(), by_place_.end(), std::pair{y, x},
                                        [&](const std::pair<std::int32_t, std::int32_t>& p, const std::size_t r) {
                                          return p < std::pair{runs_[r].y, runs_[r].x};
                                        });
    if (after == by_place_.begin()) return -1;
    const Run& run = runs_[*(after - 1)];
    return run.y == y && x - run.x < run.length ? run.first + (x - run.x) : -1;
  }

  // ---- files ----
  // The list's numbers out of a raster `cols` wide, and back into one, where a place without a cell keeps what it has.
  template <class T>
  std::vector<T> take_from(const T* raster, const int cols) const {
    std::vector<T> field(static_cast<std::size_t>(cells_));
    for (const Run& r : runs_) {
      const T* from = raster + static_cast<std::int64_t>(r.y) * cols + r.x;
      std::copy(from, from + r.length, field.begin() + r.first);
    }
    return field;
  }
  template <class T, class U>
  void put_into(const std::vector<T>& field, U* raster, const int cols) const {
    if (field.size() != static_cast<std::size_t>(cells_))
      throw std::invalid_argument("CellList: a field of " + std::to_string(field.size()) + " numbers for " + std::to_string(cells_) + " cells");
    for (const Run& r : runs_)
      for (std::int64_t n = 0; n < r.length; n++)
        raster[static_cast<std::int64_t>(r.y) * cols + r.x + n] = static_cast<U>(field[static_cast<std::size_t>(r.first + n)]);
  }

  // ---- the supply ----
  std::int64_t cells() const override { return cells_; }
  void         neighbors(const std::int64_t cell, std::vector<std::int64_t>& to) const override {
    const Place p = place(cell);
    for (const Way way : WAYS)
      if (const std::int64_t other = across(p, way); other >= 0) to.push_back(other);
  }
  std::string name(const std::int64_t cell) const override {
    const Place p = place(cell);
    return at_row_and_column(p.y, p.x);
  }
  double area(const std::int64_t cell) const override { return by_row_.area(place(cell).y); }

 private:
  // Four, in the order of WAYS.
  void faces(const std::int64_t cell, std::vector<SuppliedFace>& out) const override {
    const Place  p    = place(cell);
    const Edges* edge = nullptr;   // looked up at the first of them
    for (std::size_t k = 0; k < WAYS.size(); k++) {
      SuppliedFace f{.other = across(p, WAYS[k]), .G = by_row_.G(p.y, k)};
      if (f.other < 0) {
        if (!edge) edge = &*std::lower_bound(edges_.begin(), edges_.end(), cell, [](const Edges& e, const std::int64_t c) { return e.cell < c; });
        f.kind  = edge->kind[k];
        f.level = edge->level[k];
        if (f.kind == Across::EDGE_TOPOSLOPE) f.rise_from = across(p, WAYS[k ^ 1]);
      }
      out.push_back(f);
    }
  }
  std::int64_t across(const Place p, const Way way) const { return at(p.x + way.dx, p.y + way.dy); }

  // The runs by row and column, and the count of the cells. Two cells in one place are refused.
  void sort_places() {
    cells_ = runs_.empty() ? 0 : runs_.back().first + runs_.back().length;
    by_place_.resize(runs_.size());
    std::iota(by_place_.begin(), by_place_.end(), std::size_t{0});
    std::sort(by_place_.begin(), by_place_.end(), [&](const std::size_t a, const std::size_t b) {
      return std::pair{runs_[a].y, runs_[a].x} < std::pair{runs_[b].y, runs_[b].x};
    });
    for (std::size_t k = 1; k < by_place_.size(); k++) {
      const Run &before = runs_[by_place_[k - 1]], &run = runs_[by_place_[k]];
      if (before.y == run.y && run.x < before.x + before.length)
        throw std::invalid_argument("CellList: two cells of the list are at " + at_row_and_column(run.y, run.x));
    }
  }

  std::vector<Run>         runs_;
  std::vector<Edges>       edges_;
  RowGeometry              by_row_;
  std::vector<std::size_t> by_place_;   // the runs' numbers, by row and then by column
  std::int64_t             cells_ = 0;
};

}  // namespace wtm
