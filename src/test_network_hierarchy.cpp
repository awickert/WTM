// Unit cases for WTM's adapter to the depression hierarchy (src/network_hierarchy.hpp, src/network_of_cells.hpp; the
// hierarchy itself is the submodule common/dephier, tested in its own repository) on WTM's landscapes and kinds of exit.
//
// A. THE RASTER, AS A NETWORK, gives the raster hierarchy: the hierarchy's raster flood (GetDepressionHierarchy) and the
//    network's agree in every field of the tree, every label and every flow direction, by exact equality, on ground with
//    no two cells alike and on terraces where most cells have an equal. Model: sequentially_coupled's hierarchy of a raster
//    (hierarchy_of_raster) is the network's, written into the raster's arrays.
// B. THE OCEAN LEFT OUT, its place taken by exits at its elevation: the land cells drain as they did.
// C. AN OUTLINE WITH A HOLE AND A ONE-CELL NECK, worked by hand, with the hole a wall and then an exit.
// D. THE TWO KINDS OF EXIT, coast and catchment boundary, told apart in what drains and what spills.
// E. What is refused.
//
// Pure serial logic; compiled into test_dmda.x. doctest's main lives in test_dmda_gather.cpp.

#include "doctest.h"

#include "network_hierarchy.hpp"
#include "network_of_cells.hpp"
#include "test_shapes.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rd = richdem;
namespace dh = richdem::dephier;
using test_shapes::Shape;
using wtm::DRAINS_OUT;
using wtm::ExitKind;
using wtm::NO_RECEIVER;

namespace {

using Cells  = std::vector<wtm::NetworkCell>;
using Labels = std::vector<dh::dh_label_t>;
using Kinds  = std::vector<ExitKind>;
using wtm::kinds_of;

// A shape's ground as the model holds it, its cells' areas by row, and the hierarchy's raster flood on it, whose volumes
// are of cells of area 1 and are not compared.
struct Raster {
  int                            nx, ny;
  std::vector<double>            row_area;
  rd::Array2D<float>             topo;
  rd::Array2D<dh::dh_label_t>    label, final_label;
  rd::Array2D<rd::flowdir_t>     flowdirs;
  dh::DepressionHierarchy<float> deps;

  // `step`: the ground is cut into terraces this high (m); 0 leaves it as it is.
  Raster(const Shape& s, const double step, const float sea)
      : nx(s.cols()), ny(s.rows()), topo(nx, ny, sea), label(nx, ny, dh::NO_DEP), final_label(nx, ny, dh::NO_DEP),
        flowdirs(nx, ny, rd::NO_FLOW) {
    for (int j = 0; j < ny; j++) {
      row_area.push_back(100.0 + 0.7 * j);
      for (int i = 0; i < nx; i++) {
        const double z = test_shapes::ground(s, j, i);
        if (s.land(j, i)) topo(i, j) = static_cast<float>(step > 0.0 ? step * std::floor(z / step) : z);
        else { label(i, j) = dh::OCEAN; final_label(i, j) = dh::OCEAN; }
      }
    }
  }
  void build() { deps = dh::GetDepressionHierarchy<float, rd::Topology::D8>(topo, label, flowdirs); }
  std::size_t size() const { return static_cast<std::size_t>(nx) * ny; }
  wtm::NetworkCell receiver(const std::size_t c) const {
    const int d = flowdirs.data()[c];
    if (d == rd::NO_FLOW) return NO_RECEIVER;
    const auto k = static_cast<std::size_t>(d);
    return static_cast<wtm::NetworkCell>(static_cast<long>(c) + rd::d8y[k] * nx + rd::d8x[k]);
  }
};

bool has_ocean(const Shape& s) {
  return std::any_of(s.map.begin(), s.map.end(), [](const std::string& row) { return row.find('.') != std::string::npos; });
}

wtm::SurfaceNetwork network_of(const Raster& r, const Shape& s) {
  return wtm::network_of_raster(r.nx, r.ny, r.topo.data(), r.row_area, [&](const std::size_t c) {
    return !s.land(static_cast<int>(c) / r.nx, static_cast<int>(c) % r.nx);
  });
}

// The tree: every field the raster flood and the network's share, but the volumes.
void same_tree(const dh::Depression<float>& a, const dh::Depression<float>& b) {
  CHECK(a.pit_cell == b.pit_cell);
  CHECK(a.out_cell == b.out_cell);
  CHECK(a.parent == b.parent);
  CHECK(a.odep == b.odep);
  CHECK(a.geolink == b.geolink);
  CHECK(a.pit_elev == b.pit_elev);
  CHECK(a.out_elev == b.out_elev);
  CHECK(a.lchild == b.lchild);
  CHECK(a.rchild == b.rchild);
  CHECK(a.ocean_parent == b.ocean_parent);
  CHECK(a.ocean_linked == b.ocean_linked);
  CHECK(a.dep_label == b.dep_label);
}
void same(const wtm::Depression& a, const wtm::Depression& b) {
  same_tree(a, b);
  CHECK(a.cell_count == b.cell_count);
  CHECK(a.dep_area == b.dep_area);
  CHECK(a.dep_vol == b.dep_vol);
}
// The cells of leaf d in filling order.
Cells filled_in_order(const wtm::FillingOrder& order, const std::size_t d) {
  return Cells(order.cell.begin() + static_cast<std::ptrdiff_t>(order.first.at(d)),
               order.cell.begin() + static_cast<std::ptrdiff_t>(order.first.at(d + 1)));
}

// The outline. Its cells, with their ground (m):
//        x  1     2     3     4     5     6     7
//   y 1     5     4     5.5         8     9.5
//   y 2     3    hole   1     7     2     9    sea
//   y 3     5.25  6     5.75        8.25  9.75
// Cell (4, 2) is the neck. The sea, at 0 m, is at (7, 2) alone, which the three cells of column 6 touch. Every other
// place with no cell is a wall or, where the case says so, catchment boundary; the hole is what the case says. Numbered in the raster's order:
//          0  1  2     3  4
//          5     6  7  8  9
//         10 11 12    13 14
// An area of 1 m2 each, but for 2 at the cell of 1 m and 3 at the cell of 2 m.
wtm::SurfaceNetwork outline(const wtm::Exit hole, const bool boundary = false) {
  wtm::ListedCells cells;
  cells.x         = {1, 2, 3, 5, 6, 1, 3, 4, 5, 6, 1, 2, 3, 5, 6};
  cells.y         = {1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3};
  cells.elevation = {5.0f, 4.0f, 5.5f, 8.0f, 9.5f, 3.0f, 1.0f, 7.0f, 2.0f, 9.0f, 5.25f, 6.0f, 5.75f, 8.25f, 9.75f};
  cells.area.assign(15, 1.0);
  cells.area[6] = 2.0;
  cells.area[8] = 3.0;
  cells.ocean.assign(15, 0);
  return wtm::network_of_cells(cells, [&](const int x, const int y, const float ground) {
    if (x == 7 && y == 2) return wtm::coast(0.0f);
    if (x == 2 && y == 2) return hole;
    return boundary ? wtm::catchment_boundary(ground) : wtm::Exit{};
  });
}

}  // namespace

TEST_CASE("Network hierarchy: a raster, as a network, has the raster's hierarchy") {
  std::size_t merged = 0, through = 0;
  for (const Shape& s : test_shapes::all()) {
    if (!has_ocean(s)) continue;
    for (const double step : {0.0, 25.0, 80.0})
      for (const float sea : {0.0f, -500.0f, 25.0f}) {
        CAPTURE(s.name);
        CAPTURE(step);
        CAPTURE(sea);
        Raster     r(s, step, sea);
        const auto net  = network_of(r, s);
        const auto made = wtm::hierarchy_of_network(net);
        // model: sequentially_coupled's, on the raster's own arrays
        Raster     mine(s, step, sea);
        const auto deps = wtm::hierarchy_of_raster(mine.topo, mine.row_area, mine.label, mine.final_label, mine.flowdirs);
        r.build();
        REQUIRE(made.deps.size() == r.deps.size());
        REQUIRE(deps.deps.size() == r.deps.size());
        // The filling order goes with the records, and the raster's is the network's.
        CHECK(deps.filling_order.cell == made.filling_order.cell);
        CHECK(deps.filling_order.first == made.filling_order.first);
        CHECK(deps.filling_order.new_level == made.filling_order.new_level);
        REQUIRE(made.filling_order.first.size() == made.deps.size() + 1);
        for (std::size_t d = 0; d < r.deps.size(); d++) {
          CAPTURE(d);
          same_tree(made.deps[d], r.deps[d]);
          same(deps.deps[d], made.deps[d]);
          if (r.deps[d].lchild != dh::NO_VALUE) merged++;
          if (r.deps[d].ocean_parent && r.deps[d].parent != dh::OCEAN) through++;
        }
        REQUIRE(made.label.size() == r.size());
        std::size_t differ = 0, differ_mine = 0;
        for (std::size_t c = 0; c < r.size(); c++) {
          if (made.label[c] != r.label.data()[c] || made.receiver[c] != r.receiver(c)) differ++;
          if (mine.label.data()[c] != made.label[c] || mine.final_label.data()[c] != made.final_label[c] ||
              mine.receiver(c) != made.receiver[c])
            differ_mine++;
        }
        CHECK(differ == 0);
        CHECK(differ_mine == 0);
      }
  }
  // The surfaces must hold depressions that merge, and some that drain through another, or this sees neither.
  CHECK(merged > 0);
  CHECK(through > 0);
}

TEST_CASE("Network hierarchy: with exits in place of the ocean cells the land drains as before") {
  // On ground with no two cells alike. Among equals, and among outlets at one level, the choice may fall otherwise.
  for (const Shape& s : test_shapes::all()) {
    if (!has_ocean(s) || !s.z.empty()) continue;
    CAPTURE(s.name);
    const float      sea = 0.0f;
    const Raster     r(s, 0.0, sea);
    const auto       full = wtm::hierarchy_of_network(network_of(r, s));
    wtm::ListedCells cells;
    Cells            on_map;   // a listed cell's place on the full map
    std::vector<wtm::NetworkCell> id(r.size(), DRAINS_OUT);
    for (int j = 0; j < r.ny; j++)
      for (int i = 0; i < r.nx; i++) {
        if (!s.land(j, i)) continue;
        const auto c = static_cast<wtm::NetworkCell>(j * r.nx + i);
        id[c]        = static_cast<wtm::NetworkCell>(on_map.size());
        on_map.push_back(c);
        cells.x.push_back(i);
        cells.y.push_back(j);
        cells.elevation.push_back(r.topo(i, j));
        cells.area.push_back(r.row_area[static_cast<std::size_t>(j)]);
        cells.ocean.push_back(0);
      }
    // Beyond the map's edge the full raster has a wall, so this has one there too.
    const auto land = wtm::hierarchy_of_network(wtm::network_of_cells(
        cells, [&](const int x, const int y, float) {
          return x >= 0 && x < r.nx && y >= 0 && y < r.ny ? wtm::coast(sea) : wtm::Exit{};
        }));
    for (std::size_t c = 0; c < on_map.size(); c++) {
      CAPTURE(c);
      CHECK(land.label[c] == full.label[on_map[c]]);
      const auto to = full.receiver[on_map[c]];
      CHECK(land.receiver[c] == (to == NO_RECEIVER ? NO_RECEIVER : id[to]));
    }
  }
}

TEST_CASE("Network hierarchy: an outline with a hole and a one-cell neck, the hole a wall") {
  const auto net = outline(wtm::Exit{});
  // (4, 2), the neck, joins the two sides; nothing joins (1, 2) to (3, 2), across the hole.
  CHECK(std::vector<wtm::NetworkCell>(net.neighbors_of(7).begin(), net.neighbors_of(7).end()) == Cells{6, 2, 3, 8, 13, 12});
  CHECK(std::vector<wtm::NetworkCell>(net.neighbors_of(5).begin(), net.neighbors_of(5).end()) == Cells{0, 1, 11, 10});
  for (std::size_t c = 0; c < net.cells(); c++) CHECK((wtm::kind_of(net.exit_kind[c]) == ExitKind::COAST) == (c == 4 || c == 9 || c == 14));

  // The pits are at 1, 2 and 3 m: depressions 1, 2 and 3. 1 and 3 meet at 4 m and make 4; 4 meets 2 at the neck, 7 m, and
  // makes 5; 5 spills to the sea over (6, 2), 9 m.
  const auto h = wtm::hierarchy_of_network(net);
  REQUIRE(h.deps.size() == 6);
  CHECK(h.label == Labels{3, 1, 1, 2, 0, 3, 1, 1, 2, 0, 3, 1, 1, 2, 0});
  CHECK(h.final_label == Labels{4, 1, 4, 5, 0, 3, 1, 4, 2, 0, 4, 4, 4, 5, 0});
  CHECK(h.receiver == Cells{5, 6, 6, 8, DRAINS_OUT, NO_RECEIVER, NO_RECEIVER, 6, NO_RECEIVER, DRAINS_OUT, 5, 6, 6, 8, DRAINS_OUT});
  CHECK(h.deps[0].ocean_linked == Labels{5});
  CHECK(kinds_of(h.spill_leaves_by) == Kinds{ExitKind::NONE, ExitKind::NONE, ExitKind::NONE, ExitKind::NONE, ExitKind::NONE, ExitKind::COAST});

  struct Hand { unsigned pit, out; float sill; dh::dh_label_t parent, odep, geolink, l, r; unsigned count; double area, vol; };
  const dh::dh_label_t none = dh::NO_VALUE;
  const Hand hand[] = {{6, 1, 4.0f, 4, 3, 3, none, none, 2, 3.0, 6.0},
                       {8, 7, 7.0f, 5, 4, 1, none, none, 1, 3.0, 15.0},
                       {5, 1, 4.0f, 4, 1, 1, none, none, 1, 1.0, 1.0},
                       {6, 7, 7.0f, 5, 2, 2, 1, 3, 9, 10.0, 26.5},
                       {6, 9, 9.0f, 0, none, 0, 4, 2, 12, 15.0, 69.25}};
  for (std::size_t d = 1; d < h.deps.size(); d++) {
    CAPTURE(d);
    const auto& dep = h.deps[d];
    const Hand& by  = hand[d - 1];
    CHECK(dep.pit_cell == by.pit);
    CHECK(dep.out_cell == by.out);
    CHECK(dep.out_elev == by.sill);
    CHECK(dep.parent == by.parent);
    CHECK(dep.odep == by.odep);
    CHECK(dep.geolink == by.geolink);
    CHECK(dep.lchild == by.l);
    CHECK(dep.rchild == by.r);
    CHECK(dep.ocean_parent == (d == 5));
    CHECK(dep.cell_count == by.count);
    CHECK(dep.dep_area == doctest::Approx(by.area));
    CHECK(dep.dep_vol == doctest::Approx(by.vol));
  }
  // Each leaf's cells from the lowest up (the filling order). No two cells are alike here, so every cell is a level.
  CHECK(filled_in_order(h.filling_order, 1) == Cells{6, 1, 2, 12, 11, 7});
  CHECK(filled_in_order(h.filling_order, 2) == Cells{8, 3, 13});
  CHECK(filled_in_order(h.filling_order, 3) == Cells{5, 0, 10});
  CHECK(h.filling_order.first == std::vector<std::size_t>{0, 0, 6, 9, 12, 12, 12});   // the merged depressions have none
  CHECK(h.filling_order.new_level == std::vector<std::uint8_t>(12, 1));
}

TEST_CASE("Network hierarchy: an outline with a hole and a one-cell neck, the hole an exit at 3.5 m") {
  // 1 and 3 spill into the hole at its level, above their ground, before they can meet; 2 still spills over the neck into
  // 1 and leaves through it, so nothing merges.
  const auto h = wtm::hierarchy_of_network(outline(wtm::Exit{wtm::tag(ExitKind::CATCHMENT_BOUNDARY), 3.5f}));
  REQUIRE(h.deps.size() == 4);
  CHECK(h.label == Labels{3, 1, 1, 2, 0, 3, 1, 1, 2, 0, 3, 1, 1, 2, 0});
  CHECK(h.final_label == Labels{0, 0, 0, 0, 0, 3, 1, 0, 2, 0, 0, 0, 0, 0, 0});
  for (const std::size_t d : {1, 2, 3}) {
    CHECK(h.deps[d].ocean_parent);
    CHECK(h.deps[d].lchild == dh::NO_VALUE);
  }
  CHECK(h.deps[1].out_elev == 3.5f);
  CHECK(h.deps[1].out_cell == 6);
  CHECK(h.deps[1].parent == dh::OCEAN);
  CHECK(h.deps[1].dep_vol == doctest::Approx(5.0));
  CHECK(h.deps[3].out_elev == 3.5f);
  CHECK(h.deps[3].out_cell == 5);
  CHECK(h.deps[3].parent == dh::OCEAN);
  CHECK(h.deps[3].dep_vol == doctest::Approx(0.5));
  CHECK(h.deps[2].out_elev == 7.0f);
  CHECK(h.deps[2].out_cell == 7);
  CHECK(h.deps[2].parent == 1);
  CHECK(h.deps[2].geolink == 1);
  CHECK(h.deps[2].dep_vol == doctest::Approx(15.0));
  CHECK(h.deps[1].ocean_linked == Labels{2});
  CHECK(kinds_of(h.spill_leaves_by) ==
        Kinds{ExitKind::NONE, ExitKind::CATCHMENT_BOUNDARY, ExitKind::NONE, ExitKind::CATCHMENT_BOUNDARY});
}

TEST_CASE("Network hierarchy: an outline that is a catchment boundary, with one place of coast") {
  // Every cell of the outline touches a place with no cell, so every one is on the boundary. The three pits drain out where
  // they stand; the rest run inward to them; and the three cells beside the sea, which is lower than their ground, to it.
  const auto net = outline(wtm::Exit{}, true);
  const auto B = ExitKind::CATCHMENT_BOUNDARY, S = ExitKind::COAST;
  CHECK(kinds_of(net.exit_kind) == Kinds{B, B, B, B, S, B, B, B, B, S, B, B, B, B, S});
  for (std::size_t c = 0; c < net.cells(); c++)
    CHECK(net.exit_level[c] == (wtm::kind_of(net.exit_kind[c]) == S ? 0.0f : net.elevation[c]));
  const auto h = wtm::hierarchy_of_network(net);
  CHECK(h.deps.size() == 1);
  CHECK(h.receiver == Cells{5, 6, 6, 8, DRAINS_OUT, DRAINS_OUT, DRAINS_OUT, 6, DRAINS_OUT, DRAINS_OUT, 5, 6, 6, 8, DRAINS_OUT});
  CHECK(kinds_of(h.cell_leaves_by) == Kinds{B, B, B, B, S, B, B, B, B, S, B, B, B, B, S});
}

TEST_CASE("Network hierarchy: two lakes side by side, one spilling over the boundary and one to the coast") {
  // Six cells in a row: boundary | 3  1  5  2  4  3.5 | sea at 0. The lake on the 1 spills at the first cell, by that
  // cell's own exit. The lake on the 2 spills at the 4, its own cell, onto the 3.5, which drains to the sea.
  const wtm::ListedCells cells{{0, 1, 2, 3, 4, 5}, std::vector<int>(6, 0), {3.0f, 1.0f, 5.0f, 2.0f, 4.0f, 3.5f},
                               std::vector<double>(6, 1.0), std::vector<std::uint8_t>(6, 0)};
  const auto h = wtm::hierarchy_of_network(wtm::network_of_cells(cells, [](const int x, const int y, const float ground) {
    if (y != 0) return wtm::Exit{};
    return x < 0 ? wtm::catchment_boundary(ground) : wtm::coast(0.0f);
  }));
  REQUIRE(h.deps.size() == 3);
  CHECK(h.label == Labels{1, 1, 1, 2, 2, 0});
  CHECK(h.receiver == Cells{1, NO_RECEIVER, 1, NO_RECEIVER, 3, DRAINS_OUT});
  CHECK(h.deps[1].out_elev == 3.0f);
  CHECK(h.deps[1].out_cell == 0);
  CHECK(h.deps[2].out_elev == 4.0f);
  CHECK(h.deps[2].out_cell == 4);
  CHECK(h.deps[1].dep_vol == doctest::Approx(2.0));
  CHECK(h.deps[2].dep_vol == doctest::Approx(2.0));
  const auto none = ExitKind::NONE;
  CHECK(kinds_of(h.cell_leaves_by) == Kinds{none, none, none, none, none, ExitKind::COAST});
  CHECK(kinds_of(h.spill_leaves_by) == Kinds{none, ExitKind::CATCHMENT_BOUNDARY, ExitKind::COAST});
  // Until 2026-12-26 this case also moved water on the hierarchy with the stage-0 FillSpillMerge on cells
  // (src/fsm_on_cells.hpp, deleted then): each lake kept its 2 m3, 4 m3 went over the boundary and 5 m3 to the sea.
  // The fully coupled model books its water by these two arrays through src/network_of_study_area.hpp;
  // src/test_cell_list.cpp holds the way each cell of a list leaves, and tests/lake_in_solve_budget what leaves
  // to the sea against what the inputs say must leave.
}

TEST_CASE("Network hierarchy: a flat that reaches an exit at its own level drains by it") {
  // Three cells at 2 m, the last on the boundary. A pit of the flat taken first would make a depression of no depth.
  const wtm::ListedCells cells{{0, 1, 2}, {0, 0, 0}, {2.0f, 2.0f, 2.0f}, {1.0, 1.0, 1.0}, {0, 0, 0}};
  const auto h = wtm::hierarchy_of_network(wtm::network_of_cells(cells, [](const int x, const int y, const float ground) {
    return x == 3 && y == 0 ? wtm::catchment_boundary(ground) : wtm::Exit{};
  }));
  CHECK(h.deps.size() == 1);
  CHECK(h.receiver == Cells{1, 2, DRAINS_OUT});
}

TEST_CASE("Network hierarchy: what is refused") {
  SUBCASE("water with nowhere to go") {
    auto net = outline(wtm::Exit{});
    net.exit_kind.assign(net.cells(), wtm::tag(ExitKind::NONE));
    CHECK_THROWS(wtm::hierarchy_of_network(net));
  }
  SUBCASE("a piece with no way out beside one that has it") {
    // Without the neck (cell 7) the left side has none.
    wtm::SurfaceNetwork net = outline(wtm::Exit{});
    std::vector<wtm::NetworkCell> kept;
    std::vector<std::size_t>      first = {0};
    for (std::size_t c = 0; c < net.cells(); c++) {
      for (const auto b : net.neighbors_of(c))
        if (c != 7 && b != 7) kept.push_back(b);
      first.push_back(kept.size());
    }
    net.neighbor = kept;
    net.first    = first;
    CHECK_THROWS(wtm::hierarchy_of_network(net));
    // WTM's hint, which is about its mask, is the adapter's.
    std::string why;
    try { wtm::hierarchy_of_network(net); } catch (const std::runtime_error& e) { why = e.what(); }
    CHECK(why.find("can reach neither an ocean cell nor an exit") != std::string::npos);
    CHECK(why.find("where the mask has an outlet, the rest of its outline is closed") != std::string::npos);
  }
  SUBCASE("a connection written at one end only") {
    auto net = outline(wtm::Exit{});
    net.neighbor[net.first[7]] = 9;   // the neck names (6, 2), two columns away, in place of cell 6
    CHECK_THROWS(wtm::hierarchy_of_network(net));
  }
  SUBCASE("cells out of the raster's order") {
    wtm::ListedCells cells{{1, 0}, {0, 0}, {1.0f, 2.0f}, {1.0, 1.0}, {0, 0}};
    CHECK_THROWS(wtm::network_of_cells(cells, [](int, int, float) { return wtm::coast(0.0f); }));
  }
}
