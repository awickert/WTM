// Unit cases for the list of cells (src/cell_list.hpp, src/share_cell_list.hpp): first by itself against the map it was
// made from and against the raster's faces, then under the layout, the face table, the pass and the matrix, for any number
// of ranks. The map of its own has an irregular outline, a hole with ocean and outside in it, and a neck one cell wide.
//
// doctest's main lives in test_dmda_gather.cpp; this TU only registers TEST_CASEs.

#include "doctest.h"
#include "cell_list.hpp"
#include "face_flux.hpp"
#include "face_matrix.hpp"
#include "grid_geometry.hpp"
#include "layout.hpp"
#include "network_of_study_area.hpp"
#include "raster_faces.hpp"
#include "share_cell_list.hpp"
#include "test_shapes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using wtm::Across;
using wtm::CellList;
using wtm::LocalCell;
using wtm::NaturalCell;
using wtm::OwnCell;

namespace {

// '#' land, '.' ocean, 'x' outside the study area.
using Map = std::vector<std::string>;
const Map STUDY_AREA = {
    "xxxxxxxxxxxxx",
    "xx###xxxx...x",
    "x#####xx###.x",
    "x##x##xx####.",
    "x##.#######.x",   // the neck: columns 6 and 7
    "xx####xx###xx",
    "xxx##xxxx#xxx",
    "xxxxxxxxxxxxx"};

int  rows(const Map& m) { return static_cast<int>(m.size()); }
int  cols(const Map& m) { return static_cast<int>(m[0].size()); }
char at(const Map& m, const std::int64_t y, const std::int64_t x) {
  return y < 0 || y >= rows(m) || x < 0 || x >= cols(m) ? ' ' : m[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)];
}
auto cover_of(const Map& m) {
  return [&m](const std::int64_t c) {
    const char what = at(m, c / cols(m), c % cols(m));
    return what == '#' ? wtm::LAND : what == '.' ? wtm::SEA : wtm::OUTSIDE;
  };
}
double ground(const std::int64_t y, const std::int64_t x) { return 300.0 + 40.0 * std::sin(1.7 * static_cast<double>(y) + 0.9 * static_cast<double>(x)); }

// Every row has lengths of its own.
struct Grid {
  Parameters p;
  ArrayPack  a;
  explicit Grid(const Map& m) {
    p.southern_edge   = 41.3;
    p.ns_deg_per_cell = 0.5;
    p.ew_deg_per_cell = 0.7;
    p.ncells_y        = rows(m);
    p.ncells_x        = cols(m);
    cell_size_area(p, a);
  }
};
CellList list_of(const Map& m, const Across border = Across::COAST) {
  const Grid g(m);
  return CellList::from_raster(rows(m), cols(m), cover_of(m), wtm::RowGeometry(g.a), border);
}
std::vector<wtm::SuppliedFace> faces_of(const CellList& list, const std::int64_t cell) {
  std::vector<wtm::SuppliedFace> f;
  list.faces_of(
      cell, [](std::int64_t) { return wtm::LAND; },
      [&](const std::int64_t c) { return ground(list.place(c).y, list.place(c).x); }, f);
  return f;
}

int rank_count() {
  PetscMPIInt n;
  MPI_Comm_size(PETSC_COMM_WORLD, &n);
  return n;
}
int my_rank() {
  PetscMPIInt r;
  MPI_Comm_rank(PETSC_COMM_WORLD, &r);
  return r;
}

}  // namespace

TEST_CASE("cell list: the land of a map in the map's order, and nothing for any other place") {
  const Map&     m    = STUDY_AREA;
  const CellList list = list_of(m);
  std::int64_t   n    = 0;
  for (std::int32_t y = -1; y <= rows(m); y++)
    for (std::int32_t x = -1; x <= cols(m); x++) {
      CAPTURE(y);
      CAPTURE(x);
      if (at(m, y, x) != '#') {
        CHECK(list.at(x, y) == -1);
        continue;
      }
      CHECK(list.at(x, y) == n);
      CHECK((list.place(n).x == x && list.place(n).y == y));
      CHECK(list.name(n) == "row " + std::to_string(y) + ", column " + std::to_string(x));
      n++;
    }
  CHECK(list.cells() == n);
  CHECK(list.parts().runs.size() < static_cast<std::size_t>(n));
  CHECK_THROWS_AS(list.place(n), std::out_of_range);
  CHECK_THROWS_AS(list.place(-1), std::out_of_range);
}

TEST_CASE("cell list: an edge is a coast towards the ocean and a catchment boundary towards the outside") {
  const Map&             m    = STUDY_AREA;
  const CellList         list = list_of(m);
  std::array<int, 6>     kinds{};   // one a kind of Across
  std::set<std::int64_t> with_an_edge;
  for (std::int64_t c = 0; c < list.cells(); c++) {
    const auto [x, y] = list.place(c);
    CAPTURE(y);
    CAPTURE(x);
    const auto f = faces_of(list, c);
    REQUIRE(f.size() == 4);
    const char beside[4] = {at(m, y, x + 1), at(m, y, x - 1), at(m, y + 1, x), at(m, y - 1, x)};
    std::vector<std::int64_t> neighbors, across;
    list.neighbors(c, neighbors);
    for (std::size_t k = 0; k < 4; k++) {
      CAPTURE(k);
      CHECK(f[k].kind == (beside[k] == '#' ? Across::CELL : beside[k] == '.' ? Across::COAST : Across::CATCHMENT_BOUNDARY));
      CHECK(f[k].other == list.at(x + wtm::WAYS[k].dx, y + wtm::WAYS[k].dy));
      kinds[static_cast<std::size_t>(f[k].kind)]++;
      if (f[k].other >= 0) across.push_back(f[k].other);
      else with_an_edge.insert(c);
    }
    CHECK(neighbors == across);
    for (const auto& d : wtm::CellList::CORNERS)   // a corner with no cell gives a record too (surface water's eight ways)
      if (list.at(x + d[0], y + d[1]) < 0) with_an_edge.insert(c);
  }
  CHECK(kinds[static_cast<std::size_t>(Across::COAST)] > 0);
  CHECK(kinds[static_cast<std::size_t>(Across::CATCHMENT_BOUNDARY)] > 0);
  CHECK(list.parts().edges.size() == with_an_edge.size());   // no record for a cell inside
  CHECK(with_an_edge.size() < static_cast<std::size_t>(list.cells()));
}

// Held against the raster's own supply. The two may differ in one thing: the raster has a cell for the ocean.
TEST_CASE("cell list: a cell's faces and area are those the raster gives it, to the bit") {
  int compared = 0, refused = 0;
  for (const Across border : {Across::COAST, Across::EDGE_TOPOSLOPE}) {
    std::vector<Map> maps = {STUDY_AREA};
    for (const test_shapes::Shape& s : test_shapes::all()) maps.push_back(s.map);
    for (const Map& m : maps) {
      const Grid             g(m);
      const wtm::RasterFaces raster(g.p, g.a, border);
      const auto             z = [&](const std::int64_t c) { return ground(c / cols(m), c % cols(m)); };
      // Land at the border with no land opposite: its ground has no slope to go on with.
      bool no_slope = false;
      for (int y = 0; y < rows(m); y++)
        for (int x = 0; x < cols(m); x++)
          for (const wtm::Way way : wtm::WAYS)
            no_slope |= at(m, y, x) == '#' && at(m, y + way.dy, x + way.dx) == ' ' && at(m, y - way.dy, x - way.dx) != '#';
      if (border == Across::EDGE_TOPOSLOPE && no_slope) {
        CHECK_THROWS_AS(list_of(m, border), std::invalid_argument);
        refused++;
        continue;
      }
      const CellList                 list = list_of(m, border);
      std::vector<wtm::SuppliedFace> theirs;
      for (std::int64_t c = 0; c < list.cells(); c++) {
        const auto [x, y]        = list.place(c);
        const std::int64_t there = static_cast<std::int64_t>(y) * cols(m) + x;
        CAPTURE(there);
        const auto mine = faces_of(list, c);
        raster.faces_of(there, cover_of(m), z, theirs);
        REQUIRE(mine.size() == theirs.size());
        CHECK(list.area(c) == raster.area(there));
        for (std::size_t k = 0; k < mine.size(); k++) {
          CHECK(mine[k].G == theirs[k].G);
          CHECK(mine[k].rise == theirs[k].rise);
          CHECK(mine[k].kind == (theirs[k].kind == Across::OCEAN ? Across::COAST : theirs[k].kind));
          if (mine[k].kind == Across::CELL)
            CHECK(static_cast<std::int64_t>(list.place(mine[k].other).y) * cols(m) + list.place(mine[k].other).x == theirs[k].other);
          compared++;
        }
      }
    }
  }
  CHECK(compared > 0);
  CHECK(refused > 0);
}

TEST_CASE("cell list: the cells may come in any order, each has the same neighbors, and no place holds two") {
  const Map&                   m    = STUDY_AREA;
  const Grid                   g(m);
  const CellList               plain = list_of(m);
  std::vector<CellList::Place> places;
  for (std::int64_t c = plain.cells() - 1; c >= 0; c--) places.push_back(plain.place(c));
  std::swap(places[3], places[17]);
  const auto kind = [&](const std::int32_t x, const std::int32_t y) { return at(m, y, x) == '.' ? Across::COAST : Across::CATCHMENT_BOUNDARY; };
  const CellList turned(places, wtm::RowGeometry(g.a), kind);
  REQUIRE(turned.cells() == plain.cells());
  for (std::int64_t c = 0; c < turned.cells(); c++) {
    const auto p = turned.place(c);
    CAPTURE(c);
    REQUIRE((p.x == places[static_cast<std::size_t>(c)].x && p.y == places[static_cast<std::size_t>(c)].y));
    const auto mine = faces_of(turned, c), theirs = faces_of(plain, plain.at(p.x, p.y));
    for (std::size_t k = 0; k < 4; k++) {
      CHECK(mine[k].kind == theirs[k].kind);
      CHECK(mine[k].G == theirs[k].G);
      if (mine[k].other < 0) continue;
      const auto a = turned.place(mine[k].other), b = plain.place(theirs[k].other);
      CHECK((a.x == b.x && a.y == b.y));
    }
  }

  // THE SURFACE NETWORK TAKES ONLY THE RASTER'S ORDER. A list in another order is a list still, for the groundwater;
  // but the depression hierarchy's ties go by cell number, which is by position (north, then west) only for cells
  // numbered so, and network_of_places refuses another numbering (richdem::dephier::NumberedNorthThenWest).
  const std::vector<float> level_ground(static_cast<std::size_t>(plain.cells()), 1.0f);
  CHECK_NOTHROW(wtm::network_of_list(plain, level_ground));
  CHECK_THROWS_AS(wtm::network_of_list(turned, level_ground), std::logic_error);

  places.push_back(places[5]);
  CHECK_THROWS_AS(CellList(places, wtm::RowGeometry(g.a), kind), std::invalid_argument);
  places.back() = {2, rows(m)};   // a row without lengths
  CHECK_THROWS_AS(CellList(places, wtm::RowGeometry(g.a), kind), std::invalid_argument);
  places.pop_back();
  CHECK_THROWS_AS(CellList(places, wtm::RowGeometry(g.a), [](int, int) { return Across::OCEAN; }), std::invalid_argument);
}

TEST_CASE("cell list: a field out of a raster and back leaves every other place as it was") {
  const Map&          m    = STUDY_AREA;
  const CellList      list = list_of(m);
  std::vector<double> raster;
  for (int c = 0; c < rows(m) * cols(m); c++) raster.push_back(10.0 * c);
  std::vector<double> field = list.take_from(raster.data(), cols(m));
  REQUIRE(field.size() == static_cast<std::size_t>(list.cells()));
  for (std::int64_t c = 0; c < list.cells(); c++)
    CHECK(field[static_cast<std::size_t>(c)] == 10.0 * (static_cast<double>(list.place(c).y) * cols(m) + list.place(c).x));
  for (double& v : field) v += 1.0;
  list.put_into(field, raster.data(), cols(m));
  for (int c = 0; c < rows(m) * cols(m); c++) CHECK(raster[static_cast<std::size_t>(c)] == 10.0 * c + (at(m, c / cols(m), c % cols(m)) == '#' ? 1.0 : 0.0));
  field.pop_back();
  CHECK_THROWS_AS(list.put_into(field, raster.data(), cols(m)), std::invalid_argument);
}

TEST_CASE("cell list: rank 0's reaches every rank, and so does what is wrong with it") {
  const Map&     m      = STUDY_AREA;
  const Grid     g(m);
  const CellList mine   = list_of(m);
  const CellList shared = wtm::share_cell_list(PETSC_COMM_WORLD, [&] {
    CHECK(my_rank() == 0);
    return list_of(m);
  }, wtm::RowGeometry(g.a));
  REQUIRE(shared.cells() == mine.cells());
  for (std::int64_t c = 0; c < mine.cells(); c++) {
    const auto a = faces_of(shared, c), b = faces_of(mine, c);
    CHECK(shared.area(c) == mine.area(c));
    for (std::size_t k = 0; k < 4; k++) CHECK((a[k].other == b[k].other && a[k].kind == b[k].kind && a[k].G == b[k].G));
  }
  const auto broken = [&]() -> CellList { throw std::invalid_argument("two cells in one place"); };
  CHECK_THROWS_WITH_AS(wtm::share_cell_list(PETSC_COMM_WORLD, broken, wtm::RowGeometry(g.a)), "two cells in one place", std::runtime_error);
}

// The groundwater's side of the model on a list, on every rank count: the layout, its ghosts, the faces, one pass of
// fluxes, and the matrix. Nothing here has a place for a cell that is not in the list.
TEST_CASE("cell list: the layout, a pass of fluxes and the matrix, of a study area shared among the ranks") {
  const Map&         m     = STUDY_AREA;
  const CellList     list  = list_of(m);
  const std::int64_t n     = list.cells();
  const int          ranks = rank_count();
  for (const int stretch : {1, 3, 1000}) {   // cells dealt round singly, in threes, and all to rank 0
    CAPTURE(stretch);
    std::vector<std::int32_t> owner;
    if (my_rank() == 0)
      for (std::int64_t c = 0; c < n; c++) owner.push_back(static_cast<std::int32_t>(c / stretch % ranks));
    wtm::Layout layout(PETSC_COMM_WORLD, list, owner.data());

    std::int64_t all = layout.own();
    MPI_Allreduce(MPI_IN_PLACE, &all, 1, MPI_INT64_T, MPI_SUM, PETSC_COMM_WORLD);
    CHECK(all == n);

    // Fields come from rank 0's list of numbers, one a cell.
    const auto on_zero = [&](const auto& of) {
      std::vector<double> a;
      if (my_rank() == 0)
        for (std::int64_t c = 0; c < n; c++) a.push_back(of(c));
      return a;
    };
    const auto z = [&](const std::int64_t c) { return ground(list.place(c).y, list.place(c).x); };
    const auto h = [&](const std::int64_t c) { return z(c) - 5.0 - std::cos(static_cast<double>(c)); };
    const auto t = [&](const std::int64_t c) { return 1.0e3 * (2.0 + std::sin(static_cast<double>(c))); };   // 1/T
    Vec cover = layout.make_vector_with_ghosts(), topo = layout.make_vector_with_ghosts(), tau = layout.make_vector_with_ghosts(),
        head = layout.make_vector_with_ghosts(), x = layout.make_vector(), f = layout.make_vector();
    VecSet(cover, wtm::LAND);   // every cell of a list is
    layout.from_zero_held(on_zero(z).data(), topo);
    layout.from_zero_held(on_zero(t).data(), tau);
    layout.from_zero(on_zero(h).data(), x);
    layout.update_ghosts(x, head);

    const wtm::FaceTable faces(layout, list, cover, topo);
    const wtm::PassCells cells(layout, faces, cover);
    CHECK(cells.computed().size() == static_cast<std::size_t>(layout.own()));
    CHECK(cells.outside().empty());

    double to_sea = 0.0;
    {
      const auto hh = layout.read_local(head), tt = layout.read_local(tau);
      const auto out = layout.write_own(f);
      for (const LocalCell c : cells.read()) {
        CHECK(hh[c] == h(layout.natural_of(c).v));
        CHECK(tt[c] == t(layout.natural_of(c).v));
      }
      for (const OwnCell c : cells.computed()) {
        const LocalCell here = layout.local_of(c);
        out[c] = wtm::sum_over(faces.of(c), [&](const wtm::Face& face) {
          const auto far = wtm::far_side(
              face.kind, face.level, hh[here], tt[here], [&] { return wtm::FarSide{hh[face.other], tt[face.other]}; }, [&] { return face.rise; },
              [&] { return 0.5 * tt[here]; });
          const double q = wtm::face_flux(tt[here], far.tau, face.G, hh[here], far.head);
          if (face.kind == Across::CATCHMENT_BOUNDARY) CHECK(q == 0.0);
          if (face.kind == Across::COAST) to_sea += q;
          return q;
        });
      }
    }
    // What leaves the cells, all together, is what goes to the sea: nothing leaves through the catchment's boundary, and
    // what one cell gives another gets. The two sides of a face between rows have one G.
    double leaves;
    VecSum(f, &leaves);
    MPI_Allreduce(MPI_IN_PLACE, &to_sea, 1, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
    CHECK(to_sea > 0.0);
    CHECK(leaves == doctest::Approx(to_sea).epsilon(1e-12));

    // Back on rank 0: one number for each cell of the list, the same whoever owned it.
    std::vector<double> back;
    layout.to_zero(x, back);
    if (my_rank() == 0) CHECK(back == on_zero(h));
    else CHECK(back.empty());

    // A row for each cell, with a place for itself and one for each neighbor, and none for an edge.
    Mat     A = wtm::make_face_matrix(PETSC_COMM_WORLD, layout, faces);
    MatInfo info;
    PetscInt size;
    MatGetSize(A, &size, nullptr);
    CHECK(size == n);
    MatGetInfo(A, MAT_GLOBAL_SUM, &info);
    std::vector<std::int64_t> neighbors;
    for (std::int64_t c = 0; c < n; c++) list.neighbors(c, neighbors);
    CHECK(info.nz_used == static_cast<double>(n) + static_cast<double>(neighbors.size()));

    MatDestroy(&A);
    for (Vec* v : {&cover, &topo, &tau, &head, &x, &f}) VecDestroy(v);
  }
}

// ---- the surface network ----

TEST_CASE("Cell list: its surface network drains as the map's does, and leaves by the same ways") {
  const CellList     list = list_of(STUDY_AREA, wtm::Across::CATCHMENT_BOUNDARY);
  const Grid         g(STUDY_AREA);
  const int          nx = cols(STUDY_AREA), ny = rows(STUDY_AREA);
  // THE PIT (2026-12-26). Since surface water leaves through a cell's corners too (f41d724a), every cell of STUDY_AREA that
  // touches the outside or the sea at a side or a corner has an exit at its own ground, and the sinusoid's one depression
  // (row 4, column 5, which touches the outside at its upper right corner) drains: both hierarchies held the ocean alone,
  // and the guard below failed. Only (3, 9) and (4, 9) touch nothing but land; the second is put 100 m down, which makes
  // one depression there under either rule (worked out by flooding from the exits, laptop 2026-12-26).
  const auto pit = [](const std::int64_t y, const std::int64_t x) { return y == 4 && x == 9 ? 100.0 : 0.0; };
  std::vector<float> map_ground(static_cast<std::size_t>(nx * ny), 0.0f);
  for (std::int64_t c = 0; c < nx * ny; c++)
    if (wtm::is_land(cover_of(STUDY_AREA)(c)))
      map_ground[static_cast<std::size_t>(c)] = static_cast<float>(ground(c / nx, c % nx) - pit(c / nx, c % nx));

  const auto on_map  = wtm::hierarchy_of_network(wtm::network_of_map(nx, ny, map_ground.data(), g.a.cell_area, cover_of(STUDY_AREA),
                                                                       wtm::Across::CATCHMENT_BOUNDARY));
  const auto on_list = wtm::hierarchy_of_network(wtm::network_of_list(list, list.take_from(map_ground.data(), nx)));
  REQUIRE(on_list.deps.size() == on_map.deps.size());
  REQUIRE(on_list.deps.size() > 1);
  for (std::size_t d = 1; d < on_map.deps.size(); d++) {
    CHECK(on_list.deps[d].out_elev == on_map.deps[d].out_elev);
    CHECK(on_list.deps[d].dep_vol == doctest::Approx(on_map.deps[d].dep_vol));
    CHECK(on_list.spill_leaves_by[d] == on_map.spill_leaves_by[d]);
  }
  const auto  list_by = wtm::cells_leave_by(on_list), map_by = wtm::cells_leave_by(on_map);
  std::size_t to_sea = 0, over_boundary = 0;
  for (std::int64_t c = 0; c < list.cells(); c++) {
    const auto place = list.place(c);
    const auto k     = static_cast<std::size_t>(place.y * nx + place.x), n = static_cast<std::size_t>(c);
    CAPTURE(list.name(c));
    CHECK(on_list.label[n] == on_map.label[k]);
    CHECK(list_by[n] == map_by[k]);
    to_sea += list_by[n] == wtm::ExitKind::COAST;
    over_boundary += list_by[n] == wtm::ExitKind::CATCHMENT_BOUNDARY;
  }
  CHECK(to_sea > 0);
  CHECK(over_boundary > 0);
  CHECK(to_sea + over_boundary == static_cast<std::size_t>(list.cells()));
}

TEST_CASE("Cell list: a corner without a cell is what the cell beside it says it is") {
  // The sea touches the land cells at one corner each: cell 0 at (1, 1) by its lower right, where (2, 1) and (1, 2) are land
  // and know it. Its own exit is the sea, not the boundary on its other sides.
  const Map  m = {"xxxx", "x##x", "x#.x", "xxxx"};
  const Grid g(m);
  const auto net = wtm::network_of_list(list_of(m), {5.0f, 6.0f, 7.0f});
  CHECK(wtm::kinds_of(net.exit_kind) == std::vector<wtm::ExitKind>(3, wtm::ExitKind::COAST));
  CHECK(net.exit_level == std::vector<float>(3, 0.0f));
}
