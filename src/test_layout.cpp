// Unit cases for the layout over the DMDA (src/layout.hpp), for 1, 2 and 4 ranks (tests/run_unit_tests.sh runs these
// and more). They hold it against the DMDA itself: PETSc's own [j][i] views, its ghost update, its ordering (AO), its
// local numbering and its ownership ranges. Each case reads the numbers the layout hands a loop, through the layout.
//
// doctest's main lives in test_dmda_gather.cpp; this TU only registers TEST_CASEs.

#include "doctest.h"
#include "grid_geometry.hpp"
#include "layout.hpp"
#include "test_shapes.hpp"

#include <array>
#include <concepts>
#include <utility>
#include <vector>

using test_shapes::Shape;
using wtm::Across;
using wtm::LocalCell;
using wtm::NaturalCell;
using wtm::OwnCell;

// ---- the wrong use does not compile ----
template <class V, class Cell>
concept Indexes = requires(const V& v, const Cell c) { v[c]; };
template <class V, class Cell>
concept Writes = requires(const V& v, const Cell c) { v[c] = 1.0; };

static_assert(Indexes<wtm::OwnView<const double>, OwnCell>);
static_assert(!Indexes<wtm::OwnView<const double>, LocalCell>, "a ghost read through an own view");
static_assert(!Indexes<wtm::OwnView<const double>, NaturalCell>, "a natural number as a place in an array");
static_assert(!Indexes<wtm::OwnView<const double>, int>, "a bare number as a cell");
static_assert(Indexes<wtm::LocalView<const double>, LocalCell>);
static_assert(!Indexes<wtm::LocalView<const double>, OwnCell>, "an own cell's number as a place among the ghosts");
static_assert(!Indexes<wtm::LocalView<const double>, NaturalCell>, "a natural number as a place in an array");
static_assert(!Indexes<wtm::LocalView<const double>, int>, "a bare number as a cell");
static_assert(Writes<wtm::OwnView<double>, OwnCell> && Writes<wtm::LocalView<double>, LocalCell>);
static_assert(!Writes<wtm::OwnView<const double>, OwnCell> && !Writes<wtm::LocalView<const double>, LocalCell>);
static_assert(!std::copy_constructible<wtm::OwnView<double>> && std::movable<wtm::OwnView<double>>);
static_assert(!std::convertible_to<LocalCell, OwnCell> && !std::convertible_to<OwnCell, LocalCell>);

namespace {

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

// A DMDA made as the model makes it, a layout over it, and vectors of both kinds holding `poison` until filled.
struct Fixture {
  static constexpr double poison = -999.0;
  int           rows, cols;
  DM            da = nullptr;
  DMDALocalInfo at;
  Fixture(const int rows_, const int cols_) : rows(rows_), cols(cols_) {
    DMDACreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DMDA_STENCIL_STAR, cols, rows, PETSC_DECIDE,
                 PETSC_DECIDE, 1, 1, nullptr, nullptr, &da);
    DMSetFromOptions(da);
    DMSetUp(da);
    DMDAGetLocalInfo(da, &at);
  }
  ~Fixture() {
    for (Vec v : made) VecDestroy(&v);
    DMDestroy(&da);
  }
  Vec global() { return keep(true); }
  Vec local() { return keep(false); }
  // A global vector whose cells hold of(j, i), written through PETSc's own view.
  template <class Of>
  Vec field(const Of& of) {
    Vec           v = global();
    PetscScalar** a;
    DMDAVecGetArray(da, v, &a);
    for (int j = at.ys; j < at.ys + at.ym; j++)
      for (int i = at.xs; i < at.xs + at.xm; i++) a[j][i] = of(j, i);
    DMDAVecRestoreArray(da, v, &a);
    return v;
  }
  // The same with ghosts, brought by PETSc's own update.
  template <class Of>
  Vec field_with_ghosts(const Of& of) {
    Vec g = field(of), l = local();
    DMGlobalToLocalBegin(da, g, INSERT_VALUES, l);
    DMGlobalToLocalEnd(da, g, INSERT_VALUES, l);
    return l;
  }

 private:
  Vec keep(const bool of_all) {
    Vec v;
    if (of_all) DMCreateGlobalVector(da, &v);
    else DMCreateLocalVector(da, &v);
    VecSet(v, poison);
    made.push_back(v);
    return v;
  }
  std::vector<Vec> made;
};

// Maps to number: the shapes' sizes, and strips and sizes that no rank count divides.
std::vector<std::pair<int, int>> sizes() {
  std::vector<std::pair<int, int>> all = {{16, 16}, {4, 13}, {13, 4}, {11, 1}, {1, 11}, {3, 100}, {100, 3}};
  for (const Shape& s : test_shapes::all()) all.emplace_back(s.rows(), s.cols());
  return all;
}

double number(const int j, const int i) { return 1000.0 * j + i + 0.25; }

}  // namespace

TEST_CASE("layout: the numbering, the global numbers and the owners are the DMDA's") {
  for (const auto& [rows, cols] : sizes()) {
    CAPTURE(rows);
    CAPTURE(cols);
    Fixture           grid(rows, cols);
    const wtm::Layout layout(grid.da);
    AO                ao;
    DMDAGetAO(grid.da, &ao);
    ISLocalToGlobalMapping mapping;
    DMGetLocalToGlobalMapping(grid.da, &mapping);
    const PetscInt* range;   // each rank's first global number
    Vec             v = grid.global();
    VecGetOwnershipRanges(v, &range);

    REQUIRE(layout.own() == grid.at.xm * grid.at.ym);
    int n = 0;
    for (int j = grid.at.ys; j < grid.at.ys + grid.at.ym; j++)
      for (int i = grid.at.xs; i < grid.at.xs + grid.at.xm; i++, n++) {
        const OwnCell c{n};
        CHECK(layout.natural_of(c).v == j * cols + i);
        CHECK(layout.global_of(layout.natural_of(c)) == range[my_rank()] + n);   // an own cell's place in the vector
        CHECK(layout.owner_of(layout.natural_of(c)) == my_rank());
      }
    for (int k = 0; k < rows * cols; k++) {
      const NaturalCell c{k};
      PetscInt          global = k;
      AOApplicationToPetsc(ao, 1, &global);
      CHECK(layout.global_of(c) == global);
      const int owner = layout.owner_of(c);
      CHECK((global >= range[owner] && global < range[owner + 1]));
    }
    int ghosts = 0;
    for (const LocalCell c : layout.held()) {
      const PetscInt local = c.v;
      PetscInt       global;
      ISLocalToGlobalMappingApply(mapping, 1, &local, &global);   // what MatSetValuesLocal would do with the number
      CHECK(global == layout.global_of(layout.natural_of(c)));
      ghosts += layout.owner_of(layout.natural_of(c)) != my_rank();
    }
    CHECK(ghosts == static_cast<int>(layout.held().size()) - layout.own());
    if (rank_count() > 1 && rows * cols > 100) CHECK(ghosts > 0);   // the case has ghosts to number
  }
}

TEST_CASE("layout: a cell's faces are what [j][i+1], [j][i-1], [j+1][i], [j-1][i] read, in that order") {
  for (const Across edge : {Across::EDGE_TOPOSLOPE, Across::EDGE_SEA_LEVEL})
    for (const Shape& s : test_shapes::all()) {
      CAPTURE(s.name);
      Fixture           grid(s.rows(), s.cols());
      const wtm::Layout layout(grid.da);
      Parameters        p;
      ArrayPack         a;
      p.southern_edge   = 41.3;
      p.ns_deg_per_cell = 0.5;
      p.ew_deg_per_cell = 0.7;
      p.ncells_y        = s.rows();
      p.ncells_x        = s.cols();
      cell_size_area(p, a);
      const wtm::RasterFaces raster(p, a, edge);
      Vec mask   = grid.field_with_ghosts([&](const int j, const int i) { return s.land(j, i) ? 1.0 : 0.0; });
      Vec ground = grid.field_with_ghosts([&](const int j, const int i) { return test_shapes::ground(s, j, i); });
      Vec head   = grid.field_with_ghosts([&](const int j, const int i) { return number(j, i); });

      const wtm::FaceTable faces(layout, raster, mask, ground);
      PetscScalar **       x, **z, **m;
      DMDAVecGetArrayRead(grid.da, head, &x);
      DMDAVecGetArrayRead(grid.da, ground, &z);
      DMDAVecGetArrayRead(grid.da, mask, &m);
      {
        const auto view = layout.read_local(head);
        int        n = 0, land = 0, land_beside_ghost_land = 0;
        for (int j = grid.at.ys; j < grid.at.ys + grid.at.ym; j++)
          for (int i = grid.at.xs; i < grid.at.xs + grid.at.xm; i++, n++) {
            CAPTURE(j);
            CAPTURE(i);
            const OwnCell c{n};
            CHECK(view[layout.local_of(c)] == x[j][i]);
            CHECK(faces.area(c) == a.cell_area[j]);
            CHECK(faces.area_in_solve(c) == p.cellsize_n_s_metres * p.cellsize_n_s_metres / a.geom_ew[j]);
            const auto                  f = faces.of(c);
            const std::array<int, 4>    dj = {0, 0, 1, -1}, di = {1, -1, 0, 0};
            const std::array<double, 4> G = {a.geom_ew[j], a.geom_ew[j], a.geom_jp1[j], a.geom_jm1[j]};
            for (int k = 0; k < 4; k++) {
              CAPTURE(k);
              const int  jj = j + dj[k], ii = i + di[k];
              const bool off = jj < 0 || jj >= s.rows() || ii < 0 || ii >= s.cols();
              CHECK(f[k].G == G[k]);
              if (off) {
                CHECK(f[k].kind == edge);
                CHECK(f[k].rise == (edge == Across::EDGE_TOPOSLOPE ? z[j][i] - z[j - dj[k]][i - di[k]] : 0.0));
              } else {
                CHECK(view[f[k].other] == x[jj][ii]);
                CHECK(f[k].kind == (m[jj][ii] == 0 ? Across::OCEAN : Across::CELL));
                CHECK(f[k].rise == 0.0);
                const bool ghost = layout.owner_of(layout.natural_of(f[k].other)) != my_rank();
                land_beside_ghost_land += s.land(j, i) && ghost && f[k].kind == Across::CELL;
              }
            }
            land += s.land(j, i);
          }
        // The two shapes made for the cut do what they are for.
        int least = land, cut = land_beside_ghost_land;
        MPI_Allreduce(MPI_IN_PLACE, &least, 1, MPI_INT, MPI_MIN, PETSC_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &cut, 1, MPI_INT, MPI_MIN, PETSC_COMM_WORLD);
        if (rank_count() == 2 || rank_count() == 4) {
          if (s.name == "a rank without land") CHECK(least == 0);
          if (s.name == "land cut by the ranks") CHECK(cut > 0);   // on every rank
        }
      }
      DMDAVecRestoreArrayRead(grid.da, head, &x);
      DMDAVecRestoreArrayRead(grid.da, ground, &z);
      DMDAVecRestoreArrayRead(grid.da, mask, &m);
    }
}

// What the lists owe the pass, asked of the mask itself and not of the rows they are made from: every land cell is
// computed, every other cell is either computed or outside and is not land, once each, and 1/T is read at every land
// cell and its four neighbors, no place twice. And the counts are the rows', so nothing more is visited than they say.
TEST_CASE("layout: the cells a pass visits hold every land cell and every neighbor of one, each once") {
  for (const Shape& s : test_shapes::all()) {
    CAPTURE(s.name);
    Fixture           grid(s.rows(), s.cols());
    const wtm::Layout layout(grid.da);
    const wtm::CellBox own{grid.at.xs, grid.at.ys, grid.at.xm, grid.at.ym}, ghosted{grid.at.gxs, grid.at.gys, grid.at.gxm, grid.at.gym};
    const wtm::PassRows  rows(own, ghosted, [&](const int j, const int i) { return s.land(j, i); });
    const wtm::PassCells cells(layout, rows), every(layout, wtm::PassRows::every_cell(own, ghosted));

    std::vector<int> computed(layout.own(), 0), outside(layout.own(), 0), read(grid.at.gxm * grid.at.gym, 0);
    for (const OwnCell c : cells.computed()) computed[c.v]++;
    for (const OwnCell c : cells.outside()) outside[c.v]++;
    for (const LocalCell c : cells.read()) read[c.v]++;
    const auto place = [&](const int j, const int i) { return (j - grid.at.gys) * grid.at.gxm + i - grid.at.gxs; };
    int n = 0;
    for (int j = grid.at.ys; j < grid.at.ys + grid.at.ym; j++)
      for (int i = grid.at.xs; i < grid.at.xs + grid.at.xm; i++, n++) {
        CAPTURE(j);
        CAPTURE(i);
        CHECK(computed[n] + outside[n] == 1);
        CHECK((!s.land(j, i) || computed[n] == 1));
        if (computed[n] == 0) continue;
        CHECK(read[place(j, i)] == 1);
        if (i + 1 < s.cols()) CHECK(read[place(j, i + 1)] == 1);
        if (i > 0) CHECK(read[place(j, i - 1)] == 1);
        if (j + 1 < s.rows()) CHECK(read[place(j + 1, i)] == 1);
        if (j > 0) CHECK(read[place(j - 1, i)] == 1);
      }
    for (const int times : read) CHECK(times <= 1);
    CHECK(static_cast<long>(cells.computed().size()) == rows.computed_cells());
    CHECK(static_cast<long>(cells.read().size()) == rows.transmissivity_cells());

    CHECK(static_cast<int>(every.computed().size()) == layout.own());
    CHECK(every.outside().empty());
    CHECK(static_cast<int>(every.read().size()) == grid.at.gxm * grid.at.gym);
  }
}

TEST_CASE("layout: every held cell has its owner's value after a ghost update, and the new one after the next") {
  for (const auto& [rows, cols] : sizes()) {
    CAPTURE(rows);
    CAPTURE(cols);
    Fixture           grid(rows, cols);
    const wtm::Layout layout(grid.da);
    Vec               field = grid.global(), with_ghosts = grid.local();   // poison everywhere
    for (const double added : {0.0, 0.5}) {
      {
        const auto w = layout.write_own(field);
        for (int n = 0; n < layout.own(); n++) w[OwnCell{n}] = 3.0 * layout.natural_of(OwnCell{n}).v + added;
      }
      layout.update_ghosts(field, with_ghosts);
      const auto r = layout.read_local(with_ghosts);
      for (const LocalCell c : layout.held()) CHECK(r[c] == 3.0 * layout.natural_of(c).v + added);
    }
  }
}

TEST_CASE("layout: a field goes to rank 0 in the grid's order and comes back the same") {
  for (const auto& [rows, cols] : sizes()) {
    CAPTURE(rows);
    CAPTURE(cols);
    Fixture             grid(rows, cols);
    wtm::Layout         layout(grid.da);
    Vec                 field = grid.global(), back = grid.global();
    std::vector<double> whole;
    {
      const auto w = layout.write_own(field);
      for (int n = 0; n < layout.own(); n++) w[OwnCell{n}] = 3.0 * layout.natural_of(OwnCell{n}).v + 0.25;
    }
    layout.to_zero(field, whole);
    REQUIRE(whole.size() == (my_rank() == 0 ? static_cast<std::size_t>(rows * cols) : 0u));
    for (std::size_t k = 0; k < whole.size(); k++) CHECK(whole[k] == 3.0 * k + 0.25);
    layout.from_zero(whole.data(), back);
    const auto r = layout.read_own(back), was = layout.read_own(field);
    for (int n = 0; n < layout.own(); n++) CHECK(r[OwnCell{n}] == was[OwnCell{n}]);
  }
}

TEST_CASE("layout: a view gives its array back, is empty when moved from, and refuses the wrong kind of vector") {
  Fixture           grid(16, 16);
  const wtm::Layout layout(grid.da);
  Vec               field = grid.global(), with_ghosts = grid.local();
  PetscReal         norm;
  VecNorm(field, NORM_2, &norm);   // PETSc keeps this answer until an array it gave out to be written comes back
  REQUIRE(norm > 0.0);
  {
    auto w = layout.write_own(field);
    const wtm::OwnView<double> taken = std::move(w);
    CHECK(!w);
    REQUIRE(taken);
    for (int n = 0; n < layout.own(); n++) taken[OwnCell{n}] = 0.0;
  }
  VecNorm(field, NORM_2, &norm);
  CHECK(norm == 0.0);
  CHECK(!wtm::OwnView<const double>());

  // The arrays PETSc hands a callback, indexed [j][i], seen as cells.
  Vec           numbered = grid.field_with_ghosts([](const int j, const int i) { return number(j, i); });
  PetscScalar **x, **f;
  DMDAVecGetArray(grid.da, numbered, &x);
  DMDAVecGetArray(grid.da, field, &f);
  {
    const auto xv = layout.read_local_rows(x);
    const auto fv = layout.write_own_rows(f);
    CHECK(layout.read_own_rows(f)[OwnCell{0}] == f[grid.at.ys][grid.at.xs]);
    CHECK(!layout.read_own_rows(nullptr));
    CHECK(!layout.write_local_rows(nullptr));
    for (int n = 0; n < layout.own(); n++) fv[OwnCell{n}] = 2.0 * xv[layout.local_of(OwnCell{n})];
  }
  for (int j = grid.at.ys; j < grid.at.ys + grid.at.ym; j++)
    for (int i = grid.at.xs; i < grid.at.xs + grid.at.xm; i++) CHECK(f[j][i] == 2.0 * number(j, i));
  DMDAVecRestoreArray(grid.da, numbered, &x);
  DMDAVecRestoreArray(grid.da, field, &f);

  if (rank_count() > 1) {
    CHECK_THROWS(layout.read_own(with_ghosts));
    CHECK_THROWS(layout.read_local(field));
  }
}
