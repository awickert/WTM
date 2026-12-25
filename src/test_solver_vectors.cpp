// Unit cases for the solver on vectors and matrices that no DMDA made (src/face_matrix.hpp, and the way update()
// registers its functions, src/transient_groundwater.cpp), for any number of ranks.
//
// The matrix is held against DMCreateMatrix's, place for place. The registration is held against the DMDA's own on a
// small nonlinear diffusion problem, one residual and one Jacobian for both, with Anderson, Newton and Picard: the
// iterates, the norms and the counts are the same to the last bit. Then the same problem with the land alone dealt to
// the ranks in regions of no regular shape, one rank with no cell at all, on vectors with ghosts of VecCreateGhost.
// There the sums run in another order and GAMG builds another preconditioner, so the answer is compared within a bound.
//
// doctest's main lives in test_dmda_gather.cpp; this TU only registers TEST_CASEs.

#include "doctest.h"
#include "face_matrix.hpp"
#include "grid_geometry.hpp"
#include "layout.hpp"
#include "test_shapes.hpp"

#include <petscsnes.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

using test_shapes::Shape;
using wtm::Across;
using wtm::NaturalCell;
using wtm::OwnCell;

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

DM grid_of(const Shape& s) {
  DM da;
  DMDACreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DMDA_STENCIL_STAR, s.cols(), s.rows(), PETSC_DECIDE,
               PETSC_DECIDE, 1, 1, nullptr, nullptr, &da);
  DMSetFromOptions(da);
  DMSetUp(da);
  return da;
}

// ---- the problem ----
// x - start + sum over the faces of G e (x_c - x_n) - source = 0 on land, x = 0 in the ocean, where e is the harmonic
// mean of T = exp(x / 10) at the two cells. An implicit step of the model's own equation, scaled so that Anderson
// converges on it. Everything that goes with a cell comes from its number on the map.
struct Row {
  PetscInt place;                  // the cell in a vector with ghosts
  PetscInt global;                 // and among the unknowns of all ranks
  int      natural;
  bool     land;
  int      faces = 0;
  std::array<PetscInt, 4> across;  // the neighbor in a vector with ghosts; -1: ocean that no vector holds, whose head is 0
  std::array<PetscInt, 4> column;  // and among the unknowns; -1 likewise
  std::array<double, 4>   G;
};
double start_of(const Row& r) { return r.land ? 2.5 + 2.4 * std::sin(1.7 * r.natural) : 0.0; }
double source_of(const Row& r) { return r.land ? 0.3 + 0.2 * std::cos(0.9 * r.natural) : 0.0; }
double wall_of(const int a, const int b) { return 0.1 + 0.05 * std::sin(0.6 * (std::min(a, b) + 3.0 * std::max(a, b))); }
double T_of(const double x) { return std::exp(x / 10.0); }

struct Problem {
  std::vector<Row> rows;                     // this rank's cells, in the order of its vectors
  Vec              ghosted = nullptr;
  void (*update)(const Problem&, Vec) = nullptr;   // the ghost update into `ghosted`
  const wtm::Layout* layout = nullptr;

  void residual(const double* x, double* f) const {   // x with ghosts, f by own cells
    for (std::size_t n = 0; n < rows.size(); n++) {
      const Row&   r = rows[n];
      const double c = x[r.place];
      double       v = r.land ? c - start_of(r) - source_of(r) : c;
      for (int k = 0; r.land && k < r.faces; k++) {
        const double o = r.across[k] < 0 ? 0.0 : x[r.across[k]];
        v += r.G[k] * 2.0 * T_of(c) * T_of(o) / (T_of(c) + T_of(o)) * (c - o);
      }
      f[n] = v;
    }
  }
  // The residual's derivative, or (`frozen`) Picard's operator, e held.
  void matrix(const double* x, Mat A, const bool frozen) const {
    MatZeroEntries(A);
    for (const Row& r : rows) {
      const double            c = x[r.place];
      std::array<PetscInt, 5> cols{r.global};
      std::array<double, 5>   vals{1.0};
      int                     count = 1;
      for (int k = 0; r.land && k < r.faces; k++) {
        const double o = r.across[k] < 0 ? 0.0 : x[r.across[k]];
        const double a = T_of(c), b = T_of(o), e = 2.0 * a * b / (a + b);
        const double by_c = frozen ? 0.0 : 0.2 * a * b * b / ((a + b) * (a + b)) * (c - o);   // de/dc (c - o)
        const double by_o = frozen ? 0.0 : 0.2 * b * a * a / ((a + b) * (a + b)) * (c - o);
        vals[0] += r.G[k] * (e + by_c);
        cols[count]   = r.column[k];
        vals[count++] = r.G[k] * (by_o - e);
      }
      MatSetValues(A, 1, &r.global, count, cols.data(), vals.data(), INSERT_VALUES);
    }
    MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY);
  }
};

// ---- the callbacks: the DMDA's form, and the plain one ----
PetscErrorCode dmda_residual(DMDALocalInfo* at, void* x, void* f, void* p) {
  static_cast<Problem*>(p)->residual(static_cast<PetscScalar**>(x)[at->gys] + at->gxs, static_cast<PetscScalar**>(f)[at->ys] + at->xs);
  return 0;
}
PetscErrorCode dmda_jacobian(DMDALocalInfo* at, void* x, Mat, Mat P, void* p) {
  static_cast<Problem*>(p)->matrix(static_cast<PetscScalar**>(x)[at->gys] + at->gxs, P, false);
  return 0;
}
PetscErrorCode plain_residual(SNES, Vec x, Vec f, void* ctx) {
  const Problem& p = *static_cast<Problem*>(ctx);
  p.update(p, x);
  const PetscScalar* from;
  PetscScalar*       to;
  VecGetArrayRead(p.ghosted, &from);
  VecGetArray(f, &to);
  p.residual(from, to);
  VecRestoreArray(f, &to);
  VecRestoreArrayRead(p.ghosted, &from);
  return 0;
}
PetscErrorCode plain_matrix(Vec x, Mat P, void* ctx, const bool frozen) {
  const Problem& p = *static_cast<Problem*>(ctx);
  p.update(p, x);
  const PetscScalar* from;
  VecGetArrayRead(p.ghosted, &from);
  p.matrix(from, P, frozen);
  VecRestoreArrayRead(p.ghosted, &from);
  return 0;
}
PetscErrorCode plain_jacobian(SNES, Vec x, Mat, Mat P, void* ctx) { return plain_matrix(x, P, ctx, false); }
PetscErrorCode picard_operator(SNES, Vec x, Mat, Mat P, void* ctx) { return plain_matrix(x, P, ctx, true); }
PetscErrorCode picard_rhs(SNES, Vec, Vec b, void* ctx) {
  const Problem& p = *static_cast<Problem*>(ctx);
  PetscScalar*   to;
  VecGetArray(b, &to);
  for (std::size_t n = 0; n < p.rows.size(); n++) to[n] = start_of(p.rows[n]) + source_of(p.rows[n]);
  VecRestoreArray(b, &to);
  return 0;
}

// ---- a solve, and all that it did ----
enum class Method { ANDERSON, NEWTON, PICARD };
const char* name_of(const Method m) { return m == Method::ANDERSON ? "anderson" : m == Method::NEWTON ? "newton" : "picard"; }

struct Solve {
  std::vector<std::vector<double>> iterates;   // this rank's cells at every iteration
  std::vector<double>              norms;
  PetscInt                         iterations = 0, evaluations = 0, linear = 0;
  SNESConvergedReason              reason = SNES_CONVERGED_ITERATING;
};
PetscErrorCode record(SNES snes, PetscInt, PetscReal norm, void* ctx) {
  Solve& s = *static_cast<Solve*>(ctx);
  Vec    x;
  SNESGetSolution(snes, &x);
  PetscInt           own;
  const PetscScalar* a;
  VecGetLocalSize(x, &own);
  VecGetArrayRead(x, &a);
  s.iterates.emplace_back(a, a + own);
  VecRestoreArrayRead(x, &a);
  s.norms.push_back(norm);
  return 0;
}

// `da` given: registered with the DMDA, the solver holding it. Not given: on plain vectors, no DM anywhere, as
// transient_groundwater.cpp does it.
Solve solve(Problem& p, const Method method, DM da, Vec like) {
  Solve s;
  SNES  snes;
  Vec   x, r;
  Mat   A = nullptr;
  VecDuplicate(like, &x);
  VecDuplicate(like, &r);
  SNESCreate(PETSC_COMM_WORLD, &snes);
  const std::string prefix = std::string("sv_") + name_of(method) + "_";
  const auto option = [&](const char* key, const char* value) {
    PetscOptionsSetValue(nullptr, ("-" + prefix + key).c_str(), value);
  };
  option("snes_rtol", "1e-12");
  option("snes_stol", "0");
  option("snes_max_it", "200");
  if (method == Method::ANDERSON) {
    option("snes_type", "anderson");
    option("snes_anderson_m", "10");
    option("snes_anderson_beta", "0.5");
    option("snes_anderson_restart_type", "periodic");
    option("snes_anderson_restart", "20");
  } else {
    option("snes_type", "newtonls");
    option("snes_linesearch_type", method == Method::NEWTON ? "bt" : "basic");
    option("ksp_type", method == Method::NEWTON ? "gmres" : "cg");
    option("ksp_rtol", "1e-6");
    option("pc_type", "gamg");
    option("pc_gamg_agg_nsmooths", "0");
  }
  SNESSetOptionsPrefix(snes, prefix.c_str());
  if (da) SNESSetDM(snes, da);
  if (method != Method::ANDERSON && !da)
    A = wtm::make_matrix(PETSC_COMM_WORLD, static_cast<PetscInt>(p.rows.size()), [&](const PetscInt n, PetscInt* columns) {
      const Row& row = p.rows[static_cast<std::size_t>(n)];
      columns[0]     = row.global;
      std::copy_n(row.column.begin(), row.faces, columns + 1);
      return 1 + row.faces;
    });
  if (method == Method::PICARD) {
    if (da) DMCreateMatrix(da, &A);
    SNESSetPicard(snes, r, picard_rhs, A, A, picard_operator, &p);
  } else if (da) {
    DMDASNESSetFunctionLocal(da, INSERT_VALUES, dmda_residual, &p);
    if (method == Method::NEWTON) DMDASNESSetJacobianLocal(da, dmda_jacobian, &p);
  } else {
    SNESSetFunction(snes, r, plain_residual, &p);
    if (method == Method::NEWTON) SNESSetJacobian(snes, A, A, plain_jacobian, &p);
  }
  SNESSetFromOptions(snes);
  SNESMonitorSet(snes, record, &s, nullptr);
  PetscScalar* a;
  VecGetArray(x, &a);
  for (std::size_t n = 0; n < p.rows.size(); n++) a[n] = start_of(p.rows[n]);
  VecRestoreArray(x, &a);
  SNESSolve(snes, nullptr, x);
  SNESGetConvergedReason(snes, &s.reason);
  SNESGetIterationNumber(snes, &s.iterations);
  SNESGetNumberFunctionEvals(snes, &s.evaluations);
  SNESGetLinearSolveIterations(snes, &s.linear);
  SNESDestroy(&snes);
  MatDestroy(&A);
  VecDestroy(&x);
  VecDestroy(&r);
  return s;
}

const std::array<std::array<int, 2>, 4> kAcross{{{0, 1}, {0, -1}, {1, 0}, {-1, 0}}};   // E, W, j+1, j-1

// The problem over the DMDA's layout: every cell of the map an unknown, ocean too.
Problem whole_grid(const Shape& s, const wtm::Layout& layout, DM da) {
  Problem  p;
  PetscInt gxs, gys, gxm;
  DMDAGetGhostCorners(da, &gxs, &gys, nullptr, &gxm, nullptr, nullptr);
  for (int n = 0; n < layout.own(); n++) {
    const auto natural = static_cast<int>(layout.natural_of(OwnCell{n}).v);
    const int  j = natural / s.cols(), i = natural % s.cols();
    Row        r{layout.local_of(OwnCell{n}).v, layout.global_of(NaturalCell{natural}), natural, s.land(j, i), 0, {}, {}, {}};
    for (const auto& [dj, di] : kAcross) {
      const int b = j + dj, a = i + di;
      if (b < 0 || a < 0 || b >= s.rows() || a >= s.cols()) continue;
      r.across[r.faces]   = (b - gys) * gxm + (a - gxs);
      r.column[r.faces]   = layout.global_of(NaturalCell{b * s.cols() + a});
      r.G[r.faces++]      = wall_of(natural, b * s.cols() + a);
    }
    p.rows.push_back(r);
  }
  DMCreateLocalVector(da, &p.ghosted);
  p.layout = &layout;
  p.update = [](const Problem& of, Vec x) { of.layout->update_ghosts(x, of.ghosted); };
  return p;
}

// The problem over the land alone, each cell with the rank whose seed is nearest. The last rank gets nothing where
// there are three or more.
Problem irregular(const Shape& s, Vec& like) {
  std::vector<int> land;
  for (int k = 0; k < s.rows() * s.cols(); k++)
    if (s.land(k / s.cols(), k % s.cols())) land.push_back(k);
  const int              with_cells = rank_count() >= 3 ? rank_count() - 1 : rank_count();
  std::map<int, int>     owner;
  std::vector<PetscInt>  first(static_cast<std::size_t>(rank_count()) + 1, 0);
  for (const int k : land) {
    double nearest = 1e30;
    for (int r = 0; r < with_cells; r++) {
      const int    seed = land[(2 * r + 1) * land.size() / (2 * with_cells)];
      const double dj = k / s.cols() - seed / s.cols(), di = k % s.cols() - seed % s.cols(), d = dj * dj + di * di;
      if (d < nearest) { nearest = d; owner[k] = r; }
    }
    first[static_cast<std::size_t>(owner[k]) + 1]++;
  }
  for (std::size_t r = 1; r < first.size(); r++) first[r] += first[r - 1];
  std::map<int, PetscInt> global;
  std::vector<PetscInt>   next(first);
  for (const int k : land) global[k] = next[static_cast<std::size_t>(owner[k])]++;

  Problem                 p;
  std::map<int, PetscInt> place;
  std::vector<PetscInt>   ghosts;
  const PetscInt          mine = first[static_cast<std::size_t>(my_rank())];
  const PetscInt          own  = first[static_cast<std::size_t>(my_rank()) + 1] - mine;
  for (const int k : land) {
    if (owner[k] != my_rank()) continue;
    const int j = k / s.cols(), i = k % s.cols();
    Row       r{global[k] - mine, global[k], k, true, 0, {}, {}, {}};
    for (const auto& [dj, di] : kAcross) {
      const int b = j + dj, a = i + di, o = b * s.cols() + a;
      if (b < 0 || a < 0 || b >= s.rows() || a >= s.cols()) continue;
      r.G[r.faces] = wall_of(k, o);
      if (!s.land(b, a)) {
        r.across[r.faces] = r.column[r.faces] = -1;
      } else {
        r.column[r.faces] = global[o];
        if (owner[o] == my_rank()) {
          r.across[r.faces] = global[o] - mine;
        } else {
          if (!place.count(o)) {
            place[o] = own + static_cast<PetscInt>(ghosts.size());
            ghosts.push_back(global[o]);
          }
          r.across[r.faces] = place[o];
        }
      }
      r.faces++;
    }
    p.rows.push_back(r);
  }
  VecCreateGhost(PETSC_COMM_WORLD, own, PETSC_DETERMINE, static_cast<PetscInt>(ghosts.size()), ghosts.data(), &like);
  // the numbers with ghosts are the local form of `like`, which the solver's own vectors do not share
  VecGhostGetLocalForm(like, &p.ghosted);
  static Vec held;
  held     = like;
  p.update = [](const Problem&, Vec x) {
    VecCopy(x, held);
    VecGhostUpdateBegin(held, INSERT_VALUES, SCATTER_FORWARD);
    VecGhostUpdateEnd(held, INSERT_VALUES, SCATTER_FORWARD);
  };
  return p;
}

// The last iterate over the whole map, the same on every rank; 0 where no rank has a cell.
std::vector<double> on_the_map(const Shape& s, const Problem& p, const Solve& of) {
  std::vector<double> all(static_cast<std::size_t>(s.rows()) * s.cols(), 0.0);
  for (std::size_t n = 0; n < p.rows.size(); n++) all[static_cast<std::size_t>(p.rows[n].natural)] = of.iterates.back()[n];
  MPI_Allreduce(MPI_IN_PLACE, all.data(), static_cast<int>(all.size()), MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
  return all;
}

std::vector<Shape> to_solve() {
  std::vector<Shape> some;
  for (const Shape& s : test_shapes::all())
    if (s.name == test_shapes::all().front().name || s.name == "landscape nested" || s.name == "landscape corsica4" ||
        s.name == "landscape minneopa8")
      some.push_back(s);
  return some;
}

}  // namespace

TEST_CASE("solver: the matrix from the faces is DMCreateMatrix's, place for place") {
  for (const Shape& s : test_shapes::all()) {
    CAPTURE(s.name);
    DM                da = grid_of(s);
    const wtm::Layout layout(da);
    Parameters        p;
    ArrayPack         a;
    p.southern_edge   = 41.3;
    p.ns_deg_per_cell = 0.5;
    p.ew_deg_per_cell = 0.7;
    p.ncells_y        = s.rows();
    p.ncells_x        = s.cols();
    cell_size_area(p, a);
    Vec own, mask, ground;
    DMCreateGlobalVector(da, &own);
    DMCreateLocalVector(da, &mask);
    DMCreateLocalVector(da, &ground);
    const auto fill = [&](Vec v, const auto& of) {
      {
        const auto w = layout.write_own(own);
        for (int n = 0; n < layout.own(); n++) {
          const auto k = static_cast<int>(layout.natural_of(OwnCell{n}).v);
          w[OwnCell{n}] = of(k / s.cols(), k % s.cols());
        }
      }
      layout.update_ghosts(own, v);
    };
    fill(mask, [&](const int j, const int i) { return s.land(j, i) ? 1.0 : 0.0; });
    fill(ground, [&](const int j, const int i) { return test_shapes::ground(s, j, i); });
    const wtm::FaceTable faces(layout, wtm::RasterFaces(p, a, Across::EDGE_SEA_LEVEL), mask, ground);

    Mat made = wtm::make_face_matrix(PETSC_COMM_WORLD, layout, faces), theirs;
    DMCreateMatrix(da, &theirs);
    PetscInt from, to, their_from, their_to;
    MatGetOwnershipRange(made, &from, &to);
    MatGetOwnershipRange(theirs, &their_from, &their_to);
    REQUIRE(from == their_from);
    REQUIRE(to == their_to);
    long wrong = 0;
    for (PetscInt row = from; row < to; row++) {
      const auto row_of = [&](Mat A) {
        PetscInt           count;
        const PetscInt*    cols;
        const PetscScalar* vals;
        MatGetRow(A, row, &count, &cols, &vals);
        std::vector<std::pair<PetscInt, double>> r;
        for (PetscInt k = 0; k < count; k++) r.emplace_back(cols[k], vals[k]);
        MatRestoreRow(A, row, &count, &cols, &vals);
        return r;
      };
      wrong += row_of(made) != row_of(theirs);
    }
    CHECK(wrong == 0);
    MatType type, their_type;
    MatGetType(made, &type);
    MatGetType(theirs, &their_type);
    CHECK(std::string(type) == their_type);
    MatDestroy(&made);
    MatDestroy(&theirs);
    VecDestroy(&own);
    VecDestroy(&mask);
    VecDestroy(&ground);
    DMDestroy(&da);
  }
}

TEST_CASE("solver: without the DMDA, the same iterates and counts to the last bit") {
  for (const Shape& s : to_solve())
    for (const Method method : {Method::ANDERSON, Method::NEWTON, Method::PICARD}) {
      CAPTURE(s.name);
      CAPTURE(name_of(method));
      DM                da = grid_of(s);
      const wtm::Layout layout(da);
      Problem           p = whole_grid(s, layout, da);
      Vec               like;
      DMCreateGlobalVector(da, &like);
      const Solve with = solve(p, method, da, like), without = solve(p, method, nullptr, like);
      CHECK(with.reason > 0);
      CHECK(with.iterations >= 2);
      CHECK(without.reason == with.reason);
      CHECK(without.iterations == with.iterations);
      CHECK(without.evaluations == with.evaluations);
      CHECK(without.linear == with.linear);
      CHECK(without.norms == with.norms);
      CHECK(without.iterates == with.iterates);
      VecDestroy(&p.ghosted);
      VecDestroy(&like);
      DMDestroy(&da);
    }
}

// The solves stop at 1e-12 of the first residual, which is of order 1 to 100 here, and the residual's derivative is
// at least 1 on the diagonal, so 1e-9 leaves room for the stop, not for a wrong neighbor.
TEST_CASE("solver: regions of any shape, land alone, a rank with no cell: the same answer") {
  for (const Shape& s : to_solve())
    for (const Method method : {Method::ANDERSON, Method::NEWTON, Method::PICARD}) {
      CAPTURE(s.name);
      CAPTURE(name_of(method));
      DM                da = grid_of(s);
      const wtm::Layout layout(da);
      Problem           grid = whole_grid(s, layout, da);
      Vec               like, like_regions;
      DMCreateGlobalVector(da, &like);
      const Solve on_grid = solve(grid, method, da, like);
      Problem     land    = irregular(s, like_regions);
      const Solve on_land = solve(land, method, nullptr, like_regions);
      CHECK(on_land.reason > 0);
      CHECK(std::abs(on_land.iterations - on_grid.iterations) <= 1);
      const auto a = on_the_map(s, grid, on_grid), b = on_the_map(s, land, on_land);
      double     worst = 0.0;
      for (std::size_t k = 0; k < a.size(); k++) worst = std::max(worst, std::abs(a[k] - b[k]));
      CHECK(worst < 1e-9);
      VecGhostRestoreLocalForm(like_regions, &land.ghosted);
      VecDestroy(&like_regions);
      VecDestroy(&grid.ghosted);
      VecDestroy(&like);
      DMDestroy(&da);
    }
}
