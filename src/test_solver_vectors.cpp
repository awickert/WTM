// Unit cases for the solver on vectors and matrices that no DMDA made (src/face_matrix.hpp, and the way update()
// registers its functions, src/transient_groundwater.cpp), for any number of ranks.
//
// The matrix is held against DMCreateMatrix's, place for place. The registration is held against the DMDA's own on a
// small nonlinear diffusion problem, one residual and one Jacobian for both, with Anderson, Newton and Picard: the
// iterates, the norms and the counts are the same to the last bit. Then the same problem on a layout made from an owner
// map: the land alone, dealt to the ranks in regions of no regular shape, one rank with no cell at all.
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
#include <memory>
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

// ---- a map, its layout and its faces ----
struct Ground {
  Shape                           shape;
  DM                              da;
  std::unique_ptr<wtm::Layout>    layout;
  std::unique_ptr<wtm::FaceTable> faces;

  // `owner` for a layout of the land alone; without it, the DMDA's.
  explicit Ground(const Shape& s, const std::vector<std::int32_t>* owner = nullptr) : shape(s), da(grid_of(s)) {
    std::vector<double> mask, ground;   // read on rank 0
    for (int j = 0; j < s.rows(); j++)
      for (int i = 0; i < s.cols(); i++) {
        mask.push_back(s.land(j, i) ? 1.0 : 0.0);
        ground.push_back(test_shapes::ground(s, j, i));
      }
    if (owner) layout = std::make_unique<wtm::Layout>(PETSC_COMM_WORLD, s.rows(), s.cols(), owner->data(), mask.data());
    else layout = std::make_unique<wtm::Layout>(da);
    Parameters p;
    ArrayPack  a;
    p.southern_edge   = 41.3;
    p.ns_deg_per_cell = 0.5;
    p.ew_deg_per_cell = 0.7;
    p.ncells_y        = s.rows();
    p.ncells_x        = s.cols();
    cell_size_area(p, a);
    Vec m = layout->make_vector_with_ghosts(), z = layout->make_vector_with_ghosts();
    layout->from_zero_held(mask.data(), m);
    layout->from_zero_held(ground.data(), z);
    faces = std::make_unique<wtm::FaceTable>(*layout, wtm::RasterFaces(p, a, Across::EDGE_SEA_LEVEL), m, z);
    VecDestroy(&m);
    VecDestroy(&z);
  }
  ~Ground() {
    faces.reset();
    layout.reset();   // before its DMDA
    DMDestroy(&da);
  }
  Ground(const Ground&)            = delete;
  Ground& operator=(const Ground&) = delete;
};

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
  std::array<PetscInt, 4> across;  // the neighbor in a vector with ghosts
  std::array<PetscInt, 4> column;  // and among the unknowns; -1: ocean that no rank holds
  std::array<double, 4>   G;
};
double start_of(const Row& r) { return r.land ? 2.5 + 2.4 * std::sin(1.7 * r.natural) : 0.0; }
double source_of(const Row& r) { return r.land ? 0.3 + 0.2 * std::cos(0.9 * r.natural) : 0.0; }
double wall_of(const int a, const int b) { return 0.1 + 0.05 * std::sin(0.6 * (std::min(a, b) + 3.0 * std::max(a, b))); }
double T_of(const double x) { return std::exp(x / 10.0); }

struct Problem {
  const Ground&    of;
  std::vector<Row> rows;      // this rank's cells, in the order of its vectors
  Vec              ghosted;   // a head with its ghosts. What a rank holds of the ocean's stays at 0

  explicit Problem(const Ground& ground) : of(ground), ghosted(ground.layout->make_vector_with_ghosts()) {
    const wtm::Layout& layout = *of.layout;
    for (int n = 0; n < layout.own(); n++) {
      const auto k = static_cast<int>(layout.natural_of(OwnCell{n}).v);
      Row        r{layout.local_of(OwnCell{n}).v, layout.global_of(NaturalCell{k}), k,
                   of.shape.land(k / of.shape.cols(), k % of.shape.cols()), 0, {}, {}, {}};
      for (const wtm::Face& face : of.faces->of(OwnCell{n})) {
        if (face.kind != Across::CELL && face.kind != Across::OCEAN) continue;
        r.across[r.faces] = face.other.v;
        r.column[r.faces] = wtm::column_across(layout, face);
        r.G[r.faces++]    = wall_of(k, static_cast<int>(layout.natural_of(face.other).v));
      }
      rows.push_back(r);
    }
  }
  ~Problem() { VecDestroy(&ghosted); }
  Problem(const Problem&)            = delete;
  Problem& operator=(const Problem&) = delete;

  void residual(const double* x, double* f) const {   // x with ghosts, f by own cells
    for (std::size_t n = 0; n < rows.size(); n++) {
      const Row&   r = rows[n];
      const double c = x[r.place];
      double       v = r.land ? c - start_of(r) - source_of(r) : c;
      for (int k = 0; r.land && k < r.faces; k++) {
        const double o = x[r.across[k]];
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
        const double o = x[r.across[k]];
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
  p.of.layout->update_ghosts(x, p.ghosted);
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
  p.of.layout->update_ghosts(x, p.ghosted);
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
Solve solve(Problem& p, const Method method, DM da = nullptr, const char* preconditioner = "gamg") {
  Solve s;
  SNES  snes;
  Vec   x = p.of.layout->make_vector(), r = p.of.layout->make_vector();
  Mat   A = nullptr;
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
    option("pc_type", preconditioner);
    option("pc_gamg_agg_nsmooths", "0");
  }
  SNESSetOptionsPrefix(snes, prefix.c_str());
  if (da) SNESSetDM(snes, da);
  if (method != Method::ANDERSON && !da) A = wtm::make_face_matrix(PETSC_COMM_WORLD, *p.of.layout, *p.of.faces);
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

// Each land cell with the rank whose seed is nearest. The last rank gets nothing where there are three or more.
std::vector<std::int32_t> regions(const Shape& s) {
  std::vector<int> land;
  for (int k = 0; k < s.rows() * s.cols(); k++)
    if (s.land(k / s.cols(), k % s.cols())) land.push_back(k);
  const int                 with_cells = rank_count() >= 3 ? rank_count() - 1 : rank_count();
  std::vector<std::int32_t> owner(static_cast<std::size_t>(s.rows()) * s.cols(), -1);
  for (const int k : land) {
    double nearest = 1e30;
    for (int r = 0; r < with_cells; r++) {
      const int    seed = land[(2 * r + 1) * land.size() / (2 * with_cells)];
      const double dj = k / s.cols() - seed / s.cols(), di = k % s.cols() - seed % s.cols(), d = dj * dj + di * di;
      if (d < nearest) {
        nearest                            = d;
        owner[static_cast<std::size_t>(k)] = r;
      }
    }
  }
  return owner;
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
    const Ground g(s);
    Mat          made = wtm::make_face_matrix(PETSC_COMM_WORLD, *g.layout, *g.faces), theirs;
    DMCreateMatrix(g.da, &theirs);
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
  }
}

TEST_CASE("solver: without the DMDA, the same iterates and counts to the last bit") {
  for (const Shape& s : to_solve())
    for (const Method method : {Method::ANDERSON, Method::NEWTON, Method::PICARD}) {
      CAPTURE(s.name);
      CAPTURE(name_of(method));
      const Ground g(s);
      Problem      p(g);
      const Solve  with = solve(p, method, g.da, "bjacobi"), without = solve(p, method, nullptr, "bjacobi");
      CHECK(with.reason > 0);
      CHECK(with.iterations >= 2);
      CHECK(without.reason == with.reason);
      CHECK(without.iterations == with.iterations);
      CHECK(without.evaluations == with.evaluations);
      CHECK(without.linear == with.linear);
      CHECK(without.norms == with.norms);
      CHECK(without.iterates == with.iterates);
    }
}

TEST_CASE("solver: without the DMDA, GAMG: the same counts and answer") {
  for (const Shape& s : to_solve())
    for (const Method method : {Method::NEWTON, Method::PICARD}) {
      CAPTURE(s.name);
      CAPTURE(name_of(method));
      const Ground g(s);
      Problem      p(g);
      const Solve  with = solve(p, method, g.da), again = solve(p, method, g.da), without = solve(p, method);
      int same[2] = {again.iterates == with.iterates, without.iterates == with.iterates};
      MPI_Allreduce(MPI_IN_PLACE, same, 2, MPI_INT, MPI_MIN, PETSC_COMM_WORLD);
      const auto   a = on_the_map(s, p, with), b = on_the_map(s, p, again), c = on_the_map(s, p, without);
      double       by_itself = 0.0, apart = 0.0;
      for (std::size_t k = 0; k < a.size(); k++) {
        by_itself = std::max(by_itself, std::abs(a[k] - b[k]));
        apart     = std::max(apart, std::abs(a[k] - c[k]));
      }
      if (my_rank() == 0)
        printf("GAMG %s, %s: with the DMDA twice, same bits %d (%.1e); without it, same bits %d (%.1e)\n", s.name.c_str(),
               name_of(method), same[0], by_itself, same[1], apart);
      CHECK(without.reason > 0);
      CHECK(without.iterations == with.iterations);
      CHECK(without.linear == with.linear);
      CHECK(apart < 1e-9);
    }
}

// The solves stop at 1e-12 of the first residual, which is of order 1 to 100 here, and the residual's derivative is
// at least 1 on the diagonal, so 1e-9 leaves room for the stop, not for a wrong neighbor.
TEST_CASE("solver: regions of any shape, land alone, a rank with no cell: the same answer") {
  for (const Shape& s : to_solve())
    for (const Method method : {Method::ANDERSON, Method::NEWTON, Method::PICARD}) {
      CAPTURE(s.name);
      CAPTURE(name_of(method));
      const std::vector<std::int32_t> owner = regions(s);
      const Ground                    grid(s), land(s, &owner);
      Problem                         p_grid(grid), p_land(land);
      const Solve                     on_grid = solve(p_grid, method, grid.da), on_land = solve(p_land, method);
      CHECK(on_land.reason > 0);
      CHECK(std::abs(on_land.iterations - on_grid.iterations) <= 1);
      const auto a = on_the_map(s, p_grid, on_grid), b = on_the_map(s, p_land, on_land);
      double     worst = 0.0;
      for (std::size_t k = 0; k < a.size(); k++) worst = std::max(worst, std::abs(a[k] - b[k]));
      CHECK(worst < 1e-9);
    }
}
