// Unit tests for the gather to rank 0 and the scatter from it -- the primitives that
// the ArrayPack distribution (benchmark/DISTRIBUTED_ARP_DESIGN.md) is built on --
// as the model calls them: through the layout (src/layout.hpp, to_zero and
// from_zero, over src/dmda_gather.hpp). A rank's cells are walked by their number
// and named by their place in the grid, so nothing here but make_da says what shape
// a rank's region has.
//
// These are MPI tests: build test_dmda.x and run under mpirun at several rank
// counts, e.g.  mpirun -n 1 ./test_dmda.x ; mpirun -n 2 ./test_dmda.x ; ...
// The row-major layout (index = j*Mx + i, x fastest) must hold independent of
// how PETSc decomposes the grid, so the value of these tests is running them at
// n > 1. tests/run_unit_tests.sh runs the full rank sweep.
//
// doctest provides the assertions; PetscInitialize/Finalize wrap main. Every
// rank runs every assertion; a failure on any rank makes that process exit
// non-zero, which mpirun propagates.

#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"

#include "layout.hpp"

#include <petscdm.h>
#include <petscdmda.h>

#include <vector>

namespace {

// Unique, exactly-representable value per (i,j) so equality checks are strict.
double encode(int i, int j) {
  return 1000000.0 * j + i + 0.25;
}

// Build a DMDA of the requested global size with the default (PETSC_DECIDE)
// decomposition over the run's communicator.
DM make_da(PetscInt Mx, PetscInt My) {
  DM da;
  DMDACreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DMDA_STENCIL_STAR, Mx, My, PETSC_DECIDE,
               PETSC_DECIDE, 1, 1, nullptr, nullptr, &da);
  DMSetFromOptions(da);
  DMSetUp(da);
  return da;
}

// The value of the cell with this number in the grid's order.
double encode(const wtm::NaturalCell c, const PetscInt Mx) {
  return encode(static_cast<int>(c.v % Mx), static_cast<int>(c.v / Mx));
}

// Fill a global vector's owned cells with encode(i,j).
void fill_owned(const wtm::Layout& layout, Vec g, const PetscInt Mx) {
  const auto a = layout.write_own(g);
  for (int n = 0; n < layout.own(); n++) a[wtm::OwnCell{n}] = encode(layout.natural_of(wtm::OwnCell{n}), Mx);
}

PetscMPIInt my_rank() {
  PetscMPIInt r;
  MPI_Comm_rank(PETSC_COMM_WORLD, &r);
  return r;
}

// A spread of grid shapes: square, wide, tall, sizes not divisible by common
// rank counts, and degenerate 1-wide / 1-tall strips.
const std::vector<std::pair<PetscInt, PetscInt>> kShapes = {
    {7, 5}, {5, 7}, {16, 16}, {13, 4}, {4, 13}, {1, 11}, {11, 1}, {100, 3}, {3, 100}};

}  // namespace

TEST_CASE("gatherToAll: every rank receives the exact row-major full field") {
  for (auto [Mx, My] : kShapes) {
    DM da = make_da(Mx, My);
    Vec g;
    DMCreateGlobalVector(da, &g);
    fill_owned(wtm::Layout(da), g, Mx);

    DMDAFullGridGather gs(da);
    CHECK(gs.width() == Mx);
    CHECK(gs.height() == My);

    std::vector<double> full;
    gs.gatherToAll(g, full);

    REQUIRE(full.size() == static_cast<size_t>(Mx * My));
    int bad = 0;
    for (PetscInt j = 0; j < My; j++)
      for (PetscInt i = 0; i < Mx; i++)
        if (full[j * Mx + i] != encode(i, j)) bad++;
    CHECK(bad == 0);  // holds on ALL ranks (that is the point of gatherToAll)

    VecDestroy(&g);
    DMDestroy(&da);
  }
}

TEST_CASE("to_zero: rank 0 gets the field, other ranks get empty") {
  for (auto [Mx, My] : kShapes) {
    DM da = make_da(Mx, My);
    Vec g;
    DMCreateGlobalVector(da, &g);
    wtm::Layout layout(da);
    fill_owned(layout, g, Mx);

    std::vector<double> full;
    layout.to_zero(g, full);

    if (my_rank() == 0) {
      REQUIRE(full.size() == static_cast<size_t>(Mx * My));
      int bad = 0;
      for (PetscInt j = 0; j < My; j++)
        for (PetscInt i = 0; i < Mx; i++)
          if (full[j * Mx + i] != encode(i, j)) bad++;
      CHECK(bad == 0);
    } else {
      CHECK(full.empty());
    }
    VecDestroy(&g);
    DMDestroy(&da);
  }
}

TEST_CASE("from_zero then to_zero round-trips identity") {
  for (auto [Mx, My] : kShapes) {
    DM da = make_da(Mx, My);
    Vec g;
    DMCreateGlobalVector(da, &g);
    VecSet(g, -999.0);  // poison, so a missed cell shows up

    wtm::Layout layout(da);

    std::vector<double> full;
    if (my_rank() == 0) {
      full.assign(Mx * My, 0.0);
      for (PetscInt j = 0; j < My; j++)
        for (PetscInt i = 0; i < Mx; i++) full[j * Mx + i] = encode(i, j);
    }

    layout.from_zero(full.data(), g);  // rank0 full -> distributed

    std::vector<double> back;
    layout.to_zero(g, back);  // distributed -> rank0 full

    if (my_rank() == 0) {
      int bad = 0;
      for (PetscInt j = 0; j < My; j++)
        for (PetscInt i = 0; i < Mx; i++)
          if (back[j * Mx + i] != encode(i, j)) bad++;
      CHECK(bad == 0);
    }
    VecDestroy(&g);
    DMDestroy(&da);
  }
}

TEST_CASE("from_zero delivers each rank its correct owned cells") {
  for (auto [Mx, My] : kShapes) {
    DM da = make_da(Mx, My);
    Vec g;
    DMCreateGlobalVector(da, &g);
    VecSet(g, -999.0);

    wtm::Layout layout(da);
    std::vector<double> full;
    if (my_rank() == 0) {
      full.assign(Mx * My, 0.0);
      for (PetscInt j = 0; j < My; j++)
        for (PetscInt i = 0; i < Mx; i++) full[j * Mx + i] = encode(i, j);
    }
    layout.from_zero(full.data(), g);

    // Each rank checks its OWNED cells directly against encode(i,j).
    int bad = 0;
    {
      const auto a = layout.read_own(g);
      for (int n = 0; n < layout.own(); n++)
        if (a[wtm::OwnCell{n}] != encode(layout.natural_of(wtm::OwnCell{n}), Mx)) bad++;
    }
    CHECK(bad == 0);

    VecDestroy(&g);
    DMDestroy(&da);
  }
}

TEST_CASE("to_zero then from_zero round-trips a distributed field") {
  for (auto [Mx, My] : kShapes) {
    DM da = make_da(Mx, My);
    Vec g;
    DMCreateGlobalVector(da, &g);
    wtm::Layout layout(da);
    fill_owned(layout, g, Mx);

    std::vector<double> full;
    layout.to_zero(g, full);  // distributed -> full on rank 0

    Vec g2;
    DMCreateGlobalVector(da, &g2);
    VecSet(g2, -999.0);
    layout.from_zero(full.data(), g2);  // full -> distributed

    // g and g2 must now be identical.
    PetscReal nrm;
    VecAXPY(g2, -1.0, g);  // g2 -= g
    VecNorm(g2, NORM_INFINITY, &nrm);
    CHECK(nrm == 0.0);

    VecDestroy(&g);
    VecDestroy(&g2);
    DMDestroy(&da);
  }
}

int main(int argc, char** argv) {
  PetscInitialize(&argc, &argv, nullptr, nullptr);
  doctest::Context ctx;
  ctx.applyCommandLine(argc, argv);
  const int res = ctx.run();
  PetscFinalize();
  return res;
}
