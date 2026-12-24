// Unit tests for the carried-state table's form (src/carried_state.hpp): what write_snapshot and continue_from_restart
// iterate. The model's own table (carried_table, src/WTM.cpp) is exercised by tests/restart_continues and
// tests/lake_in_solve_restart; here the form is tested on small tables made for the purpose.
//
// WHAT THE FORM TOUCHES IS WHAT IS READ HERE:
//   BUDGET COLUMN  check_budget_column refuses a table in which a stored-water term of ModelStoredVolume has no row,
//                  or two, by the term's name; ModelStoredVolume is the sum of exactly those terms (an identity on a
//                  state with water in transit and no cells).
//   ROUND TRIP     a table written with write_carried and read back with read_carried gives every scalar and rank-0
//                  field back exactly, on every rank for a scalar; an item the run did not hold is listed in
//                  not_held and its reader is not called.
//   REFUSED        a file lacking an item (neither held nor listed as not held) is refused naming it, and so is a file
//                  holding a scalar the table has no row for.
// Compiled into test_dmda.x (doctest's main and PetscInitialize live in test_dmda_gather.cpp); run under mpirun at
// several rank counts by tests/run_unit_tests.sh, which is what exercises the broadcast of the scalars.
#include "doctest.h"
#include "carried_state.hpp"
#include "irf.hpp"

#include <mpi.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Held {
  double a = 0.0, b = 0.0;
  long   k = 0;
  std::vector<double> grid;
  bool   have_grid = true;
  int    grid_reads = 0;
};

// A table of three scalars and one rank-0 field over a 3 x 2 grid, and the budget's terms each given a row.
std::vector<wtm::CarriedItem> small_table(Held& h, const bool with_transit_row = true, const bool twice = false) {
  using CI = wtm::CarriedItem;
  std::vector<CI> t;
  CI a; a.name = "a"; a.kind = CI::kScalar; a.lives = "h.a";
  a.out_scalar = [&h](wtm::RestartFile& r) { r.set("a", h.a); };
  a.in = [&h](const wtm::RestartFile& r) { h.a = r.num("a"); };
  t.push_back(a);
  CI b = a; b.name = "b"; b.out_scalar = [&h](wtm::RestartFile& r) { r.set("b", h.b); };
  b.in = [&h](const wtm::RestartFile& r) { h.b = r.num("b"); };
  t.push_back(b);
  CI k = a; k.name = "k"; k.out_scalar = [&h](wtm::RestartFile& r) { r.set("k", h.k); };
  k.in = [&h](const wtm::RestartFile& r) { h.k = r.integer("k"); };
  t.push_back(k);
  CI g; g.name = "grid"; g.kind = CI::kRank0Field; g.lives = "h.grid, rank 0";
  g.held = [&h] { return h.have_grid; };
  g.out_field = [&h] { return h.grid; };
  g.in = [&h](const wtm::RestartFile& r) { h.grid_reads++; if (const auto* f = r.field("grid")) h.grid = *f; };
  t.push_back(g);
  for (const auto& term : wtm::stored_water_terms()) {   // the budget column: one row per term
    const std::string name = term.name;
    if (name == "water_in_transit" && !with_transit_row) continue;
    CI w; w.name = name; w.kind = CI::kScalar; w.lives = "budget"; w.stored = &term;
    w.out_scalar = [name](wtm::RestartFile& r) { r.set(name, 0.0); };
    t.push_back(w);
    if (twice && name == "water_in_transit") { w.name = name + "_again"; t.push_back(w); }
  }
  return t;
}

int rank_of() { int r; MPI_Comm_rank(MPI_COMM_WORLD, &r); return r; }

wtm::RestartFile blank() { wtm::RestartFile r; r.nx = 3; r.ny = 2; return r; }

}   // namespace

TEST_CASE("carried state: BUDGET COLUMN: every stored-water term is carried by exactly one row") {
  Held h;
  CHECK_NOTHROW(wtm::check_budget_column(small_table(h)));
  std::string said;
  try { wtm::check_budget_column(small_table(h, false)); } catch (const std::logic_error& e) { said = e.what(); }
  CHECK(said.find("0 rows for the budget's stored-water term 'water_in_transit'") != std::string::npos);
  said.clear();
  try { wtm::check_budget_column(small_table(h, true, true)); } catch (const std::logic_error& e) { said = e.what(); }
  CHECK(said.find("2 rows for the budget's stored-water term 'water_in_transit'") != std::string::npos);
  CHECK_THROWS_AS(wtm::stored_term("no_such_water"), std::logic_error);
  // ModelStoredVolume is the sum of the terms: with no cells, the water in transit alone.
  Parameters params;
  ArrayPack  arp;
  arp.water_in_transit = 6253.5498657226562;
  double sum = 0.0;
  for (const auto& t : wtm::stored_water_terms()) sum += t.m3(params, arp);
  CHECK(ModelStoredVolume(params, arp) == sum);
  CHECK(ModelStoredVolume(params, arp) == 6253.5498657226562);
}

TEST_CASE("carried state: ROUND TRIP, and an item not held is listed and not read") {
  const int rank = rank_of();
  Held w;
  w.a = 0.1 + 0.2; w.b = -1.0 / 3.0; w.k = 123456789012L; w.grid = {1.5, -2.25, 3e-17, 4.0, 5.0, 6.0};
  if (rank != 0) w.grid.clear();   // a rank-0 field
  wtm::RestartFile r = blank();
  wtm::write_carried(small_table(w), r, rank);
  Held got;
  wtm::RestartFile in = rank == 0 ? r : blank();
  wtm::read_carried(small_table(got), in, rank, MPI_COMM_WORLD, "round trip");
  CHECK(got.a == 0.1 + 0.2);   // on every rank: the scalars are broadcast
  CHECK(got.b == -1.0 / 3.0);
  CHECK(got.k == 123456789012L);
  if (rank == 0) CHECK(got.grid == w.grid);
  if (rank == 0) CHECK(r.text("not_held") == "none");
  // Not held: listed, absent from the file, and its reader not called.
  Held w2 = w;
  w2.have_grid = false;
  wtm::RestartFile r2 = blank();
  wtm::write_carried(small_table(w2), r2, rank);
  if (rank == 0) { CHECK(r2.text("not_held") == "grid"); CHECK(r2.field("grid") == nullptr); }
  Held got2;
  wtm::RestartFile in2 = rank == 0 ? r2 : blank();
  wtm::read_carried(small_table(got2), in2, rank, MPI_COMM_WORLD, "not held");
  CHECK(got2.grid_reads == 0);
  CHECK(got2.a == 0.1 + 0.2);
}

TEST_CASE("carried state: REFUSED: a file lacking an item, or holding one the table has no row for") {
  const int rank = rank_of();
  Held w;
  w.grid = {1, 2, 3, 4, 5, 6};
  wtm::RestartFile r = blank();
  wtm::write_carried(small_table(w), r, rank);
  wtm::RestartFile lacking = r;
  if (rank == 0) lacking.scalars.erase("b");
  else lacking = blank();
  Held got;
  std::string said;
  try { wtm::read_carried(small_table(got), lacking, rank, MPI_COMM_WORLD, "lacking.tif"); }
  catch (const std::runtime_error& e) { said = e.what(); }
  CHECK(said.find("lacking.tif is refused: it lacks b;") != std::string::npos);   // on every rank
  CHECK(got.a == 0.0);   // nothing taken up from a refused file
  wtm::RestartFile extra = r;
  if (rank == 0) extra.set("c", 1.0);
  else extra = blank();
  said.clear();
  try { wtm::read_carried(small_table(got), extra, rank, MPI_COMM_WORLD, "extra.tif"); }
  catch (const std::runtime_error& e) { said = e.what(); }
  CHECK(said.find("holds c, which this build has no row for") != std::string::npos);
}
