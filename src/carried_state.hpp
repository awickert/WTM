#pragma once
// THE CARRIED STATE: ONE TABLE OF EVERYTHING A STEP HANDS TO THE NEXT (2026-12-25; benchmark/minneopa/results.txt,
// sections 60 and 68).
//
// Each row names one carried item and says (1) where it lives (which array or scalar, on which rank), (2) whether
// it holds water the budget counts, and then which term of ModelStoredVolume it is, and (3) how it is written to a
// snapshot and read back. write_snapshot and continue_from_restart (src/WTM.cpp) do nothing item by item: they
// iterate the table (write_carried, read_carried below). So an item with a row is written, read, refused when a
// snapshot lacks it, and, if it holds water, counted in the budget; a new carrier is one row.
//
// WHAT MAKES FORGETTING FAIL, AND WHAT DOES NOT.
//  - Water. ModelStoredVolume (irf.cpp) is the sum of stored_water_terms() and nothing else, and each term must be
//    the budget column of exactly one row: check_budget_column refuses the table otherwise, at every snapshot written
//    and read, the first written before the first step. So a carrier of water cannot be counted without being
//    carried, nor carried as water without being counted.
//  - A snapshot lacking an item, or holding one this build has no row for, is refused by the item's name. A field
//    or scalar the run did not hold when it wrote (a lake ceiling before any lake, the table one step back before
//    there is one) is listed in the scalar `not_held`; nothing is ever defaulted.
//  - A value carried from step to step that has NO row (a plain member read across steps) is not seen by the table:
//    C++ cannot enumerate a program's variables. What catches it is the split-run identity of the restart suites
//    (tests/restart_continues, tests/lake_in_solve_restart: CONTINUES at exactly 0), wherever a fixture exercises it.
//    Shown on a scratch build: results.txt, section 68.
//
// CELL ORDER. A field is handed to and from the snapshot on rank 0 as one value for each cell of the run, in the
// cells' own order, which the layout supplies (src/layout.hpp, to_zero and from_zero: NaturalCell) and which is also the order
// of every rank-0 field (ArrayPack, FlowPlacement). Nothing here indexes cells: the order of fields in files is decided
// in that one class.
#include "restart.hpp"

#include <mpi.h>

#include <functional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <vector>

struct Parameters;
struct ArrayPack;

namespace wtm {

// THE WATER THE BUDGET COUNTS AS STORED, one term per carrier that holds it (irf.cpp). Rank 0.
struct StoredTerm {
  const char* name;
  double (*m3)(const Parameters&, const ArrayPack&);
};
const std::vector<StoredTerm>& stored_water_terms();
// The term of that name; throws if there is none (a row cannot claim water the budget has no term for).
const StoredTerm* stored_term(const std::string& name);

struct CarriedItem {
  enum Kind { kCells, kRank0Field, kScalar };
  // kCells: a field held by every rank on its own cells; gathered to rank 0 (collective, every rank in table order)
  // kRank0Field: a whole-grid field held by rank 0 alone
  // kScalar: one value; written from rank 0, read on every rank (broadcast)
  std::string name;   // the band's description or the scalar's key in the snapshot
  Kind        kind;
  std::string lives;  // where it lives in the model (for the reader of this table)
  const StoredTerm* stored = nullptr;   // the budget term its water is; nullptr: it holds no water the budget counts
  // Does the run hold it now? kCells: every rank must answer alike; otherwise rank 0's answer is used.
  std::function<bool()> held = [] { return true; };
  std::function<std::vector<double>()> out_field;   // kCells: collective, rank 0 gets the grid; kRank0Field: rank 0
  std::function<void(RestartFile&)> out_scalar;     // kScalar: rank 0 sets the value under `name`
  // Reading. Called on every rank, in table order, for an item the file holds, with the file (rank 0: the whole
  // file; every rank: every scalar). A kCells reader is collective. Empty: nothing to take up (loaded elsewhere, or
  // for the reader of the file only), named in the row.
  std::function<void(const RestartFile&)> in;
};

// Every budget term is the budget column of exactly one row, and no other row has one.
inline void check_budget_column(const std::vector<CarriedItem>& table) {
  for (const auto& term : stored_water_terms()) {
    int rows = 0;
    for (const auto& it : table) rows += it.stored == &term;
    if (rows != 1)
      throw std::logic_error(std::string("the carried-state table has ") + std::to_string(rows) +
                             " rows for the budget's stored-water term '" + term.name +
                             "': every term ModelStoredVolume sums must be carried by exactly one row");
  }
}

// WRITE: called on every rank; r is filled on rank 0.
inline void write_carried(const std::vector<CarriedItem>& table, RestartFile& r, const int rank) {
  check_budget_column(table);
  std::string not_held;
  for (const auto& it : table) {
    if (it.kind == CarriedItem::kCells) {   // collective: every rank asks and gathers alike
      if (!it.held()) { if (rank == 0) not_held += (not_held.empty() ? "" : ",") + it.name; continue; }
      auto v = it.out_field();
      if (rank == 0) r.add(it.name, std::move(v));
      continue;
    }
    if (rank != 0) continue;
    if (!it.held()) { not_held += (not_held.empty() ? "" : ",") + it.name; continue; }
    if (it.kind == CarriedItem::kRank0Field) r.add(it.name, it.out_field());
    else it.out_scalar(r);
  }
  if (rank == 0) r.set("not_held", not_held.empty() ? std::string("none") : not_held);   // never an empty item
}

// READ: rank 0 has read the file into r; the other ranks pass an empty one. Refuses, on every rank and by name, a
// file that lacks an item of the table (neither held nor listed as not held) or holds one the table has no row for.
// Then every scalar is given to every rank and each held item is taken up, in table order.
inline void read_carried(const std::vector<CarriedItem>& table, RestartFile& r, const int rank, MPI_Comm comm,
                         const std::string& path) {
  check_budget_column(table);
  std::string refusal;
  if (rank == 0) {
    std::set<std::string> listed;
    if (!r.has("not_held")) refusal += " lacks not_held;";   // "none" when it holds everything
    std::stringstream ss(r.text("not_held"));
    for (std::string s; std::getline(ss, s, ',');) listed.insert(s);
    std::set<std::string> known = {"version", "not_held"};
    for (const auto& it : table) {
      known.insert(it.name);
      const bool in_file = it.kind == CarriedItem::kScalar ? r.has(it.name) : r.field(it.name) != nullptr;
      if (!in_file && !listed.count(it.name)) refusal += " lacks " + it.name + ";";
    }
    for (const auto& s : r.scalars)
      if (!known.count(s.first)) refusal += " holds " + s.first + ", which this build has no row for;";
    for (const auto& f : r.fields)
      if (!known.count(f.first)) refusal += " holds the band " + f.first + ", which this build has no row for;";
  }
  // Every scalar, and the refusal, to every rank, as text ("key=value" lines): the very strings rank 0 read.
  std::string wire = refusal + "\n";
  if (rank == 0)
    for (const auto& s : r.scalars) wire += s.first + "=" + s.second + "\n";
  int len = static_cast<int>(wire.size());
  MPI_Bcast(&len, 1, MPI_INT, 0, comm);
  wire.resize(static_cast<size_t>(len));
  MPI_Bcast(&wire[0], len, MPI_CHAR, 0, comm);
  std::stringstream ws(wire);
  std::getline(ws, refusal);
  if (!refusal.empty())
    throw std::runtime_error("the starting water table " + path + " is refused: it" + refusal +
                             " every item the model carries from step to step is in a snapshot, or listed in its "
                             "not_held; there is no default for a carried value.");
  if (rank != 0)
    for (std::string line; std::getline(ws, line);) {
      const auto eq = line.find('=');
      if (eq != std::string::npos) r.scalars[line.substr(0, eq)] = line.substr(eq + 1);
    }
  std::set<std::string> listed;
  std::stringstream ss(r.text("not_held"));
  for (std::string s; std::getline(ss, s, ',');) listed.insert(s);
  for (const auto& it : table)
    if (it.in && !listed.count(it.name)) it.in(r);
}

}   // namespace wtm
