// A LIST OF CELLS (cell_list.hpp) MADE ON RANK 0 AND GIVEN TO EVERY RANK. Rank 0 alone reads the mask; the layout needs the
// same list everywhere.
#pragma once

#include "cell_list.hpp"
#include "owner_map.hpp"   // refuse_together

#include <mpi.h>

#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace wtm {

// `make()` gives the CellList, on rank 0, and is not called on the others. What it throws is thrown on every rank, with the
// same words. `by_row` is the same on all. Collective.
template <class Make>
CellList share_cell_list(MPI_Comm comm, const Make& make, const RowGeometry& by_row) {
  int rank;
  MPI_Comm_rank(comm, &rank);
  CellList::Parts parts;
  std::string     wrong;
  if (rank == 0) {
    try {
      parts = make().parts();
    } catch (const std::exception& e) {
      wrong = e.what();
    }
  }
  const auto too_long = [](const auto& a) { return a.size() * sizeof(a[0]) > static_cast<std::size_t>(std::numeric_limits<int>::max()); };
  if (wrong.empty() && (too_long(parts.runs) || too_long(parts.edges)))
    wrong = "the list of cells has " + std::to_string(parts.runs.size()) + " runs and " + std::to_string(parts.edges.size()) +
            " cells with an edge, more than one message carries";
  refuse_together(comm, wrong);
  const auto send = [&](auto& a) {
    static_assert(std::is_trivially_copyable_v<std::remove_reference_t<decltype(a[0])>>);
    std::int64_t n = static_cast<std::int64_t>(a.size());
    MPI_Bcast(&n, 1, MPI_INT64_T, 0, comm);
    a.resize(static_cast<std::size_t>(n));
    MPI_Bcast(a.data(), static_cast<int>(a.size() * sizeof(a[0])), MPI_BYTE, 0, comm);
  };
  send(parts.runs);
  send(parts.edges);
  return CellList(std::move(parts), by_row);
}

}  // namespace wtm
