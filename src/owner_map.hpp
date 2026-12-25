// THE OWNER MAP, READ FROM ITS FILE, and the layout made from it (parallel.layout: regions). A raster on the inputs'
// own grid holds for each land cell the rank that has it, and a negative number for a cell outside the mask, as
// benchmark/region_partition/partition.py writes it. Rank 0 reads it; what is wrong with it, the reading included, is
// told to every rank, and every rank throws the same words.
#pragma once

#include "layout.hpp"

#include <mpi.h>
#include <richdem/common/Array2D.hpp>

#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace wtm {

// Every rank throws rank 0's `wrong`, if it holds anything.
inline void refuse_together(MPI_Comm comm, std::string wrong) {
  int length = static_cast<int>(wrong.size());
  MPI_Bcast(&length, 1, MPI_INT, 0, comm);
  if (length == 0) return;
  wrong.resize(static_cast<std::size_t>(length));
  MPI_Bcast(wrong.data(), length, MPI_CHAR, 0, comm);
  throw std::runtime_error(wrong);
}

// `mask` is the whole grid's on rank 0, and not read elsewhere. `rows` and `cols` are the inputs' on every rank.
template <class Mask>
std::unique_ptr<Layout> layout_from_owner_map(MPI_Comm comm, const std::string& path, const int rows, const int cols, const Mask* mask) {
  int rank;
  MPI_Comm_rank(comm, &rank);
  richdem::Array2D<std::int32_t> owner;
  std::string                    wrong;
  if (rank == 0) {
    try {
      owner = richdem::Array2D<std::int32_t>(path);
      if (owner.width() != cols || owner.height() != rows)
        wrong = "the owner map " + path + " is " + std::to_string(owner.width()) + " x " + std::to_string(owner.height()) +
                " cells and the topography is " + std::to_string(cols) + " x " + std::to_string(rows) + ".";
    } catch (const std::exception& e) {
      wrong = "the owner map " + path + " could not be read: " + e.what();
    }
  }
  refuse_together(comm, wrong);
  try {
    return std::make_unique<Layout>(comm, rows, cols, owner.data(), mask);
  } catch (const std::invalid_argument& e) {   // on every rank, with one message (region_cells.hpp)
    throw std::runtime_error("the owner map " + path + " does not fit this run. " + e.what());
  }
}

}  // namespace wtm
