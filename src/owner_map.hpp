// THE OWNER MAP, READ FROM ITS FILE, and the layout made from it (parallel.layout: regions). A raster on the inputs'
// own grid holds for each land cell the rank that has it, and a negative number for a cell outside the mask, as
// benchmark/region_partition/partition.py writes it. Rank 0 reads it; what is wrong with it, the reading included, is
// told to every rank, and every rank throws the same words.
#pragma once

#include "cell_list.hpp"
#include "layout.hpp"
#include "refuse_together.hpp"

#include <mpi.h>
#include <richdem/common/array2d.hpp>
#include <richdem/io/raster.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace wtm {

// What is in the file, on rank 0; empty elsewhere. Collective: every rank throws what is wrong.
inline richdem::Array2D<std::int32_t> read_owner_map(MPI_Comm comm, const std::string& path, const int rows, const int cols) {
  int rank;
  MPI_Comm_rank(comm, &rank);
  richdem::Array2D<std::int32_t> owner;
  std::string                    wrong;
  if (rank == 0) {
    try {
      owner = richdem::read_raster<std::int32_t>(path).grid;
      if (owner.width() != cols || owner.height() != rows)
        wrong = "the owner map " + path + " is " + std::to_string(owner.width()) + " x " + std::to_string(owner.height()) +
                " cells and the topography is " + std::to_string(cols) + " x " + std::to_string(rows) + ".";
    } catch (const std::exception& e) {
      wrong = "the owner map " + path + " could not be read: " + e.what();
    }
  }
  refuse_together(comm, wrong);
  return owner;
}

inline std::runtime_error does_not_fit(const std::string& path, const std::string& why) {
  return std::runtime_error("the owner map " + path + " does not fit this run. " + why);
}

// THE LAYOUT OF A RUN ON THE WHOLE RASTER. `mask` is the whole grid's on rank 0, and not read elsewhere. `rows` and `cols`
// are the inputs' on every rank. No path: one rank has all the land.
template <class Mask>
std::unique_ptr<Layout> layout_from_owner_map(MPI_Comm comm, const std::string& path, const int rows, const int cols, const Mask* mask) {
  if (path.empty()) {
    std::vector<std::int32_t> owner;   // read on rank 0
    int                       rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
      owner.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
      for (std::size_t k = 0; k < owner.size(); k++) owner[k] = mask[k] == 0 ? -1 : 0;
    }
    return std::make_unique<Layout>(comm, rows, cols, owner.data(), mask);
  }
  const richdem::Array2D<std::int32_t> owner = read_owner_map(comm, path, rows, cols);
  try {
    return std::make_unique<Layout>(comm, rows, cols, owner.data(), mask);
  } catch (const std::invalid_argument& e) {   // on every rank, with one message (region_cells.hpp)
    throw does_not_fit(path, e.what());
  }
}

// THE LAYOUT OF A RUN ON A LIST of cells, the same list on every rank. The map is a raster all the same, `rows` by `cols`:
// the list takes its cells' owners out of it. No path: one rank has all the cells.
inline std::unique_ptr<Layout> layout_from_owner_map(MPI_Comm comm, const std::string& path, const int rows, const int cols, const CellList& list) {
  int rank;
  MPI_Comm_rank(comm, &rank);
  std::vector<std::int32_t> owner;   // one a cell of the list, on rank 0
  if (path.empty()) {
    if (rank == 0) owner.assign(static_cast<std::size_t>(list.cells()), 0);
    return std::make_unique<Layout>(comm, list, owner.data());
  }
  std::string wrong;
  {
    const richdem::Array2D<std::int32_t> map = read_owner_map(comm, path, rows, cols);
    if (rank == 0) {
      owner = list.take_from(map.data(), cols);
      const auto          given   = [](const std::int32_t r) { return r >= 0; };
      const std::ptrdiff_t outside = std::count_if(map.data(), map.data() + map.size(), given) - std::count_if(owner.begin(), owner.end(), given);
      if (outside > 0) wrong = "It gives a rank to " + std::to_string(outside) + " cells that are not land in the mask.";
    }
  }
  if (!wrong.empty()) wrong = does_not_fit(path, wrong).what();
  refuse_together(comm, wrong);
  try {
    return std::make_unique<Layout>(comm, list, owner.data());
  } catch (const std::invalid_argument& e) {
    throw does_not_fit(path, e.what());
  }
}

}  // namespace wtm
