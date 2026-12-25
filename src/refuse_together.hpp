// WHAT RANK 0 ALONE CAN SEE IS WRONG, told to every rank: a file it read, or a list it made.
#pragma once

#include <mpi.h>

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

}  // namespace wtm
