// THE SOLVER'S MATRICES, FROM THE LAYOUT'S FACES (benchmark/REGION_LAYOUT_DESIGN.md, sections 5.2 and 7.3). Row by row
// a matrix has its own cell's column and one for each neighbor whose value is in the vectors, by PETSc's global numbers.
// That is all PETSc needs to set the storage aside, so nothing here asks for a DMDA.
//
//   make_matrix(comm, own_rows, columns_of)   the matrix with those places set aside, every one of them holding a zero.
//   column_across(layout, face)               the global number of the cell across a face, or -1 where there is none.
//   make_face_matrix(comm, layout, faces)     the two together: Newton's matrix and Picard's.
//
// Over the DMDA's layout it is DMCreateMatrix's matrix place for place (src/test_solver_vectors.cpp). The zeros count:
// GAMG gathers cells along every stored place, at the default threshold those that hold 0 among them, so a pattern
// without the ocean's columns has another preconditioner, and an answer equal only to the solver's tolerance.
#pragma once

#include "layout.hpp"

#include <petscmat.h>

#include <array>
#include <vector>

namespace wtm {

// The most columns a row has: the cell and its four neighbors.
constexpr int kRowColumns = 5;

// `columns_of(row, columns)` puts the global numbers of this rank's row `row` (0 .. own_rows - 1) into `columns` and
// returns how many they are; a negative number is no column, and is left out. It is asked twice for each row. The
// caller destroys the matrix. Setting a place that was not set aside is an error. Collective.
template <class ColumnsOf>
Mat make_matrix(MPI_Comm comm, const PetscInt own_rows, const ColumnsOf& columns_of) {
  Mat A;
  PetscCallAbort(comm, MatCreate(comm, &A));
  PetscCallAbort(comm, MatSetSizes(A, own_rows, own_rows, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCallAbort(comm, MatSetType(A, MATAIJ));
  PetscCallAbort(comm, MatSetFromOptions(A));
  PetscCallAbort(comm, MatSetBlockSize(A, 1));
  PetscInt end = 0;
  PetscCallMPIAbort(comm, MPI_Scan(&own_rows, &end, 1, MPIU_INT, MPI_SUM, comm));
  const PetscInt first = end - own_rows;

  std::array<PetscInt, kRowColumns> columns;
  std::vector<PetscInt> here(static_cast<std::size_t>(own_rows)), elsewhere(static_cast<std::size_t>(own_rows));
  for (PetscInt n = 0; n < own_rows; n++) {
    const int count = columns_of(n, columns.data());
    for (int k = 0; k < count; k++) {
      if (columns[k] < 0) continue;
      (columns[k] >= first && columns[k] < end ? here : elsewhere)[static_cast<std::size_t>(n)]++;
    }
  }
  // Only the one of the two that fits the matrix's type does anything (one rank, or several).
  PetscCallAbort(comm, MatSeqAIJSetPreallocation(A, 0, here.data()));
  PetscCallAbort(comm, MatMPIAIJSetPreallocation(A, 0, here.data(), 0, elsewhere.data()));

  const std::array<PetscScalar, kRowColumns> zeros{};
  for (PetscInt n = 0; n < own_rows; n++) {
    const PetscInt row   = first + n;
    const PetscInt count = columns_of(n, columns.data());
    PetscCallAbort(comm, MatSetValues(A, 1, &row, count, columns.data(), zeros.data(), INSERT_VALUES));
  }
  PetscCallAbort(comm, MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCallAbort(comm, MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscCallAbort(comm, MatSetOption(A, MAT_NEW_NONZERO_LOCATION_ERR, PETSC_TRUE));
  return A;
}

// The column of the cell across a face, or -1 where there is none: at the map's edge, and at an OCEAN cell of a layout
// that holds the land alone (the DMDA's holds every cell of the map). MatSetValues passes over a negative column.
inline PetscInt column_across(const Layout& layout, const Face& face) {
  if (face.kind != Across::CELL && face.kind != Across::OCEAN) return -1;
  const NaturalCell other = layout.natural_of(face.other);
  return layout.stored(other) ? layout.global_of(other) : -1;
}

inline Mat make_face_matrix(MPI_Comm comm, const Layout& layout, const FaceTable& faces) {
  return make_matrix(comm, layout.own(), [&](const PetscInt n, PetscInt* columns) {
    const OwnCell c{static_cast<std::int32_t>(n)};
    int           count = 0;
    columns[count++]    = layout.global_of(layout.natural_of(c));
    for (const Face& face : faces.of(c)) columns[count++] = column_across(layout, face);
    return count;
  });
}

}  // namespace wtm
