// THE LAND-ONLY SUPPLY OF A LAYOUT (layout.hpp): which cells a rank holds, and how its vectors talk to the other ranks',
// when the land is shared out by an OWNER MAP (a rank for every land cell, as benchmark/region_partition/partition.py
// writes one) and cells outside the mask are held by nobody. benchmark/REGION_LAYOUT_DESIGN.md, sections 5.1 and 7.3.
// The layout asks this; a loop never does.
//
// A RANK'S PLACES, in the order of a vector with ghosts:
//   own      the land cells the map gives it, in the grid's order. The solver's vectors hold these and nothing else.
//   ghosts   the land cells beside them that other ranks own, in the grid's order. update_ghosts fills these.
//   shore    the cells outside the mask beside its own cells, in the grid's order. They are nobody's and are no part of any
//            solve. They have a place because a land cell reads something there: the flux through a coast is made with 1/T
//            on both sides, and 1/T out there comes from that cell's ground, e-folding depth and conductivity; and at the
//            map's edge the ground's slope is taken from the opposite neighbor, which may be such a cell. from_zero_held
//            fills them. A new vector holds 0 there, which is the sea's head and its depth to water, and update_ghosts
//            leaves them as they are.
//
// WHOSE A CELL IS is kept as RUNS: stretches of the grid's order that one rank owns. A rank's cells have their global
// numbers in the grid's order, so a run's cells are consecutive in PETSc's numbering too, and one short record answers for
// all of them. Every rank has every run: as many as there are coasts and region edges met along the rows of the grid.
#pragma once

#include <petscvec.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wtm {

class RegionCells {
 public:
  // On rank 0 `owner` and `mask` hold the whole grid in its own order (row by row): the rank of each land cell, any
  // negative number outside the mask, and a mask that is 0 there. Not read on the others. Collective. A map that does not
  // fit the mask or the number of ranks is refused on EVERY rank, with the same words.
  template <class Mask>
  RegionCells(MPI_Comm comm, const int rows, const int cols, const std::int32_t* owner, const Mask* mask) : comm_(comm) {
    PetscMPIInt ranks;
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &ranks);
    cells_ = static_cast<std::int64_t>(rows) * cols;
    share_runs(cols, ranks, owner, mask);
    number_runs(ranks);
    find_places(rows, cols);
    make_ghost_update();
  }
  ~RegionCells() {
    if (ghosts_) VecScatterDestroy(&ghosts_);
    if (zero_) VecScatterDestroy(&zero_);
    if (on_zero_) VecDestroy(&on_zero_);
  }
  RegionCells(const RegionCells&)            = delete;
  RegionCells& operator=(const RegionCells&) = delete;

  int own() const { return own_; }
  int places() const { return static_cast<int>(natural_.size()); }   // own, ghosts and shore
  // The grid's number of the cell at a place.
  std::int64_t natural_of(const std::int32_t place) const { return natural_[static_cast<std::size_t>(place)]; }
  // The place of a cell this rank holds.
  std::int32_t place_of(const std::int64_t cell) const {
    const auto begin = natural_.begin(), ghosts = begin + own_, shore = ghosts + ghost_, end = natural_.end();
    for (const auto& [from, to] : {std::pair{begin, ghosts}, std::pair{ghosts, shore}, std::pair{shore, end}}) {
      const auto at = std::lower_bound(from, to, cell);
      if (at != to && *at == cell) return static_cast<std::int32_t>(at - begin);
    }
    throw std::out_of_range("Layout: this rank does not hold cell " + std::to_string(cell));
  }

  // Of any cell of the grid. Only a land cell has an owner and a global number.
  bool     stored(const std::int64_t cell) const { return run_of(cell) != nullptr; }
  int      owner_of(const std::int64_t cell) const { return the_run_of(cell).owner; }
  PetscInt global_of(const std::int64_t cell) const {
    const Run& run = the_run_of(cell);
    return run.global + static_cast<PetscInt>(cell - run.first);
  }

  Vec make_vector() const {
    Vec v;
    PetscCallAbort(comm_, VecCreate(comm_, &v));
    PetscCallAbort(comm_, VecSetSizes(v, own_, PETSC_DETERMINE));
    PetscCallAbort(comm_, VecSetType(v, VECSTANDARD));
    PetscCallAbort(comm_, VecSet(v, 0.0));
    return v;
  }
  Vec make_vector_with_ghosts() const {
    Vec v;
    PetscCallAbort(PETSC_COMM_SELF, VecCreateSeq(PETSC_COMM_SELF, places(), &v));
    PetscCallAbort(PETSC_COMM_SELF, VecSet(v, 0.0));
    return v;
  }

  void update_ghosts(Vec field, Vec with_ghosts) const {
    PetscCallAbort(comm_, VecScatterBegin(ghosts_, field, with_ghosts, INSERT_VALUES, SCATTER_FORWARD));
    PetscCallAbort(comm_, VecScatterEnd(ghosts_, field, with_ghosts, INSERT_VALUES, SCATTER_FORWARD));
  }

  // Rank 0's whole grid. A cell nobody holds gets `outside` there.
  void to_zero(Vec field, std::vector<double>& natural, const double outside) {
    make_way_to_zero();
    PetscCallAbort(comm_, VecScatterBegin(zero_, field, on_zero_, INSERT_VALUES, SCATTER_FORWARD));
    PetscCallAbort(comm_, VecScatterEnd(zero_, field, on_zero_, INSERT_VALUES, SCATTER_FORWARD));
    natural.clear();
    if (rank_ != 0) return;
    natural.assign(static_cast<std::size_t>(cells_), outside);
    const PetscScalar* a;
    PetscCallAbort(PETSC_COMM_SELF, VecGetArrayRead(on_zero_, &a));
    for (const Run& run : runs_) std::copy(a + run.global, a + run.global + (run.end - run.first), natural.begin() + run.first);
    PetscCallAbort(PETSC_COMM_SELF, VecRestoreArrayRead(on_zero_, &a));
  }
  // What `natural` holds outside the mask goes nowhere.
  template <class T>
  void from_zero(const T* natural, Vec field) {
    make_way_to_zero();
    if (rank_ == 0) {
      PetscScalar* a;
      PetscCallAbort(PETSC_COMM_SELF, VecGetArray(on_zero_, &a));
      for (const Run& run : runs_)
        for (std::int64_t c = run.first; c < run.end; c++) a[run.global + (c - run.first)] = static_cast<PetscScalar>(natural[c]);
      PetscCallAbort(PETSC_COMM_SELF, VecRestoreArray(on_zero_, &a));
    }
    PetscCallAbort(comm_, VecScatterBegin(zero_, on_zero_, field, INSERT_VALUES, SCATTER_REVERSE));
    PetscCallAbort(comm_, VecScatterEnd(zero_, on_zero_, field, INSERT_VALUES, SCATTER_REVERSE));
  }
  // Every place, the shore with the rest.
  template <class T>
  void from_zero_held(const T* natural, Vec with_ghosts) {
    Vec field = make_vector();
    from_zero(natural, field);
    update_ghosts(field, with_ghosts);
    PetscCallAbort(comm_, VecDestroy(&field));

    gather_shores();
    std::vector<double> sent(shores_.size()), mine(natural_.size() - own_ - ghost_);
    for (std::size_t k = 0; k < sent.size(); k++) sent[k] = static_cast<double>(natural[shores_[k]]);
    MPI_Scatterv(sent.data(), shore_counts_.data(), shore_starts_.data(), MPI_DOUBLE, mine.data(), static_cast<int>(mine.size()),
                 MPI_DOUBLE, 0, comm_);
    PetscScalar* a;
    PetscCallAbort(PETSC_COMM_SELF, VecGetArray(with_ghosts, &a));
    std::copy(mine.begin(), mine.end(), a + own_ + ghost_);
    PetscCallAbort(PETSC_COMM_SELF, VecRestoreArray(with_ghosts, &a));
  }

 private:
  // Cells first .. end - 1 of the grid's order are `owner`'s, and `global` is the first one's number in PETSc's vectors.
  struct Run {
    std::int64_t first, end;
    int          owner;
    PetscInt     global;
  };

  const Run* run_of(const std::int64_t cell) const {
    const auto after = std::upper_bound(runs_.begin(), runs_.end(), cell,
                                        [](const std::int64_t c, const Run& run) { return c < run.first; });
    if (after == runs_.begin()) return nullptr;
    const Run& run = *(after - 1);
    return cell < run.end ? &run : nullptr;
  }
  const Run& the_run_of(const std::int64_t cell) const {
    const Run* run = run_of(cell);
    if (run == nullptr)
      throw std::out_of_range("Layout: no rank holds cell " + std::to_string(cell) + ", which is outside the mask or off the map");
    return *run;
  }

  // Rank 0 reads the map, and says what is wrong with it or sends the runs.
  template <class Mask>
  void share_runs(const int cols, const int ranks, const std::int32_t* owner, const Mask* mask) {
    std::vector<std::int64_t> sent;   // first, end, owner of each run
    std::string               wrong;
    if (rank_ == 0) {
      struct Fault {
        std::int64_t cells = 0, first = -1;
        void add(const std::int64_t c) { if (cells++ == 0) first = c; }
      } no_owner, no_such_rank, not_land;
      for (std::int64_t c = 0; c < cells_; c++) {
        const bool land = mask[c] != 0;
        if (land && owner[c] < 0) no_owner.add(c);
        if (land && owner[c] >= ranks) no_such_rank.add(c);
        if (!land && owner[c] >= 0) not_land.add(c);
        if (!land) continue;
        if (!sent.empty() && sent[sent.size() - 2] == c && sent.back() == owner[c]) sent[sent.size() - 2] = c + 1;
        else sent.insert(sent.end(), {c, c + 1, owner[c]});
      }
      const auto say = [&](const Fault& f, const std::string& what) {
        if (f.cells > 0)
          wrong += "\n  " + std::to_string(f.cells) + " " + what + "; the first is at row " + std::to_string(f.first / cols) +
                   ", column " + std::to_string(f.first % cols) + ", with owner " + std::to_string(owner[f.first]);
      };
      say(no_owner, "land cells have no owner");
      say(no_such_rank, "land cells are given to a rank that is not there (this run has ranks 0 to " + std::to_string(ranks - 1) + ")");
      say(not_land, "cells outside the mask have an owner");
      if (!wrong.empty()) wrong = "Layout: the owner map cannot be used." + wrong;
    }
    // The refusal first, so that every rank knows of it before it waits for anything else.
    int length = static_cast<int>(wrong.size());
    MPI_Bcast(&length, 1, MPI_INT, 0, comm_);
    if (length > 0) {
      wrong.resize(static_cast<std::size_t>(length));
      MPI_Bcast(wrong.data(), length, MPI_CHAR, 0, comm_);
      throw std::invalid_argument(wrong);
    }
    int numbers = static_cast<int>(sent.size());
    MPI_Bcast(&numbers, 1, MPI_INT, 0, comm_);
    sent.resize(static_cast<std::size_t>(numbers));
    MPI_Bcast(sent.data(), numbers, MPI_INT64_T, 0, comm_);
    runs_.reserve(sent.size() / 3);
    for (std::size_t k = 0; k < sent.size(); k += 3) runs_.push_back({sent[k], sent[k + 1], static_cast<int>(sent[k + 2]), 0});
  }

  // One rank's cells after another's, each rank's in the grid's order.
  void number_runs(const int ranks) {
    std::vector<PetscInt> next(static_cast<std::size_t>(ranks) + 1, 0);
    for (const Run& run : runs_) next[static_cast<std::size_t>(run.owner) + 1] += static_cast<PetscInt>(run.end - run.first);
    for (std::size_t r = 1; r < next.size(); r++) next[r] += next[r - 1];
    for (Run& run : runs_) {
      run.global = next[static_cast<std::size_t>(run.owner)];
      next[static_cast<std::size_t>(run.owner)] += static_cast<PetscInt>(run.end - run.first);
    }
  }

  void find_places(const int rows, const int cols) {
    for (const Run& run : runs_)
      if (run.owner == rank_)
        for (std::int64_t c = run.first; c < run.end; c++) natural_.push_back(c);
    own_ = static_cast<int>(natural_.size());
    std::vector<std::int64_t> ghosts, shore;
    const auto look = [&](const std::int64_t cell) {
      const Run* run = run_of(cell);
      if (run == nullptr) shore.push_back(cell);
      else if (run->owner != rank_) ghosts.push_back(cell);
    };
    for (const std::int64_t c : natural_) {
      const std::int64_t j = c / cols, i = c % cols;
      if (i + 1 < cols) look(c + 1);
      if (i > 0) look(c - 1);
      if (j + 1 < rows) look(c + cols);
      if (j > 0) look(c - cols);
    }
    for (std::vector<std::int64_t>* some : {&ghosts, &shore}) {   // a cell beside several of ours has one place
      std::sort(some->begin(), some->end());
      some->erase(std::unique(some->begin(), some->end()), some->end());
      natural_.insert(natural_.end(), some->begin(), some->end());
    }
    ghost_ = static_cast<int>(ghosts.size());
  }

  // One scatter fills the own places and the ghosts of a vector with ghosts.
  void make_ghost_update() {
    std::vector<PetscInt> global;
    for (int place = 0; place < own_ + ghost_; place++) global.push_back(global_of(natural_of(place)));
    Vec field = make_vector(), with_ghosts = make_vector_with_ghosts();
    IS  from, to;
    PetscCallAbort(comm_, ISCreateGeneral(PETSC_COMM_SELF, own_ + ghost_, global.data(), PETSC_COPY_VALUES, &from));
    PetscCallAbort(comm_, ISCreateStride(PETSC_COMM_SELF, own_ + ghost_, 0, 1, &to));
    PetscCallAbort(comm_, VecScatterCreate(field, from, with_ghosts, to, &ghosts_));
    PetscCallAbort(comm_, ISDestroy(&from));
    PetscCallAbort(comm_, ISDestroy(&to));
    PetscCallAbort(comm_, VecDestroy(&field));
    PetscCallAbort(comm_, VecDestroy(&with_ghosts));
  }

  // Made at their first use: they hold every land cell, and every rank's shore, on rank 0.
  void make_way_to_zero() {
    if (zero_) return;
    Vec field = make_vector();
    PetscCallAbort(comm_, VecScatterCreateToZero(field, &zero_, &on_zero_));
    PetscCallAbort(comm_, VecDestroy(&field));
  }
  void gather_shores() {
    if (shores_gathered_) return;
    shores_gathered_ = true;
    PetscMPIInt ranks;
    MPI_Comm_size(comm_, &ranks);
    const int mine = static_cast<int>(natural_.size()) - own_ - ghost_;
    if (rank_ == 0) shore_counts_.resize(static_cast<std::size_t>(ranks));
    MPI_Gather(&mine, 1, MPI_INT, shore_counts_.data(), 1, MPI_INT, 0, comm_);
    int all = 0;
    for (const int count : shore_counts_) {
      shore_starts_.push_back(all);
      all += count;
    }
    shores_.resize(static_cast<std::size_t>(all));
    MPI_Gatherv(natural_.data() + own_ + ghost_, mine, MPI_INT64_T, shores_.data(), shore_counts_.data(), shore_starts_.data(),
                MPI_INT64_T, 0, comm_);
  }

  MPI_Comm                  comm_;
  PetscMPIInt               rank_  = 0;
  std::int64_t              cells_ = 0;             // of the grid
  std::vector<Run>          runs_;                  // in the grid's order
  std::vector<std::int64_t> natural_;               // the grid's number of the cell at each place
  int                       own_ = 0, ghost_ = 0;   // the shore is the rest of the places
  VecScatter                ghosts_  = nullptr;
  VecScatter                zero_    = nullptr;
  Vec                       on_zero_ = nullptr;
  bool                      shores_gathered_ = false;
  std::vector<int>          shore_counts_, shore_starts_;   // rank 0: each rank's part of shores_
  std::vector<std::int64_t> shores_;
};

}  // namespace wtm
