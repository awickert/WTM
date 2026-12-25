// THE LAYOUT: the one place that knows how the model's cells lie in this rank's arrays. A loop written on it speaks
// of cells and faces, never of rows and columns, so the same loop holds when a rank's cells are a region of any shape
// (benchmark/REGION_LAYOUT_DESIGN.md, section 4). There is one type, made in one of two ways:
//   from a DMDA          a rank's cells are its rectangle of the grid, land or not, and its vectors are the DMDA's;
//   from an owner map    a rank's cells are the land cells the map gives it, of any shape, and a cell outside the mask is
//                        nobody's (region_cells.hpp). A place in a vector with ghosts is still kept for each such cell
//                        beside a rank's land, THE SHORE: a loop reads the cell across an OCEAN face as it does over the
//                        DMDA. A run has such a layout under parallel.layout: regions (owner_map.hpp).
// What a loop asks for is the same data either way; which of the two it is, is asked only outside the loops.
//
//   Layout      the numbering of this rank's cells; views of the vectors; the ghost update; whose cell is whose; the
//               grid's own order, for files.
//   FaceTable   each own cell's faces and area. Made from a layout, the grid's supply of cells (cell_supply.hpp), the cover and the
//               ground; made again when the ground changes (a transient run's topography), so it cannot be half new.
//   PassCells   the lists of cells a loop over this rank's cells visits: its land cells, which it computes, its other
//               cells, and where it must have 1/T. Made from the layout, the cover and the table.
//
//   const auto x   = layout.read_local(x_local);       // own cells and ghosts
//   const auto por = layout.read_own(porosity);        // own cells
//   for (int n = 0; n < layout.own(); n++) {
//     const wtm::OwnCell   c{n};
//     const wtm::LocalCell at = layout.local_of(c);
//     for (const wtm::Face& k : faces.of(c)) ... x[at], x[k.other], por[c] ...
//   }
//
// THREE KINDS OF CELL NUMBER, as three types, so that one cannot stand for another:
//   OwnCell      0 .. own() - 1: this rank's cells in the order of its vectors, and of any array it keeps a cell.
//   LocalCell    a place in a vector WITH ghosts. Over the DMDA that is the rectangle and its border in row order,
//                where own cells are not the first ones; layout.local_of(c) says where an own cell stands. It is also
//                the number MatSetValuesLocal takes. From an owner map: own cells, then ghosts, then the shore.
//   NaturalCell  the supply's own number, j * columns + i on a raster, the same on every rank count.
// An OwnView takes an OwnCell and nothing else, a LocalView a LocalCell and nothing else; so a ghost read by an own
// view, or a natural number used as a place in an array, does not compile (src/test_layout.cpp holds that).
#pragma once

#include "across.hpp"
#include "cell_supply.hpp"
#include "dmda_gather.hpp"
#include "raster_faces.hpp"
#include "region_cells.hpp"

#include <petscdm.h>
#include <petscdmda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace wtm {

struct OwnCell {
  std::int32_t v;
  explicit constexpr OwnCell(const std::int32_t n) : v(n) {}
};
struct LocalCell {
  std::int32_t v;
  explicit constexpr LocalCell(const std::int32_t n) : v(n) {}
};
struct NaturalCell {
  std::int64_t v;
  explicit constexpr NaturalCell(const std::int64_t n) : v(n) {}
};

// A view of a vector's numbers on this rank, indexed by one kind of cell. It holds the vector's array from where it is
// made until it goes out of scope, and gives it back then. T is const double to read, double to write. An empty view
// (of a field that is off in this run) is false, and must not be indexed.
template <class Cell, class T>
class View {
 public:
  View() = default;
  // The array of a PETSc vector.
  explicit View(Vec vec) : vec_(vec) {
    if constexpr (std::is_const_v<T>) PetscCallAbort(PETSC_COMM_SELF, VecGetArrayRead(vec_, &a_));
    else PetscCallAbort(PETSC_COMM_SELF, VecGetArray(vec_, &a_));
  }
  // An array that somebody else has out and gives back (PETSc's callbacks).
  explicit View(T* array) : a_(array) {}
  ~View() { give_back(); }

  View(View&& from) noexcept : vec_(std::exchange(from.vec_, nullptr)), a_(std::exchange(from.a_, nullptr)) {}
  View& operator=(View&& from) noexcept {
    if (this != &from) {
      give_back();
      vec_ = std::exchange(from.vec_, nullptr);
      a_   = std::exchange(from.a_, nullptr);
    }
    return *this;
  }
  View(const View&)            = delete;
  View& operator=(const View&) = delete;

  T& operator[](const Cell c) const { return a_[c.v]; }
  explicit operator bool() const { return a_ != nullptr; }

 private:
  void give_back() {
    if (vec_ == nullptr) return;
    if constexpr (std::is_const_v<T>) PetscCallAbort(PETSC_COMM_SELF, VecRestoreArrayRead(vec_, &a_));
    else PetscCallAbort(PETSC_COMM_SELF, VecRestoreArray(vec_, &a_));
    vec_ = nullptr;
    a_   = nullptr;
  }

  Vec vec_ = nullptr;   // null when the array is not this view's to give back
  T*  a_   = nullptr;
};
template <class T>
using OwnView = View<OwnCell, T>;
template <class T>
using LocalView = View<LocalCell, T>;

class Layout {
 public:
  // The DMDA must outlive the layout.
  explicit Layout(DM da) : da_(da) {
    PetscInt        m, n;
    const PetscInt *lx, *ly;
    PetscCallAbort(PETSC_COMM_SELF, DMDAGetInfo(da, nullptr, &cols_, &rows_, nullptr, &m, &n, nullptr, nullptr, nullptr,
                                                nullptr, nullptr, nullptr, nullptr));
    PetscCallAbort(PETSC_COMM_SELF, DMDAGetOwnershipRanges(da, &lx, &ly, nullptr));
    PetscCallAbort(PETSC_COMM_SELF, DMDAGetCorners(da, &xs_, &ys_, nullptr, &xm_, &ym_, nullptr));
    PetscCallAbort(PETSC_COMM_SELF, DMDAGetGhostCorners(da, &gxs_, &gys_, nullptr, &gxm_, &gym_, nullptr));
    x_start_.assign(1, 0);
    y_start_.assign(1, 0);
    for (PetscInt a = 0; a < m; a++) x_start_.push_back(x_start_.back() + lx[a]);
    for (PetscInt a = 0; a < n; a++) y_start_.push_back(y_start_.back() + ly[a]);

    const auto own_row = [&](const PetscInt j) { return j >= ys_ && j < ys_ + ym_; };
    const auto own_col = [&](const PetscInt i) { return i >= xs_ && i < xs_ + xm_; };
    held_.reserve(static_cast<std::size_t>(gxm_) * gym_);
    for (PetscInt j = ys_; j < ys_ + ym_; j++)
      for (PetscInt i = xs_; i < xs_ + xm_; i++) held_.push_back(place(j, i));
    for (PetscInt j = gys_; j < gys_ + gym_; j++)
      for (PetscInt i = gxs_; i < gxs_ + gxm_; i++)
        if (own_row(j) != own_col(i)) held_.push_back(place(j, i));   // the star's border: its corners hold no values
    cells_  = static_cast<std::int64_t>(rows_) * cols_;
    own_    = static_cast<int>(xm_ * ym_);
    places_ = static_cast<int>(gxm_ * gym_);
  }
  // From an owner map, on rank 0 over all of the grid's cells by NaturalCell: the rank of every land cell and a negative
  // number outside the mask, with the mask, 0 there. Neither is read on the other ranks. `grid` is the same on all, and is
  // asked in here alone. Collective. A map that leaves land without an owner, names a rank that is not there, or gives away
  // a cell outside the mask is refused on every rank.
  template <class Mask>
  Layout(MPI_Comm comm, const CellNeighbors& grid, const std::int32_t* owner, const Mask* mask)
      : regions_(std::make_unique<RegionCells>(comm, grid, owner, mask)), cells_(grid.cells()) {
    own_    = regions_->own();
    places_ = regions_->places();
    for (int n = 0; n < places_; n++) held_.push_back(LocalCell{n});
  }
  // The same of a raster.
  template <class Mask>
  Layout(MPI_Comm comm, const int rows, const int cols, const std::int32_t* owner, const Mask* mask)
      : Layout(comm, RasterGrid(rows, cols), owner, mask) {}
  // The same of a supply whose every cell is land (cell_list.hpp).
  Layout(MPI_Comm comm, const CellNeighbors& grid, const std::int32_t* owner)
      : Layout(comm, grid, owner, all_land(comm, grid).data()) {}
  Layout(const Layout&)            = delete;
  Layout& operator=(const Layout&) = delete;

  // Made from an owner map, or else from a DMDA. For what is set up from the layout; no loop asks it.
  bool regions() const { return regions_ != nullptr; }

  // ---- this rank's cells ----
  int own() const { return own_; }
  // Every place in a vector with ghosts that holds a value: the own cells in their order, then the ghosts, then the shore.
  const std::vector<LocalCell>& held() const { return held_; }
  LocalCell   local_of(const OwnCell c) const { return held_[static_cast<std::size_t>(c.v)]; }
  NaturalCell natural_of(const LocalCell c) const {
    if (regions_) return NaturalCell{regions_->natural_of(c.v)};
    return NaturalCell{(gys_ + c.v / gxm_) * static_cast<std::int64_t>(cols_) + gxs_ + c.v % gxm_};
  }
  NaturalCell natural_of(const OwnCell c) const { return natural_of(local_of(c)); }

  // ---- vectors ----
  // A new vector of the ranks' own cells, and one of this rank's own cells and ghosts. All zeros. The caller destroys them.
  Vec make_vector() const {
    if (regions_) return regions_->make_vector();
    Vec v;
    PetscCallAbort(PETSC_COMM_SELF, DMCreateGlobalVector(da_, &v));
    PetscCallAbort(PETSC_COMM_SELF, VecSet(v, 0.0));
    return v;
  }
  Vec make_vector_with_ghosts() const {
    if (regions_) return regions_->make_vector_with_ghosts();
    Vec v;
    PetscCallAbort(PETSC_COMM_SELF, DMCreateLocalVector(da_, &v));
    PetscCallAbort(PETSC_COMM_SELF, VecSet(v, 0.0));
    return v;
  }

  // ---- views of the vectors ----
  // Own views are of the DMDA's global vectors, local views of its local ones (with ghosts).
  OwnView<const double>   read_own(Vec v) const { return OwnView<const double>(sized(v, own_)); }
  OwnView<double>         write_own(Vec v) const { return OwnView<double>(sized(v, own_)); }
  LocalView<const double> read_local(Vec v) const { return LocalView<const double>(sized(v, places_)); }
  LocalView<double>       write_local(Vec v) const { return LocalView<double>(sized(v, places_)); }
  // The same of arrays that are already out and indexed [j][i], as DMDAVecGetArray and PETSc's callbacks give them.
  // They are given back where they were taken. No array (a field that is off in this run) gives an empty view.
  // From an owner map there are no rows: a[0] is then the whole of the vector's array.
  OwnView<const double> read_own_rows(const PetscScalar* const* a) const {
    return a ? OwnView<const double>(a[ys_] + xs_) : OwnView<const double>();
  }
  OwnView<double>         write_own_rows(PetscScalar** a) const { return a ? OwnView<double>(a[ys_] + xs_) : OwnView<double>(); }
  LocalView<const double> read_local_rows(const PetscScalar* const* a) const {
    return a ? LocalView<const double>(a[gys_] + gxs_) : LocalView<const double>();
  }
  LocalView<double> write_local_rows(PetscScalar** a) const { return a ? LocalView<double>(a[gys_] + gxs_) : LocalView<double>(); }

  // ---- the ghost update ----
  // `with_ghosts` gets every cell this rank holds: its own from `field`, its ghosts from the ranks that own them.
  // Collective. No view of either may be out. The shore keeps what it held: no rank owns it.
  void update_ghosts(Vec field, Vec with_ghosts) const {
    if (regions_) return regions_->update_ghosts(field, with_ghosts);
    PetscCallAbort(PETSC_COMM_SELF, DMGlobalToLocalBegin(da_, field, INSERT_VALUES, with_ghosts));
    PetscCallAbort(PETSC_COMM_SELF, DMGlobalToLocalEnd(da_, field, INSERT_VALUES, with_ghosts));
  }

  // ---- the grid's cells among the ranks ----
  // Whether some rank holds the cell as its own. Over the DMDA every cell of the map is held; from an owner map the land
  // is, and to ask the owner or the global number of any other cell throws.
  bool stored(const NaturalCell c) const {
    if (regions_) return regions_->stored(c.v);
    return c.v >= 0 && c.v < cells_;
  }
  int owner_of(const NaturalCell c) const {
    if (regions_) return regions_->owner_of(c.v);
    const auto [px, py] = part_of(c);
    return static_cast<int>(py * (static_cast<PetscInt>(x_start_.size()) - 1) + px);
  }
  // A cell's number in PETSc's vectors over all ranks: one rank's cells after another's, each rank's in row order.
  PetscInt global_of(const NaturalCell c) const {
    if (regions_) return regions_->global_of(c.v);
    const auto [px, py]   = part_of(c);
    const PetscInt i      = static_cast<PetscInt>(c.v % cols_), j = static_cast<PetscInt>(c.v / cols_);
    const PetscInt width  = x_start_[px + 1] - x_start_[px], height = y_start_[py + 1] - y_start_[py];
    const PetscInt before = y_start_[py] * cols_ + x_start_[px] * height;   // the cells of the ranks before that one
    return before + (j - y_start_[py]) * width + (i - x_start_[px]);
  }

  // ---- the grid's own order ----
  // Rank 0's array holds every cell of the grid by NaturalCell; the other ranks' is left empty, and is not read. Collective.
  // From an owner map no rank has a value for a cell outside the mask: to_zero puts `not_stored` there, and from_zero reads
  // nothing there.
  static constexpr double not_stored = 0.0;
  void to_zero(Vec field, std::vector<double>& natural) {
    if (regions_) return regions_->to_zero(field, natural, not_stored);
    gather().gatherToZero(field, natural);
  }
  template <class T>
  void from_zero(const T* natural, Vec field) {
    if (regions_) return regions_->from_zero(natural, field);
    gather().scatterFromZero(natural, field);
  }
  // From rank 0 to every place in a vector with ghosts: own cells, ghosts and the shore. For a field that a cell outside
  // the mask has too and that a land cell reads there (the ground, the e-folding depth, the conductivity). Collective.
  template <class T>
  void from_zero_held(const T* natural, Vec with_ghosts) {
    if (regions_) return regions_->from_zero_held(natural, with_ghosts);
    Vec field = make_vector();
    from_zero(natural, field);
    update_ghosts(field, with_ghosts);
    PetscCallAbort(PETSC_COMM_SELF, VecDestroy(&field));
  }

 private:
  friend class FaceTable;
  friend class PassCells;

  // Made at its first use: it holds a vector of the whole grid on rank 0.
  DMDAFullGridGather& gather() {
    if (!gather_) gather_ = std::make_unique<DMDAFullGridGather>(da_);
    return *gather_;
  }
  // Of the DMDA's grid.
  LocalCell place(const PetscInt j, const PetscInt i) const {
    return LocalCell{static_cast<std::int32_t>((j - gys_) * gxm_ + (i - gxs_))};
  }
  // Of a cell this rank holds.
  LocalCell place(const NaturalCell c) const {
    if (regions_) return LocalCell{regions_->place_of(c.v)};
    return place(static_cast<PetscInt>(c.v / cols_), static_cast<PetscInt>(c.v % cols_));
  }
  static std::vector<char> all_land(MPI_Comm comm, const CellNeighbors& grid) {   // on rank 0, where it is read
    PetscMPIInt rank;
    MPI_Comm_rank(comm, &rank);
    return std::vector<char>(rank == 0 ? static_cast<std::size_t>(grid.cells()) : 0, 1);
  }
  // The column and the row of the DMDA's array of ranks whose rectangle holds the cell.
  std::pair<std::size_t, std::size_t> part_of(const NaturalCell c) const {
    const auto part = [](const std::vector<PetscInt>& start, const std::int64_t at) {
      return static_cast<std::size_t>(std::upper_bound(start.begin(), start.end(), at) - start.begin()) - 1;
    };
    return {part(x_start_, c.v % cols_), part(y_start_, c.v / cols_)};
  }
  // A vector with ghosts and one without are both a Vec, so only their lengths tell them apart. Where a rank has no
  // ghosts the lengths are the same, and so are the two orders.
  static Vec sized(Vec v, const PetscInt entries) {
    PetscInt has;
    PetscCallAbort(PETSC_COMM_SELF, VecGetLocalSize(v, &has));
    if (has != entries)
      throw std::invalid_argument("Layout: a view of " + std::to_string(entries) + " cells was asked of a vector of " +
                                  std::to_string(has) + ": own views are of global vectors, local views of local ones");
    return v;
  }

  // One of these two is set: what the layout was made from. The DMDA's rectangle below is all zeros without a DMDA.
  DM                           da_ = nullptr;
  std::unique_ptr<RegionCells> regions_;

  std::unique_ptr<DMDAFullGridGather> gather_;
  std::int64_t           cells_ = 0;              // of the grid
  int                    own_ = 0, places_ = 0;   // the lengths of this rank's part of a vector, and of one with ghosts
  PetscInt               rows_ = 0, cols_ = 0;    // of the DMDA's grid
  PetscInt               xs_ = 0, ys_ = 0, xm_ = 0, ym_ = 0;       // the rank's own rectangle
  PetscInt               gxs_ = 0, gys_ = 0, gxm_ = 0, gym_ = 0;   // and with its border of ghosts
  std::vector<PetscInt>  x_start_, y_start_;   // first column (row) of each column (row) of ranks, and the end
  std::vector<LocalCell> held_;
};

// One face of a cell: the cell across it, what kind of thing is there, the wall's length over the distance between the
// centers, at an EDGE_TOPOSLOPE face the ground's rise to the cell from its opposite neighbor (m), and at an OUTLET face
// the fixed head there (m). Where has_cell(kind) is false there is no cell across, and `other` must not be read.
struct Face {
  LocalCell other = LocalCell{-1};
  Across    kind  = Across::CELL;
  double    G     = 0.0;
  double    rise  = 0.0;
  double    level = 0.0;
};

class FaceTable {
 public:
  // `cover` (across.hpp: a mask of 1 on land and 0 in the ocean is one) and `ground`, with their ghosts up to date. The
  // ground of an outlet is the level of the faces towards it, so `ground` keeps it there (irf.cpp).
  FaceTable(const Layout& layout, const CellSupply& supply, Vec cover, Vec ground) {
    if (supply.cells() != layout.cells_)
      throw std::invalid_argument("FaceTable: the supply has " + std::to_string(supply.cells()) + " cells and the layout is of " +
                                  std::to_string(layout.cells_));
    const auto m = layout.read_local(cover);
    const auto z = layout.read_local(ground);
    const auto cover_at  = [&](const std::int64_t cell) { return m[layout.place(NaturalCell{cell})]; };
    const auto ground_at = [&](const std::int64_t cell) { return z[layout.place(NaturalCell{cell})]; };
    std::vector<SuppliedFace> supplied;
    offsets_.reserve(static_cast<std::size_t>(layout.own()) + 1);
    for (int n = 0; n < layout.own(); n++) {
      const std::int64_t cell = layout.natural_of(OwnCell{n}).v;
      supply.faces_of(cell, cover_at, ground_at, supplied);
      for (const SuppliedFace& f : supplied)
        faces_.push_back({f.other >= 0 ? layout.place(NaturalCell{f.other}) : LocalCell{-1}, f.kind, f.G, f.rise, f.level});
      area_.push_back(supply.area(cell));
      offsets_.push_back(faces_.size());
    }
  }

  // As many as the supply gave the cell, in the supply's order: E, W, j+1, j-1 on a raster.
  std::span<const Face> of(const OwnCell c) const {
    const std::size_t n = static_cast<std::size_t>(c.v);
    return std::span<const Face>(faces_).subspan(offsets_[n], offsets_[n + 1] - offsets_[n]);
  }
  // The cell's area (m2).
  double area(const OwnCell c) const { return area_[static_cast<std::size_t>(c.v)]; }

 private:
  std::vector<Face>        faces_;           // of all own cells, one cell's after another's
  std::vector<std::size_t> offsets_ = {0};   // cell n's faces are offsets_[n] .. offsets_[n + 1] - 1
  std::vector<double>      area_;
};

// The cells a pass over this rank's cells visits, as lists of cells, each in the order of the numbers. A cell is on
// the list of the land or on the other, so a loop over either has no question to ask of the mask.
//   computed()   this rank's land cells: the cells the pass computes.
//   outside()    its other cells. The solver keeps a row for each over the DMDA; from an owner map there are none.
//   read()       where 1/T is needed: at every land cell and at every cell across a face of one, ghosts among them. The
//                faces are the FaceTable's own, so what a loop reads through them is here by construction.
class PassCells {
 public:
  PassCells() = default;
  // `cover` with its ghosts, as the table was made from.
  PassCells(const Layout& layout, const FaceTable& faces, Vec cover) {
    const auto        m = layout.read_local(cover);
    std::vector<char> wanted(static_cast<std::size_t>(layout.places_), 0);
    for (int n = 0; n < layout.own(); n++) {
      const OwnCell   c{n};
      const LocalCell here = layout.local_of(c);
      if (!is_land(m[here])) {
        outside_.push_back(c);
        continue;
      }
      computed_.push_back(c);
      wanted[static_cast<std::size_t>(here.v)] = 1;
      for (const Face& face : faces.of(c))
        if (has_cell(face.kind)) wanted[static_cast<std::size_t>(face.other.v)] = 1;
    }
    for (int at = 0; at < layout.places_; at++)
      if (wanted[static_cast<std::size_t>(at)]) read_.push_back(LocalCell{at});
  }

  const std::vector<OwnCell>&   computed() const { return computed_; }
  const std::vector<OwnCell>&   outside() const { return outside_; }
  const std::vector<LocalCell>& read() const { return read_; }

 private:
  std::vector<OwnCell>   computed_, outside_;
  std::vector<LocalCell> read_;
};

}  // namespace wtm
