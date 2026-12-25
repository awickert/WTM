// THE LAYOUT: the one place that knows how the model's cells lie in this rank's arrays. A loop written on it speaks
// of cells and faces, never of rows and columns, so the same loop holds when a rank's cells are a region of any shape
// (benchmark/REGION_LAYOUT_DESIGN.md, section 4). This first layout wraps the DMDA: a rank's cells are its rectangle
// of the grid, land or not, and its vectors are the DMDA's.
//
//   Layout      the numbering of this rank's cells; views of the vectors; the ghost update; whose cell is whose; the
//               grid's own order, for files.
//   FaceTable   each own cell's faces and area. Made from a layout, the grid's supply of faces, the mask and the
//               ground; made again when the ground changes (a transient run's topography), so it cannot be half new.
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
//                the number MatSetValuesLocal takes.
//   NaturalCell  the grid's own number, j * columns + i on a raster, the same on every rank count.
// An OwnView takes an OwnCell and nothing else, a LocalView a LocalCell and nothing else; so a ghost read by an own
// view, or a natural number used as a place in an array, does not compile (src/test_layout.cpp holds that).
#pragma once

#include "across.hpp"
#include "dmda_gather.hpp"
#include "raster_faces.hpp"

#include <petscdm.h>
#include <petscdmda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
  // The DMDA must outlive the layout. Collective.
  explicit Layout(DM da) : da_(da), gather_(da) {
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
  }
  Layout(const Layout&)            = delete;
  Layout& operator=(const Layout&) = delete;

  // ---- this rank's cells ----
  int own() const { return static_cast<int>(xm_ * ym_); }
  // Every place in a vector with ghosts that holds a value: the own cells in their order, then the ghosts.
  const std::vector<LocalCell>& held() const { return held_; }
  LocalCell   local_of(const OwnCell c) const { return held_[static_cast<std::size_t>(c.v)]; }
  NaturalCell natural_of(const LocalCell c) const {
    return NaturalCell{(gys_ + c.v / gxm_) * static_cast<std::int64_t>(cols_) + gxs_ + c.v % gxm_};
  }
  NaturalCell natural_of(const OwnCell c) const { return natural_of(local_of(c)); }

  // ---- views of the vectors ----
  // Own views are of the DMDA's global vectors, local views of its local ones (with ghosts).
  OwnView<const double>   read_own(Vec v) const { return OwnView<const double>(sized(v, xm_ * ym_)); }
  OwnView<double>         write_own(Vec v) const { return OwnView<double>(sized(v, xm_ * ym_)); }
  LocalView<const double> read_local(Vec v) const { return LocalView<const double>(sized(v, gxm_ * gym_)); }
  LocalView<double>       write_local(Vec v) const { return LocalView<double>(sized(v, gxm_ * gym_)); }
  // Of the arrays PETSc hands a DMDA's residual or Jacobian callback, which are already out and indexed [j][i]: the
  // iterate with its ghosts, and the residual.
  LocalView<const double> local_rows(PetscScalar** x) const { return LocalView<const double>(&x[gys_][gxs_]); }
  OwnView<double>         own_rows(PetscScalar** f) const { return OwnView<double>(&f[ys_][xs_]); }

  // ---- the ghost update ----
  // `with_ghosts` gets every cell this rank holds: its own from `field`, its ghosts from the ranks that own them.
  // Collective. No view of either may be out.
  void update_ghosts(Vec field, Vec with_ghosts) const {
    PetscCallAbort(PETSC_COMM_SELF, DMGlobalToLocalBegin(da_, field, INSERT_VALUES, with_ghosts));
    PetscCallAbort(PETSC_COMM_SELF, DMGlobalToLocalEnd(da_, field, INSERT_VALUES, with_ghosts));
  }

  // ---- the grid's cells among the ranks ----
  int owner_of(const NaturalCell c) const {
    const auto [px, py] = part_of(c);
    return static_cast<int>(py * (static_cast<PetscInt>(x_start_.size()) - 1) + px);
  }
  // A cell's number in PETSc's vectors over all ranks: one rank's cells after another's, each rank's in row order.
  PetscInt global_of(const NaturalCell c) const {
    const auto [px, py]   = part_of(c);
    const PetscInt i      = static_cast<PetscInt>(c.v % cols_), j = static_cast<PetscInt>(c.v / cols_);
    const PetscInt width  = x_start_[px + 1] - x_start_[px], height = y_start_[py + 1] - y_start_[py];
    const PetscInt before = y_start_[py] * cols_ + x_start_[px] * height;   // the cells of the ranks before that one
    return before + (j - y_start_[py]) * width + (i - x_start_[px]);
  }

  // ---- the grid's own order ----
  // Rank 0's array holds the whole grid by NaturalCell; the other ranks' is left empty, and is not read. Collective.
  void to_zero(Vec field, std::vector<double>& natural) { gather_.gatherToZero(field, natural); }
  template <class T>
  void from_zero(const T* natural, Vec field) {
    gather_.scatterFromZero(natural, field);
  }

 private:
  friend class FaceTable;

  LocalCell place(const PetscInt j, const PetscInt i) const {
    return LocalCell{static_cast<std::int32_t>((j - gys_) * gxm_ + (i - gxs_))};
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

  DM                     da_;
  DMDAFullGridGather     gather_;
  PetscInt               rows_ = 0, cols_ = 0;
  PetscInt               xs_ = 0, ys_ = 0, xm_ = 0, ym_ = 0;       // the rank's own rectangle
  PetscInt               gxs_ = 0, gys_ = 0, gxm_ = 0, gym_ = 0;   // and with its border of ghosts
  std::vector<PetscInt>  x_start_, y_start_;   // first column (row) of each column (row) of ranks, and the end
  std::vector<LocalCell> held_;
};

// One face of a cell: the cell across it, what kind of thing is there, the wall's length over the distance between the
// centers, and at an EDGE_TOPOSLOPE face the ground's rise to the cell from its opposite neighbor (m). At the edge
// there is no cell across, and `other` must not be read.
struct Face {
  LocalCell other = LocalCell{-1};
  Across    kind  = Across::CELL;
  double    G     = 0.0;
  double    rise  = 0.0;
};

class FaceTable {
 public:
  // `mask` and `ground` with their ghosts up to date.
  FaceTable(const Layout& layout, const RasterFaces& raster, Vec mask, Vec ground) {
    if (raster.rows() != layout.rows_ || raster.cols() != layout.cols_)
      throw std::invalid_argument("FaceTable: the raster and the layout are not of one size");
    const auto m = layout.read_local(mask);
    const auto z = layout.read_local(ground);
    const auto mask_at   = [&](const int j, const int i) { return m[layout.place(j, i)]; };
    const auto ground_at = [&](const int j, const int i) { return z[layout.place(j, i)]; };
    faces_.reserve(4 * static_cast<std::size_t>(layout.own()));
    for (int n = 0; n < layout.own(); n++) {
      const std::int64_t c = layout.natural_of(OwnCell{n}).v;
      const int          j = static_cast<int>(c / layout.cols_), i = static_cast<int>(c % layout.cols_);
      for (const RasterFace& f : raster.faces(j, i, mask_at, ground_at)) {
        const bool a_cell = f.kind == Across::CELL || f.kind == Across::OCEAN;
        faces_.push_back({a_cell ? layout.place(f.j, f.i) : LocalCell{-1}, f.kind, f.G, f.rise});
      }
      area_.push_back(raster.area(j));
      area_in_solve_.push_back(raster.area_in_solve(j));
    }
  }

  // In the order of the raster's supply: E, W, j+1, j-1.
  std::span<const Face, 4> of(const OwnCell c) const {
    return std::span<const Face, 4>(faces_.data() + 4 * static_cast<std::size_t>(c.v), 4);
  }
  // Areas (m2) in the books' form and in the solve's: see RasterFaces.
  double area(const OwnCell c) const { return area_[static_cast<std::size_t>(c.v)]; }
  double area_in_solve(const OwnCell c) const { return area_in_solve_[static_cast<std::size_t>(c.v)]; }

 private:
  std::vector<Face>   faces_;   // four for each own cell
  std::vector<double> area_, area_in_solve_;
};

}  // namespace wtm
