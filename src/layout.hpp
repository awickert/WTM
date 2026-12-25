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
//   PassCells   the lists of cells a loop over this rank's cells visits: which it computes, which it copies, and where
//               it must have 1/T.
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
//                the number MatSetValuesLocal takes. From an owner map: own cells, then ghosts, then the shore.
//   NaturalCell  the grid's own number, j * columns + i on a raster, the same on every rank count.
// An OwnView takes an OwnCell and nothing else, a LocalView a LocalCell and nothing else; so a ghost read by an own
// view, or a natural number used as a place in an array, does not compile (src/test_layout.cpp holds that).
#pragma once

#include "across.hpp"
#include "dmda_gather.hpp"
#include "pass_rows.hpp"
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
    own_    = static_cast<int>(xm_ * ym_);
    places_ = static_cast<int>(gxm_ * gym_);
  }
  // From an owner map, on rank 0 over the whole grid by NaturalCell: the rank of every land cell and a negative number
  // outside the mask, with the mask, 0 there. Neither is read on the other ranks. Collective. A map that leaves land
  // without an owner, names a rank that is not there, or gives away a cell outside the mask is refused on every rank.
  template <class Mask>
  Layout(MPI_Comm comm, const int rows, const int cols, const std::int32_t* owner, const Mask* mask)
      : regions_(std::make_unique<RegionCells>(comm, rows, cols, owner, mask)), rows_(rows), cols_(cols) {
    own_    = regions_->own();
    places_ = regions_->places();
    for (int n = 0; n < places_; n++) held_.push_back(LocalCell{n});
  }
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
    return c.v >= 0 && c.v < static_cast<std::int64_t>(rows_) * cols_;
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
  // Rank 0's array holds the whole grid by NaturalCell; the other ranks' is left empty, and is not read. Collective.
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
  LocalCell place(const PetscInt j, const PetscInt i) const {
    if (regions_) return LocalCell{regions_->place_of(static_cast<std::int64_t>(j) * cols_ + i)};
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

  // One of these two is set: what the layout was made from. The DMDA's rectangle below is all zeros without a DMDA.
  DM                           da_ = nullptr;
  std::unique_ptr<RegionCells> regions_;

  std::unique_ptr<DMDAFullGridGather> gather_;
  int                    own_ = 0, places_ = 0;   // the lengths of this rank's part of a vector, and of one with ghosts
  PetscInt               rows_ = 0, cols_ = 0;
  PetscInt               xs_ = 0, ys_ = 0, xm_ = 0, ym_ = 0;       // the rank's own rectangle
  PetscInt               gxs_ = 0, gys_ = 0, gxm_ = 0, gym_ = 0;   // and with its border of ghosts
  std::vector<PetscInt>  x_start_, y_start_;   // first column (row) of each column (row) of ranks, and the end
  std::vector<LocalCell> held_;
};

// The cells a pass over this rank's cells visits, as lists of cells. Which they are is decided by PassRows
// (pass_rows.hpp), from the mask, by the stretch of each row between its first land cell and its last; a layout without
// rows would decide it otherwise, and the loops over these lists would not change. Made from a layout alone, every own
// cell is computed and 1/T is read at every place held: from an owner map, that is the land and what it reads.
//   computed()   the cells the pass computes. A cell outside the mask that lies between land cells of its row is one of
//                them, so the pass still asks the mask.
//   outside()    this rank's other cells, all outside the mask.
//   read()       where 1/T is needed: at every computed cell and at each of its neighbors, ghosts among them.
class PassCells {
 public:
  PassCells() = default;
  explicit PassCells(const Layout& layout) : read_(layout.held()) {
    for (int n = 0; n < layout.own(); n++) computed_.push_back(OwnCell{n});
  }
  PassCells(const Layout& layout, const PassRows& rows) {
    if (layout.regions_) throw std::invalid_argument("PassCells: a layout made from an owner map has no rows");
    const auto xm = static_cast<int>(layout.xm_), xs = static_cast<int>(layout.xs_), ys = static_cast<int>(layout.ys_);
    for (int n = 0; n < layout.own(); n++) {
      const Stretch& along = rows.computed(ys + n / xm);
      const int      i     = xs + n % xm;
      (i >= along.first && i < along.end ? computed_ : outside_).push_back(OwnCell{n});
    }
    for (PetscInt j = layout.gys_; j < layout.gys_ + layout.gym_; j++) {
      const Stretch& along = rows.transmissivity(static_cast<int>(j));
      for (int i = along.first; i < along.end; i++) read_.push_back(layout.place(j, i));
    }
  }

  const std::vector<OwnCell>&   computed() const { return computed_; }
  const std::vector<OwnCell>&   outside() const { return outside_; }
  const std::vector<LocalCell>& read() const { return read_; }

 private:
  std::vector<OwnCell>   computed_, outside_;
  std::vector<LocalCell> read_;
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
