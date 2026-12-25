// A FIELD ON RANK 0: one value for each cell the run holds, by the cell's number. The cells are every place of the raster,
// row by row, or those of a list (cell_list.hpp), so a field has no columns and no rows, and asking it for (x, y) does not
// compile. Code that is of a raster only takes a view of the field as one (raster_arrays.hpp).
#pragma once

#include <richdem/common/Array2D.hpp>

#include <cstddef>
#include <utility>
#include <vector>

namespace wtm {

template <class T>
class CellField {
 public:
  CellField() = default;
  CellField(const std::size_t cells, const T value) : v_(cells, value) {}
  explicit CellField(std::vector<T> values) : v_(std::move(values)) {}
  // Every place of a raster, row by row.
  template <class U>
  explicit CellField(const richdem::Array2D<U>& raster) : v_(raster.data(), raster.data() + raster.size()) {}
  template <class U>
  CellField& operator=(const richdem::Array2D<U>& raster) {
    v_.assign(raster.data(), raster.data() + raster.size());
    return *this;
  }

  T&       operator()(const std::size_t cell) { return v_[cell]; }
  const T& operator()(const std::size_t cell) const { return v_[cell]; }

  T*          data() { return v_.data(); }
  const T*    data() const { return v_.data(); }
  std::size_t size() const { return v_.size(); }
  bool        empty() const { return v_.empty(); }
  void        resize(const std::size_t cells, const T value = T()) { v_.assign(cells, value); }   // every cell gets the value
  void        setAll(const T value) { v_.assign(v_.size(), value); }
  auto        begin() { return v_.begin(); }
  auto        end() { return v_.end(); }
  auto        begin() const { return v_.begin(); }
  auto        end() const { return v_.end(); }

  const std::vector<T>& values() const { return v_; }

 private:
  std::vector<T> v_;
};

}  // namespace wtm
