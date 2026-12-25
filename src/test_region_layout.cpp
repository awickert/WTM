// Unit cases for the layout made from an owner map (src/layout.hpp, src/region_cells.hpp): a rank for every land cell, and
// a cell outside the mask nobody's. For any number of ranks. Every map of test_shapes.hpp is shared out in every way of
// cuts() below, and the layout is held against the map itself and against the layout over the DMDA. What a loop does is
// done here by one function, given the one layout and then the other.
//
// doctest's main lives in test_dmda_gather.cpp; this TU only registers TEST_CASEs.

#include "doctest.h"
#include "face_flux.hpp"
#include "grid_geometry.hpp"
#include "layout.hpp"
#include "owner_map.hpp"
#include "test_shapes.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>   // getpid

using test_shapes::Shape;
using wtm::Across;
using wtm::LocalCell;
using wtm::NaturalCell;
using wtm::OwnCell;

namespace {

int rank_count() {
  PetscMPIInt n;
  MPI_Comm_size(PETSC_COMM_WORLD, &n);
  return n;
}
int my_rank() {
  PetscMPIInt r;
  MPI_Comm_rank(PETSC_COMM_WORLD, &r);
  return r;
}
std::int64_t over_all_ranks(std::int64_t mine) {
  MPI_Allreduce(MPI_IN_PLACE, &mine, 1, MPI_INT64_T, MPI_SUM, PETSC_COMM_WORLD);
  return mine;
}

struct OwnerMap {
  std::string               name;
  std::vector<std::int32_t> owner;
};

std::vector<float> mask_of(const Shape& s) {   // 4-byte numbers, as the model holds its mask
  std::vector<float> mask;
  for (int j = 0; j < s.rows(); j++)
    for (int i = 0; i < s.cols(); i++) mask.push_back(s.land(j, i) ? 1.0f : 0.0f);
  return mask;
}

DM make_grid(const Shape& s) {
  DM da;
  DMDACreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DMDA_STENCIL_STAR, s.cols(), s.rows(), PETSC_DECIDE,
               PETSC_DECIDE, 1, 1, nullptr, nullptr, &da);
  DMSetFromOptions(da);
  DMSetUp(da);
  return da;
}

// A cell with a cell east and a cell south of it that stand in the same standing water, where the water is deepest with
// every depression full to its outlet; {-1, -1} without such water. As landscapes.py finds its cut through a lake: the
// ground is flooded inwards from the ocean and the map's edge, lowest first, through the eight neighbors.
std::pair<int, int> mid_lake(const Shape& s) {
  const int           rows = s.rows(), cols = s.cols();
  const auto          at   = [&](const int j, const int i) { return static_cast<std::size_t>(j * cols + i); };
  const auto          z    = [&](const int j, const int i) { return s.land(j, i) ? test_shapes::ground(s, j, i) : 0.0; };
  std::vector<double> level(at(rows - 1, cols - 1) + 1, std::numeric_limits<double>::infinity());
  using Reached = std::pair<double, int>;
  std::priority_queue<Reached, std::vector<Reached>, std::greater<>> next;
  for (int j = 0; j < rows; j++)
    for (int i = 0; i < cols; i++)
      if (!s.land(j, i) || j == 0 || i == 0 || j == rows - 1 || i == cols - 1) next.emplace(level[at(j, i)] = z(j, i), j * cols + i);
  while (!next.empty()) {
    const int j = next.top().second / cols, i = next.top().second % cols;
    next.pop();
    for (int b = std::max(j - 1, 0); b < std::min(j + 2, rows); b++)
      for (int a = std::max(i - 1, 0); a < std::min(i + 2, cols); a++)
        if (std::isinf(level[at(b, a)])) next.emplace(level[at(b, a)] = std::max(level[at(j, i)], z(b, a)), b * cols + a);
  }
  const auto depth = [&](const int j, const int i) { return s.land(j, i) ? level[at(j, i)] - z(j, i) : 0.0; };
  std::pair<int, int> best = {-1, -1};
  double              deepest = 0.0;
  for (int j = 0; j + 1 < rows; j++)
    for (int i = 0; i + 1 < cols; i++) {
      const double water = std::min({depth(j, i), depth(j, i + 1), depth(j + 1, i)});
      if (water > deepest) {
        deepest = water;
        best    = {j, i};
      }
    }
  return best;
}

template <class Of>
std::vector<std::int32_t> share_out(const Shape& s, const Of& of) {
  std::vector<std::int32_t> owner;
  int                       n = 0;   // land cells so far
  for (int j = 0; j < s.rows(); j++)
    for (int i = 0; i < s.cols(); i++) owner.push_back(s.land(j, i) ? of(j, i, n++) : -1);
  return owner;
}

// The rectangles of the DMDA, on the land.
OwnerMap rectangles(const Shape& s) {
  DM       da = make_grid(s);
  OwnerMap cut;
  {
    const wtm::Layout layout(da);
    cut = {"the DMDA's rectangles", share_out(s, [&](const int j, const int i, int) {
             return layout.owner_of(NaturalCell{static_cast<std::int64_t>(j) * s.cols() + i});
           })};
  }
  DMDestroy(&da);
  return cut;
}

// Ways to share a map's land among the ranks of this run.
std::vector<OwnerMap> cuts(const Shape& s) {
  const int             ranks = rank_count();
  std::vector<OwnerMap> all   = {rectangles(s)};
  all.push_back({"single cells, dealt round", share_out(s, [&](int, int, const int n) { return n % ranks; })});
  all.push_back({"all on the last rank", share_out(s, [&](int, int, int) { return ranks - 1; })});
  if (ranks > 1) {
    all.push_back({"single cells, none on rank 0", share_out(s, [&](int, int, const int n) { return 1 + n % (ranks - 1); })});
    all.push_back({"pairs of cells, none on the last rank", share_out(s, [&](int, int, const int n) { return n / 2 % (ranks - 1); })});
  }
  const auto [lake_j, lake_i] = mid_lake(s);
  if (lake_j >= 0)
    all.push_back({"four corners that meet in a lake", share_out(s, [&, lj = lake_j, li = lake_i](const int j, const int i, int) {
                     return ((i > li ? 1 : 0) + (j > lj ? 2 : 0)) % ranks;
                   })});
  if (s.name.starts_with("landscape ")) {
    const std::string file = s.name.substr(std::string("landscape ").size());
    for (const int regions : {2, 4, 16}) {
      std::vector<std::int32_t> owner = test_shapes::landscape_owners(file, regions);
      for (std::int32_t& r : owner)
        if (r >= 0) r %= ranks;
      all.push_back({"drainage basins, " + std::to_string(regions) + " regions", owner});
    }
  }
  return all;
}

// f(shape, its cut, the layout) for every map and every way to share it. The map is given on rank 0 only.
template <class F>
void for_every_cut(const F& f) {
  for (const Shape& s : test_shapes::all()) {
    CAPTURE(s.name);
    for (const OwnerMap& cut : cuts(s)) {
      CAPTURE(cut.name);
      const std::vector<std::int32_t> owner = my_rank() == 0 ? cut.owner : std::vector<std::int32_t>{};
      const std::vector<float>        mask  = my_rank() == 0 ? mask_of(s) : std::vector<float>{};
      wtm::Layout                     layout(PETSC_COMM_WORLD, s.rows(), s.cols(), owner.data(), mask.data());
      f(s, cut, layout);
    }
  }
}

// The land cells beside `mine`, or the cells outside the mask, that are not in it: each once, in the grid's order.
std::set<std::int64_t> beside(const Shape& s, const std::set<std::int64_t>& mine, const bool land) {
  std::set<std::int64_t> found;
  for (const std::int64_t c : mine) {
    const int j = static_cast<int>(c / s.cols()), i = static_cast<int>(c % s.cols());
    for (const auto& [b, a] : {std::pair{j, i + 1}, std::pair{j, i - 1}, std::pair{j + 1, i}, std::pair{j - 1, i}}) {
      if (b < 0 || b >= s.rows() || a < 0 || a >= s.cols() || s.land(b, a) != land) continue;
      const std::int64_t n = static_cast<std::int64_t>(b) * s.cols() + a;
      if (!mine.contains(n)) found.insert(n);
    }
  }
  return found;
}
std::set<std::int64_t> cells_of(const OwnerMap& cut, const int rank) {
  std::set<std::int64_t> mine;
  for (std::size_t c = 0; c < cut.owner.size(); c++)
    if (cut.owner[c] == rank) mine.insert(static_cast<std::int64_t>(c));
  return mine;
}

// A different number at every cell of the grid, and other ones for another `time`.
double number(const std::int64_t c, const int time = 0) { return 1000.0 * (time + 1) + static_cast<double>(c) + 0.25; }

std::vector<double> on_zero(const Shape& s, const std::function<double(int, int)>& of) {
  std::vector<double> a;
  if (my_rank() == 0)
    for (int j = 0; j < s.rows(); j++)
      for (int i = 0; i < s.cols(); i++) a.push_back(of(j, i));
  return a;
}

// What of(own cell) gives at every cell some rank owns, by its number in the grid, to the bit and on every rank. 0 elsewhere.
template <std::size_t N, class Of>
std::vector<std::array<std::uint64_t, N>> whole_grid(const wtm::Layout& layout, const Shape& s, const Of& of) {
  std::vector<std::array<std::uint64_t, N>> all(static_cast<std::size_t>(s.rows() * s.cols()));
  for (int n = 0; n < layout.own(); n++) all[static_cast<std::size_t>(layout.natural_of(OwnCell{n}).v)] = of(OwnCell{n});
  MPI_Allreduce(MPI_IN_PLACE, all.data(), static_cast<int>(N * all.size()), MPI_UINT64_T, MPI_SUM, PETSC_COMM_WORLD);
  return all;
}
std::uint64_t bits(const double x) { return std::bit_cast<std::uint64_t>(x); }
double        value(const std::uint64_t b) { return std::bit_cast<double>(b); }

wtm::RasterFaces raster_of(const Shape& s, const Across edge) {
  Parameters p;
  ArrayPack  a;
  p.southern_edge   = 41.3;
  p.ns_deg_per_cell = 0.5;
  p.ew_deg_per_cell = 0.7;
  p.ncells_y        = s.rows();
  p.ncells_x        = s.cols();
  cell_size_area(p, a);
  return wtm::RasterFaces(p, a, edge);
}

constexpr int LEAVES = 4, SOLVED = 8;   // places in what a pass gives for a cell: see below

// A pass as the model makes it, on whichever layout it is given: 1/T at every cell held, then at each own cell the sum of
// what leaves through its faces, all four kinds, and a residual. For each cell of the grid, to the bit:
//   0 to 3    the kind of what lies across each face, and that cell's number in the grid;
//   4 to 7    what leaves through each face;
//   8         the residual.
std::vector<std::array<std::uint64_t, 9>> pass(wtm::Layout& layout, const Shape& s, const Across edge, const wtm::OceanHead ocean) {
  Vec mask = layout.make_vector_with_ghosts(), ground = layout.make_vector_with_ghosts(), depth = layout.make_vector_with_ghosts(),
      tau = layout.make_vector_with_ghosts(), x_local = layout.make_vector_with_ghosts(), x = layout.make_vector(),
      f = layout.make_vector();
  const auto natural = [&](const int j, const int i) { return static_cast<std::int64_t>(j) * s.cols() + i; };
  layout.from_zero_held(on_zero(s, [&](const int j, const int i) { return s.land(j, i) ? 1.0 : 0.0; }).data(), mask);
  layout.from_zero_held(on_zero(s, [&](const int j, const int i) { return test_shapes::ground(s, j, i); }).data(), ground);
  layout.from_zero_held(on_zero(s, [&](const int j, const int i) { return 2.0 + std::sin(static_cast<double>(natural(j, i))); }).data(), depth);
  layout.from_zero(on_zero(s, [&](const int j, const int i) {
                     return s.land(j, i) ? test_shapes::ground(s, j, i) - 1.0 - std::cos(static_cast<double>(natural(j, i))) : 0.0;
                   }).data(),
                   x);
  layout.update_ghosts(x, x_local);

  const wtm::FaceTable faces(layout, raster_of(s, edge), mask, ground);
  const wtm::PassCells cells(layout);
  std::vector<std::array<double, 4>> leaves(static_cast<std::size_t>(layout.own()));
  {
    const auto m = layout.read_local(mask), z = layout.read_local(ground), d = layout.read_local(depth), h = layout.read_local(x_local);
    const auto inv_T = layout.write_local(tau);
    const auto out   = layout.write_own(f);
    const auto T_of  = [&](const LocalCell c, const double head) { return 1e-5 * d[c] * std::exp((head - z[c]) / (100.0 * d[c])); };
    for (const LocalCell c : cells.read()) inv_T[c] = 1.0 / T_of(c, h[c]);
    for (const OwnCell c : cells.outside()) out[c] = h[layout.local_of(c)];
    for (const OwnCell c : cells.computed()) {
      const LocalCell here = layout.local_of(c);
      if (m[here] == 0) {
        out[c] = h[here];
        continue;
      }
      int          k   = 0;
      const double net = wtm::sum_over(faces.of(c), [&](const wtm::Face& face) {
        const wtm::FarSide far = wtm::far_side(
            face.kind, ocean, h[here], inv_T[here], [&] { return wtm::FarSide{h[face.other], inv_T[face.other]}; },
            [&] { return face.rise; }, [&] { return 1.0 / T_of(here, z[here]); });
        return leaves[static_cast<std::size_t>(c.v)][static_cast<std::size_t>(k++)] =
                   wtm::face_flux(inv_T[here], far.tau, face.G, h[here], far.head);
      });
      out[c] = h[here] * faces.area_in_solve(c) + 1e3 * net + faces.area(c);
    }
  }
  std::vector<std::array<std::uint64_t, 9>> all;
  {
    const auto r = layout.read_own(f);
    all = whole_grid<9>(layout, s, [&](const OwnCell c) {
      std::array<std::uint64_t, 9> cell{};
      for (std::size_t k = 0; k < 4; k++) {
        const wtm::Face& face   = faces.of(c)[k];
        const bool       a_cell = face.kind == Across::CELL || face.kind == Across::OCEAN;
        cell[k] = 1000000 * static_cast<std::uint64_t>(face.kind) + (a_cell ? static_cast<std::uint64_t>(layout.natural_of(face.other).v) : 0);
        cell[LEAVES + k] = bits(leaves[static_cast<std::size_t>(c.v)][k]);
      }
      cell[SOLVED] = bits(r[c]);
      return cell;
    });
  }
  for (Vec v : {mask, ground, depth, tau, x_local, x, f}) VecDestroy(&v);
  return all;
}

}  // namespace

TEST_CASE("region layout: every land cell is held once, in the grid's order, and every rank can say by whom") {
  for_every_cut([&](const Shape& s, const OwnerMap& cut, const wtm::Layout& layout) {
    const std::set<std::int64_t> mine = cells_of(cut, my_rank());
    std::vector<std::int64_t>    expect(mine.begin(), mine.end());
    REQUIRE(layout.own() == static_cast<int>(expect.size()));
    for (int n = 0; n < layout.own(); n++) {
      CHECK(layout.natural_of(OwnCell{n}).v == expect[static_cast<std::size_t>(n)]);
      CHECK(layout.natural_of(layout.local_of(OwnCell{n})).v == expect[static_cast<std::size_t>(n)]);
    }
    const auto times = whole_grid<1>(layout, s, [](OwnCell) { return std::array<std::uint64_t, 1>{1}; });

    // Beside its own cells a rank holds the land and the shore next to them, and no more.
    const std::set<std::int64_t> ghosts = beside(s, mine, true), shore = beside(s, mine, false);
    expect.insert(expect.end(), ghosts.begin(), ghosts.end());
    expect.insert(expect.end(), shore.begin(), shore.end());
    std::vector<std::int64_t> held;
    for (const LocalCell c : layout.held()) held.push_back(layout.natural_of(c).v);
    CHECK(held == expect);

    Vec             v = layout.make_vector();
    const PetscInt* first;   // each rank's first global number
    VecGetOwnershipRanges(v, &first);
    for (int n = 0; n < layout.own(); n++) CHECK(layout.global_of(layout.natural_of(OwnCell{n})) == first[my_rank()] + n);
    std::vector<PetscInt> next(first, first + rank_count());
    int                   wrong = 0;
    for (std::int64_t c = 0; c < static_cast<std::int64_t>(cut.owner.size()); c++) {
      const std::int32_t owner = cut.owner[static_cast<std::size_t>(c)];
      if (times[static_cast<std::size_t>(c)][0] != (owner >= 0 ? 1u : 0u)) wrong++;
      if (layout.stored(NaturalCell{c}) != (owner >= 0)) wrong++;
      if (owner < 0) continue;
      if (layout.owner_of(NaturalCell{c}) != owner) wrong++;
      if (layout.global_of(NaturalCell{c}) != next[static_cast<std::size_t>(owner)]++) wrong++;
    }
    CHECK(wrong == 0);
    VecDestroy(&v);
  });
}

TEST_CASE("region layout: a cell that no rank holds has no owner and no number, and to ask says so") {
  const Shape&             s = test_shapes::all()[1];   // the island one cell wide
  const std::vector<float> mask = mask_of(s);
  const OwnerMap           cut  = rectangles(s);
  const wtm::Layout        layout(PETSC_COMM_WORLD, s.rows(), s.cols(), cut.owner.data(), mask.data());
  for (const std::int64_t c : {std::int64_t{0}, std::int64_t{-1}, static_cast<std::int64_t>(cut.owner.size())}) {
    CAPTURE(c);
    CHECK(!layout.stored(NaturalCell{c}));
    CHECK_THROWS_AS((void)layout.owner_of(NaturalCell{c}), std::out_of_range);
    CHECK_THROWS_AS((void)layout.global_of(NaturalCell{c}), std::out_of_range);
  }
}

TEST_CASE("region layout: every ghost has its owner's value after an update, the new one after the next, and the shore its own") {
  std::int64_t ghosts = 0, shore = 0;
  for_every_cut([&](const Shape& s, const OwnerMap& cut, const wtm::Layout& layout) {
    Vec field = layout.make_vector(), with_ghosts = layout.make_vector_with_ghosts();
    int wrong = 0;
    for (const LocalCell c : layout.held())
      if (layout.read_local(with_ghosts)[c] != 0.0) wrong++;   // new vectors hold 0, on the shore too
    for (const LocalCell c : layout.held()) layout.write_local(with_ghosts)[c] = -7.0;
    for (const int time : {0, 1}) {
      for (int n = 0; n < layout.own(); n++) layout.write_own(field)[OwnCell{n}] = number(layout.natural_of(OwnCell{n}).v, time);
      layout.update_ghosts(field, with_ghosts);
      const auto a = layout.read_local(with_ghosts);
      for (const LocalCell c : layout.held()) {
        const std::int64_t k     = layout.natural_of(c).v;
        const std::int32_t owner = cut.owner[static_cast<std::size_t>(k)];
        if (a[c] != (owner < 0 ? -7.0 : number(k, time))) wrong++;
        if (owner < 0) shore++;
        else if (owner != my_rank()) ghosts++;
      }
    }
    CHECK(wrong == 0);
    VecDestroy(&field);
    VecDestroy(&with_ghosts);
    (void)s;
  });
  CHECK(over_all_ranks(shore) > 0);
  if (rank_count() > 1) CHECK(over_all_ranks(ghosts) > 0);
}

TEST_CASE("region layout: a field goes from rank 0 to the ranks and back, and no value of the ocean's goes or comes") {
  for_every_cut([&](const Shape& s, const OwnerMap& cut, wtm::Layout& layout) {
    const auto             of    = [&](const int j, const int i) { return number(static_cast<std::int64_t>(j) * s.cols() + i); };
    const std::vector<double> sent = on_zero(s, of);
    const std::vector<float>  sent4(sent.begin(), sent.end());   // the model's own arrays are of 4-byte numbers
    Vec                       field = layout.make_vector(), field4 = layout.make_vector(), with_ghosts = layout.make_vector_with_ghosts();
    layout.from_zero(sent.data(), field);
    layout.from_zero(sent4.data(), field4);
    int wrong = 0;
    {
      const auto a = layout.read_own(field), a4 = layout.read_own(field4);
      for (int n = 0; n < layout.own(); n++) {
        const double expect = number(layout.natural_of(OwnCell{n}).v);
        if (a[OwnCell{n}] != expect || a4[OwnCell{n}] != static_cast<double>(static_cast<float>(expect))) wrong++;
      }
    }
    CHECK(wrong == 0);

    std::vector<double> back = {1.0, 2.0, 3.0};   // what it held before goes
    layout.to_zero(field, back);
    if (my_rank() == 0) {
      REQUIRE(back.size() == cut.owner.size());
      for (std::size_t c = 0; c < back.size(); c++)
        if (back[c] != (cut.owner[c] >= 0 ? sent[c] : wtm::Layout::not_stored)) wrong++;
    } else {
      CHECK(back.empty());
    }
    CHECK(wrong == 0);

    // To every place a rank holds: here the ocean's values do go, to the shore.
    layout.from_zero_held(sent.data(), with_ghosts);
    for (const LocalCell c : layout.held())
      if (layout.read_local(with_ghosts)[c] != number(layout.natural_of(c).v)) wrong++;
    CHECK(wrong == 0);
    for (Vec v : {field, field4, with_ghosts}) VecDestroy(&v);
  });
}

TEST_CASE("layout: over the DMDA too, rank 0 fills every place a rank holds") {
  for (const Shape& s : test_shapes::all()) {
    CAPTURE(s.name);
    DM da = make_grid(s);
    {
      wtm::Layout layout(da);
      Vec         with_ghosts = layout.make_vector_with_ghosts();
      layout.from_zero_held(on_zero(s, [&](const int j, const int i) { return number(static_cast<std::int64_t>(j) * s.cols() + i); }).data(),
                            with_ghosts);
      int wrong = 0;
      for (const LocalCell c : layout.held())
        if (layout.read_local(with_ghosts)[c] != number(layout.natural_of(c).v)) wrong++;
      CHECK(wrong == 0);
      VecDestroy(&with_ghosts);
    }
    DMDestroy(&da);
  }
}

TEST_CASE("region layout: a cell's faces are those it has over the DMDA, to the bit and in their order") {
  for (const Across edge : {Across::EDGE_TOPOSLOPE, Across::EDGE_SEA_LEVEL}) {
    std::array<std::int64_t, 4> kinds{};
    for (const Shape& s : test_shapes::all()) {
      CAPTURE(s.name);
      // Of each face: G, the rise, its kind, and the number of the cell across, or -1. And the two areas.
      const auto table_of = [&](wtm::Layout& layout) {
        Vec mask = layout.make_vector_with_ghosts(), ground = layout.make_vector_with_ghosts();
        layout.from_zero_held(on_zero(s, [&](const int j, const int i) { return s.land(j, i) ? 1.0 : 0.0; }).data(), mask);
        layout.from_zero_held(on_zero(s, [&](const int j, const int i) { return test_shapes::ground(s, j, i); }).data(), ground);
        const wtm::FaceTable faces(layout, raster_of(s, edge), mask, ground);
        VecDestroy(&mask);
        VecDestroy(&ground);
        return whole_grid<18>(layout, s, [&](const OwnCell c) {
          std::array<std::uint64_t, 18> cell{};
          for (std::size_t k = 0; k < 4; k++) {
            const wtm::Face& f = faces.of(c)[k];
            cell[4 * k]        = bits(f.G);
            cell[4 * k + 1]    = bits(f.rise);
            cell[4 * k + 2]    = static_cast<std::uint64_t>(f.kind);
            cell[4 * k + 3]    = static_cast<std::uint64_t>(f.other.v < 0 ? -1 : layout.natural_of(f.other).v);
          }
          cell[16] = bits(faces.area(c));
          cell[17] = bits(faces.area_in_solve(c));
          return cell;
        });
      };
      DM         da = make_grid(s);
      const auto over_dmda = [&] {
        wtm::Layout layout(da);
        return table_of(layout);
      }();
      DMDestroy(&da);
      for (const OwnerMap& cut : cuts(s)) {
        CAPTURE(cut.name);
        const std::vector<float> mask = mask_of(s);
        wtm::Layout              layout(PETSC_COMM_WORLD, s.rows(), s.cols(), cut.owner.data(), mask.data());
        const auto               over_regions = table_of(layout);
        int                      wrong        = 0;
        for (std::size_t c = 0; c < cut.owner.size(); c++) {
          if (cut.owner[c] < 0) continue;
          if (over_regions[c] != over_dmda[c]) wrong++;
          for (std::size_t k = 0; k < 4; k++) kinds[over_regions[c][4 * k + 2]]++;
        }
        CHECK(wrong == 0);
      }
    }
    CHECK(kinds[static_cast<std::size_t>(Across::CELL)] > 0);
    CHECK(kinds[static_cast<std::size_t>(Across::OCEAN)] > 0);
    CHECK(kinds[static_cast<std::size_t>(edge)] > 0);
  }
}

TEST_CASE("region layout: one loop, given either layout, finds the same at every land cell, to the bit") {
  for (const auto& [edge, ocean] : {std::pair{Across::EDGE_TOPOSLOPE, wtm::OceanHead::ZERO},
                                    std::pair{Across::EDGE_SEA_LEVEL, wtm::OceanHead::ITERATE}}) {
    for (const Shape& s : test_shapes::all()) {
      CAPTURE(s.name);
      DM         da = make_grid(s);
      const auto over_dmda = [&, e = edge, o = ocean] {
        wtm::Layout layout(da);
        return pass(layout, s, e, o);
      }();
      DMDestroy(&da);
      for (const OwnerMap& cut : cuts(s)) {
        CAPTURE(cut.name);
        const std::vector<float> mask = mask_of(s);
        wtm::Layout              layout(PETSC_COMM_WORLD, s.rows(), s.cols(), cut.owner.data(), mask.data());
        const auto               over_regions = pass(layout, s, edge, ocean);
        int                      wrong = 0, not_finite = 0;
        for (std::size_t c = 0; c < cut.owner.size(); c++) {
          if (cut.owner[c] < 0) continue;
          if (over_regions[c] != over_dmda[c]) wrong++;
          if (!std::isfinite(value(over_regions[c][SOLVED]))) not_finite++;
        }
        CHECK(wrong == 0);
        CHECK(not_finite == 0);
      }
    }
  }
}

TEST_CASE("region layout: what leaves a cell through a face enters the cell across it, across the regions' edges too") {
  std::int64_t across_regions = 0;
  for_every_cut([&](const Shape& s, const OwnerMap& cut, wtm::Layout& layout) {
    const auto   all    = pass(layout, s, Across::EDGE_TOPOSLOPE, wtm::OceanHead::ZERO);
    const auto   leaves = [&](const int j, const int i, const std::size_t k) {
      return value(all[static_cast<std::size_t>(j * s.cols() + i)][LEAVES + k]);
    };
    const auto owner = [&](const int j, const int i) { return cut.owner[static_cast<std::size_t>(j * s.cols() + i)]; };
    enum { E, W, NEXT_ROW, ROW_BEFORE };
    int wrong = 0;
    for (int j = 0; j < s.rows(); j++)
      for (int i = 0; i < s.cols(); i++) {
        if (!s.land(j, i)) continue;
        if (i + 1 < s.cols() && s.land(j, i + 1)) {
          if (leaves(j, i, E) != -leaves(j, i + 1, W) || leaves(j, i, E) == 0.0) wrong++;
          across_regions += owner(j, i) != owner(j, i + 1);
        }
        if (j + 1 < s.rows() && s.land(j + 1, i)) {
          if (leaves(j, i, NEXT_ROW) != -leaves(j + 1, i, ROW_BEFORE) || leaves(j, i, NEXT_ROW) == 0.0) wrong++;
          across_regions += owner(j, i) != owner(j + 1, i);
        }
      }
    CHECK(wrong == 0);
  });
  if (rank_count() > 1) CHECK(across_regions > 0);
}

TEST_CASE("region layout: an owner map of the DMDA's rectangles gives each rank the DMDA's land cells, in the DMDA's order") {
  for (const Shape& s : test_shapes::all()) {
    CAPTURE(s.name);
    DM                        da = make_grid(s);
    std::vector<std::int64_t> land, held;
    {
      const wtm::Layout over_dmda(da);
      for (int n = 0; n < over_dmda.own(); n++) {
        const std::int64_t c = over_dmda.natural_of(OwnCell{n}).v;
        if (s.land(static_cast<int>(c / s.cols()), static_cast<int>(c % s.cols()))) land.push_back(c);
      }
    }
    DMDestroy(&da);
    const std::vector<float> mask = mask_of(s);
    const OwnerMap           cut  = rectangles(s);
    const wtm::Layout        layout(PETSC_COMM_WORLD, s.rows(), s.cols(), cut.owner.data(), mask.data());
    for (int n = 0; n < layout.own(); n++) held.push_back(layout.natural_of(OwnCell{n}).v);
    CHECK(held == land);
  }
}

TEST_CASE("region layout: a bad owner map is refused on every rank, with what is wrong with it") {
  const Shape&             s    = test_shapes::all()[1];   // the island one cell wide: its first land cell is (1, 2)
  const std::vector<float> mask = my_rank() == 0 ? mask_of(s) : std::vector<float>{};
  const std::int32_t       ranks = rank_count();
  const auto refusal = [&](const std::function<void(std::vector<std::int32_t>&)>& spoil) {
    std::vector<std::int32_t> owner = share_out(s, [&](int, int, const int n) { return n % ranks; });
    spoil(owner);
    if (my_rank() != 0) owner.clear();
    try {
      wtm::Layout(PETSC_COMM_WORLD, s.rows(), s.cols(), owner.data(), mask.data());
    } catch (const std::invalid_argument& e) { return std::string(e.what()); }
    return std::string();
  };
  const std::size_t first_land = static_cast<std::size_t>(s.cols()) + 2;
  CHECK(refusal([](std::vector<std::int32_t>&) {}).empty());
  const std::string no_owner = refusal([&](std::vector<std::int32_t>& owner) { owner[first_land] = -1; });
  CHECK(no_owner.find("1 land cells have no owner; the first is at row 1, column 2") != std::string::npos);
  const std::string no_rank = refusal([&](std::vector<std::int32_t>& owner) { owner[first_land] = ranks; });
  CHECK(no_rank.find("1 land cells are given to a rank that is not there") != std::string::npos);
  CHECK(no_rank.find("with owner " + std::to_string(ranks)) != std::string::npos);
  const std::string not_land = refusal([&](std::vector<std::int32_t>& owner) { owner[0] = owner[1] = 0; });
  CHECK(not_land.find("2 cells outside the mask have an owner; the first is at row 0, column 0") != std::string::npos);
  const std::string all_three = refusal([&](std::vector<std::int32_t>& owner) {
    owner[0]              = 0;
    owner[first_land]     = -1;
    owner[first_land + static_cast<std::size_t>(s.cols())] = ranks + 5;
  });
  for (const char* words : {"have no owner", "is not there", "outside the mask"}) CHECK(all_three.find(words) != std::string::npos);
  // The layout can still be made after a refusal: no rank is left waiting in another's call.
  CHECK(refusal([](std::vector<std::int32_t>&) {}).empty());
}

// The map as a file (owner_map.hpp). What it says is held against the layout made from the same numbers; the file is
// written here as partition.py's readers have it, one row of the grid to a line, the first row first.
TEST_CASE("owner map: a file gives the layout its numbers give, and a file that does not fit is refused on every rank") {
  const Shape              s     = test_shapes::all().front();
  const std::vector<float> mask  = mask_of(s);
  const int                ranks = rank_count(), rows = s.rows(), cols = s.cols();
  std::vector<std::int32_t> owner;   // the land in turn to the ranks: no two maps that mix rows and columns are alike
  for (std::size_t c = 0, n = 0; c < mask.size(); c++) owner.push_back(mask[c] != 0 ? static_cast<std::int32_t>((n++ / 3) % static_cast<std::size_t>(ranks)) : -1);
  const std::string file = (std::filesystem::temp_directory_path() / ("wtm_owner_map_" + std::to_string(getpid()) + ".asc")).string();
  const auto write = [&](const std::vector<std::int32_t>& map, const int lines) {
    if (my_rank() != 0) return;
    std::ofstream f(file);
    f << "ncols " << cols << "\nnrows " << lines << "\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -1\n";
    for (int j = 0; j < lines; j++)
      for (int i = 0; i < cols; i++) f << map[static_cast<std::size_t>(j * cols + i)] << (i + 1 < cols ? ' ' : '\n');
  };
  const auto refusal = [&](const std::string& path) {
    try {
      wtm::layout_from_owner_map(PETSC_COMM_WORLD, path, rows, cols, my_rank() == 0 ? mask.data() : nullptr);
    } catch (const std::runtime_error& e) { return std::string(e.what()); }
    return std::string();
  };

  write(owner, rows);
  {
    const auto        read = wtm::layout_from_owner_map(PETSC_COMM_WORLD, file, rows, cols, my_rank() == 0 ? mask.data() : nullptr);
    const wtm::Layout given(PETSC_COMM_WORLD, rows, cols, owner.data(), mask.data());
    REQUIRE(read->own() == given.own());
    for (int n = 0; n < given.own(); n++) CHECK(read->natural_of(OwnCell{n}).v == given.natural_of(OwnCell{n}).v);
  }
  write(owner, rows - 1);
  CHECK(refusal(file).find(std::to_string(cols) + " x " + std::to_string(rows - 1) + " cells and the topography is " +
                           std::to_string(cols) + " x " + std::to_string(rows)) != std::string::npos);
  std::vector<std::int32_t> bad = owner;
  *std::find(bad.begin(), bad.end(), 0) = ranks;
  write(bad, rows);
  CHECK(refusal(file).find("1 land cells are given to a rank that is not there") != std::string::npos);
  CHECK(refusal(file + ".none").find("could not be read") != std::string::npos);
  if (my_rank() == 0) std::filesystem::remove(file);
}

TEST_CASE("region layout: an array that is out is one row, a wrong vector is refused, and rows of a rectangle are") {
  for_every_cut([&](const Shape&, const OwnerMap&, const wtm::Layout& layout) {
    Vec          field = layout.make_vector(), with_ghosts = layout.make_vector_with_ghosts();
    PetscScalar *own, *local;
    VecGetArray(field, &own);
    VecGetArray(with_ghosts, &local);
    {
      const auto a = layout.write_own_rows(&own);
      const auto b = layout.write_local_rows(&local);
      for (int n = 0; n < layout.own(); n++) a[OwnCell{n}] = n;
      for (const LocalCell c : layout.held()) b[c] = 2 * c.v;
    }
    int wrong = 0;
    for (int n = 0; n < layout.own(); n++) wrong += own[n] != n || layout.read_own_rows(&own)[OwnCell{n}] != n;
    for (const LocalCell c : layout.held()) wrong += local[c.v] != 2 * c.v || layout.read_local_rows(&local)[c] != 2 * c.v;
    CHECK(wrong == 0);
    VecRestoreArray(field, &own);
    VecRestoreArray(with_ghosts, &local);
    if (static_cast<int>(layout.held().size()) != layout.own()) {
      CHECK_THROWS_AS((void)layout.read_own(with_ghosts), std::invalid_argument);
      CHECK_THROWS_AS((void)layout.read_local(field), std::invalid_argument);
    }
    CHECK_THROWS_AS(wtm::PassCells(layout, wtm::PassRows()), std::invalid_argument);
    VecDestroy(&field);
    VecDestroy(&with_ghosts);
  });
}
