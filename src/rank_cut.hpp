#ifndef WTM_RANK_CUT_HPP
#define WTM_RANK_CUT_HPP

// THE GRID CUT AMONG THE RANKS BY WHAT THEIR CELLS COST (parallel.rank_cut: land | work; 2026-12-24;
// benchmark/minneopa/results.txt, sections 46f and 47).
//
// PETSc's DMDA cuts the grid into m columns by n rows of rectangles, one a rank, and left to itself makes the
// columns equally wide and the rows equally high. A rank's pass over its cells in the residual takes time by
// its LAND cells above all (0.44 ms a land cell over the Minneopa run to equilibrium; a cell outside the mask
// about a fourteenth of that when this was built, and about a thirtieth once the pass computed only each
// row's stretch of land: section 50), and every rank then waits for the slowest. Where the land is a watershed inside
// a rectangle of ocean cells, equal rectangles are very uneven in land: on Minneopa at 16 ranks the fullest
// holds 2.32 times the mean.
//
// EVERY CELL IS GIVEN A WEIGHT, a whole number, and the cut evens the sums of the weights (the LOADS) of the
// rectangles. What the weights are is the caller's: 1 on land and 0 elsewhere is the cut by land cells; a land
// cell's work in the pass against 1 for any other cell is the cut by work (WTM.cpp, choose_rank_cut).
//
// A DMDA takes the widths of its columns and the heights of its rows from the caller, and still needs every
// column cut to run the whole height of the grid and every row cut the whole width. So the question is the one
// of cutting a table of loads into m by n blocks with straight cuts so that the fullest block holds as little
// as it can. Here it is answered the way Nicol (1994, "Rectilinear partitioning of irregular data parallel
// computations", J. Parallel Distrib. Comput. 23) does: hold the row cuts and place the column cuts so that
// the fullest block is the least it can be for those rows, which is a problem in one direction and is solved
// exactly (balanced_cut_one_way); then hold those columns and place the rows likewise; and so on until the
// fullest block no longer falls. It starts from the equal cut, and every placing is the best for the cuts it
// is given, of which the cut before it is one: so the fullest block never rises, and THE CUT'S FULLEST
// RECTANGLE HOLDS NO MORE THAN THE EQUAL CUT'S OF THE SAME SHAPE. It is the best cut for neither direction
// changed alone, not the best of all cuts (that problem is NP-hard: Grigni and Manne, 1996).
//
// ONE DEFINITION: balanced_cut() is the only place the cut is computed, and rank_loads() the only place the
// loads of the rectangles are summed. src/CreateSNES.cpp hands the result to DMDACreate2d; nothing else works
// out a rank's rectangle from the mask. No PETSc and no MPI in this file: src/test_rank_cut.cpp holds it.

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wtm {

struct RankCut {
  int              m = 0, n = 0;   // columns and rows of rectangles; m * n is the number of ranks
  std::vector<int> lx, ly;         // the columns' widths (they sum to nx) and the rows' heights (to ny), in cells
};

// `parts` runs of `length` cells as nearly equal as whole cells allow, the remainder to the first runs: PETSc's
// own rule for a DMDA whose widths it is left to decide.
inline std::vector<int> equal_widths(const int length, const int parts) {
  std::vector<int> w(static_cast<std::size_t>(parts));
  for (int k = 0; k < parts; k++) w[static_cast<std::size_t>(k)] = length / parts + (k < length % parts ? 1 : 0);
  return w;
}

// The load of each rectangle of a cut, by rank: the rectangle in column px and row py is rank py * m + px, as
// the DMDA numbers them. `weight` is each cell's weight, row by row (cell (i, j) at j * nx + i); with 1 on land
// and 0 elsewhere the loads are the land cells of the ranks.
inline std::vector<long> rank_loads(const std::vector<unsigned char>& weight, const int nx, const int ny,
                                    const std::vector<int>& lx, const std::vector<int>& ly) {
  const std::size_t m = lx.size(), n = ly.size();
  std::vector<int>  column_of(static_cast<std::size_t>(nx));
  for (std::size_t a = 0, i = 0; a < m; a++)
    for (int q = 0; q < lx[a]; q++) column_of[i++] = static_cast<int>(a);
  std::vector<long> count(m * n, 0);
  std::size_t       j = 0;
  for (std::size_t b = 0; b < n; b++)
    for (int q = 0; q < ly[b]; q++, j++)
      for (int i = 0; i < nx; i++)
        count[b * m + static_cast<std::size_t>(column_of[static_cast<std::size_t>(i)])] +=
            weight[j * static_cast<std::size_t>(nx) + static_cast<std::size_t>(i)];
  (void)ny;
  return count;
}

// ONE DIRECTION, THE OTHER HELD. `load` is `length` rows of `across` numbers: load[p * across + k] is the weight in
// position p of the direction being cut (a column of cells, or a row of them) that lies in strip k of the
// direction held. Returns the widths of `parts` runs of positions, each at least `min_width`, for which the
// largest sum of any run in any strip is the least possible; `fullest` is given as a value known to be reachable
// (that of the cut in hand) and is returned as that least value.
//
// For a given ceiling: first, from the far end, which positions the rest can be cut from into the runs that
// remain (a run from a position is tried to the nearest such position at least `min_width` on, which is the
// lightest run there is; loads are never negative). Then, from the near end, each run is made as long as the
// ceiling allows among the ends from which the rest can still be cut. The least ceiling is found by halving
// between 0 and the value in hand: the loads are whole numbers, so the search is exact.
inline std::vector<int> balanced_cut_one_way(const std::vector<long>& load, const int length, const int across,
                                         const int parts, const int min_width, long& fullest) {
  const std::size_t A = static_cast<std::size_t>(across), L = static_cast<std::size_t>(length), P = static_cast<std::size_t>(parts);
  std::vector<long> before((L + 1) * A, 0L);   // the weight before each position, by strip
  for (std::size_t p = 0; p < L; p++)
    for (std::size_t k = 0; k < A; k++) before[(p + 1) * A + k] = before[p * A + k] + load[p * A + k];
  const auto under = [&](const std::size_t from, const std::size_t to, const long ceiling) {   // the run [from, to)
    for (std::size_t k = 0; k < A; k++)
      if (before[to * A + k] - before[from * A + k] > ceiling) return false;
    return true;
  };
  std::vector<int>  widths(P);
  std::vector<char> can((P + 1) * (L + 1));   // can[p * (L + 1) + e]: the cells from e on can be cut into the runs after the p-th
  const auto        fits = [&](const long ceiling) {
    std::fill(can.begin(), can.end(), 0);
    can[P * (L + 1) + L] = 1;
    for (std::size_t p = P; p-- > 0;) {
      std::size_t next = L + 1;               // the nearest end at least min_width on from which the rest can be cut
      for (std::size_t e = L + 1; e-- > 0;) {
        const std::size_t to = e + static_cast<std::size_t>(min_width);
        if (to <= L && can[(p + 1) * (L + 1) + to]) next = to;
        can[p * (L + 1) + e] = next <= L && under(e, next, ceiling);
      }
    }
    if (!can[0]) return false;
    std::size_t at = 0;
    for (std::size_t p = 0; p < P; p++) {
      std::size_t end = 0;
      for (std::size_t e = at + static_cast<std::size_t>(min_width); e <= L && under(at, e, ceiling); e++)
        if (can[(p + 1) * (L + 1) + e]) end = e;
      widths[p] = static_cast<int>(end - at);   // an end exists: can[p][at] says so
      at = end;
    }
    return true;
  };
  long lo = 0, hi = fullest;
  while (lo < hi) {
    const long mid = lo + (hi - lo) / 2;
    if (fits(mid)) hi = mid; else lo = mid + 1;
  }
  if (!fits(hi))
    throw std::runtime_error("balanced_cut_one_way: the cut in hand does not fit under its own fullest rectangle (" +
                             std::to_string(hi) + "): the loads and the value given do not belong together");
  fullest = hi;
  return widths;
}

// THE CUT OF A GIVEN SHAPE: m columns by n rows, every column at least `min_width` cells wide and every row
// as many high (the DMDA's stencil width: a rank's rectangle may not be thinner than the ghost cells its
// neighbor takes from it). `rounds`, if given, receives the number of times both directions were placed.
inline RankCut balanced_cut(const std::vector<unsigned char>& weight, const int nx, const int ny, const int m, const int n,
                        const int min_width, int* rounds = nullptr) {
  if (m < 1 || n < 1 || min_width < 1 || m * min_width > nx || n * min_width > ny)
    throw std::runtime_error("balanced_cut: " + std::to_string(m) + " columns by " + std::to_string(n) + " rows of rectangles at least " +
                             std::to_string(min_width) + " cells wide do not fit in a grid of " + std::to_string(nx) + " by " +
                             std::to_string(ny) + " cells");
  if (weight.size() != static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny))
    throw std::runtime_error("balanced_cut: the weights are of " + std::to_string(weight.size()) + " cells, the grid " +
                             std::to_string(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny)));
  RankCut cut;
  cut.m = m; cut.n = n;
  cut.lx = equal_widths(nx, m);
  cut.ly = equal_widths(ny, n);
  const auto most = [&] { const auto c = rank_loads(weight, nx, ny, cut.lx, cut.ly); return *std::max_element(c.begin(), c.end()); };
  // the weight of each position of one direction within each strip of the other
  const auto loads = [&](const bool columns) {
    const std::vector<int>& held = columns ? cut.ly : cut.lx;
    const int               length = columns ? nx : ny, across = columns ? n : m;
    std::vector<int>        strip_of(static_cast<std::size_t>(columns ? ny : nx));
    for (std::size_t a = 0, q = 0; a < held.size(); a++)
      for (int k = 0; k < held[a]; k++) strip_of[q++] = static_cast<int>(a);
    std::vector<long> load(static_cast<std::size_t>(length) * static_cast<std::size_t>(across), 0L);
    for (int j = 0; j < ny; j++)
      for (int i = 0; i < nx; i++) {
        const int p = columns ? i : j, k = strip_of[static_cast<std::size_t>(columns ? j : i)];
        load[static_cast<std::size_t>(p) * static_cast<std::size_t>(across) + static_cast<std::size_t>(k)] +=
            weight[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(i)];
      }
    return load;
  };
  long fullest = most();
  int  done    = 0;
  for (;;) {   // ends: the fullest rectangle is a whole number that falls in every round but the last
    const long before = fullest;
    cut.lx = balanced_cut_one_way(loads(true), nx, n, m, min_width, fullest);
    cut.ly = balanced_cut_one_way(loads(false), ny, m, n, min_width, fullest);
    done++;
    if (fullest >= before) break;
  }
  if (rounds) *rounds = done;
  return cut;
}

// The shapes m by n with m * n = ranks that fit the grid, in order of m.
inline std::vector<std::pair<int, int>> rank_shapes(const int nx, const int ny, const int ranks, const int min_width) {
  std::vector<std::pair<int, int>> shapes;
  for (int m = 1; m <= ranks; m++)
    if (ranks % m == 0 && m * min_width <= nx && (ranks / m) * min_width <= ny) shapes.push_back({m, ranks / m});
  return shapes;
}

// THE CUT WITH ITS SHAPE CHOSEN. Every shape m by n that fits is cut, and the one whose fullest rectangle
// holds the least is taken; of shapes that tie, the one whose cuts are shortest in all (cells along
// the cuts: (m - 1) * ny + (n - 1) * nx, which is what the ranks exchange as ghost cells), and of those the one
// with the fewest columns. (Andy, 2026-12-24: "you can cut in any orientation".) The rule reads the loads alone,
// and on a watershed it takes strips, which even the pass best and cut more lakes between ranks than squarer
// rectangles do: on Minneopa the extended FSM's exchange waits longer under them and the evaluation as a whole is
// shorter on 16 ranks and no longer on 64 (benchmark/minneopa/results.txt, section 47e). It was taken out for
// a day's commit (ac365fdd) on the exchange alone and put back when all the rounds were in.
// `tried`, if given, receives every shape with its fullest rectangle.
struct RankShapeTried { int m, n; long fullest; };
inline RankCut balanced_cut(const std::vector<unsigned char>& weight, const int nx, const int ny, const int ranks,
                        const int min_width, std::vector<RankShapeTried>* tried = nullptr) {
  const auto shapes = rank_shapes(nx, ny, ranks, min_width);
  if (shapes.empty())
    throw std::runtime_error("balanced_cut: " + std::to_string(ranks) + " ranks cannot each have a rectangle at least " +
                             std::to_string(min_width) + " cells wide in a grid of " + std::to_string(nx) + " by " +
                             std::to_string(ny) + " cells");
  RankCut best;
  long    best_fullest = -1, best_length = 0;
  for (const auto& [m, n] : shapes) {
    RankCut    cut = balanced_cut(weight, nx, ny, m, n, min_width);
    const auto c = rank_loads(weight, nx, ny, cut.lx, cut.ly);
    const long fullest = *std::max_element(c.begin(), c.end());
    const long length  = static_cast<long>(m - 1) * ny + static_cast<long>(n - 1) * nx;
    if (tried) tried->push_back({m, n, fullest});
    if (best_fullest < 0 || fullest < best_fullest || (fullest == best_fullest && length < best_length)) {
      best = std::move(cut); best_fullest = fullest; best_length = length;
    }
  }
  return best;
}

}   // namespace wtm

#endif
