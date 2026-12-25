// A CELL'S HEAD AGAINST ITS NEIGHBORS': the one definition of "above all of them", "between them" and "below
// all of them", and of which cells the question is asked of. Two things read it, and they must not part:
//   the step's accept or reject (FanDarcyGroundwater::update): a step is refused when a cell crossed;
//   the count of cells left below every neighbor (WTM.cpp, cells_below_all_neighbors).
#pragma once

#include "across.hpp"

#include <algorithm>
#include <limits>

namespace wtm {

struct NeighborHeads {
  double low  = 0.0;   // the lowest of the neighbors' heads (m)
  double high = 0.0;   // the highest
};

// Asked only of a land cell inside the grid with four land neighbors: the ocean's level is a sink beside a cell.
template <class Mask>
bool all_land_around(const Mask& mask, const int j, const int i, const int rows, const int cols) {
  return j > 0 && i > 0 && j < rows - 1 && i < cols - 1 && mask[j][i] != 0 && mask[j - 1][i] != 0 &&
         mask[j + 1][i] != 0 && mask[j][i - 1] != 0 && mask[j][i + 1] != 0;
}

// head(j, i) gives a cell's head.
template <class Head>
NeighborHeads neighbor_heads(const Head& head, const int j, const int i) {
  const double s = head(j - 1, i), n = head(j + 1, i), w = head(j, i - 1), e = head(j, i + 1);
  return {std::min({s, n, w, e}), std::max({s, n, w, e})};
}

// THE SAME TWO OVER A CELL'S FACES (FaceTable::of, src/layout.hpp), for a loop that knows no rows. A face at an
// edge, a catchment boundary among them, has no cell across it, so a cell there is not asked, as above; nor is a cell with no face at all, which
// has no neighbor to be compared with. A cell may have any number of faces. Whether the cell itself is land is the
// caller's to ask. head(k.other) gives the head of the cell across face k; asked only where all_land_around holds.
template <class Faces>
bool all_land_around(const Faces& faces) {
  return !faces.empty() && std::all_of(faces.begin(), faces.end(), [](const auto& k) { return k.kind == Across::CELL; });
}

template <class Head, class Faces>
NeighborHeads neighbor_heads(const Head& head, const Faces& faces) {
  NeighborHeads of{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
  for (const auto& k : faces) {
    const double h = head(k.other);
    of.low  = std::min(of.low, h);
    of.high = std::max(of.high, h);
  }
  return of;
}

// A CELL THAT CROSSED ITS NEIGHBORS IN ONE STEP (Andy, 2026-12-24). Groundwater flows down the head gradient, so it
// can bring a cell down to its lowest neighbor and no further. Refused:
//   FROM_ABOVE     the cell began the step above all its neighbors and fell below them all;
//   FROM_BETWEEN   it began between them, fell below them all, and its table ends deeper than evaporation reaches,
//                  where nothing but that flow could have taken the water.
// Left alone: a cell that began below them all, or level with the lowest (a low point that evaporation feeds is
// common and right), and a cell that did not fall itself (its neighbors rose past it).
// CROSSING_MARGIN is how far under its lowest neighbor a cell must end. It is also what lets a shorter step always
// succeed: where evaporation draws a cell down past level neighbors, it does so at any step length, but by less than
// this once the step is short enough.
// WHY 1 mm (kept by Andy, 2026-12-24): it stands above the error the solver leaves in a head and far below a real
// crossing. Measured on Corsica, one step of 0.25 or 1 yr from saturation: rounding (1 rank against 4) moves a head by at
// most 1.8e-12 m; stopping at the default solver tolerances instead of much tighter ones, by at most 2.6e-4 m, a quarter
// of the margin. The crossings of the 1-yr step are 0.27, 0.57 and 1.49 m. So the margin is an allowance for the
// SOLVER'S error, not for rounding: at 1e-9 m a cell that belongs level with its lowest neighbor could be refused
// because the solve stopped a little early. It is fixed in meters: a looser solver.tolerance or
// solver.convergence.water_volume_tol leaves more error, and may outgrow it. benchmark/minneopa/results.txt, section 73.
constexpr double CROSSING_MARGIN = 1e-3;   // m of head
constexpr double LEVEL_MARGIN    = 1e-9;   // m of head: closer than this at the step's start is level

enum class Crossing { NONE, FROM_ABOVE, FROM_BETWEEN };

// head_*: the cell's head; at_start, at_end: its neighbors'; depth_end: its water table's depth below the ground at the
// step's end (m, positive down); evap_reach: the depth at which evaporation ends (m), the largest double where it has no end.
inline Crossing crossing(const double head_start, const NeighborHeads& at_start, const double head_end,
                         const NeighborHeads& at_end, const double depth_end, const double evap_reach) {
  if (!(head_end < head_start) || !(at_end.low - head_end > CROSSING_MARGIN)) return Crossing::NONE;
  if (head_start > at_start.high + LEVEL_MARGIN) return Crossing::FROM_ABOVE;
  if (head_start > at_start.low + LEVEL_MARGIN && depth_end > evap_reach) return Crossing::FROM_BETWEEN;
  return Crossing::NONE;
}

}  // namespace wtm
