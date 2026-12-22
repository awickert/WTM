#ifndef WTM_LAKE_EVAPORATION_HPP
#define WTM_LAKE_EVAPORATION_HPP

// ONE EQUATION PER LAKE for evaporation (2026-12-18; benchmark/marginal_lake_evaporation/README.md).
//
// A cell evaporates at the open-water rate while it holds standing water and at the land rate
// otherwise. Chosen cell by cell from the state at one instant and charged for a whole step, that
// rule let a lake's shallow edge be charged far more open-water evaporation than it had water: the
// edge dried within the step, was called land, stayed wet, and was called open water again. On
// GitHub issue 6's bowl the lake level saw-toothed by 0.4 m at a 1-yr step and never settled, and
// the lake's mean depended on the step.
//
// A lake has ONE level, so it is solved as one unknown. Its budget for the step is the water in its
// cells, the water still owed to them, and the evaporation the pass just charged. The level h is the
// one value at which
//
//     standing water at level h  +  evaporation(h)  =  budget,
//
// with the open-water rate on cells below h and the land rate on cells above it. The left side
// rises with h and jumps up at each cell's elevation, so there is exactly one answer. Either h lies
// between two elevations and every cell is wet or dry, or h sits ON an elevation and the cells there
// take the PARTIAL rate that closes the budget: open water for the part of the step they are wet.
// No taper and no smoothing width are involved.
//
// A LAKE THAT SPLITS (Andy, 2026-12-18). If the level comes out below a sill inside the lake, the
// two sides can no longer trade water. The cells still under water then fall into more than one
// connected group, and each group is solved again with the budget of its own cells. That is the
// depression hierarchy's tree, read off the lake's own elevations.
//
// Pure functions over plain arrays: no PETSc, no MPI, no I/O. Unit tests: src/test_lake_evaporation.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace wtm {

// One cell of a lake, as the lake equation sees it.
//   z       ground elevation (m)
//   area    cell area (m^2)
//   open    open-water evaporation over the step (m)
//   land    land evaporation over the step, at the surface (m)
//   budget  what the cell brings to the lake's budget, as a DEPTH (m): its standing water, plus the
//           water owed to it, plus the evaporation the pass just charged it. Never negative on
//           account of the table: an empty pore space is `deficit`, not a negative budget.
//   deficit the empty pore space under the cell, as a depth of water (m, >= 0): what has to be
//           filled before the cell can hold standing water. It is charged to the lake ONLY IF THE
//           LAKE REACHES THE CELL, as FillSpillMerge does (it adds a cell's pore space when the
//           flood gets there). Summing it up front let a dry cell far above the level, with its
//           table meters down, lower a lake it had nothing to do with. Found on review of the
//           extended-FillSpillMerge design, 2026-12-18.
struct LakeCell {
  std::size_t k;
  double      z, area, open, land, budget;
  double      deficit = 0.0;
};

struct LakeSolution {
  double level = 0.0;               // the lake's level (m); meaningless when no cell is wet
  int    n_wet = 0;                 // cells charged the full open-water rate
  int    n_partial = 0;             // cells charged a partial rate (they sit at the level)
  double partial_fraction = 0.0;    // 0..1: where those cells sit between the land and open rates
};

// Solve one CONNECTED lake. `cells` is sorted by elevation in place. On return rate[c] is the
// evaporation (m over the step) for cells[c]: `open` if under water, `land` if above the level,
// and in between for the cells at the level. state[c] is 2 (under water), 1 (at the level), 0 (dry).
inline LakeSolution solve_lake_level(std::vector<LakeCell>& cells, std::vector<double>& rate,
                                     std::vector<char>& state, const double tie = 1.0e-9) {
  std::sort(cells.begin(), cells.end(), [](const LakeCell& a, const LakeCell& b) { return a.z < b.z; });
  const std::size_t n = cells.size();
  rate.assign(n, 0.0);
  state.assign(n, 0);
  LakeSolution sol;
  if (n == 0) return sol;

  // Groups of equal elevation: they wet and dry together, and share a partial rate.
  std::vector<std::size_t> g0{0};
  for (std::size_t c = 1; c < n; c++)
    if (cells[c].z - cells[c - 1].z > tie) g0.push_back(c);
  g0.push_back(n);
  const std::size_t G = g0.size() - 1;

  // Per group: area, area x elevation, open-water and land evaporation volumes, empty pore space.
  std::vector<double> ga(G, 0.0), gza(G, 0.0), gopen(G, 0.0), gland(G, 0.0), gdef(G, 0.0);
  double budget = 0.0, land_all = 0.0;
  for (std::size_t g = 0; g < G; g++)
    for (std::size_t c = g0[g]; c < g0[g + 1]; c++) {
      ga[g]    += cells[c].area;
      gza[g]   += cells[c].z * cells[c].area;
      gopen[g] += cells[c].open * cells[c].area;
      gland[g] += cells[c].land * cells[c].area;
      gdef[g]  += cells[c].deficit * cells[c].area;
      budget   += cells[c].budget * cells[c].area;
      land_all += cells[c].land * cells[c].area;
    }
  // Running sums over the lowest j groups.
  // EX = what a wet group costs beyond a dry one: open - land, and its pore space filled.
  std::vector<double> A(G + 1, 0.0), ZA(G + 1, 0.0), EX(G + 1, 0.0);
  for (std::size_t g = 0; g < G; g++) {
    A[g + 1]  = A[g] + ga[g];
    ZA[g + 1] = ZA[g] + gza[g];
    EX[g + 1] = EX[g] + (gopen[g] - gland[g]) + gdef[g];
  }
  // With the lowest j groups under water: standing volume at level h is h*A[j] - ZA[j], the
  // evaporation is land_all + (open - land) of those groups, and their pore space is full. So
  // h_j = (budget - land_all - EX[j] + ZA[j]) / A[j].
  const double free_water = budget - land_all;
  std::size_t  jwet = G;
  std::size_t  gpart = G;       // the group at the level, if any
  double       frac = 0.0;
  for (;;) {
    if (jwet == 0) break;                                   // nothing can be kept under water
    const double h = (free_water - EX[jwet] + ZA[jwet]) / A[jwet];
    const double ztop = cells[g0[jwet - 1]].z;
    if (h > ztop) { sol.level = h; break; }                 // the top wet group is under water
    // The level would fall to the top group's elevation or below. Put the level ON it and ask how
    // much open-water evaporation that group can afford.
    const std::size_t g = jwet - 1;
    const double standing = ztop * A[g] - ZA[g];            // water held by the groups below it
    const double reaching = free_water - EX[g] - standing;  // water that reaches group g with the level on it
    const double extra    = reaching - gdef[g];             // ...and what is left once its pore space is full
    const double room     = gopen[g] - gland[g];
    if (extra >= 0.0 && room > 0.0 && extra <= room) {
      gpart = g; frac = extra / room; jwet = g; sol.level = ztop;
      break;
    }
    if (reaching >= 0.0 && extra < 0.0) {
      // The lake reaches the group but cannot fill its pore space: the level stands at its
      // elevation, the water goes into the ground there, and the group evaporates as land.
      jwet = g; sol.level = ztop;
      break;
    }
    jwet = g;                                               // the lake does not reach it
  }
  for (std::size_t g = 0; g < G; g++)
    for (std::size_t c = g0[g]; c < g0[g + 1]; c++) {
      if (g < jwet)        { rate[c] = cells[c].open; state[c] = 2; sol.n_wet++; }
      else if (g == gpart) { rate[c] = cells[c].land + frac * (cells[c].open - cells[c].land); state[c] = 1; sol.n_partial++; }
      else                 { rate[c] = cells[c].land; state[c] = 0; }
    }
  sol.partial_fraction = frac;
  return sol;
}

// Solve every lake on a grid. A lake starts as a connected group (8 neighbors) of candidate cells.
// If the cells that stay wet fall into more than one connected group, the lake has split and each
// group is solved again with its own cells; dry candidate cells go with the wet group they touch
// first. Returns, per grid cell, the evaporation over the step (m), or NaN where the cell is in no
// lake and the caller's own rule applies. `in_lake[k]` nonzero marks a candidate; the other arrays
// are read only where it is set.
struct LakeGridStats {
  long lakes = 0, partial = 0, splits = 0;
};

inline std::vector<double> solve_lakes_on_grid(const int nx, const int ny, const std::vector<char>& in_lake,
                                               const std::vector<LakeCell>& cell_of, LakeGridStats* stats = nullptr) {
  const double NaN = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> out(static_cast<std::size_t>(nx) * ny, NaN);
  // Scratch, per grid cell: -9 not in the lake being solved; -1 in it and dry; -2 wet, not yet
  // grouped; >= 0 the wet group it belongs to.
  std::vector<int>    comp(static_cast<std::size_t>(nx) * ny, -9);
  std::vector<char>   seen(static_cast<std::size_t>(nx) * ny, 0);

  // Work list of lakes still to solve, each a list of grid indices.
  std::vector<std::vector<std::size_t>> todo;
  for (int j0 = 0; j0 < ny; j0++)
    for (int i0 = 0; i0 < nx; i0++) {
      const std::size_t k0 = static_cast<std::size_t>(j0) * nx + i0;
      if (!in_lake[k0] || seen[k0]) continue;
      std::vector<std::size_t> lake, stack{k0};
      seen[k0] = 1;
      while (!stack.empty()) {
        const std::size_t k = stack.back(); stack.pop_back();
        lake.push_back(k);
        const int i = static_cast<int>(k % nx), j = static_cast<int>(k / nx);
        for (int dj = -1; dj <= 1; dj++)
          for (int di = -1; di <= 1; di++) {
            const int ii = i + di, jj = j + dj;
            if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
            const std::size_t kk = static_cast<std::size_t>(jj) * nx + ii;
            if (in_lake[kk] && !seen[kk]) { seen[kk] = 1; stack.push_back(kk); }
          }
      }
      todo.push_back(std::move(lake));
    }

  std::vector<LakeCell> cells;
  std::vector<double>   rate;
  std::vector<char>     state;
  while (!todo.empty()) {
    const std::vector<std::size_t> lake = std::move(todo.back());
    todo.pop_back();
    cells.clear();
    for (const std::size_t k : lake) cells.push_back(cell_of[k]);
    const LakeSolution sol = solve_lake_level(cells, rate, state);

    // Do the cells that stay wet (under water, or at the level) still hang together?
    for (const std::size_t k : lake) comp[k] = -1;
    std::vector<std::size_t> wet;
    for (std::size_t c = 0; c < cells.size(); c++)
      if (state[c] > 0) { wet.push_back(cells[c].k); comp[cells[c].k] = -2; }   // -2: wet, not yet labeled
    int ncomp = 0;
    std::vector<std::size_t> frontier;
    for (const std::size_t k0 : wet) {
      if (comp[k0] != -2) continue;
      comp[k0] = ncomp;
      std::vector<std::size_t> stack{k0};
      while (!stack.empty()) {
        const std::size_t k = stack.back(); stack.pop_back();
        frontier.push_back(k);
        const int i = static_cast<int>(k % nx), j = static_cast<int>(k / nx);
        for (int dj = -1; dj <= 1; dj++)
          for (int di = -1; di <= 1; di++) {
            const int ii = i + di, jj = j + dj;
            if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
            const std::size_t kk = static_cast<std::size_t>(jj) * nx + ii;
            if (comp[kk] == -2) { comp[kk] = ncomp; stack.push_back(kk); }
          }
      }
      ncomp++;
    }
    if (ncomp > 1) {
      // SPLIT. Hand each dry cell of this lake to the wet group it touches first (breadth first from
      // all groups at once), then solve each group as a lake of its own. Each is strictly smaller.
      for (std::size_t f = 0; f < frontier.size(); f++) {
        const std::size_t k = frontier[f];
        const int i = static_cast<int>(k % nx), j = static_cast<int>(k / nx);
        for (int dj = -1; dj <= 1; dj++)
          for (int di = -1; di <= 1; di++) {
            const int ii = i + di, jj = j + dj;
            if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
            const std::size_t kk = static_cast<std::size_t>(jj) * nx + ii;
            if (comp[kk] == -1) { comp[kk] = comp[k]; frontier.push_back(kk); }
          }
      }
      std::vector<std::vector<std::size_t>> parts(ncomp);
      for (const std::size_t k : lake)
        if (comp[k] >= 0) parts[comp[k]].push_back(k);
      for (auto& p : parts) todo.push_back(std::move(p));
      if (stats) stats->splits++;
      for (const std::size_t k : lake) comp[k] = -9;
      continue;
    }
    for (std::size_t c = 0; c < cells.size(); c++) out[cells[c].k] = rate[c];
    for (const std::size_t k : lake) comp[k] = -9;
    if (stats) { stats->lakes++; if (sol.n_partial > 0) stats->partial++; }
  }
  return out;
}

}  // namespace wtm

#endif
