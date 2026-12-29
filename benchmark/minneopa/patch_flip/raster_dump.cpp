// MODEL: SEQUENTIALLY_COUPLED'S HIERARCHY OF A RASTER, WRITTEN OUT WHOLE, in dh_dump.x's form (2026-12-26), so that WTM's own raster
// hierarchy (src/dephier.hpp until 2026-12-26) and the depression hierarchy repository's (wtm::hierarchy_of_raster,
// src/network_of_cells.hpp; the repository is the submodule common/dephier since 2026-12-29, and was a copy in
// src/dephier/ for the three days before) can be held against each other on the same raster. Which one is built is
// chosen by what the tree holds. To write out a tree from before 2026-12-29, build that tree's own copy of this file:
// since then wtm::hierarchy_of_raster returns the records with the filling order. Outside the model: nothing in src/ is
// changed.
//
// The ground as src/irf.cpp reads it: the ocean, where the mask is 0, at 0 m, and a land cell without a value (at or
// below UNDEF, -1e7, or not a number) at 0 m too. Every row has an area of 1 (the tree does not depend on it).
// OUTPUT, in <outdir>: cells.tsv and deps.tsv as dh_dump.x writes them, every cell of the raster listed (an ocean cell
// has label 0); exit_kind, exit_level and leaves_by are 0, and receiver is the cell that flowdirs points to.
//
// Usage: raster_dump.x <topography.tif> <mask.tif> <outdir>

#if __has_include("../../../common/dephier/include/dephier/dephier.hpp")
#include "../../../src/network_of_cells.hpp"
#define FROM_REPOSITORY 1
#else
#include "../../../src/dephier.hpp"
#define FROM_REPOSITORY 0
#endif

#include <richdem/common/array2d.hpp>
#include <richdem/io/raster.hpp>
#include <richdem/common/constants.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace rd = richdem;
namespace dh = richdem::dephier;

static std::uint32_t bits(const float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
template <class L>
static long long lab(const L v) {
  if (v == std::numeric_limits<L>::max()) return -1;
  return static_cast<long long>(v);
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "Syntax: " << argv[0] << " <topography.tif> <mask.tif> <outdir>\n";
    return 2;
  }
  rd::Array2D<float>       topo = rd::read_raster<float>(argv[1]).grid;
  const rd::Array2D<float> mask = rd::read_raster<float>(argv[2]).grid;
  const std::string        outdir = argv[3];
  const int                nx = topo.width(), ny = topo.height();
  const std::vector<double> area(static_cast<std::size_t>(ny), 1.0);
  rd::Array2D<dh::dh_label_t> label(nx, ny, dh::NO_DEP), final_label(nx, ny, dh::NO_DEP);
  rd::Array2D<rd::flowdir_t>  flowdirs(nx, ny, rd::NO_FLOW);
  constexpr float UNDEF = -1.0e7f;   // src/irf.cpp:31
  for (std::size_t c = 0; c < topo.size(); c++) {
    if (mask(c) == 0) { label(c) = dh::OCEAN; final_label(c) = dh::OCEAN; topo(c) = 0; }
    else if (!(topo(c) > UNDEF)) topo(c) = 0;
  }
#if FROM_REPOSITORY
  const auto deps = wtm::hierarchy_of_raster(topo, area, label, final_label, flowdirs).deps;
#else
  const auto deps = dh::GetDepressionHierarchy<float, rd::Topology::D8>(topo, area, label, final_label, flowdirs);
#endif
  constexpr auto dx = rd::get_dx_for_topology<rd::Topology::D8>();
  constexpr auto dy = rd::get_dy_for_topology<rd::Topology::D8>();
  std::FILE* f = std::fopen((outdir + "/cells.tsv").c_str(), "w");
  if (!f) { std::cerr << "cannot write in " << outdir << "\n"; return 1; }
  std::fprintf(f, "c\tx\ty\tz\texit_kind\texit_level\tlabel\tfinal_label\tleaves_by\treceiver\n");
  for (int y = 0; y < ny; y++)
    for (int x = 0; x < nx; x++) {
      const std::size_t c = static_cast<std::size_t>(y) * nx + x;
      const int         d = flowdirs(x, y);
      const long long   to = d == rd::NO_FLOW ? -1 : static_cast<long long>((y + dy[d]) * nx + x + dx[d]);
      std::fprintf(f, "%zu\t%d\t%d\t%08x\t0\t00000000\t%lld\t%lld\t0\t%lld\n", c, x, y, bits(topo(x, y)), lab(label(x, y)),
                   lab(final_label(x, y)), to);
    }
  std::fclose(f);
  f = std::fopen((outdir + "/deps.tsv").c_str(), "w");
  std::fprintf(f, "d\tpit_cell\tpit_elev\tout_cell\tout_elev\tparent\todep\tgeolink\tlchild\trchild\tocean_parent\tcell_count\tdep_vol\t"
                  "spill_leaves_by\n");
  for (std::size_t d = 0; d < deps.size(); d++) {
    const auto& D = deps[d];
    std::fprintf(f, "%zu\t%lld\t%08x\t%lld\t%08x\t%lld\t%lld\t%lld\t%lld\t%lld\t%d\t%u\t%.17g\t0\n", d, lab(D.pit_cell), bits(D.pit_elev),
                 lab(D.out_cell), bits(D.out_elev), lab(D.parent), lab(D.odep), lab(D.geolink), lab(D.lchild), lab(D.rchild),
                 D.ocean_parent ? 1 : 0, static_cast<unsigned>(D.cell_count), D.dep_vol);
  }
  std::fclose(f);
  std::printf("raster_dump (%s): %d x %d cells, %zu depressions\n", FROM_REPOSITORY ? "the depression hierarchy repository's" : "WTM's own", nx, ny, deps.size());
  return 0;
}
