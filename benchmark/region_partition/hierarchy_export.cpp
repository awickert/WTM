// THE DEPRESSION HIERARCHY AND THE LAKE NETWORK, WRITTEN OUT FOR THE PARTITION TOOL (2026-12-25; region-layout,
// stage 2 of benchmark/REGION_LAYOUT_PLAN.md). Outside the model: nothing in src/ is changed.
//
// The model builds its lake network on rank 0 (src/WTM.cpp, build_lake_set) but does not write it out. This program
// does what the model does for a run on a LIST OF CELLS (parallel.layout: regions, which always runs on one), with the
// model's own headers:
//
//   the cells   the mask's land cells as the model lists them (src/WTM.cpp, list_the_cells: wtm::CellList::from_raster,
//            src/cell_list.hpp). A cell's edge is a COAST where the mask has sea (0) and a CATCHMENT_BOUNDARY where
//            it has no data, and at the raster's own border, the only boundaries.land such a run takes; an OUTLET at its
//            own ground where the mask has 2, and then the catchment boundary is closed (src/network_of_study_area.hpp).
//   the ground  the topography on the list, with a land cell at or below UNDEF (-1e7) or without a value set to 0, as
//            src/irf.cpp does.
//   the network and the hierarchy   wtm::network_of_list (src/network_of_study_area.hpp) and wtm::hierarchy_of_network
//            (src/network_hierarchy.hpp), the functions build_lake_set calls. Surface water leaves over a catchment
//            boundary at the cell's own ground, and runs inwards where the ground falls inwards; it no longer leaves
//            to an elevation-0 ocean beside every cell outside the study area, as this program's first version had it
//            (GetDepressionHierarchy on the raster with those cells as OCEAN; benchmark/minneopa/results.txt 80, 81).
//   the lakes   wtm::lakes_from_hierarchy (src/extended_fsm_from_hierarchy.hpp), every listed cell land.
//   the units on ONE rank   as ExtendedFsmParts::build makes them on one rank (src/extended_fsm_parts.hpp:239-276: every node
//            with cells owned by rank 0, levels 0, levels_given), so that a one-rank run's EFSMUNIT lines
//            (unit=<its index there>) can be matched to the landscape's units
//
// CELL AREA. The hierarchy reads a cell's area only for the depressions' volumes; the labels and the tree do not depend
// on it. This program gives every row an area of 1 and writes no volume. The check that what it makes is the model's
// network is the count line below, which has the model's own form (HierarchyCounts::said) and is compared with a run's.
//
// OUTPUT, in <outdir>:
//   leaf.i32     int32, nx*ny, row-major (index j*nx + i, row 0 first as the raster stores it): the leaf node a
//                land cell lies in (ExtendedFsm::leaf_of), -1 for none (land whose water leaves the model without a
//                pit on its way) and off the list
//   nodes.tsv    one line a node of the network: k parent lchild rchild neighbor spill_leaf contained sill
//                leaf_cells unit (unit in the landscape's order, -1 for none)
//   units.tsv    one line a unit, in the landscape's order (ExtendedFsm::units): unit level nodes leaves cells
//                top (the unit's node with no parent) out_units (the distinct units its nodes spill into, ';'
//                separated, '-' for none) onerank (its index on one rank, the EFSMUNIT unit=)
//   grid.txt     nx ny
//
// Usage: hierarchy_export.x <topography.tif> <mask.tif> <outdir>

#include "../../src/extended_fsm.hpp"
#include "../../src/extended_fsm_from_hierarchy.hpp"
#include "../../src/network_of_study_area.hpp"
#include "../../src/study_area.hpp"

#include <richdem/common/array2d.hpp>
#include <richdem/io/raster.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace rd = richdem;
namespace dh = richdem::dephier;

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "Syntax: " << argv[0] << " <topography.tif> <mask.tif> <outdir>" << std::endl;
    return 2;
  }
  const std::string outdir = argv[3];
  rd::Array2D<float> topo = rd::read_raster<float>(argv[1]).grid;
  rd::Array2D<float> mask = rd::read_raster<float>(argv[2]).grid;
  const int    nx = topo.width(), ny = topo.height();
  const size_t n  = static_cast<size_t>(nx) * ny;
  if (mask.width() != nx || mask.height() != ny) {
    std::cerr << "mask and topography differ in size" << std::endl;
    return 2;
  }
  // ---- the cells, as src/WTM.cpp list_the_cells makes them ----
  const std::vector<unsigned char> outside = take_out_cells_without_data(mask);   // src/study_area.cpp take_mask
  const auto cover = [&](const std::int64_t k) {   // cover_of (src/study_area.hpp)
    if (!outside.empty() && outside[static_cast<size_t>(k)])
      return outside[static_cast<size_t>(k)] == OUTLET_MARK ? wtm::OUTLET_COVER : wtm::OUTSIDE;
    return mask.data()[k] != 0 ? wtm::LAND : wtm::SEA;
  };
  ArrayPack geometry;   // a row's area and faces: 1, see the header
  geometry.cell_area.assign(static_cast<size_t>(ny), 1.0);
  geometry.geom_ew.assign(static_cast<size_t>(ny), 1.0);
  geometry.geom_jp1.assign(static_cast<size_t>(ny), 1.0);
  geometry.geom_jm1.assign(static_cast<size_t>(ny), 1.0);
  // An outlet's ground is the level of the edges towards it (src/WTM.cpp list_the_cells reads it from the topography).
  const wtm::CellList list = wtm::CellList::from_raster(ny, nx, cover, wtm::RowGeometry(geometry), wtm::Across::CATCHMENT_BOUNDARY,
                                                        [&](const std::int64_t k) -> double { return topo.data()[k]; });
  const size_t        nc   = static_cast<size_t>(list.cells());
  constexpr double UNDEF = -1.0e7;   // src/irf.cpp:31
  std::vector<float> ground = list.take_from(topo.data(), nx);
  for (float& z : ground)
    if (z <= UNDEF || std::isnan(z)) z = 0;   // src/irf.cpp: "Change undefined cells to 0", and a land cell without a value
  std::printf("cells: the list holds the %zu land cells of the mask, of the %zu places of the raster\n", nc, n);

  // ---- the hierarchy and the lakes, as build_lake_set makes them ----
  const wtm::NetworkHierarchy h = wtm::hierarchy_of_network(wtm::network_of_list(list, ground));
  wtm::ExtendedFsm net;
  net.z.assign(ground.begin(), ground.end());
  net.area.assign(nc, 1.0); net.porosity.assign(nc, 1.0); net.open.assign(nc, 0.0); net.land.assign(nc, 0.0); net.precip.assign(nc, 0.0);
  const auto made = wtm::lakes_from_hierarchy(h.deps, h.filling_order, h.label.data(), [](const size_t) { return true; }, net);
  std::printf("%s\n", made.said().c_str());

  // ---- the units, and their sizes as ExtendedFsmParts::build counts them (src/extended_fsm_parts.hpp:110-123, 175) ----
  const int nn = static_cast<int>(net.nodes.size()), nu = static_cast<int>(net.units.size());
  std::vector<long> ucells(nu, 0), uleaves(nu, 0);
  for (int u = 0; u < nu; u++)
    for (const int k : net.units[u])
      if (net.nodes[k].lchild < 0 && net.nodes[k].rchild < 0) { uleaves[u]++; ucells[u] += static_cast<long>(net.nodes[k].cells.size()); }
  std::vector<long> sorted = ucells;
  std::sort(sorted.begin(), sorted.end());
  const int big = nu > 0 ? static_cast<int>(std::max_element(ucells.begin(), ucells.end()) - ucells.begin()) : -1;
  const long land = static_cast<long>(nc);
  long       land_no_leaf = 0;
  for (size_t c = 0; c < nc; c++) land_no_leaf += net.leaf_of[c] < 0 ? 1 : 0;
  std::printf("network: nodes %d units %d; the largest unit has %ld cells in %ld leaf depressions, the median unit %ld cells; "
              "land cells %ld, of them in no leaf %ld; grid %d by %d\n",
              nn, nu, big >= 0 ? ucells[big] : 0L, big >= 0 ? uleaves[big] : 0L, sorted.empty() ? 0L : sorted[sorted.size() / 2],
              land, land_no_leaf, nx, ny);

  // ---- the units as ONE rank holds them (src/extended_fsm_parts.hpp:239-276 with every owner 0) ----
  std::vector<int> to_local(nn, -1);
  int              mine = 0;
  for (int k = 0; k < nn; k++)
    if (net.unit_of[k] >= 0) to_local[k] = mine++;
  wtm::ExtendedFsm one;
  one.nodes.resize(mine);
  std::vector<int> global_of(mine, -1);
  const auto here = [&](const int g) { return g >= 0 ? to_local[g] : -1; };
  for (int k = 0; k < nn; k++) {
    if (to_local[k] < 0) continue;
    const wtm::LakeNode& a  = net.nodes[k];
    wtm::LakeNode&       nd = one.nodes[to_local[k]];
    global_of[to_local[k]]  = k;
    nd.parent = here(a.parent); nd.lchild = here(a.lchild); nd.rchild = here(a.rchild); nd.neighbor = here(a.neighbor);
    nd.contained = a.contained; nd.sill = a.sill; nd.level = 0;
    if (a.spill_leaf >= 0 && to_local[a.spill_leaf] < 0) { nd.spill_leaf = -1; nd.spill_far = a.spill_leaf; }
    else nd.spill_leaf = here(a.spill_leaf);
    if (a.lchild < 0 && a.rchild < 0) nd.cells = a.cells;
  }
  one.z = net.z; one.area = net.area; one.porosity = net.porosity; one.open = net.open; one.land = net.land; one.precip = net.precip;
  one.levels_given = true;
  one.finish();
  std::vector<int> onerank_of(nu, -1);
  for (int v = 0; v < static_cast<int>(one.units.size()); v++) {
    const int u = net.unit_of[global_of[one.units[v].front()]];
    onerank_of[u] = v;
  }

  // ---- write ----
  {
    std::vector<int32_t> leaf(n, -1);
    list.put_into(net.leaf_of, leaf.data(), nx);
    std::FILE* f = std::fopen((outdir + "/leaf.i32").c_str(), "wb");
    if (!f) { std::cerr << "cannot write in " << outdir << std::endl; return 1; }
    std::fwrite(leaf.data(), sizeof(int32_t), n, f);
    std::fclose(f);
  }
  {
    std::ofstream g(outdir + "/grid.txt");
    g << nx << " " << ny << "\n";
  }
  {
    std::ofstream f(outdir + "/nodes.tsv");
    f << "k\tparent\tlchild\trchild\tneighbor\tspill_leaf\tcontained\tsill\tleaf_cells\tunit\n";
    f.precision(9);
    for (int k = 0; k < nn; k++) {
      const wtm::LakeNode& a = net.nodes[k];
      const bool leaf = a.lchild < 0 && a.rchild < 0;
      f << k << "\t" << a.parent << "\t" << a.lchild << "\t" << a.rchild << "\t" << a.neighbor << "\t" << a.spill_leaf << "\t"
        << (a.contained ? 1 : 0) << "\t" << a.sill << "\t" << (leaf ? a.cells.size() : 0) << "\t" << net.unit_of[k] << "\n";
    }
  }
  {
    std::ofstream f(outdir + "/units.tsv");
    f << "unit\tlevel\tnodes\tleaves\tcells\ttop\tout_units\tonerank\n";
    for (int u = 0; u < nu; u++) {
      int top = -1;
      std::set<int> outs;
      for (const int k : net.units[u]) {
        if (net.nodes[k].parent < 0) top = k;
        const int l = net.nodes[k].spill_leaf;
        const int v = l < 0 ? -1 : net.unit_of[l];
        if (v >= 0 && v != u) outs.insert(v);
      }
      std::string o;
      for (const int v : outs) o += (o.empty() ? "" : ";") + std::to_string(v);
      f << u << "\t" << net.unit_level[u] << "\t" << net.units[u].size() << "\t" << uleaves[u] << "\t" << ucells[u] << "\t" << top
        << "\t" << (o.empty() ? "-" : o) << "\t" << onerank_of[u] << "\n";
    }
  }
  return 0;
}
