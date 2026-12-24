// THE DEPRESSION HIERARCHY AND THE LAKE NETWORK, WRITTEN OUT FOR THE PARTITION TOOL (2026-12-25; region-layout,
// stage 2 of benchmark/REGION_LAYOUT_PLAN.md). Outside the model: nothing in src/ is changed.
//
// The model builds the hierarchy on rank 0 (src/WTM.cpp, run(): GetDepressionHierarchy<float, D8>) and turns it
// into its lake network (src/WTM.cpp, build_lake_set), but writes neither out. dephier.x writes only the two label
// rasters, not the tree. This program does what the model does, with the model's own headers:
//
//   inputs   as src/irf.cpp InitialiseBoth/InitialiseEquilibrium leave them for the hierarchy: topography with
//            cells at or below UNDEF (-1e7) set to 0 and cells outside the mask set to 0; label OCEAN outside the
//            mask, NO_DEP elsewhere
//   the hierarchy   richdem::dephier::GetDepressionHierarchy<float, rd::Topology::D8> (src/dephier.hpp), as the
//            model calls it
//   the network     the same conversion as build_lake_set (src/WTM.cpp:716-778), copied here line for line
//            because that function is static in WTM.cpp (A PROPOSAL for the model: move it into a header both can
//            include, so that there is one definition); then LakeNetwork::finish() (src/lake_network.hpp)
//   the units on ONE rank   as LakeParts::build makes them on one rank (src/lake_parts.hpp:239-276: every node
//            with cells owned by rank 0, levels 0, levels_given), so that a one-rank run's UNITWORK lines
//            (unit=<its index there>) can be matched to the landscape's units
//
// CELL AREA. GetDepressionHierarchy reads cell_area only in CalculateMarginalVolumes (src/dephier.hpp:798, 811-851),
// which fills the depressions' volumes; the labels and the tree do not depend on it. This program passes 1 for every
// row and writes no volume. The check that what it makes is the model's network is the count line below, which has
// the model's own form (src/WTM.cpp:773-777) and is compared with a run's.
//
// OUTPUT, in <outdir>:
//   leaf.i32     int32, nx*ny, row-major (index j*nx + i, row 0 first as the raster stores it): the leaf node a
//                land cell lies in (LakeNetwork::leaf_of), -1 for none (the hierarchy's OCEAN label on land: land
//                that drains to the ocean or off the grid without a pit) and outside the mask
//   nodes.tsv    one line a node of the network: k parent lchild rchild neighbor spill_leaf contained sill
//                leaf_cells unit (unit in the landscape's order, -1 for none)
//   units.tsv    one line a unit, in the landscape's order (LakeNetwork::units): unit level nodes leaves cells
//                top (the unit's node with no parent) out_units (the distinct units its nodes spill into, ';'
//                separated, '-' for none) onerank (its index on one rank, the UNITWORK unit=)
//   grid.txt     nx ny
//
// Usage: hierarchy_export.x <topography.tif> <mask.tif> <outdir>

#include "../../src/dephier.hpp"
#include "../../src/lake_network.hpp"

#include <richdem/common/Array2D.hpp>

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
  rd::Array2D<float> topo(argv[1]);
  rd::Array2D<float> mask(argv[2]);
  const int    nx = topo.width(), ny = topo.height();
  const size_t n  = static_cast<size_t>(nx) * ny;
  if (mask.width() != nx || mask.height() != ny) {
    std::cerr << "mask and topography differ in size" << std::endl;
    return 2;
  }
  constexpr double UNDEF = -1.0e7;   // src/irf.cpp:31
  for (size_t c = 0; c < n; c++) {
    if (topo(c) <= UNDEF) topo(c) = 0;      // src/irf.cpp InitialiseBoth, "Change undefined cells to 0"
    if (mask(c) == 0) topo(c) = 0;          // src/irf.cpp InitialiseBoth, "Wtd is 0 in the ocean"
  }
  rd::Array2D<dh::dh_label_t> label(nx, ny, dh::NO_DEP), final_label(nx, ny, dh::NO_DEP);
  rd::Array2D<rd::flowdir_t>  flowdirs(nx, ny, rd::NO_FLOW);
  for (size_t c = 0; c < n; c++)
    if (mask(c) == 0) { label(c) = dh::OCEAN; final_label(c) = dh::OCEAN; }
  const std::vector<double> cell_area(static_cast<size_t>(ny), 1.0);   // volumes only; see the header
  auto deps = dh::GetDepressionHierarchy<float, rd::Topology::D8>(topo, cell_area, label, final_label, flowdirs);

  // ---- build_lake_set (src/WTM.cpp:716-778), the parts that make the network's shape ----
  wtm::LakeNetwork net;
  net.z.resize(n); net.area.assign(n, 1.0); net.porosity.assign(n, 1.0); net.open.assign(n, 0.0); net.land.assign(n, 0.0);
  for (size_t c = 0; c < n; c++) net.z[c] = topo(c);
  size_t cells_in_lakes = 0, repeated = 0, leaves = 0, inner = 0, through = 0;
  net.nodes.resize(deps.size());
  for (size_t d = 0; d < deps.size(); d++) {
    const auto&    dep = deps[d];
    wtm::LakeNode& nd  = net.nodes[d];
    if (dep.dep_label == dh::OCEAN) continue;
    const auto id = [](const dh::dh_label_t v) { return (v == dh::NO_VALUE || v == dh::OCEAN) ? -1 : static_cast<int>(v); };
    nd.sill       = dep.out_elev;
    nd.lchild     = id(dep.lchild);
    nd.rchild     = id(dep.rchild);
    nd.contained  = !dep.ocean_parent;
    nd.parent     = (dep.ocean_parent || dep.parent == dh::NO_PARENT) ? -1 : id(dep.parent);
    nd.neighbor   = id(dep.odep);
    nd.spill_leaf = id(dep.geolink);
    if (dep.ocean_parent) through++;
    if (nd.lchild >= 0 || nd.rchild >= 0) { inner++; continue; }
    leaves++;
    for (const auto c : dep.my_cells)
      if (mask.data()[c] != 0) nd.cells.push_back(c);
    std::sort(nd.cells.begin(), nd.cells.end(),
              [&](const size_t a, const size_t b) { return net.z[a] < net.z[b] || (net.z[a] == net.z[b] && a < b); });
    const size_t listed = nd.cells.size();
    nd.cells.erase(std::unique(nd.cells.begin(), nd.cells.end()), nd.cells.end());
    repeated += listed - nd.cells.size();
    cells_in_lakes += nd.cells.size();
  }
  net.finish();
  size_t tag_differs = 0;
  for (size_t c = 0; c < n; c++) {
    if (mask.data()[c] == 0) continue;
    const auto lab    = label.data()[c];
    const int  theirs = (lab == dh::OCEAN || lab == dh::NO_DEP) ? -1 : static_cast<int>(lab);
    if (net.leaf_of[c] != theirs) tag_differs++;
  }
  std::printf("lakes in the solve: %zu leaf depressions with %zu cells, %zu depressions formed by merging, %zu that drain "
              "through another (%zu repeated entries in the hierarchy's lists dropped); land cells whose leaf differs from "
              "the hierarchy's label array: %zu\n",
              leaves, cells_in_lakes, inner, through, repeated, tag_differs);

  // ---- the units, and their sizes as LakeParts::build counts them (src/lake_parts.hpp:110-123, 175) ----
  const int nn = static_cast<int>(net.nodes.size()), nu = static_cast<int>(net.units.size());
  std::vector<long> ucells(nu, 0), uleaves(nu, 0);
  for (int u = 0; u < nu; u++)
    for (const int k : net.units[u])
      if (net.nodes[k].lchild < 0 && net.nodes[k].rchild < 0) { uleaves[u]++; ucells[u] += static_cast<long>(net.nodes[k].cells.size()); }
  std::vector<long> sorted = ucells;
  std::sort(sorted.begin(), sorted.end());
  const int big = nu > 0 ? static_cast<int>(std::max_element(ucells.begin(), ucells.end()) - ucells.begin()) : -1;
  long land = 0, land_no_leaf = 0;
  for (size_t c = 0; c < n; c++)
    if (mask.data()[c] != 0) { land++; land_no_leaf += net.leaf_of[c] < 0 ? 1 : 0; }
  std::printf("network: nodes %d units %d; the largest unit has %ld cells in %ld leaf depressions, the median unit %ld cells; "
              "land cells %ld, of them in no leaf %ld; grid %d by %d\n",
              nn, nu, big >= 0 ? ucells[big] : 0L, big >= 0 ? uleaves[big] : 0L, sorted.empty() ? 0L : sorted[sorted.size() / 2],
              land, land_no_leaf, nx, ny);

  // ---- the units as ONE rank holds them (src/lake_parts.hpp:239-276 with every owner 0) ----
  std::vector<int> to_local(nn, -1);
  int              mine = 0;
  for (int k = 0; k < nn; k++)
    if (net.unit_of[k] >= 0) to_local[k] = mine++;
  wtm::LakeNetwork one;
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
  one.z = net.z; one.area = net.area; one.porosity = net.porosity; one.open = net.open; one.land = net.land;
  one.levels_given = true;
  one.finish();
  std::vector<int> onerank_of(nu, -1);
  for (int v = 0; v < static_cast<int>(one.units.size()); v++) {
    const int u = net.unit_of[global_of[one.units[v].front()]];
    onerank_of[u] = v;
  }

  // ---- write ----
  {
    std::vector<int32_t> leaf(n);
    for (size_t c = 0; c < n; c++) leaf[c] = mask.data()[c] != 0 ? net.leaf_of[c] : -1;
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
