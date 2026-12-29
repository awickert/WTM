// THE DEPRESSION HIERARCHY OF A STUDY AREA, WRITTEN OUT WHOLE, so that two builds of WTM can be held against each other
// depression by depression (2026-12-26; the vendored hierarchy against WTM's own). Outside the model: nothing in src/ is
// changed. It reads only what every build of WTM since 2026-12-25 has (wtm::network_of_list, wtm::hierarchy_of_network,
// wtm::cells_leave_by), so the same file builds against either.
//
// Two networks, as the two tools make them:
//   mask     <topography.tif> <mask.tif> <outdir>: the mask's land cells, as hierarchy_export.x lists them (a COAST where
//            the mask has sea, a CATCHMENT_BOUNDARY where it has no data and at the raster's border, an OUTLET where it
//            has 2)
//   outlet   <topography.tif> <outlet row> <outlet column> <outdir>: every cell with ground, one OUTLET, the border a
//            COAST, as watershed_of_outlet.x lists them
//   map      <topography.tif> <mask.tif> <border> <outdir>: the full raster, as the fully coupled model on rectangles makes
//            it (wtm::network_of_map; the ground as src/irf.cpp reads it, the ocean at 0 m); <border> is the map's own
//            edge, boundaries.land: catchment_boundary, or anything else for no exit there
//
// OUTPUT, in <outdir>:
//   cells.tsv  one line a listed cell: c x y z(bits) exit_kind exit_level(bits) label final_label leaves_by receiver
//              (the cell its water runs to; -1 for none, a pit or the ocean; -2 where it drains out by its exit)
//   deps.tsv   one line a depression: d pit_cell pit_elev(bits) out_cell out_elev(bits) parent odep geolink lchild rchild
//              ocean_parent cell_count dep_vol spill_leaves_by
// Labels are written as signed 64-bit numbers, so that NO_VALUE reads -1 from either build (int32 2147483647 and uint32
// 4294967295 both become -1).
//
// Usage: dh_dump.x mask <topography.tif> <mask.tif> <outdir>
//        dh_dump.x outlet <topography.tif> <outlet row> <outlet column> <outdir>
//        dh_dump.x map <topography.tif> <mask.tif> <border> <outdir>

#include "../../../src/network_of_study_area.hpp"
#include "../../../src/study_area.hpp"

#include <richdem/common/array2d.hpp>
#include <richdem/io/raster.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <iostream>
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
  if (v == std::numeric_limits<L>::max()) return -1;   // NO_VALUE, NO_DEP, NO_PARENT in either build
  return static_cast<long long>(v);
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (!((mode == "mask" && argc == 5) || (mode == "outlet" && argc == 6) || (mode == "map" && argc == 6))) {
    std::cerr << "Syntax: " << argv[0] << " mask <topography.tif> <mask.tif> <outdir>\n"
              << "        " << argv[0] << " outlet <topography.tif> <outlet row> <outlet column> <outdir>\n"
              << "        " << argv[0] << " map <topography.tif> <mask.tif> <border> <outdir>\n";
    return 2;
  }
  const rd::Array2D<float> topo = rd::read_raster<float>(argv[2]).grid;
  const int                nx = topo.width(), ny = topo.height();
  const std::size_t        n  = static_cast<std::size_t>(nx) * ny;
  const std::string        outdir = argv[argc - 1];
  constexpr double         UNDEF  = -1.0e7;   // src/irf.cpp:31
  ArrayPack                geometry;          // a row's area and faces: 1, as the two tools have them
  geometry.cell_area.assign(static_cast<std::size_t>(ny), 1.0);
  geometry.geom_ew.assign(static_cast<std::size_t>(ny), 1.0);
  geometry.geom_jp1.assign(static_cast<std::size_t>(ny), 1.0);
  geometry.geom_jm1.assign(static_cast<std::size_t>(ny), 1.0);

  std::vector<unsigned char> outside;
  std::vector<std::uint8_t>  none(n, 0);
  rd::Array2D<float>         mask;
  std::int64_t               outlet = -1;
  if (mode == "mask" || mode == "map") {
    mask = rd::read_raster<float>(argv[3]).grid;
    if (mask.width() != nx || mask.height() != ny) { std::cerr << "mask and topography differ in size\n"; return 2; }
    outside = take_out_cells_without_data(mask);   // src/study_area.cpp take_mask
  } else {
    const int oy = std::stoi(argv[3]), ox = std::stoi(argv[4]);
    outlet = static_cast<std::int64_t>(oy) * nx + ox;
    for (std::size_t k = 0; k < n; k++) {
      const float z = topo.data()[k];
      if (!(z > UNDEF) || topo.is_no_data_value(z)) none[k] = 1;
    }
  }
  const auto cover = [&](const std::int64_t k) {
    if (mode == "outlet") return k == outlet ? wtm::OUTLET_COVER : none[static_cast<std::size_t>(k)] ? wtm::SEA : wtm::LAND;
    if (!outside.empty() && outside[static_cast<std::size_t>(k)])
      return outside[static_cast<std::size_t>(k)] == OUTLET_MARK ? wtm::OUTLET_COVER : wtm::OUTSIDE;
    return mask.data()[k] != 0 ? wtm::LAND : wtm::SEA;
  };
  std::vector<std::pair<int, int>> place;   // each cell's column and row
  wtm::SurfaceNetwork              net;
  if (mode == "map") {
    std::vector<float> ground(topo.data(), topo.data() + n);
    for (std::size_t k = 0; k < n; k++) {
      const auto kind = cover(static_cast<std::int64_t>(k));
      if (!wtm::is_land(kind) && !wtm::is_outlet(kind)) ground[k] = 0;
      else if (!(ground[k] > UNDEF)) ground[k] = 0;
      place.push_back({static_cast<int>(k % static_cast<std::size_t>(nx)), static_cast<int>(k / static_cast<std::size_t>(nx))});
    }
    const wtm::Across border = std::string(argv[4]) == "catchment_boundary" ? wtm::Across::CATCHMENT_BOUNDARY : wtm::Across::EDGE_TOPOSLOPE;
    net = wtm::network_of_map(nx, ny, ground.data(), geometry.cell_area,
                              [&](const std::size_t k) { return cover(static_cast<std::int64_t>(k)); }, border);
  } else {
    const wtm::CellList list = wtm::CellList::from_raster(
        ny, nx, cover, wtm::RowGeometry(geometry), mode == "mask" ? wtm::Across::CATCHMENT_BOUNDARY : wtm::Across::COAST,
        [&](const std::int64_t k) -> double { return topo.data()[k]; });
    std::vector<float> ground = list.take_from(topo.data(), nx);
    if (mode == "mask")
      for (float& z : ground)
        if (z <= UNDEF || std::isnan(z)) z = 0;   // as hierarchy_export.x and src/irf.cpp do
    for (std::int64_t c = 0; c < list.cells(); c++) {
      const auto p = list.place(c);
      place.push_back({static_cast<int>(p.x), static_cast<int>(p.y)});
    }
    net = wtm::network_of_list(list, ground);
  }
  const wtm::NetworkHierarchy      h   = wtm::hierarchy_of_network(net);
  const std::vector<wtm::ExitKind> by  = wtm::cells_leave_by(h);

  std::FILE* f = std::fopen((outdir + "/cells.tsv").c_str(), "w");
  if (!f) { std::cerr << "cannot write in " << outdir << "\n"; return 1; }
  std::fprintf(f, "c\tx\ty\tz\texit_kind\texit_level\tlabel\tfinal_label\tleaves_by\treceiver\n");
  for (std::size_t c = 0; c < net.cells(); c++) {
    const auto& p = place[c];
    const auto      r  = h.receiver[c];
    const long long to = r == wtm::NO_RECEIVER ? -1 : r == wtm::DRAINS_OUT ? -2 : static_cast<long long>(r);
    std::fprintf(f, "%zu\t%d\t%d\t%08x\t%d\t%08x\t%lld\t%lld\t%d\t%lld\n", c, p.first, p.second,
                 bits(net.elevation[c]), static_cast<int>(net.exit_kind[c]), bits(net.exit_level[c]), lab(h.label[c]),
                 lab(h.final_label[c]), static_cast<int>(by[c]), to);
  }
  std::fclose(f);
  f = std::fopen((outdir + "/deps.tsv").c_str(), "w");
  std::fprintf(f, "d\tpit_cell\tpit_elev\tout_cell\tout_elev\tparent\todep\tgeolink\tlchild\trchild\tocean_parent\tcell_count\tdep_vol\t"
                  "spill_leaves_by\n");
  for (std::size_t d = 0; d < h.deps.size(); d++) {
    const auto& D = h.deps[d];
    std::fprintf(f, "%zu\t%lld\t%08x\t%lld\t%08x\t%lld\t%lld\t%lld\t%lld\t%lld\t%d\t%u\t%.17g\t%d\n", d, lab(D.pit_cell), bits(D.pit_elev), lab(D.out_cell),
                 bits(D.out_elev), lab(D.parent), lab(D.odep), lab(D.geolink), lab(D.lchild), lab(D.rchild), D.ocean_parent ? 1 : 0,
                 static_cast<unsigned>(D.cell_count), D.dep_vol, static_cast<int>(h.spill_leaves_by[d]));
  }
  std::fclose(f);
  std::printf("dh_dump %s: %zu cells listed, %zu depressions\n", mode.c_str(), net.cells(), h.deps.size());
  return 0;
}
