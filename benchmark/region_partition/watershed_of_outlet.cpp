// THE WATERSHED OF AN OUTLET, BY THE MODEL'S OWN ROUTING (2026-12-25; benchmark/minneopa, the `dem` inputs). Outside the
// model: nothing in src/ is changed.
//
// Every cell of the topography's raster is land and on one list of cells, as a run on a list has them (src/WTM.cpp,
// list_the_cells: wtm::CellList::from_raster). One cell is an OUTLET (mask value 2: an exit at its own ground for the land
// beside it), and the raster's own border is a COAST (an exit at sea level, 0 m), so that water that does not reach the
// outlet leaves the raster wherever the ground takes it there. The network and its depression hierarchy are the model's
// (wtm::network_of_list, wtm::hierarchy_of_network, the functions build_lake_set calls), and so is the way out of each
// cell once the depressions on its way are full (wtm::cells_leave_by, as build_lake_set has it in g_drainage.leaves_by).
// The watershed of the outlet is the cells whose water leaves by it. Every depression spills, in the end: a closed basin
// whose sill leads to the outlet is in the watershed, whether or not the climate would ever fill it.
//
// The border is a coast and not a catchment boundary because, with an outlet in the mask, the model closes every
// catchment boundary (src/network_of_study_area.hpp); a coast stays open. A cell beside the border then drains out at
// once, as a catchment boundary at its own ground would let it: the two differ only in where the water stands at the
// border, and a watershed that reaches the border is refused below, as one the raster is too small for.
//
// CELL AREA. Every row has an area of 1: the labels, the routing, and the levels do not depend on it (hierarchy_export.cpp).
//
// OUTPUT, in <outdir>, row-major from row 0 as the raster stores it, nx*ny values:
//   leaves_by.u8   how each cell's water leaves: 1 the coast (the raster's border, or a cell without ground), 2 a
//                  catchment boundary (none here), 3 the outlet (wtm::ExitKind); 0 for the outlet cell itself and the cells
//                  without ground, which are not on the list
//   depth.f32      how deep water stands on each cell when every depression that floods it is full (m): the spill level
//                  of the outermost depression above it (from final_label up the parents, short of the ocean) less the
//                  ground; 0 where none floods it
//   direct.u8      1 where a cell's water reaches an exit without ending in any depression on its way (the
//                  hierarchy's cell_leaves_by is not NONE): with leaves_by, the watershed with no depression filled
//   receiver.i32   where each cell's water runs, as the hierarchy has it (NetworkHierarchy::receiver): the raster index
//                  (row * nx + column) of the cell, or -1 where it drains out by an exit or has no receiver
//   grid.txt       nx ny
//
// Usage: watershed_of_outlet.x <topography.tif> <outlet row> <outlet column> <outdir>

#include "../../src/network_of_study_area.hpp"
#include "../../src/study_area.hpp"

#include <richdem/common/array2d.hpp>
#include <richdem/io/raster.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace rd = richdem;
namespace dh = richdem::dephier;

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "Syntax: " << argv[0] << " <topography.tif> <outlet row> <outlet column> <outdir>" << std::endl;
    return 2;
  }
  const rd::Array2D<float> topo = rd::read_raster<float>(argv[1]).grid;
  const int                oy = std::stoi(argv[2]), ox = std::stoi(argv[3]);
  const std::string        outdir = argv[4];
  const int                nx = topo.width(), ny = topo.height();
  const std::size_t        n  = static_cast<std::size_t>(nx) * ny;
  if (oy < 1 || oy >= ny - 1 || ox < 1 || ox >= nx - 1) {
    std::cerr << "the outlet must be inside the raster's border" << std::endl;
    return 2;
  }
  // A cell without ground (beyond the tiles) is sea: the land beside it drains out there, as at the border, and a
  // watershed that comes within one cell of one is cut by it, as by the border.
  constexpr double UNDEF = -1.0e7;   // src/irf.cpp:31
  std::vector<std::uint8_t> none(n, 0);
  std::size_t               nones = 0;
  for (std::size_t k = 0; k < n; k++) {
    const float z = topo.data()[k];
    if (!(z > UNDEF) || topo.is_no_data_value(z)) { none[k] = 1; nones++; }
  }
  const std::int64_t outlet = static_cast<std::int64_t>(oy) * nx + ox;
  if (none[static_cast<std::size_t>(outlet)]) { std::cerr << "the outlet has no ground" << std::endl; return 2; }
  const auto cover = [&](const std::int64_t k) {
    return k == outlet ? wtm::OUTLET_COVER : none[static_cast<std::size_t>(k)] ? wtm::SEA : wtm::LAND;
  };
  ArrayPack geometry;   // a row's area and faces: 1, see the header
  geometry.cell_area.assign(static_cast<std::size_t>(ny), 1.0);
  geometry.geom_ew.assign(static_cast<std::size_t>(ny), 1.0);
  geometry.geom_jp1.assign(static_cast<std::size_t>(ny), 1.0);
  geometry.geom_jm1.assign(static_cast<std::size_t>(ny), 1.0);
  const wtm::CellList list = wtm::CellList::from_raster(ny, nx, cover, wtm::RowGeometry(geometry), wtm::Across::COAST,
                                                        [&](const std::int64_t k) -> double { return topo.data()[k]; });
  const std::size_t        nc     = static_cast<std::size_t>(list.cells());
  const std::vector<float> ground = list.take_from(topo.data(), nx);
  std::printf("cells: %zu on the list, of the %zu places of the raster (%zu without ground, taken as sea); the outlet at row %d, "
              "column %d, ground %.3f m\n", nc, n, nones, oy, ox, static_cast<double>(topo.data()[outlet]));

  const wtm::NetworkHierarchy       h  = wtm::hierarchy_of_network(wtm::network_of_list(list, ground));
  const std::vector<wtm::ExitKind> by = wtm::cells_leave_by(h);

  std::vector<std::uint8_t> kind(nc), out(n, 0);
  std::vector<float>        depth(nc, 0.0f), depth_out(n, 0.0f);
  std::size_t               count[4] = {0, 0, 0, 0};
  for (std::size_t c = 0; c < nc; c++) {
    kind[c] = static_cast<std::uint8_t>(by[c]);
    count[kind[c]]++;
    // Full, a depression is part of its parent: the level is that of the outermost depression above the cell
    dh::dh_label_t d = h.final_label[c];
    if (d == dh::OCEAN || d == dh::NO_DEP) continue;
    while (!h.deps[d].ocean_parent && h.deps[d].parent != dh::NO_PARENT && h.deps[d].parent != dh::OCEAN) d = h.deps[d].parent;
    depth[c] = std::max(0.0f, h.deps[d].out_elev - ground[c]);
  }
  list.put_into(kind, out.data(), nx);
  list.put_into(depth, depth_out.data(), nx);
  std::printf("leave by: the coast (the raster's border) %zu cells, a catchment boundary %zu, the outlet %zu, none %zu\n", count[1],
              count[2], count[3], count[0]);
  // A cell on the border always leaves there, at its coast: a watershed that the border cuts shows in the ring inside it.
  std::size_t on_border = 0;
  for (int y = 0; y < ny; y++)
    for (int x = 0; x < nx; x++)
      if ((y <= 1 || y >= ny - 2 || x <= 1 || x >= nx - 2) && out[static_cast<std::size_t>(y) * nx + x] == 3) on_border++;
  std::printf("watershed cells within one cell of the raster's border: %zu\n", on_border);
  std::size_t by_none = 0;
  for (int y = 1; y < ny - 1; y++)
    for (int x = 1; x < nx - 1; x++) {
      if (out[static_cast<std::size_t>(y) * nx + x] != 3) continue;
      bool near = false;
      for (int b = -2; b <= 2 && !near; b++)
        for (int a = -2; a <= 2 && !near; a++) {
          const int yy = y + b, xx = x + a;
          near = yy >= 0 && yy < ny && xx >= 0 && xx < nx && none[static_cast<std::size_t>(yy) * nx + xx];
        }
      by_none += near ? 1 : 0;
    }
  std::printf("watershed cells within one cell of a cell without ground: %zu\n", by_none);
  on_border += by_none;
  std::vector<std::uint8_t> direct(nc, 0), direct_out(n, 0);
  std::size_t               direct_to_outlet = 0;
  for (std::size_t c = 0; c < nc; c++) {
    direct[c] = wtm::kind_of(h.cell_leaves_by[c]) != wtm::ExitKind::NONE ? 1 : 0;   // NONE: it ends in a depression
    direct_to_outlet += direct[c] && kind[c] == 3 ? 1 : 0;
  }
  list.put_into(direct, direct_out.data(), nx);
  std::printf("with no depression filled, %zu cells reach the outlet\n", direct_to_outlet);

  std::FILE* f = std::fopen((outdir + "/leaves_by.u8").c_str(), "wb");
  if (!f) { std::cerr << "cannot write in " << outdir << std::endl; return 1; }
  std::fwrite(out.data(), 1, n, f);
  std::fclose(f);
  f = std::fopen((outdir + "/direct.u8").c_str(), "wb");
  std::fwrite(direct_out.data(), 1, n, f);
  std::fclose(f);
  f = std::fopen((outdir + "/depth.f32").c_str(), "wb");
  std::fwrite(depth_out.data(), sizeof(float), n, f);
  std::fclose(f);
  std::vector<std::int32_t> receiver(nc, -1), receiver_out(n, -1);
  for (std::size_t c = 0; c < nc; c++) {
    const auto r = h.receiver[c];
    if (r == wtm::NO_RECEIVER || r == wtm::DRAINS_OUT) continue;
    const auto p = list.place(static_cast<std::int64_t>(r));
    receiver[c]  = static_cast<std::int32_t>(static_cast<std::int64_t>(p.y) * nx + p.x);
  }
  list.put_into(receiver, receiver_out.data(), nx);
  f = std::fopen((outdir + "/receiver.i32").c_str(), "wb");
  std::fwrite(receiver_out.data(), sizeof(std::int32_t), n, f);
  std::fclose(f);
  std::ofstream(outdir + "/grid.txt") << nx << " " << ny << "\n";
  if (count[0] > 0) { std::cerr << count[0] << " cells leave by no exit" << std::endl; return 1; }
  if (on_border > 0) { std::cerr << "the watershed reaches the raster's border: the raster is too small for it" << std::endl; return 3; }
  return 0;
}
