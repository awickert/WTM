// Unit cases for the raster's supply of faces and areas (src/raster_faces.hpp). In each, what the code makes and what
// the case reads is one object: the four faces returned for a cell, or its area. The lengths they are held against
// are cell_size_area's rows; the kinds and rises are held against the map drawn with a border around it.
//
// doctest's main lives in test_dmda_gather.cpp; this TU only registers TEST_CASEs.

#include "doctest.h"
#include "grid_geometry.hpp"
#include "raster_faces.hpp"
#include "test_shapes.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <vector>

using test_shapes::Shape;
using wtm::Across;

namespace {

// Latitudes off the equator and pixels that are not square, so that every row has lengths of its own.
struct Grid {
  Parameters p;
  ArrayPack  a;
  Grid(const int rows, const int cols) {
    p.southern_edge   = 41.3;
    p.ns_deg_per_cell = 0.5;
    p.ew_deg_per_cell = 0.7;
    p.ncells_y        = rows;
    p.ncells_x        = cols;
    cell_size_area(p, a);
  }
};

int number(const Shape& s, const int j, const int i) { return j * s.cols() + i; }   // a cell's, row by row

std::vector<wtm::SuppliedFace> faces_of(const wtm::RasterFaces& raster, const Shape& s, const int cell) {
  std::vector<wtm::SuppliedFace> faces = {{}, {}};   // what it held before goes
  const auto land = [&](const std::int64_t c) { return s.land(static_cast<int>(c / s.cols()), static_cast<int>(c % s.cols())); };
  raster.faces_of(
      cell, [&](const std::int64_t c) { return land(c) ? 1.0 : 0.0; },
      [&](const std::int64_t c) { return test_shapes::ground(s, static_cast<int>(c / s.cols()), static_cast<int>(c % s.cols())); },
      faces);
  REQUIRE(faces.size() == 4);
  return faces;
}

}  // namespace

TEST_CASE("raster faces: E, W, j+1, j-1, each with the row's own G, to the bit") {
  for (const Shape& s : test_shapes::all()) {
    CAPTURE(s.name);
    const Grid             g(s.rows(), s.cols());
    const wtm::RasterFaces raster(g.p, g.a, Across::EDGE_TOPOSLOPE);
    for (int j = 0; j < s.rows(); j++) {
      // the case can tell the three lengths of a row from one another
      REQUIRE(std::set<double>{g.a.geom_ew[j], g.a.geom_jp1[j], g.a.geom_jm1[j]}.size() == 3);
      for (int i = 0; i < s.cols(); i++) {
        CAPTURE(j);
        CAPTURE(i);
        const int  c = number(s, j, i);
        const auto f = faces_of(raster, s, c);
        CHECK((f[0].other == (i + 1 < s.cols() ? c + 1 : -1) && f[0].G == g.a.geom_ew[j]));
        CHECK((f[1].other == (i > 0 ? c - 1 : -1) && f[1].G == g.a.geom_ew[j]));
        CHECK((f[2].other == (j + 1 < s.rows() ? c + s.cols() : -1) && f[2].G == g.a.geom_jp1[j]));
        CHECK((f[3].other == (j > 0 ? c - s.cols() : -1) && f[3].G == g.a.geom_jm1[j]));
        std::vector<std::int64_t> beside, across;
        raster.neighbors(c, beside);
        for (const auto& face : f)
          if (face.other >= 0) across.push_back(face.other);
        CHECK(beside == across);   // the numbering's neighbors are the cells across the faces
      }
    }
  }
}

TEST_CASE("raster faces: a face has the same G from both its sides, to the bit") {
  for (const Shape& s : test_shapes::all()) {
    CAPTURE(s.name);
    const Grid             g(s.rows(), s.cols());
    const wtm::RasterFaces raster(g.p, g.a, Across::COAST);
    int                    shared = 0;
    for (int j = 0; j < s.rows(); j++)
      for (int i = 0; i < s.cols(); i++)
        for (const wtm::SuppliedFace& f : faces_of(raster, s, number(s, j, i))) {
          if (f.kind != Across::CELL && f.kind != Across::OCEAN) continue;
          const auto back = faces_of(raster, s, static_cast<int>(f.other));
          const auto same = std::find_if(back.begin(), back.end(), [&](const auto& b) { return b.other == number(s, j, i); });
          REQUIRE(same != back.end());
          CHECK(f.G == same->G);
          shared++;
        }
    CHECK(shared == 2 * (s.rows() * (s.cols() - 1) + s.cols() * (s.rows() - 1)));   // every inner face, twice
  }
}

TEST_CASE("raster faces: the kind across a face, and the ground's rise at the map's edge") {
  for (const Across edge : {Across::EDGE_TOPOSLOPE, Across::COAST})
    for (const Shape& s : test_shapes::all()) {
      CAPTURE(s.name);
      const Grid             g(s.rows(), s.cols());
      const wtm::RasterFaces raster(g.p, g.a, edge);
      // The map with a border of 'X' drawn around it: cell (j, i) stands at [j + 1][i + 1].
      std::vector<std::string> drawn(1, std::string(s.cols() + 2, 'X'));
      for (const std::string& row : s.map) drawn.push_back("X" + row + "X");
      drawn.push_back(std::string(s.cols() + 2, 'X'));
      const int dj[4] = {0, 0, 1, -1}, di[4] = {1, -1, 0, 0};
      for (int j = 0; j < s.rows(); j++)
        for (int i = 0; i < s.cols(); i++) {
          CAPTURE(j);
          CAPTURE(i);
          const auto f = faces_of(raster, s, number(s, j, i));
          for (int k = 0; k < 4; k++) {
            CAPTURE(k);
            const char there = drawn[j + 1 + dj[k]][i + 1 + di[k]];
            CHECK(f[k].kind == (there == 'X' ? edge : there == '#' ? Across::CELL : Across::OCEAN));
            const double rise = there == 'X' && edge == Across::EDGE_TOPOSLOPE
                                    ? test_shapes::ground(s, j, i) - test_shapes::ground(s, j - dj[k], i - di[k])
                                    : 0.0;
            CHECK(f[k].rise == rise);
          }
        }
    }
}

// The left half of a map's sea is made to lie outside the study area. From both sides a face between such a cell and
// another has no cell across it, and every other face is what it was.
TEST_CASE("raster faces: a face towards a cell outside the study area is a catchment boundary, from both its sides") {
  int boundaries = 0;
  for (const Across edge : {Across::EDGE_TOPOSLOPE, Across::COAST})
    for (const Shape& s : test_shapes::all()) {
      CAPTURE(s.name);
      const Grid             g(s.rows(), s.cols());
      const wtm::RasterFaces raster(g.p, g.a, edge);
      const auto cover = [&](const std::int64_t c) {
        const int j = static_cast<int>(c / s.cols()), i = static_cast<int>(c % s.cols());
        return s.land(j, i) ? wtm::LAND : 2 * i < s.cols() ? wtm::OUTSIDE : wtm::SEA;
      };
      const auto z = [&](const std::int64_t c) { return test_shapes::ground(s, static_cast<int>(c / s.cols()), static_cast<int>(c % s.cols())); };
      std::vector<wtm::SuppliedFace> f;
      for (int c = 0; c < s.rows() * s.cols(); c++) {
        CAPTURE(c);
        const auto plain = faces_of(raster, s, c);
        raster.faces_of(c, cover, z, f);
        REQUIRE(f.size() == plain.size());
        for (std::size_t k = 0; k < f.size(); k++) {
          CHECK(f[k].G == plain[k].G);
          const bool closed = wtm::is_outside(cover(c)) || (plain[k].other >= 0 && wtm::is_outside(cover(plain[k].other)));
          CHECK(f[k].kind == (closed ? Across::CATCHMENT_BOUNDARY : plain[k].kind));
          CHECK(f[k].other == (closed ? -1 : plain[k].other));
          CHECK(f[k].rise == (closed ? 0.0 : plain[k].rise));
          boundaries += closed && s.land(c / s.cols(), c % s.cols());
        }
      }
    }
  CHECK(boundaries > 0);   // some of them beside land
}

TEST_CASE("raster faces: the area of each row is the product of its two sides, to the bit") {
  const Grid             g(60, 3);
  const wtm::RasterFaces raster(g.p, g.a, Across::EDGE_TOPOSLOPE);
  for (int j = 0; j < 60; j++) CHECK(raster.area(3 * j + 1) == g.p.cellsize_n_s_metres * g.a.cellsize_e_w_metres[j]);
}

TEST_CASE("raster faces: what cannot be supplied is refused") {
  const Grid one_wide(5, 1), one_high(1, 5), square(4, 4);
  CHECK_THROWS(wtm::RasterFaces(one_wide.p, one_wide.a, Across::EDGE_TOPOSLOPE));   // no opposite neighbor to rise from
  CHECK_THROWS(wtm::RasterFaces(one_high.p, one_high.a, Across::EDGE_TOPOSLOPE));
  CHECK_NOTHROW(wtm::RasterFaces(one_wide.p, one_wide.a, Across::COAST));
  CHECK_THROWS(wtm::RasterFaces(square.p, square.a, Across::OCEAN));                // not a kind of map edge
}
