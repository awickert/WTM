// Unit tests for cell_size_area (src/grid_geometry.cpp): the per-row cell geometry derived from the GDAL
// geotransform (#124). Spherical geometry -- N-S cell height is constant, E-W width shrinks with cos
// (latitude) -- plus the conservative finite-volume face factors (geom_ew / geom_jp1 / geom_jm1, see
// benchmark/GRID_CONVENTION.md). The golden test proves this reproduces the old cells_per_degree path;
// these tests prove it independently matches ANALYTIC spherical geometry and, crucially, the shared-face
// identity geom_jp1[j] == geom_jm1[j+1] that guarantees exact FV conservation.
//
// Pure math over the Parameters/ArrayPack structs (no PETSc/MPI/IO); compiled into test_dmda.x and run by
// tests/run_unit_tests.sh. doctest's main lives in test_dmda_gather.cpp; this TU only registers TEST_CASEs.

#include "doctest.h"
#include "irf.hpp"

#include <cmath>

namespace {

constexpr double kEarthRadius = 6371000.0;      // must match cell_size_area
constexpr double kDegToRad    = M_PI / 180.0;
constexpr double kMPerDegree  = kEarthRadius * kDegToRad;

// Build a params + arp for a north-up domain and run the geometry computation.
void compute(Parameters& p, ArrayPack& a, double southern_edge, double ns_deg, double ew_deg, int ny) {
  p.southern_edge   = southern_edge;
  p.ns_deg_per_cell = ns_deg;
  p.ew_deg_per_cell = ew_deg;
  p.ncells_y        = ny;
  cell_size_area(p, a);
}

// Analytic E-W width at row j: trapezoidal average of cos(lat) at the cell's S and N edges. Row j is the
// band j cells DOWN from the north edge (southern_edge + ny cells): rasters are north-up, so row 0 is north.
double expect_ew(double southern_edge, double ns_deg, double ew_deg, int ny, int j) {
  const double latN = (southern_edge + (ny - j) * ns_deg) * kDegToRad;
  const double latS = (southern_edge + (ny - j - 1) * ns_deg) * kDegToRad;
  return kMPerDegree * ew_deg * 0.5 * (std::cos(latN) + std::cos(latS));
}

}  // namespace

TEST_CASE("cell_size_area: constant N-S height = R * dphi") {
  Parameters p; ArrayPack a;
  compute(p, a, 10.0, 0.5, 0.5, 8);
  CHECK(p.cellsize_n_s_metres == doctest::Approx(kMPerDegree * 0.5));
}

TEST_CASE("cell_size_area: E-W width follows cos(latitude), analytic + monotone") {
  Parameters p; ArrayPack a;
  const double south = 0.0, ns = 1.0, ew = 1.0;  const int ny = 60;  // lat 0..60N
  compute(p, a, south, ns, ew, ny);
  for (int j = 0; j < ny; j++)
    CHECK(a.cellsize_e_w_metres[j] == doctest::Approx(expect_ew(south, ns, ew, ny, j)));
  // Strictly shrinking northward (cos decreases with |lat|), so strictly GROWING with j: row 0 is the
  // northernmost band (59-60 N), the last row the southernmost, ~ the full R*dlon at the equator.
  for (int j = 1; j < ny; j++) CHECK(a.cellsize_e_w_metres[j] > a.cellsize_e_w_metres[j - 1]);
  CHECK(a.cellsize_e_w_metres[ny - 1] == doctest::Approx(kMPerDegree * ew).epsilon(2e-4));  // row spans 0..1 deg
}

TEST_CASE("cell_size_area: non-square spacing (ew != ns) scales the E-W base independently") {
  Parameters p; ArrayPack a;
  compute(p, a, 0.0, 1.0, 2.0, 5);  // E-W spacing twice N-S
  CHECK(p.cellsize_n_s_metres == doctest::Approx(kMPerDegree * 1.0));
  for (int j = 0; j < 5; j++)
    CHECK(a.cellsize_e_w_metres[j] == doctest::Approx(expect_ew(0.0, 1.0, 2.0, 5, j)));
}

TEST_CASE("cell_size_area: area = height * width and strictly positive") {
  Parameters p; ArrayPack a;
  compute(p, a, -20.0, 0.5, 0.75, 40);  // straddles the equator (lat -20..0)
  for (int j = 0; j < 40; j++) {
    CHECK(a.cell_area[j] == doctest::Approx(p.cellsize_n_s_metres * a.cellsize_e_w_metres[j]));
    CHECK(a.cell_area[j] > 0.0);
  }
}

TEST_CASE("cell_size_area: FV shared-face identity geom_jp1[j] == geom_jm1[j+1] (exact conservation)") {
  Parameters p; ArrayPack a;
  compute(p, a, 12.34, 0.5, 0.9, 30);  // arbitrary, non-square, off-equator
  // The north face of cell j and the south face of cell j+1 are the SAME line of latitude, so their
  // geometric flux factors must be bit-for-bit equal -- this is what makes adjacent-cell fluxes
  // equal-and-opposite (exact mass conservation). An off-by-one in the edge latitudes would break it.
  for (int j = 0; j < 29; j++)
    CHECK(a.geom_jp1[j] == a.geom_jm1[j + 1]);  // exact bit equality: same latitude, same formula
  // geom_ew is the reciprocal-style E-W factor cellsize_n_s / cellsize_e_w[j].
  for (int j = 0; j < 30; j++)
    CHECK(a.geom_ew[j] == doctest::Approx(p.cellsize_n_s_metres / a.cellsize_e_w_metres[j]));
}

// THROUGH A REAL NORTH-UP GEOTRANSFORM (benchmark/GRID_ROW_ORIENTATION.md). GDAL reads a raster top
// down, so array row 0 is the raster's NORTH row and row j+1 is row j's SOUTH neighbor. The tests above
// hand-set southern_edge and so never pass through a raster; that is how a geometry that gave row 0 the
// SOUTHERNMOST band went unseen from 2021 to 2026. These go through derive_grid_geometry from a dy < 0
// geotransform, as wtm.x and dephier.x do.
//   (1) the code touches: arp.cell_area[j], arp.geom_jp1[j] / geom_jm1[j], built by cell_size_area from the
//       scalars derive_grid_geometry takes from the geotransform.
//   (2) the test reads: the same vectors.
//   (3) the same object: yes. The expectation is the model's own trapezoid (R*dphi times the mean of the
//       E-W widths at the band's two edges) evaluated on a band named by its edge LATITUDES, so the only
//       thing these can catch is which band a row is given.
// Fixture: 10 rows of 6 degrees from 60 N down to the equator, 1 degree wide. A wide span on purpose:
// row 0 (54-60 N) and row 9 (0-6 N) differ in area by 45%, so a mirrored assignment cannot pass.
namespace {

void compute_from_geotransform(Parameters& p, ArrayPack& a, double north_edge, double ns_deg, double ew_deg,
                               int ny) {
  a.frame.geotransform = std::array<double, 6>{-100.0, ew_deg, 0.0, north_edge, 0.0, -ns_deg};  // north-up: dy < 0
  a.frame.projection   = "GEOGCS[\"WGS 84\"]";                              // geographic, not projected
  p.ncells_y          = ny;
  derive_grid_geometry(p, a);
  cell_size_area(p, a);
}

// E-W length (m) of a line of latitude lat_deg, one cell wide.
double ew_at(double lat_deg, double ew_deg) { return kMPerDegree * ew_deg * std::cos(lat_deg * kDegToRad); }

}  // namespace

TEST_CASE("north-up raster: row 0 gets the NORTHERNMOST band, row ny-1 the southernmost") {
  Parameters p; ArrayPack a;
  const double north = 60.0, ns = 6.0, ew = 1.0;  const int ny = 10;
  compute_from_geotransform(p, a, north, ns, ew, ny);
  const double cns = kMPerDegree * ns;
  // Row 0 is the band [54, 60] N.
  CHECK(a.cell_area[0] == doctest::Approx(cns * 0.5 * (ew_at(60.0, ew) + ew_at(54.0, ew))));
  // Every row j is the band [north - (j+1) ns, north - j ns].
  for (int j = 0; j < ny; j++) {
    const double latN = north - j * ns, latS = north - (j + 1) * ns;
    CHECK(a.cell_area[j] == doctest::Approx(cns * 0.5 * (ew_at(latN, ew) + ew_at(latS, ew))));
  }
  // So area GROWS with j on a northern-hemisphere north-up raster.
  for (int j = 1; j < ny; j++) CHECK(a.cell_area[j] > a.cell_area[j - 1]);
}

TEST_CASE("north-up raster: the face between rows j and j+1 carries their SHARED latitude") {
  Parameters p; ArrayPack a;
  const double north = 60.0, ns = 6.0, ew = 1.0;  const int ny = 10;
  compute_from_geotransform(p, a, north, ns, ew, ny);
  const double cns = kMPerDegree * ns;
  // The stencil pairs geom_jp1[j] with neighbor j+1 and geom_jm1[j] with neighbor j-1
  // (src/transient_groundwater.cpp). Rows j and j+1 share the line of latitude north - (j+1) ns.
  for (int j = 0; j + 1 < ny; j++) {
    const double shared = north - (j + 1) * ns;
    CHECK(a.geom_jp1[j] == doctest::Approx(ew_at(shared, ew) / cns));      // seen from j toward j+1
    CHECK(a.geom_jm1[j + 1] == doctest::Approx(ew_at(shared, ew) / cns));  // seen from j+1 toward j
    CHECK(a.geom_jp1[j] == a.geom_jm1[j + 1]);  // bit-equal: equal-and-opposite fluxes, exact conservation
  }
  // The two domain edges: the face toward j-1 of row 0 is the NORTH edge, the face toward j+1 of the
  // last row the SOUTH edge.
  CHECK(a.geom_jm1[0] == doctest::Approx(ew_at(north, ew) / cns));
  CHECK(a.geom_jp1[ny - 1] == doctest::Approx(ew_at(north - ny * ns, ew) / cns));
}

TEST_CASE("cell_size_area: hemisphere symmetry about the equator") {
  Parameters p; ArrayPack a;
  const double ns = 1.0, ew = 1.0;  const int ny = 20;  // lat -10..+10, symmetric about 0
  compute(p, a, -10.0, ns, ew, ny);
  // Row j and row (ny-1-j) sit at mirror-image latitude bands, so their E-W widths must match.
  for (int j = 0; j < ny / 2; j++)
    CHECK(a.cellsize_e_w_metres[j] == doctest::Approx(a.cellsize_e_w_metres[ny - 1 - j]));
}
