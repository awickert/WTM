// Unit cases for the face rule (src/face_flux.hpp): one for each thing that can lie across a face.
//   (1) what the code touches: the far side it chooses (head and 1/T) and the flux it makes of it, which every solver,
//       the Jacobian and the books add into a cell;
//   (2) what is read: the same flux and the same far side;
//   (3) the same object: yes. The expected values are either whole numbers worked by hand on a fixture made of powers
//       of two, where nothing rounds, or the arithmetic the call sites wrote out before the rule was in one place, on
//       numbers that do round, and compared to the bit.
// Which cell or edge lies across each face, its geometry and its rise are the raster's to say, and have their cases in
// src/test_raster_faces.cpp; here they are given. Every number of the fixture is different where a mistake could
// exchange two of them.
#include "doctest.h"
#include "face_flux.hpp"

#include <array>
#include <cmath>
#include <vector>

namespace {

using wtm::Across;

struct Side { double head, tau; };   // a cell: its head (m) and 1/T
constexpr double TAU_SURFACE = 0.25;   // the cell's 1/T with its water table at the surface

// The far side of a face with `other` across it (or `rise`, at an edge of the map), and the flux through it.
wtm::FarSide far_of(const Side& cell, const Across kind, const Side& other, const double rise) {
  return wtm::far_side(kind, 0.0, cell.head, cell.tau, [&] { return wtm::FarSide{other.head, other.tau}; },
                       [&] { return rise; }, [] { return TAU_SURFACE; });
}
double flux_of(const Side& cell, const Across kind, const Side& other, const double rise, const double G) {
  const auto far = far_of(cell, kind, other, rise);
  return wtm::face_flux(cell.tau, far.tau, G, cell.head, far.head);
}

constexpr Side NOTHING = {-1e9, -1e9};   // there is no cell across: must not be read

}  // namespace

TEST_CASE("face flux: a sum over four faces is taken in their order") {
  // 1e16 + 1 - 1e16 + 1 is 1, and any other order of the four gives 0 or 2.
  const auto add = [](const std::array<double, 4>& v) { return wtm::sum_over(v, [](const double one) { return one; }); };
  CHECK(add({1e16, 1.0, -1e16, 1.0}) == 1.0);
  CHECK(add({1e16, -1e16, 1.0, 1.0}) == 2.0);   // guard: the order does matter on these numbers
}

TEST_CASE("face flux: a sum is over as many faces as a cell has") {
  const auto add = [](const std::vector<double>& v) { return wtm::sum_over(v, [](const double one) { return one; }); };
  CHECK(add({}) == 0.0);
  CHECK(add({7.0}) == 7.0);
  CHECK(add({1.0, 2.0, 4.0}) == 7.0);
  CHECK(add({1.0, 2.0, 4.0, 8.0, 16.0, 32.0}) == 63.0);
  CHECK(add({1e16, 1.0, -1e16, 1.0, -1.0, 1e16}) == 1e16);   // in their order: 0 is what is left before the last
  CHECK(std::signbit(add({-0.0})));                           // from the first face, not from 0.0
}

TEST_CASE("face flux: across lies another cell") {
  const Side c = {30, 1}, west = {21, 3}, south = {18, 1}, north = {44, 1};
  CHECK(flux_of(c, Across::CELL, west, 0, 4) == 2.0 / (1 + 3) * 4 * (30 - 21));
  CHECK(flux_of(c, Across::CELL, south, 0, 32) == 384.0);   // 2 / (1 + 1) * 32 * (30 - 18)
  CHECK(flux_of(c, Across::CELL, north, 0, 16) == -224.0);
  // The shared face from its other side carries the same water the other way.
  CHECK(flux_of(south, Across::CELL, c, 0, 32) == -384.0);
}

TEST_CASE("face flux: across lies the ocean, at head 0 whatever the cell holds") {
  const Side c = {30, 1}, sea = {2, 7};   // the ocean cell holds a head of 2
  CHECK(flux_of(c, Across::OCEAN, sea, 0, 4) == 2.0 / (1 + 7) * 4 * 30);
  CHECK(far_of(c, Across::OCEAN, sea, 0).tau == 7);   // its own 1/T all the same
  // The rule for the ocean is for the ocean: a land neighbor keeps its head.
  CHECK(far_of(c, Across::CELL, sea, 0).head == 2);
}

TEST_CASE("face flux: across lies the map's edge, ground sloping on (neumann_toposlope)") {
  const Side c = {44, 1};
  for (const double rise : {16.0, -24.0}) {
    const auto far = far_of(c, Across::EDGE_TOPOSLOPE, NOTHING, rise);
    CHECK(far.head == 44 + rise);
    CHECK(far.tau == 1);
  }
  // 16 m of rise over G = 0.5 brings 8 m3/s in. Both forms, the opposite signs.
  CHECK(flux_of(c, Across::EDGE_TOPOSLOPE, NOTHING, 16, 0.5) == -8.0);
  CHECK(wtm::toposlope_inflow(1.0, 0.5, 16.0) == 8.0);
}

TEST_CASE("face flux: nothing crosses a catchment boundary, at any head and any 1/T") {
  for (const Side& c : {Side{44, 1}, Side{-3.7, 0.123}, Side{812.3, 1e9}}) {
    CHECK(flux_of(c, Across::CATCHMENT_BOUNDARY, NOTHING, 1e9, 0.7) == 0.0);
    CHECK(far_of(c, Across::CATCHMENT_BOUNDARY, NOTHING, 1e9).head == c.head);
  }
}

TEST_CASE("face flux: across lies a coast with no cell for the sea (and the map's edge, dirichlet_sea_level)") {
  const Side c   = {44, 1};
  const auto far = far_of(c, Across::COAST, NOTHING, 0);
  CHECK(far.head == 0.0);
  CHECK(far.tau == TAU_SURFACE);   // the cell's own 1/T at the surface, not its present one
  CHECK(flux_of(c, Across::COAST, NOTHING, 0, 0.5) == 2.0 / (1 + 0.25) * 0.5 * 44);
}

TEST_CASE("face flux: a kind either has a cell across it or has none, and a cover is one of three") {
  CHECK((wtm::has_cell(Across::CELL) && wtm::has_cell(Across::OCEAN)));
  for (const Across kind : {Across::COAST, Across::CATCHMENT_BOUNDARY, Across::EDGE_TOPOSLOPE}) CHECK(!wtm::has_cell(kind));
  CHECK((wtm::is_land(wtm::LAND) && !wtm::is_outside(wtm::LAND)));
  CHECK((!wtm::is_land(wtm::SEA) && !wtm::is_outside(wtm::SEA)));
  CHECK((!wtm::is_land(wtm::OUTSIDE) && wtm::is_outside(wtm::OUTSIDE)));
}

// Multiplication in floating point is not associative, and each caller's own order is kept: this is what holds a
// change of the rule to answers identical to the bit. The left sides are the lines as they stood in
// src/transient_groundwater.cpp up to ad4854ef.
TEST_CASE("face flux: the order of the arithmetic is the callers' own, to the bit") {
  long   others = 0;   // how often a different order gives a different number, so that the cases can tell
  double x = 0.37;
  const auto next = [&x] { x = std::fmod(x * 997.0 + 0.1234567, 1.0); return 0.01 + x; };
  for (int n = 0; n < 2000; n++) {
    const double a = 1e3 * next(), b = 1e3 * next(), G = 1.3 * next(), h = 700 * next(), g = 700 * next(), dt = 3e7 * next();
    const double w = next(), rise = 40 * (next() - 0.5);
    CHECK((2.0 / (a + b)) * G * (h - g) == wtm::face_flux(a, b, G, h, g));                              // residual, explicit half, Jacobian
    CHECK((2. / (a + b)) * G == wtm::face_T(a, b) * G);                                                 // dev.scaled_residual
    CHECK(w * dt * 2.0 / (a + b) * G * h == wtm::face_flux(a, b, G, h, 0.0, w * dt));                   // the books, ocean cell
    CHECK(w * dt * (2.0 / (a + b)) * G * h == w * dt * wtm::face_T(a, b) * G * h);                      // the books, edge at sea level
    CHECK(w * dt * (1.0 / a) * G * rise == wtm::toposlope_inflow(1.0 / a, G, rise, w * dt));            // the books, sloping edge
    CHECK(dt * b * G * rise == wtm::toposlope_inflow(b, G, rise, dt));                                  // Picard's right-hand side
    CHECK((1.0 / a) * G * (-rise) == -wtm::toposlope_inflow(1.0 / a, G, rise));                         // Jacobian, sloping edge
    others += w * dt * ((2.0 / (a + b)) * G * h) != wtm::face_flux(a, b, G, h, 0.0, w * dt) ? 1 : 0;
  }
  CHECK(others > 100);
}
