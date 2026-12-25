// Unit cases for the face rule (src/face_flux.hpp): one for each thing that can lie across a face.
//   (1) what the code touches: the far side it chooses (head and 1/T) and the flux it makes of it, which every solver,
//       the Jacobian and the books add into a cell;
//   (2) what is read: the same flux and the same far side;
//   (3) the same object: yes. The expected values are either whole numbers worked by hand on a fixture made of powers
//       of two, where nothing rounds, or the arithmetic the call sites wrote out before the rule was in one place, on
//       numbers that do round, and compared to the bit.
// The fixture is 3 x 3 with an ocean cell in it, and every value on it is different, so that a face left out, taken
// out of order or read from the wrong neighbor changes the answer.
#include "doctest.h"
#include "face_flux.hpp"

#include <array>
#include <cmath>
#include <vector>

namespace {

using wtm::Across;
using wtm::OceanHead;
using Grid = std::array<std::array<double, 3>, 3>;

constexpr Grid MASK = {{{1, 1, 1}, {1, 1, 0}, {1, 1, 1}}};            // (1, 2) is ocean
constexpr Grid TOPO = {{{40, 48, 56}, {24, 32, 8}, {16, 20, 28}}};
constexpr Grid HEAD = {{{39, 44, 50}, {21, 30, 2}, {12, 18, 22}}};    // the ocean cell's iterate is 2, not yet 0
constexpr Grid TAU  = {{{0.5, 1, 2}, {3, 1, 7}, {3, 1, 0.5}}};
constexpr Grid EW   = {{{2, 2, 2}, {4, 4, 4}, {8, 8, 8}}};
constexpr Grid JP1  = {{{16, 16, 16}, {32, 32, 32}, {64, 64, 64}}};
constexpr Grid JM1  = {{{0.5, 0.5, 0.5}, {16, 16, 16}, {32, 32, 32}}};
constexpr double TAU_SURFACE = 0.25;   // the cell's 1/T with its water table at the surface

wtm::MapEdge map_with(const Across edge) { return {3, 3, edge}; }

wtm::FarSide far_of(const int j, const int i, const wtm::GridFace& to, const wtm::MapEdge& map, const OceanHead ocean) {
  return wtm::far_side(
      wtm::across(to, map, MASK), ocean, HEAD[j][i], TAU[j][i],
      [&] { return wtm::FarSide{HEAD[to.j][to.i], TAU[to.j][to.i]}; },
      [&] { return wtm::rise_from_opposite(TOPO, j, i, to); }, [] { return TAU_SURFACE; });
}

double flux_of(const int j, const int i, const wtm::GridFace& to, const wtm::MapEdge& map, const OceanHead ocean) {
  const auto far = far_of(j, i, to, map, ocean);
  return wtm::face_flux(TAU[j][i], far.tau, to.G, HEAD[j][i], far.head);
}

}  // namespace

TEST_CASE("face flux: four faces, in the order E, W, j+1, j-1, each with its own geometry") {
  const auto f = wtm::faces_at(1, 1, EW, JP1, JM1);
  const int    dj[4] = {0, 0, 1, -1}, di[4] = {1, -1, 0, 0};
  const double G[4]  = {4, 4, 32, 16};
  for (int k = 0; k < 4; k++) {
    CHECK(f[k].j == 1 + dj[k]);
    CHECK(f[k].i == 1 + di[k]);
    CHECK(f[k].G == G[k]);
  }
  // The order a sum is taken in: 1e16 + 1 - 1e16 + 1 is 1, and any other order of the four gives 0 or 2.
  const auto add = [](const std::array<double, 4>& v) {
    const std::array<wtm::GridFace, 4> faces = {{{0, 0, v[0]}, {0, 0, v[1]}, {0, 0, v[2]}, {0, 0, v[3]}}};
    return wtm::sum_over(faces, [](const wtm::GridFace& to) { return to.G; });
  };
  CHECK(add({1e16, 1.0, -1e16, 1.0}) == 1.0);
  CHECK(add({1e16, -1e16, 1.0, 1.0}) == 2.0);   // guard: the order does matter on these numbers
}

TEST_CASE("face flux: across lies another cell") {
  const auto map = map_with(Across::EDGE_TOPOSLOPE);
  const auto f   = wtm::faces_at(1, 1, EW, JP1, JM1);
  CHECK(wtm::across(f[1], map, MASK) == Across::CELL);
  CHECK(wtm::across(f[1], map) == Across::CELL);
  // west: 2 / (1 + 3) * 4 * (30 - 21); j+1: 2 / (1 + 1) * 32 * (30 - 18); j-1: 2 / (1 + 1) * 16 * (30 - 44)
  CHECK(flux_of(1, 1, f[1], map, OceanHead::ZERO) == 18.0);
  CHECK(flux_of(1, 1, f[2], map, OceanHead::ZERO) == 384.0);
  CHECK(flux_of(1, 1, f[3], map, OceanHead::ZERO) == -224.0);
  // The shared face from its other side carries the same water the other way.
  CHECK(flux_of(2, 1, wtm::faces_at(2, 1, EW, JP1, JM1)[3], map, OceanHead::ZERO) == -384.0);
}

TEST_CASE("face flux: across lies the ocean, at head 0 or at its iterate, as the caller says") {
  const auto map  = map_with(Across::EDGE_TOPOSLOPE);
  const auto east = wtm::faces_at(1, 1, EW, JP1, JM1)[0];
  CHECK(wtm::across(east, map, MASK) == Across::OCEAN);
  CHECK(wtm::across(east, map) == Across::CELL);   // a caller that does not ask is not told
  CHECK(flux_of(1, 1, east, map, OceanHead::ZERO) == 2.0 / (1 + 7) * 4 * 30);
  CHECK(flux_of(1, 1, east, map, OceanHead::ITERATE) == 2.0 / (1 + 7) * 4 * (30 - 2));
  CHECK(far_of(1, 1, east, map, OceanHead::ZERO).tau == 7);   // its own 1/T either way
  // The rule for the ocean is for the ocean: a land neighbor keeps its head under both.
  const auto west = wtm::faces_at(1, 1, EW, JP1, JM1)[1];
  CHECK(far_of(1, 1, west, map, OceanHead::ZERO).head == 21);
}

TEST_CASE("face flux: across lies the map's edge, ground sloping on (neumann_toposlope)") {
  const auto map = map_with(Across::EDGE_TOPOSLOPE);
  // At the middle of each side: the face that leaves the map, and the ground's rise from the opposite neighbor.
  struct Side { int j, i, face; double rise, G; };
  for (const auto& s : std::vector<Side>{{1, 2, 0, 8 - 32, 4}, {1, 0, 1, 24 - 32, 4}, {2, 1, 2, 20 - 32, 64}, {0, 1, 3, 48 - 32, 0.5}}) {
    CAPTURE(s.face);
    const auto to = wtm::faces_at(s.j, s.i, EW, JP1, JM1)[s.face];
    CHECK(wtm::across(to, map, MASK) == Across::EDGE_TOPOSLOPE);
    CHECK(wtm::rise_from_opposite(TOPO, s.j, s.i, to) == s.rise);
    const auto far = far_of(s.j, s.i, to, map, OceanHead::ZERO);
    CHECK(far.head == HEAD[s.j][s.i] + s.rise);
    CHECK(far.tau == TAU[s.j][s.i]);
  }
  // North side, 1/T = 1: 16 m of rise over G = 0.5 brings 8 m3/s in. Both forms, the opposite signs.
  const auto north = wtm::faces_at(0, 1, EW, JP1, JM1)[3];
  CHECK(flux_of(0, 1, north, map, OceanHead::ZERO) == -8.0);
  CHECK(wtm::toposlope_inflow(1.0, north.G, 16.0) == 8.0);
}

TEST_CASE("face flux: across lies the map's edge at sea level (dirichlet_sea_level)") {
  const auto map = map_with(Across::EDGE_SEA_LEVEL);
  const auto to  = wtm::faces_at(0, 1, EW, JP1, JM1)[3];
  CHECK(wtm::across(to, map, MASK) == Across::EDGE_SEA_LEVEL);
  const auto far = far_of(0, 1, to, map, OceanHead::ITERATE);
  CHECK(far.head == 0.0);
  CHECK(far.tau == TAU_SURFACE);   // the cell's own 1/T at the surface, not its present one
  CHECK(flux_of(0, 1, to, map, OceanHead::ITERATE) == 2.0 / (1 + 0.25) * 0.5 * 44);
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
