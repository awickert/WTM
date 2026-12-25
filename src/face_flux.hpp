// THE FACE RULE: the far side of a cell's face, by what lies across it (across.hpp), and the water that crosses it. The
// faces themselves, and what lies across each, come from the layout's FaceTable (layout.hpp).
// Everything that needs the flux between two cells takes it from here (src/transient_groundwater.cpp):
//   the residual (FormFunctionLocal) and, under dev.scaled_residual, the sum of its conductances;
//   the explicit half of TR-BDF2's first stage (compute_tr_explicit);
//   Newton's Jacobian (FormJacobianLocal);
//   Picard's operator and right-hand side (FormPicardOperator, FormPicardRHS);
//   the books of what crosses to the ocean and through the map's edge (accumulate_ocean_outflow).
// They do not all treat an ocean neighbor alike, and that is kept: see OceanHead.
//
// THE ORDER OF ARITHMETIC IS PART OF THE RULE. Floating-point multiplication is not associative, so the functions
// below multiply in the order written, and a caller that scales a flux by its time step says where the scale goes:
// in the `scale` argument, first of all the factors, or outside.
#pragma once

#include "across.hpp"

#include <cstdint>

namespace wtm {

// The head a caller gives an ocean neighbor. ZERO: sea level, whatever the field holds there. ITERATE: the value the
// solver's iterate holds at that cell, which the residual there (f = x) brings to 0 as the solve converges.
enum class OceanHead : std::uint8_t { ZERO, ITERATE };

// The sum over a cell's four faces, in the order they are given: E, W, j+1, j-1 from the FaceTable. It starts from the
// first face, not from 0.0.
template <class Faces, class OfFace>
double sum_over(const Faces& faces, const OfFace& of) {
  return of(faces[0]) + of(faces[1]) + of(faces[2]) + of(faces[3]);
}

// What a flux needs of the far side of a face: its head (m) and tau = 1/T there.
struct FarSide {
  double head, tau;
};

// The far side of a face of a cell with head h_c and 1/T tau_c. cell(): the head and 1/T of the cell across, where
// there is one. rise(): how far the ground rises to the cell from its opposite neighbor. tau_at_surface(): 1/T of this
// cell with its water table at the surface.
template <class Cell, class Rise, class TauAtSurface>
FarSide far_side(const Across kind, const OceanHead ocean, const double h_c, const double tau_c, const Cell& cell,
                 const Rise& rise, const TauAtSurface& tau_at_surface) {
  if (kind == Across::EDGE_TOPOSLOPE) return {h_c + rise(), tau_c};
  if (kind == Across::EDGE_SEA_LEVEL) return {0.0, tau_at_surface()};
  FarSide far = cell();
  if (kind == Across::OCEAN && ocean == OceanHead::ZERO) far.head = 0.0;
  return far;
}

// The transmissivity of a face: the harmonic mean of its two sides', from their 1/T.
inline double face_T(const double tau_c, const double tau_far, const double scale = 1.0) {
  return scale * 2.0 / (tau_c + tau_far);
}

// The water that leaves the cell through a face (m3/s; times `scale`). Positive outward.
inline double face_flux(const double tau_c, const double tau_far, const double G, const double h_c, const double h_far,
                        const double scale = 1.0) {
  return face_T(tau_c, tau_far, scale) * G * (h_c - h_far);
}

// The same flux at an EDGE_TOPOSLOPE face with the cell's own head canceled out of it: what ENTERS the cell (m3/s;
// times `scale`), a constant of the terrain. T_c is the cell's transmissivity. Equal to -face_flux there but for
// rounding, which the head brings in; the Jacobian, Picard's right-hand side and the books are written with this one.
inline double toposlope_inflow(const double T_c, const double G, const double rise, const double scale = 1.0) {
  return scale * T_c * G * rise;
}

}  // namespace wtm
