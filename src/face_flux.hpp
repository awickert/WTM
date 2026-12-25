// THE FACE RULE: the far side of a cell's face, by what lies across it (across.hpp), and the water that crosses it. The
// faces themselves, and what lies across each, come from the layout's FaceTable (layout.hpp).
// Everything that needs the flux between two cells takes it from here (src/transient_groundwater.cpp):
//   the residual (FormFunctionLocal) and, under dev.scaled_residual, the sum of its conductances;
//   the explicit half of TR-BDF2's first stage (compute_tr_explicit);
//   Newton's Jacobian (FormJacobianLocal);
//   Picard's operator and right-hand side (FormPicardOperator, FormPicardRHS);
//   the books of what crosses to the ocean and through the map's edge (accumulate_ocean_outflow).
// They all have an ocean neighbor stand at head 0, sea level, whatever the field holds there, and an OUTLET at its
// level, the outlet's own ground, with the 1/T a COAST has. Across a CATCHMENT_BOUNDARY
// they all have nothing cross: far_side puts the cell's own head and 1/T beyond it, so the flux is 0 and stays 0 as the
// head changes, and what is written out by kind (the Jacobian, Picard's, the books) passes the face over.
//
// THE ORDER OF ARITHMETIC IS PART OF THE RULE. Floating-point multiplication is not associative, so the functions
// below multiply in the order written, and a caller that scales a flux by its time step says where the scale goes:
// in the `scale` argument, first of all the factors, or outside.
#pragma once

#include "across.hpp"

#include <cstddef>

namespace wtm {

// The sum over a cell's faces, however many it has, in the order they are given: E, W, j+1, j-1 from a raster's
// FaceTable. It starts from the first face, not from 0.0. A cell with no face has nothing crossing.
template <class Faces, class OfFace>
double sum_over(const Faces& faces, const OfFace& of) {
  if (faces.empty()) return 0.0;
  double sum = of(faces[0]);
  for (std::size_t k = 1; k < faces.size(); k++) sum += of(faces[k]);
  return sum;
}

// What a flux needs of the far side of a face: its head (m) and tau = 1/T there.
struct FarSide {
  double head, tau;
};

// The far side of a face of a cell with head h_c and 1/T tau_c. `level`: the fixed head of an OUTLET face (m), read
// there alone. cell(): the head and 1/T of the cell across, where there is one; of an ocean cell the 1/T alone is taken.
// rise(): how far the ground rises to the cell from its opposite neighbor. tau_at_surface(): 1/T of this cell with its
// water table at the surface.
template <class Cell, class Rise, class TauAtSurface>
FarSide far_side(const Across kind, const double level, const double h_c, const double tau_c, const Cell& cell,
                 const Rise& rise, const TauAtSurface& tau_at_surface) {
  if (kind == Across::CATCHMENT_BOUNDARY) return {h_c, tau_c};
  if (kind == Across::EDGE_TOPOSLOPE) return {h_c + rise(), tau_c};
  if (kind == Across::COAST) return {0.0, tau_at_surface()};
  if (kind == Across::OUTLET) return {level, tau_at_surface()};
  FarSide far = cell();
  if (kind == Across::OCEAN) far.head = 0.0;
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
