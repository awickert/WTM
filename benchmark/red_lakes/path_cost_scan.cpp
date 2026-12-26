#include "evaporation_path.hpp"
#include "et_access_ramp.hpp"
#include <chrono>
#include <cstdio>
long g_evals = 0;
#include <vector>
int main() {
  g_storativity_surface_smoothing_width = 0.01;
  const double yr = 31536000.0, por = 0.25, land = 0.45 / yr, open = 0.70 / yr, surface = storedVolume(0.0, por);
  const auto ramp = [](double w) { g_evals++; return wtm::etAccessRampCurve(w, 8.0); };
  std::vector<double> ends;
  long worst = 0; double ws = 0, wq = 0, wt = 0; long total = 0, n = 0;
  for (const double tau : {0.586 * yr, 0.414 * yr, 2.9 * yr})
    for (int a = -60; a <= 20; a++) {                       // start: from 1e-12 m to 3 m below, at, and a little above the surface
      const double below = a <= 0 ? std::pow(10.0, a / 5.0) * 3.0 : 0.0;
      const double S0 = a > 0 ? surface + (a - 1) * 1e-6 : surface - below * por;
      for (int b = -200; b <= 200; b++) {                   // inflow: from far below the land rate to far above it
        const double q = land * (1.0 + b / 20.0) + (b % 7) * 1e-13 / yr;
        g_evals = 0;
        const wtm::EvapPath p = wtm::evaporation_path(S0, q, tau, open, land, 0.0, por, false, ramp);   // precipitation 0: all of land ramped, as measured
        ends.push_back(p.stored_end); ends.push_back(p.evaporated); total += g_evals; n++;
        if (g_evals > worst) { worst = g_evals; ws = S0 - surface; wq = q / land; wt = tau / yr; }
      }
    }
  { FILE* f = std::fopen(OUT, "wb"); std::fwrite(ends.data(), 8, ends.size(), f); std::fclose(f); }
  std::printf("paths %ld; ramp evaluations: mean %.1f, worst %ld (start %.3e m of water from the surface, inflow %.6f of the land rate, stage %.3f yr)\n", n, (double)total / n, worst, ws, wq, wt);
}
