#ifndef WTM_WALK_REUSE_PROBE_HPP
#define WTM_WALK_REUSE_PROBE_HPP

// AN INSTRUMENT, NOT A BEHAVIOR (2026-12-25, branch walk-reuse-study; benchmark/minneopa/walk_reuse_design.md and
// results.txt, section 65). Under routing: in_solve the lake walk is made in full at every evaluation of the
// residual. This holds each walk against the walk before it on the same rank, UNIT BY UNIT (the walk's unit of
// work, LakeNetwork::units), and writes what it finds to <dir>/walkreuse_r<rank>.txt, where <dir> is the value of
// the environment variable WTM_WALK_REUSE. Without that variable nothing is made and the walk's hook stays null.
//
// WHAT A UNIT'S INPUTS ARE (everything its walk reads that can differ from one evaluation to the next):
//   own     at each cell of its leaves: the inflow, the starting stored water, the cell's own path (stored at the
//           end, evaporated, when it reaches its surface), and the direct runoff;
//   sent    every change of every rate and every lump that units upstream send it, as the walk hands them over
//           (src/walk_reuse_hook.hpp), from this rank's units and from other ranks' alike;
//   tau     the stage's length.
// A unit's input change d_in is the largest RELATIVE change of any of them against the previous evaluation:
// |a - b| / max(|a|, |b|) for a value (0 where a == b, both NaN included), |ta - tb| / tau for a moment of what it
// is sent; infinity where the number of things it is sent differs, or tau does. d_own is the same over `own` only.
// WHAT ITS OUTPUTS ARE: at each of its cells the stored water at the end, the evaporation, and the shed (the
// arrays the residual is made from); d_out_rel the largest relative change of any of them, d_out_abs the largest
// absolute change of the stored water at the end (m of water: what the residual of that cell moves by, before
// the division by the specific yield).
// ITS EVENT SEQUENCE: A = the changes of the lakes (regime, becoming or ending as a lake, a ground going under or
// coming out), in the order made; B = A with every dry cell reaching its surface. "same" = the same tokens in the
// same order as at the previous evaluation; only their moments may differ.
//
// WITH WTM_WALK_REUSE_TOL=<tol> IT ALSO ACTS (a TRIAL of option (b) of the design, which changes the answer by
// design): a unit whose inputs lie within tol of those it had when its answer was last kept (own and sent, by
// the measures above, and the same tau) has its cells' answer replaced by the kept one; any other unit's answer
// is kept anew. The walk is still made in full (it is the reference the counts are made against), so this costs
// time and saves none; it shows what such reuse does to the solve and to the answer. Not the same as (b) itself
// in one respect: a unit downstream of a reused one is walked with the fresh sends, not the kept ones.

#include "lake_network.hpp"
#include "walk_reuse_hook.hpp"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace wtm {

class WalkReuseProbe {
 public:
  static constexpr int NT = 5;                               // the tolerances: bit, 1e-15, 1e-12, 1e-9, 1e-6
  static constexpr double TOL[NT] = {0.0, 1e-15, 1e-12, 1e-9, 1e-6};
  static constexpr int NB = 8;                               // d_in bins: 0, <=1e-15, <=1e-12, <=1e-9, <=1e-6, <=1e-3, >1e-3, structural

  // The probe of this process, or null without WTM_WALK_REUSE.
  static WalkReuseProbe* get() {
    static WalkReuseProbe* p = make();
    return p;
  }

  ~WalkReuseProbe() {
    if (!out_) return;
    summary();
    std::fclose(out_);
  }

  // After each walk: `r` is the walk's answer (changed only under WTM_WALK_REUSE_TOL).
  void after(const LakeNetwork& net, const std::vector<double>& s0, const std::vector<double>& q0, const std::vector<double>& oe,
             const std::vector<double>& ov, const std::vector<double>& oa, const std::vector<double>* direct, const double tau,
             LakeNetworkResult& r, const LakeWalkTiming* timing, const int stage, const bool loose, const double deltat,
             const bool in_snes, const long snes_it) {
    const std::size_t nu = net.units.size(), nc = net.z.size();
    if (net.built != built_) layout(net);
    const WalkReuseContext& ctx = walk_reuse_context();
    if (ctx.solve != solve_seen_) { solve_seen_ = ctx.solve; k_in_solve_ = 0; }
    k_in_solve_++;
    evals_++;
    const bool have_prev = prev_ok_ && prev_built_ == net.built && prev_q0_.size() == nc;
    // the inputs of this walk, by cell
    std::vector<double> dir(nc, 0.0);
    if (direct && direct->size() == nc) dir = *direct;
    // the seconds of each unit in this walk, and of the walk's parts
    std::vector<double> ut(nu, 0.0);
    double wt = 0.0;
    if (timing && timing->unit_seconds.size() == nu) {
      if (prev_unit_s_.size() != nu) prev_unit_s_.assign(nu, 0.0);
      for (std::size_t u = 0; u < nu; u++) { ut[u] = timing->unit_seconds[u] - prev_unit_s_[u]; prev_unit_s_[u] = timing->unit_seconds[u]; }
      double all = 0.0;
      for (const double v : timing->part) all += v;
      wt = all - prev_parts_; prev_parts_ = all;
    }
    // the lake levels by node
    std::vector<double> lvl(net.nodes.size(), std::numeric_limits<double>::quiet_NaN());
    for (const Lake& l : r.lakes) if (l.node >= 0 && static_cast<std::size_t>(l.node) < lvl.size()) lvl[l.node] = l.level;

    const WalkReuseHook& h = hook_;
    long   in_u[NT] = {}, in_c[NT] = {}, own_u[NT] = {}, own_c[NT] = {};
    double in_t[NT] = {}, own_t[NT] = {};
    long   sa_u = 0, sa_c = 0, sb_u = 0, sb_c = 0, cells = 0;
    double sa_t = 0.0, sb_t = 0.0, ut_all = 0.0;
    double inj[NT] = {}, outmax = 0.0, lvlmax = 0.0, tshift_a = 0.0;
    long   allbit = 1, lake_struct = 0, detbad = 0, seqbad = 0;
    for (std::size_t u = 0; u < nu; u++) {
      const auto&   cl = unit_cells_[u];
      const long    n  = static_cast<long>(cl.size());
      cells += n; ut_all += ut[u];
      if (!have_prev) continue;
      double d_own = (tau == prev_tau_) ? 0.0 : inf();
      for (const std::size_t c : cl) {
        d_own = std::max({d_own, rel(q0[c], prev_q0_[c]), rel(s0[c], prev_s0_[c]), rel(oe[c], prev_oe_[c]), rel(ov[c], prev_ov_[c]),
                          rel(oa[c], prev_oa_[c]), rel(dir[c], prev_dir_[c])});
      }
      const WalkReuseUnitRecord& a = h.units.size() == nu ? h.units[u] : empty_;
      const WalkReuseUnitRecord& b = prev_rec_.size() == nu ? prev_rec_[u] : empty_;
      const double d_sent = sent_change(a, b, tau);
      const double d_in   = std::max(d_own, d_sent);
      if (d_in != 0.0) allbit = 0;
      // outputs
      double d_out = 0.0, d_abs = 0.0;
      for (const std::size_t c : cl) {
        d_out = std::max({d_out, rel(r.stored_end[c], prev_se_[c]), rel(r.evaporated[c], prev_ev_[c]), rel(r.shed[c], prev_sh_[c])});
        const double ds = std::fabs(r.stored_end[c] - prev_se_[c]);
        if (std::isfinite(ds)) d_abs = std::max(d_abs, ds);
        else if (!(std::isnan(r.stored_end[c]) && std::isnan(prev_se_[c]))) d_abs = inf();
      }
      for (const int k : net.units[u]) {
        const bool now = !std::isnan(lvl[k]), was = !std::isnan(prev_lvl_[k]);
        if (now != was) lake_struct++;
        else if (now) lvlmax = std::max(lvlmax, std::fabs(lvl[k] - prev_lvl_[k]));
      }
      outmax = std::max(outmax, d_abs);
      // THE PROBE'S OWN CHECK: the walk is deterministic, so a unit whose inputs are all the same to the bit must give
      // the same answer and the same sequence to the bit. If not, the probe has missed an input.
      if (d_in == 0.0 && d_out != 0.0) detbad++;
      for (int i = 0; i < NT; i++) {
        if (d_in <= TOL[i]) { in_u[i]++; in_c[i] += n; in_t[i] += ut[u]; if (d_in > 0.0) inj[i] = std::max(inj[i], d_abs); }
        if (d_own <= TOL[i]) { own_u[i]++; own_c[i] += n; own_t[i] += ut[u]; }
      }
      const bool same_a = a.lake_tok == b.lake_tok, same_b = a.all_tok == b.all_tok;
      if (same_a) {
        sa_u++; sa_c += n; sa_t += ut[u];
        for (std::size_t q = 0; q < a.lake_t.size(); q++) tshift_a = std::max(tshift_a, std::fabs(a.lake_t[q] - b.lake_t[q]) / tau);
      }
      if (same_b) { sb_u++; sb_c += n; sb_t += ut[u]; }
      if (d_in == 0.0 && !(same_b && a.all_t == b.all_t)) seqbad++;
      // run-level tallies
      const int bin = d_bin(d_in);
      hist_in_[bin][same_a ? 1 : 0]++; hist_in_t_[bin][same_a ? 1 : 0] += ut[u];
      hist_in_b_[bin][same_b ? 1 : 0]++;
      if (d_in > 0.0 && std::isfinite(d_in)) {
        const int rb = d_out == 0.0 ? 0 : (std::isfinite(d_out) ? 1 + std::clamp(static_cast<int>(std::floor(std::log10(d_out / d_in))) + 10, 0, 20) : 22);
        hist_ratio_[same_a ? 1 : 0][rb]++;
      }
      UnitTally& ta = tally_[u];
      ta.evals++; ta.seconds += ut[u]; ta.same_a += same_a; ta.same_b += same_b;
      for (int i = 0; i < NT; i++) if (d_in <= TOL[i]) ta.seconds_le[i] += ut[u], ta.evals_le[i]++;
      ta.events += static_cast<long>(a.lake_tok.size());
    }
    // keep this walk's own answer as the previous one, before the trial of (b) may write over r
    prev_se_ = r.stored_end; prev_ev_ = r.evaporated; prev_sh_ = r.shed;
    // the trial of option (b)
    long reused_u = 0, reused_c = 0;
    if (reuse_tol_ >= 0.0) reuse(net, s0, q0, oe, ov, oa, dir, tau, r, reused_u, reused_c);

    std::fprintf(out_, "WR e=%ld att=%ld pass=%d solve=%ld it=%ld k=%ld stage=%d loose=%d insnes=%d dt=%.9g tau=%.9g prev=%d units=%zu cells=%ld ut=%.6g wt=%.6g",
                 evals_, ctx.attempt, ctx.pass, ctx.solve, snes_it, k_in_solve_, stage, loose ? 1 : 0, in_snes ? 1 : 0, deltat, tau,
                 have_prev ? 1 : 0, nu, cells, ut_all, wt);
    put("in_u", in_u); put("in_c", in_c); put("in_t", in_t);
    put("own_u", own_u); put("own_c", own_c); put("own_t", own_t);
    std::fprintf(out_, " sA_u=%ld sA_c=%ld sA_t=%.6g sB_u=%ld sB_c=%ld sB_t=%.6g tshiftA=%.3e", sa_u, sa_c, sa_t, sb_u, sb_c, sb_t, tshift_a);
    put("inj", inj);
    std::fprintf(out_, " outmax=%.3e lvlmax=%.3e lakestruct=%ld allbit=%ld reused_u=%ld reused_c=%ld detbad=%ld seqbad=%ld\n", outmax, lvlmax,
                 lake_struct, have_prev ? allbit : 0, reused_u, reused_c, detbad, seqbad);
    if (evals_ % 50 == 0) std::fflush(out_);

    // keep this walk's inputs as the previous ones (its answer was kept above)
    prev_q0_ = q0; prev_s0_ = s0; prev_oe_ = oe; prev_ov_ = ov; prev_oa_ = oa; prev_dir_ = dir;
    prev_lvl_ = lvl; prev_tau_ = tau; prev_built_ = net.built; prev_ok_ = true;
    prev_rec_ = h.units;
  }

 private:
  struct UnitTally {
    long   evals = 0, same_a = 0, same_b = 0, events = 0;
    double seconds = 0.0;
    double seconds_le[NT] = {};
    long   evals_le[NT] = {};
    long   reused = 0;
  };

  static double inf() { return std::numeric_limits<double>::infinity(); }
  static double rel(const double a, const double b) {
    if (a == b) return 0.0;
    if (std::isnan(a) && std::isnan(b)) return 0.0;
    if (std::isnan(a) || std::isnan(b)) return inf();
    return std::fabs(a - b) / std::max(std::fabs(a), std::fabs(b));
  }
  static double sent_change(const WalkReuseUnitRecord& a, const WalkReuseUnitRecord& b, const double tau) {
    if (a.sent_rates != b.sent_rates || a.sent_lumps != b.sent_lumps || a.sent.size() != b.sent.size()) return inf();
    double d = 0.0;
    for (std::size_t q = 0; q + 1 < a.sent.size(); q += 2) {
      if (a.sent[q] != b.sent[q]) d = std::max(d, std::fabs(a.sent[q] - b.sent[q]) / tau);
      d = std::max(d, rel(a.sent[q + 1], b.sent[q + 1]));
    }
    return d;
  }
  static int d_bin(const double d) {
    if (d == 0.0) return 0;
    if (!std::isfinite(d)) return 7;
    if (d <= 1e-15) return 1;
    if (d <= 1e-12) return 2;
    if (d <= 1e-9) return 3;
    if (d <= 1e-6) return 4;
    if (d <= 1e-3) return 5;
    return 6;
  }
  template <class T>
  void put(const char* name, const T (&v)[NT]) {
    std::fprintf(out_, " %s=", name);
    for (int i = 0; i < NT; i++) {
      if constexpr (std::is_floating_point_v<T>) std::fprintf(out_, i ? ",%.6g" : "%.6g", static_cast<double>(v[i]));
      else std::fprintf(out_, i ? ",%ld" : "%ld", static_cast<long>(v[i]));
    }
  }

  static WalkReuseProbe* make() {
    const char* dir = std::getenv("WTM_WALK_REUSE");
    if (!dir || !*dir) return nullptr;
    static WalkReuseProbe p;
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    p.rank_ = rank;
    const std::string path = std::string(dir) + "/walkreuse_r" + std::to_string(rank) + ".txt";
    p.out_ = std::fopen(path.c_str(), "w");
    if (!p.out_) return nullptr;
    const char* tol = std::getenv("WTM_WALK_REUSE_TOL");
    p.reuse_tol_ = (tol && *tol) ? std::atof(tol) : -1.0;
    std::fprintf(p.out_,
                 "DEF walk_reuse_probe rank=%d reuse_tol=%g (negative: off). One WR line a walk on this rank.\n"
                 "DEF e: walks on this rank so far; att: step attempt (WTM.cpp take_step); pass: its coupling pass; solve: SNESSolve calls so far; "
                 "it: SNESGetIterationNumber at the walk; k: walks since this solve began; stage: TR-BDF2 stage; loose: a loose pass; insnes: inside SNESSolve; "
                 "dt: the step (s); tau: the stage (s); prev: 1 if the previous walk on this rank is held against (same network); "
                 "units, cells: the rank's units and their leaf cells; ut: seconds in the units' walks (LakeWalkTiming::unit_seconds, this walk); "
                 "wt: seconds in all the walk's parts (LakeWalkTiming::part, this walk).\n"
                 "DEF in_u, in_c, in_t: units, their cells, their seconds, whose input change d_in (own and sent, see the header of "
                 "src/walk_reuse_probe.hpp) is <= 0 (bit), 1e-15, 1e-12, 1e-9, 1e-6 (cumulative); own_*: the same with d_own (own cell inputs only).\n"
                 "DEF sA_*: units, cells, seconds whose lake event sequence (A) is token for token that of the previous walk; sB_*: sequence B "
                 "(A and the dry cells reaching their surface); tshiftA: largest |moment change| / tau of an event in a unit with A the same.\n"
                 "DEF inj: for each tolerance, the largest |change of stored water at the end| (m) at a cell of a unit whose 0 < d_in <= that tolerance "
                 "(what reuse at that tolerance would leave out, against the previous walk); outmax: the same over all units; lvlmax: largest |change| "
                 "of a lake level (m) where the node is a lake in both walks; lakestruct: nodes a lake in one walk and not the other; allbit: every "
                 "unit's d_in is 0; reused_u, reused_c: units and cells whose answer the trial of (b) replaced by a kept one; detbad, seqbad: "
                 "units whose d_in is 0 but whose answer (detbad) or sequence B with its moments (seqbad) is not the previous walk's to the bit "
                 "(the probe's own check: must be 0, or an input has been missed).\n",
                 rank, p.reuse_tol_);
    walk_reuse_hook() = &p.hook_;
    return &p;
  }

  void layout(const LakeNetwork& net) {
    built_ = net.built;
    unit_cells_.assign(net.units.size(), {});
    for (std::size_t u = 0; u < net.units.size(); u++)
      for (const int k : net.units[u])
        if (net.nodes[k].lchild < 0 && net.nodes[k].rchild < 0)
          unit_cells_[u].insert(unit_cells_[u].end(), net.nodes[k].cells.begin(), net.nodes[k].cells.end());
    tally_.assign(net.units.size(), UnitTally{});
    unit_level_ = net.unit_level;
    unit_nodes_.assign(net.units.size(), 0);
    for (std::size_t u = 0; u < net.units.size(); u++) unit_nodes_[u] = static_cast<long>(net.units[u].size());
    prev_ok_ = false; prev_unit_s_.clear();
    snap_ok_.assign(net.units.size(), 0); snap_rec_.assign(net.units.size(), WalkReuseUnitRecord{}); snap_tau_.assign(net.units.size(), 0.0);
    layouts_++;
  }

  void reuse(const LakeNetwork& net, const std::vector<double>& s0, const std::vector<double>& q0, const std::vector<double>& oe,
             const std::vector<double>& ov, const std::vector<double>& oa, const std::vector<double>& dir, const double tau,
             LakeNetworkResult& r, long& reused_u, long& reused_c) {
    const std::size_t nc = net.z.size(), nu = net.units.size();
    if (snap_q0_.size() != nc) {
      for (std::vector<double>* v : {&snap_q0_, &snap_s0_, &snap_oe_, &snap_ov_, &snap_oa_, &snap_dir_, &snap_se_, &snap_ev_, &snap_sh_}) v->assign(nc, 0.0);
    }
    for (std::size_t u = 0; u < nu; u++) {
      const auto& cl = unit_cells_[u];
      const WalkReuseUnitRecord& a = hook_.units.size() == nu ? hook_.units[u] : empty_;
      bool fits = snap_ok_[u] && snap_tau_[u] == tau;
      if (fits) {
        double d = sent_change(a, snap_rec_[u], tau);
        for (const std::size_t c : cl)
          d = std::max({d, rel(q0[c], snap_q0_[c]), rel(s0[c], snap_s0_[c]), rel(oe[c], snap_oe_[c]), rel(ov[c], snap_ov_[c]),
                        rel(oa[c], snap_oa_[c]), rel(dir[c], snap_dir_[c])});
        fits = d <= reuse_tol_;
      }
      if (fits) {
        for (const std::size_t c : cl) { r.stored_end[c] = snap_se_[c]; r.evaporated[c] = snap_ev_[c]; r.shed[c] = snap_sh_[c]; }
        reused_u++; reused_c += static_cast<long>(cl.size());
        tally_[u].reused++;
      } else {
        for (const std::size_t c : cl) {
          snap_q0_[c] = q0[c]; snap_s0_[c] = s0[c]; snap_oe_[c] = oe[c]; snap_ov_[c] = ov[c]; snap_oa_[c] = oa[c]; snap_dir_[c] = dir[c];
          snap_se_[c] = r.stored_end[c]; snap_ev_[c] = r.evaporated[c]; snap_sh_[c] = r.shed[c];
        }
        snap_rec_[u] = a; snap_tau_[u] = tau; snap_ok_[u] = 1;
      }
    }
    reused_all_ += reused_u;
  }

  void summary() {
    std::fprintf(out_, "DEF HIN: units over the whole run by d_in bin (0, <=1e-15, <=1e-12, <=1e-9, <=1e-6, <=1e-3, >1e-3, structural); "
                       "differ/same: sequence A differs from / is the previous walk's; HINT: the same, seconds; HINB: the same, sequence B.\n");
    static const char* bn[NB] = {"0", "1e-15", "1e-12", "1e-9", "1e-6", "1e-3", ">1e-3", "struct"};
    for (int b = 0; b < NB; b++)
      std::fprintf(out_, "HIN bin=%s A_differ=%ld A_same=%ld seconds_A_differ=%.6g seconds_A_same=%.6g B_differ=%ld B_same=%ld\n", bn[b], hist_in_[b][0],
                   hist_in_[b][1], hist_in_t_[b][0], hist_in_t_[b][1], hist_in_b_[b][0], hist_in_b_[b][1]);
    std::fprintf(out_, "DEF HRATIO: units with 0 < d_in < infinity, by floor(log10(d_out_rel / d_in)) from -10 to 10 (clamped); zero: d_out_rel = 0; "
                       "nonfinite: d_out_rel infinite (a cell NaN in one walk only); split by sequence A the same or not.\n");
    for (int s = 0; s < 2; s++) {
      std::fprintf(out_, "HRATIO A_%s zero=%ld", s ? "same" : "differ", hist_ratio_[s][0]);
      for (int b = 1; b <= 21; b++) std::fprintf(out_, " %d:%ld", b - 11, hist_ratio_[s][b]);
      std::fprintf(out_, " nonfinite=%ld\n", hist_ratio_[s][22]);
    }
    std::fprintf(out_, "DEF UNIT: by unit over the run: level, nodes, leaf cells, walks held against the one before, seconds, events (sequence A "
                       "tokens), walks with A the same, with B the same, and for each tolerance (0, 1e-15, 1e-12, 1e-9, 1e-6) the walks and the "
                       "seconds with d_in <= it; reused: walks the trial of (b) replaced its answer.\n");
    for (std::size_t u = 0; u < tally_.size(); u++) {
      const UnitTally& t = tally_[u];
      std::fprintf(out_, "UNIT u=%zu level=%d nodes=%ld cells=%zu evals=%ld seconds=%.6g events=%ld sameA=%ld sameB=%ld", u,
                   u < unit_level_.size() ? unit_level_[u] : -1, unit_nodes_[u], unit_cells_[u].size(), t.evals, t.seconds, t.events, t.same_a,
                   t.same_b);
      std::fprintf(out_, " evals_le=%ld,%ld,%ld,%ld,%ld seconds_le=%.6g,%.6g,%.6g,%.6g,%.6g reused=%ld\n", t.evals_le[0], t.evals_le[1], t.evals_le[2],
                   t.evals_le[3], t.evals_le[4], t.seconds_le[0], t.seconds_le[1], t.seconds_le[2], t.seconds_le[3], t.seconds_le[4], t.reused);
    }
    std::fprintf(out_, "END walks=%ld layouts=%ld reused_units_total=%ld\n", evals_, layouts_, reused_all_);
  }

  FILE*  out_ = nullptr;
  int    rank_ = 0;
  double reuse_tol_ = -1.0;
  long   built_ = -1, prev_built_ = -1, evals_ = 0, solve_seen_ = -1, k_in_solve_ = 0, layouts_ = 0, reused_all_ = 0;
  WalkReuseHook hook_;
  WalkReuseUnitRecord empty_;
  std::vector<std::vector<std::size_t>> unit_cells_;
  std::vector<int>  unit_level_;
  std::vector<long> unit_nodes_;
  bool              prev_ok_ = false;
  double            prev_tau_ = 0.0, prev_parts_ = 0.0;
  std::vector<double> prev_q0_, prev_s0_, prev_oe_, prev_ov_, prev_oa_, prev_dir_, prev_se_, prev_ev_, prev_sh_, prev_lvl_, prev_unit_s_;
  std::vector<WalkReuseUnitRecord> prev_rec_;
  long hist_in_[NB][2] = {}, hist_in_b_[NB][2] = {}, hist_ratio_[2][23] = {};
  double hist_in_t_[NB][2] = {};
  std::vector<UnitTally> tally_;
  // the trial of (b): each unit's kept answer and the inputs it was kept for
  std::vector<char>   snap_ok_;
  std::vector<double> snap_tau_;
  std::vector<WalkReuseUnitRecord> snap_rec_;
  std::vector<double> snap_q0_, snap_s0_, snap_oe_, snap_ov_, snap_oa_, snap_dir_, snap_se_, snap_ev_, snap_sh_;
};

}  // namespace wtm

#endif
