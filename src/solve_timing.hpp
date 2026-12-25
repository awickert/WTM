#pragma once

#include <array>
#include <mpi.h>

namespace wtm {

// WHERE A RANK'S CLOCK TIME GOES OUTSIDE THE RESIDUAL (output.trace.timing; 2026-12-23). RANKTIME splits the
// evaluations of the residual. On 64 ranks they were 149 s a rank of a groundwater solve of 406 s
// (benchmark/minneopa/results.txt, section 18), and nothing said where the other 257 s went. This holds one
// rank's seconds in every other part of a run, and the counts that explain them; WTM.cpp prints them rank by
// rank at the end of the run as SOLVETIME. Off (`on` false): no clock is read and nothing is printed.
//
// THE PARTS NEST, and each level is split so that its parts add up to it:
//   RUN     = HIERARCHY + REPORT + the rest of run() (by subtraction when printed)
//   REPORT  = REPORT_BEFORE + STEPPING + REPORT_AFTER            (WTM.cpp, update: one call a report)
//   STEPPING holds STEP (every attempt of every step, rejected ones too) and the loop around it
//   STEP    = BUILD + SNAPSHOT + PASS_SETUP + GW + SKIM + BUDGET + COUPLE + LAKE_RATES + GRID + STEP_END
//   GW      = GW_SETUP + GW_LAKE_SETUP + SNES + GW_BETWEEN + GW_ESTIMATE + GW_BUDGET + GW_COMMIT
//             (FanDarcyGroundwater::update: the interval the model reports as "GW time")
//   COUPLE  = COUPLE_GATHER + COUPLE_RANK0 + COUPLE_FSM + COUPLE_LEVEL + COUPLE_CEILING + COUPLE_SCATTER
//             (couple_surface_and_recharge, WTM.cpp): the gathers to rank 0; rank 0's own loops over the whole
//             grid; FillSpillMerge on the step's water; FillSpillMerge again on the table of record; the lake
//             ceiling, which ends in a scatter; and the recharge update with its scatters. Every rank but 0 waits
//             in COUPLE_CEILING while rank 0 works alone, so rank 0's parts are the ones to read.
//   SNES    = EVAL_IN_SNES + EVAL_WAIT + CONV + the solver's own work between them (by subtraction when printed)
//   CONV    = WATERSTEP + RESWATER + the little that is left (SNESConvergedDefault, the verdict)
// GW is timed around the call, in WTM.cpp, and its parts inside it, so the two are independent readings.
// EVAL_* is an evaluation of the residual AS THE SOLVER SEES IT: the ghost exchange of the iterate and the
// evaluation itself. RESID_* is the part of it inside FormFunctionLocal, which is what RANKTIME's `residual`
// sums, so EVAL - RESID is the ghost exchange (and, on many ranks, waiting in it).
// EVAL_WAIT is this rank's wait, after its own evaluation, for the last rank to finish its evaluation: an
// MPI_Barrier made for the purpose after each evaluation (transient_groundwater.cpp, TimedResidualEvaluation).
// Without it that wait falls in the solver's first call to all ranks and reads as the solver's own time: on
// 64 ranks of the Minneopa case, 141 s a rank of a 245 s solve (benchmark/minneopa/results.txt, section 32).
//
// A PART THAT ENDS IN A COLLECTIVE CALL HOLDS WAITING. A rank that reaches MPI_Allreduce, a scatter or a
// gather before the others stays in it until the slowest has arrived, so the time shows in the part that makes
// the call and not in the part that made the other rank late. The comments at the clocks say which parts those
// are. *_REDUCE is the time inside the MPI_Allreduce calls of a part alone, where that could be told apart.
struct SolveTiming {
  enum Part {
    RUN, HIERARCHY,
    REPORT, REPORT_BEFORE, STEPPING, REPORT_AFTER,
    STEP, BUILD, SNAPSHOT, PASS_SETUP, GW, SKIM, BUDGET, COUPLE, LAKE_RATES, GRID, STEP_END,
    COUPLE_GATHER, COUPLE_RANK0, COUPLE_FSM, COUPLE_LEVEL, COUPLE_CEILING, COUPLE_SCATTER,
    GW_SETUP, GW_LAKE_SETUP, SNES, GW_BETWEEN, GW_ESTIMATE, GW_BUDGET, GW_COMMIT,
    EVAL_IN_SNES, RESID_IN_SNES, EVAL_WAIT, EVAL_EXTRA, RESID_EXTRA,
    CONV, WATERSTEP, WATERSTEP_REDUCE, RESWATER, RESWATER_REDUCE,
    NPART
  };
  // REPORTS, ATTEMPTS (calls of take_step), REJECTED (of them), PASSES (calls of the groundwater update),
  // SOLVES (SNESSolve), ITERATIONS (the solver's, summed over the solves), evaluations of the residual inside a
  // solve and outside one, calls of the convergence test, and the MPI_Allreduce calls inside *_REDUCE.
  enum Count { REPORTS, ATTEMPTS, REJECTED, PASSES, SOLVES, ITERATIONS, EVALS_IN_SNES, EVALS_EXTRA, CONV_CALLS, REDUCES, NCOUNT };
  static const char* name(const int p) {
    static const char* names[NPART] = {
        "run", "hierarchy", "report", "report_before", "stepping", "report_after",
        "step", "build", "snapshot", "pass_setup", "gw", "skim", "budget", "couple", "lake_rates", "grid", "step_end",
        "couple_gather", "couple_rank0", "couple_fsm", "couple_level", "couple_ceiling", "couple_scatter",
        "gw_setup", "gw_lake_setup", "snes", "gw_between", "gw_estimate", "gw_budget", "gw_commit",
        "eval", "resid", "eval_wait", "eval_extra", "resid_extra",
        "conv", "waterstep", "waterstep_reduce", "reswater", "reswater_reduce"};
    return names[p];
  }
  static const char* count_name(const int c) {
    static const char* names[NCOUNT] = {"reports", "attempts", "rejected", "passes", "solves", "iterations",
                                        "evals", "evals_extra", "conv_calls", "reduces"};
    return names[c];
  }
  bool                       on      = false;
  bool                       in_snes = false;   // inside SNESSolve: an evaluation is the solver's, not an extra one
  std::array<double, NPART>  part{};
  std::array<double, NCOUNT> count{};
  double clock() const { return on ? MPI_Wtime() : 0.0; }
  void   add(const Part p, const double t0) { if (on) part[p] += MPI_Wtime() - t0; }
  void   tally(const Count c, const double n = 1.0) { if (on) count[c] += n; }

  // One part, from here to the end of the scope, however the scope is left.
  struct Scope {
    SolveTiming& st; Part p; double t0;
    Scope(SolveTiming& s, const Part part_) : st(s), p(part_), t0(s.clock()) {}
    ~Scope() { st.add(p, t0); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
  };
  // A stretch of code cut into parts end to end: `to` closes the part under way and opens the next, and the
  // end of the scope closes the last one, so the parts add up to the stretch with nothing left between them.
  struct Phases {
    SolveTiming& st; Part p; double t0;
    Phases(SolveTiming& s, const Part first) : st(s), p(first), t0(s.clock()) {}
    void to(const Part next) {
      if (!st.on) return;
      const double now = MPI_Wtime();
      st.part[p] += now - t0;
      p = next; t0 = now;
    }
    ~Phases() { st.add(p, t0); }
    Phases(const Phases&) = delete;
    Phases& operator=(const Phases&) = delete;
  };
};

}   // namespace wtm
