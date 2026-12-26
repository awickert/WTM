#ifndef WTM_SOLVE_MARK_HPP
#define WTM_SOLVE_MARK_HPP

// A FIELD GATHERED ONCE A SOLVE (2026-12-26). Some of what the residual hands the extended FSM is fixed for a whole
// solve: each lake cell's stored water at the start of the stage (lake_s0_vec). It was gathered to the lake cells
// (a scatter between ranks) at every evaluation, and the standing lakes kept from the call before were taken up
// only after it had been compared, cell by cell, with the water they were made for (wtm::LakeStandingMemo). The
// model now marks each solve (AppCtx::solve_mark, moved at every SNESSolve) and gathers such a field only when the
// mark has moved since it last did; the memo is told the same mark and fits by it. That the field kept is the
// field gathered again is held under the identity check (WTM_EFSM_BESIDE: transient_groundwater.cpp).

#include <vector>

namespace wtm {

class GatheredOnce {
 public:
  // The values for this mark: gathered by `gather(values)` if the mark has moved since the last gathering, or if
  // nothing has been gathered yet; kept otherwise. True if gathered now.
  template <class Gather>
  bool refresh(const long mark, Gather&& gather) {
    if (made_ && mark == mark_) return false;
    gather(values_);
    mark_ = mark; made_ = true; gathers_++;
    return true;
  }
  const std::vector<double>& values() const { return values_; }
  long                       gathers() const { return gathers_; }

 private:
  std::vector<double> values_;
  long                mark_ = 0, gathers_ = 0;
  bool                made_ = false;
};

}  // namespace wtm

#endif
