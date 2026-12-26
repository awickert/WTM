#ifndef WTM_LEFT_TO_FINISH_HPP
#define WTM_LEFT_TO_FINISH_HPP

// FIELDS AN EVALUATION LEAVES TO BE FINISHED, AND A READ THAT COMES TOO EARLY (2026-12-26).
//
// Some of what the residual works out is read only after a solve: what the lake cells evaporated and shed in the
// stage (the extended FSM's end, LakeEndPending in src/extended_fsm.hpp), which go into the model's evaporation and
// exfiltration fields. Those are no longer made at every evaluation but once, by a finish made after the solve
// (transient_groundwater.cpp, finish_lake_fields). Between an evaluation and that finish the fields hold the value
// of an earlier one, and a reader there would take it in silence. So the evaluation says the fields are left to
// finish (`left`), the finish says they are done (`done`), and every reader asks first (`read`): a read before the
// finish throws, and says where.

#include <stdexcept>
#include <string>

namespace wtm {

class LeftToFinish {
 public:
  void left() { left_ = true; }    // an evaluation wrote what the finish completes
  void done() { left_ = false; }   // the finish has completed it
  bool is_left() const { return left_; }
  void read(const char* where) const {
    if (left_)
      throw std::logic_error(std::string("the lake cells' evaporation and shedding were read (") + where +
                             ") after an evaluation of the residual and before its finish (finish_lake_fields)");
  }

 private:
  bool left_ = false;
};

}  // namespace wtm

#endif
