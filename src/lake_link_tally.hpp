#ifndef WTM_LAKE_LINK_TALLY_HPP
#define WTM_LAKE_LINK_TALLY_HPP

// THE WATER HANDED ACROSS RANK LINKS, COUNTED AT BOTH ENDS (model: fully_coupled; 2026-12-24; Andy: "having the
// possibility of printing the water handed across ranks makes sense to me as a way of ensuring that the budget
// closes or finding out where it doesn't").
//
// Where a lake unit overflows into a unit on another rank, what it sends goes through the exchange
// (src/extended_fsm_parts.hpp, ExtendedFsmPartsPipe) as records: a rate as a series of changes, and lumps. The tally is taken
// where the extended FSM meets the pipe (ExtendedFsmPartsPipe::send and take):
//   sent      each record the extended FSM hands the pipe after a unit, as this rank's units wrote it for leaves on
//             other ranks;
//   received  each record the pipe hands the extended FSM before a unit, for this rank's leaves, which it takes as feeds.
// Both ends read a record with one definition, LakeSent::volume (src/extended_fsm.hpp): the rate's integral to the
// end of the stage and every lump, in m^3. Summed over the ranks the two are two counts of the same water made
// apart, and they differ only by rounding unless the exchange loses or changes water on the way.
// `links` and `links_received`: the records sent and received; `largest`: the largest single record sent.
// `refused` and `links_refused`: the water and the records the pipe had no link for, or that came after the unit
// they were for was run (counted on the receiving rank). They are among the sent and never received; every link
// is known on both ranks and a unit waits for all of its own, so these are zero, and a run that has any says so
// (WTM.cpp, end of run).
// A REPORT: nothing the model computes reads it.

#include <algorithm>

namespace wtm {

struct LakeLinkTally {
  double sent = 0.0, received = 0.0, largest = 0.0, refused = 0.0;
  long   links = 0, links_received = 0, links_refused = 0;
  void add_sent(const double volume) { sent += volume; largest = std::max(largest, volume); links++; }
  void add_received(const double volume) { received += volume; links_received++; }
  void add_refused(const double volume) { refused += volume; links_refused++; }
};

}  // namespace wtm

#endif
