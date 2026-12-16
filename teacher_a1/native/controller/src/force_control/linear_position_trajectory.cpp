#include "force_control/linear_position_trajectory.hpp"
#include <cmath>

namespace force_control {
bool LinearPositionTrajectory::seed(PositionKnot anchor) {
  if (!curve_.initialize({anchor,{anchor.time_ns+1000,anchor.q}})) return false;
  due_position_.reset(); target_end_=anchor.time_ns;
  return true;
}
bool LinearPositionTrajectory::replace(const std::vector<PositionKnot>& knots) {
  if (!curve_.ready() || knots.empty() || knots.size()>capacity_) return false;
  for (std::size_t i=0;i<knots.size();++i)
    if (!std::isfinite(knots[i].q) || knots[i].time_ns<0 ||
        (i && knots[i].time_ns-knots[i-1].time_ns<1000)) return false;
  if (knots.back().time_ns<=boundary()) {
    // Keep the issued interval immutable. There is no future segment to replay:
    // the newest due position takes effect at the next uncommitted sample.
    due_position_=knots.back().q;
  } else {
    // Ignore overlapping points through the issued boundary and replace only
    // the future tail, connecting from the last commanded q (never feedback).
    if (!curve_.replaceFuture(knots,0,true).accepted) return false;
    due_position_.reset();
  }
  target_end_=knots.back().time_ns;
  return true;
}
bool LinearPositionTrajectory::sample(TimeNs time, ReferenceSample& out) const {
  if (due_position_ && time>boundary()) { out={*due_position_,0}; return true; }
  if (!curve_.sample(time,out)) return false;
  out.v=0; // downstream position mode does not consume the secant velocity
  return true;
}
bool LinearPositionTrajectory::commit(TimeNs time) {
  if (time<boundary()) return false;
  ReferenceSample endpoint;
  if (!sample(time,endpoint)) return false;
  if (due_position_ && time>boundary()) {
    if (!curve_.initialize({{time,endpoint.q},{time+1000,endpoint.q}})) return false;
    due_position_.reset();
  }
  return curve_.freezeThrough(time) && curve_.advanceTo(time);
}
}
