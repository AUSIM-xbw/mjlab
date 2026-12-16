#include "force_control/batch_trajectory.h"
#include <algorithm>
#include <cmath>

namespace force_control {
bool BatchTrajectory::valid(const std::vector<PositionKnot>& knots) const {
  if (knots.empty() || knots.size() > capacity_) return false;
  for (std::size_t i=0; i<knots.size(); ++i)
    if (!std::isfinite(knots[i].q) ||
        (i && (knots[i].time_ns <= knots[i-1].time_ns ||
               knots[i].time_ns-knots[i-1].time_ns < 1000))) return false;
  return true;
}
CubicSegment BatchTrajectory::hermite(PositionKnot a, PositionKnot b, double va, double vb) {
  const double h=(b.time_ns-a.time_ns)*1e-9, dq=b.q-a.q;
  return {a.time_ns,b.time_ns,{a.q,va,3*dq/(h*h)-(2*va+vb)/h,
                                     -2*dq/(h*h*h)+(va+vb)/(h*h)}};
}
CubicSegment BatchTrajectory::segment(PositionKnot a, PositionKnot b,
                                     double va, double vb) const {
  if (interpolation_==Interpolation::Linear)
    return {a.time_ns,b.time_ns,{a.q,(b.q-a.q)/((b.time_ns-a.time_ns)*1e-9),0,0}};
  return hermite(a,b,va,vb);
}
bool BatchTrajectory::append(std::vector<CubicSegment>& segments,
    const std::vector<PositionKnot>& knots, std::size_t first,
    PositionKnot anchor, double anchor_v, bool terminal_hold) const {
  for (std::size_t i=first; i<knots.size(); ++i) {
    double v=0;
    if (i+1<knots.size()) {
      const auto& left=i==first ? knots[i] : knots[i-1];
      v=(knots[i+1].q-left.q)/((knots[i+1].time_ns-left.time_ns)*1e-9);
    } else if (!terminal_hold && i) {
      v=(knots[i].q-knots[i-1].q)/((knots[i].time_ns-knots[i-1].time_ns)*1e-9);
    }
    if (knots[i].time_ns<=anchor.time_ns) return false;
    auto piece=segment(anchor,knots[i],anchor_v,v);
    for (double c:piece.c) if (!std::isfinite(c)) return false;
    segments.push_back(piece);
    anchor=knots[i]; anchor_v=v;
  }
  return true;
}
bool BatchTrajectory::initialize(const std::vector<PositionKnot>& knots, bool terminal_hold) {
  if (!valid(knots) || knots.size()<2 || knots.front().time_ns<0) return false;
  std::vector<CubicSegment> built;
  // Initial first knot has forward-secant tangent. Subsequent interior knots
  // use centered tangents; a replacement's first retained knot uses a secant.
  const double v=(knots[1].q-knots[0].q)/((knots[1].time_ns-knots[0].time_ns)*1e-9);
  for (std::size_t i=0; i+1<knots.size(); ++i) {
    const double va=i==0 ? v : built.back().sample(built.back().end_ns).v;
    const double vb=i+2<knots.size()
      ? (knots[i+2].q-knots[i].q)/((knots[i+2].time_ns-knots[i].time_ns)*1e-9)
      : (terminal_hold ? 0 : (knots[i+1].q-knots[i].q)/((knots[i+1].time_ns-knots[i].time_ns)*1e-9));
    auto s=segment(knots[i],knots[i+1],va,vb);
    for (double c:s.c) if (!std::isfinite(c)) return false;
    built.push_back(s);
  }
  segments_=std::move(built); terminal_=knots.back();
  terminal_hold_=terminal_hold;
  terminal_velocity_=terminal_hold ? 0 : segments_.back().sample(terminal_.time_ns).v;
  cursor_=knots.front().time_ns; frozen_end_=cursor_;
  return true;
}
bool BatchTrajectory::seed(PositionKnot anchor, double velocity) {
  if (interpolation_==Interpolation::Linear) velocity=0;
  if (anchor.time_ns<0 || !std::isfinite(anchor.q) || !std::isfinite(velocity)) return false;
  segments_={{anchor.time_ns,anchor.time_ns+1,{anchor.q,velocity,0,0}}};
  terminal_={anchor.time_ns+1,anchor.q+velocity*1e-9};
  cursor_=frozen_end_=anchor.time_ns;
  terminal_hold_=false; terminal_velocity_=velocity;
  return true;
}
SpliceResult BatchTrajectory::replaceFuture(const std::vector<PositionKnot>& knots,
                                           TimeNs threshold, bool terminal_hold) {
  SpliceResult result; result.boundary_ns=std::max(frozen_end_,cursor_);
  if (!ready() || threshold<0 || !valid(knots)) return result;
  const TimeNs b=result.boundary_ns;
  std::size_t first=0;
  while (first<knots.size() && (knots[first].time_ns<=b ||
         knots[first].time_ns-b<=threshold)) ++first;
  result.skipped_points=first;
  if (first==knots.size()) return result;
  ReferenceSample anchor;
  if (!sample(b,anchor)) return result;
  std::vector<CubicSegment> built;
  for (const auto& s:segments_) {
    if (s.begin_ns>=b) break;
    auto prefix=s;
    // Keep the original polynomial and its origin: shortening the domain
    // preserves every already committed q/v, including an interior boundary.
    prefix.end_ns=std::min(s.end_ns,b);
    built.push_back(prefix);
  }
  // During terminal holding a committed interval may extend beyond the last
  // real knot. Preserve that constant segment as well.
  if (b>terminal_.time_ns)
    built.push_back({terminal_.time_ns,b,{terminal_.q,0,0,0}});
  if (built.size()+knots.size()-first>capacity_ ||
      !append(built,knots,first,{b,anchor.q},anchor.v,terminal_hold)) return result;
  segments_=std::move(built); terminal_=knots.back();
  terminal_hold_=terminal_hold;
  terminal_velocity_=terminal_hold ? 0 : segments_.back().sample(terminal_.time_ns).v;
  result.accepted=true; result.connect_ns=knots[first].time_ns;
  return result;
}
bool BatchTrajectory::sample(TimeNs time, ReferenceSample& result) const {
  if (!ready() || time<segments_.front().begin_ns) return false;
  if (time>terminal_.time_ns && !terminal_hold_) return false;
  if (time>=terminal_.time_ns) { result={terminal_.q,terminal_velocity_}; return true; }
  const auto it=std::lower_bound(segments_.begin(),segments_.end(),time,
      [](const CubicSegment& s, TimeNs t){return s.end_ns<t;});
  if (it==segments_.end() || time<it->begin_ns) return false;
  result=it->sample(time);
  return std::isfinite(result.q) && std::isfinite(result.v);
}
bool BatchTrajectory::freezeThrough(TimeNs time) {
  if (!ready() || time<cursor_) return false;
  // Commit only issued execution time, not the enclosing cubic's full domain.
  // replaceFuture() will split that cubic exactly here when new data arrives.
  frozen_end_=std::max(frozen_end_,time);
  return true;
}
bool BatchTrajectory::advanceTo(TimeNs time) {
  if (!ready() || time<cursor_) return false;
  cursor_=time;
  // Retain the segment touching the cursor, discard only fully elapsed ones.
  auto it=std::lower_bound(segments_.begin(),segments_.end(),time,
      [](const CubicSegment& s, TimeNs t){return s.end_ns<t;});
  if (it==segments_.end()) --it;
  segments_.erase(segments_.begin(),it);
  return true;
}
}  // namespace force_control
