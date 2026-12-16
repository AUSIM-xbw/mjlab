#include "force_control/trajectory_batch_adapter.h"
#include <cmath>
#include <unordered_set>
namespace force_control {
namespace {
// Only these joints have computed-torque output. Other NaN columns retain
// their original uncontrolled semantics (including legacy head/base columns).
bool hasArmFeedforward(const std::string& name) {
  return name.size()==11 && (name[0]=='L' || name[0]=='R') &&
      name.substr(1,3)=="arm" && name[4]>='1' && name[4]<='7' && name.substr(5)=="_Joint";
}
}
bool decodeTrajectoryBatch(const transport::JointTrajectory& msg,
    std::size_t max_points, TimedTrajectoryBatch& out, std::string& error,
    const std::vector<std::string>* supported_joints, bool allow_calibration) {
  const auto reject=[&](const std::string& why){error=why; return false;};
  if (msg.joint_names.empty() || msg.points.empty() || msg.points.size()>max_points)
    return reject("empty_or_oversized_batch");
  if (msg.header.stamp.sec<0 || msg.header.stamp.nanosec>=1000000000U)
    return reject("invalid_header_stamp");
  TimedTrajectoryBatch batch;
  batch.stamp_ns=TimeNs(msg.header.stamp.sec)*1000000000LL+msg.header.stamp.nanosec;
  if (!batch.stamp_ns) return reject("shared_nonzero_header_stamp_required");
  std::unordered_set<std::string> unique;
  for (const auto& name:msg.joint_names)
    if (name.empty() || !unique.insert(name).second) return reject("duplicate_or_empty_joint");
  std::unordered_set<std::string> supported;
  if (supported_joints) supported.insert(supported_joints->begin(),supported_joints->end());
  for (const auto& pt:msg.points) {
    if (pt.time_from_start.sec<0 || pt.time_from_start.nanosec>=1000000000U)
      return reject("invalid_point_time");
    // /mpc_trajectory uses absolute source timestamps in this Duration field.
    // Header is publication metadata/order only; adding it doubles clock drift
    // across batches even though the initial epoch offset would cancel out.
    const TimeNs time=TimeNs(pt.time_from_start.sec)*1000000000LL+pt.time_from_start.nanosec;
    if (!time) return reject("nonzero_absolute_point_time_required");
    if (!batch.times.empty() && (time<=batch.times.back() || time-batch.times.back()<1000))
      return reject("duplicate_reversed_or_submicrosecond_time");
    if (pt.positions.size()!=msg.joint_names.size()) return reject("position_size_mismatch");
    if (allow_calibration && !pt.velocities.empty() &&
        pt.velocities.size()!=msg.joint_names.size()) return reject("velocity_size_mismatch");
    batch.times.push_back(time);
  }
  // NaN is a mode/ownership sentinel, never a numerical target. With explicit
  // opt-in, an entirely NaN column with finite velocities is calibration.
  // Otherwise a disabled knot excludes its column; never interpolate a hole.
  batch.positions.resize(msg.points.size());
  batch.calibration_velocities.resize(msg.points.size());
  for (std::size_t i=0;i<msg.joint_names.size();++i) {
    if (supported_joints && !supported.count(msg.joint_names[i])) continue;
    const bool calibration_allowed=allow_calibration && hasArmFeedforward(msg.joint_names[i]);
    bool uncontrolled=false;
    std::size_t calibration_count=0;
    for (std::size_t k=0;k<msg.points.size();++k) {
      const double q=msg.points[k].positions[i];
      if (std::isinf(q)) return reject("nonfinite_position point="+std::to_string(k)+
          " joint="+msg.joint_names[i]+" index="+std::to_string(i)+" value=Inf");
      uncontrolled=uncontrolled || std::isnan(q);
      if (calibration_allowed && std::isnan(q) && !msg.points[k].velocities.empty()) {
        const double v=msg.points[k].velocities[i];
        if (std::isinf(v)) return reject("nonfinite_calibration_velocity point="+
            std::to_string(k)+" joint="+msg.joint_names[i]);
        if (std::isfinite(v)) ++calibration_count;
      }
    }
    if (calibration_count) {
      if (calibration_count!=msg.points.size())
        return reject("mixed_calibration_mode joint="+msg.joint_names[i]);
      batch.calibration_names.push_back(msg.joint_names[i]);
      for (std::size_t k=0;k<msg.points.size();++k)
        batch.calibration_velocities[k].push_back(msg.points[k].velocities[i]);
      continue;
    }
    if (uncontrolled) { batch.uncontrolled_names.push_back(msg.joint_names[i]); continue; }
    batch.names.push_back(msg.joint_names[i]);
    for (std::size_t k=0;k<msg.points.size();++k)
      batch.positions[k].push_back(msg.points[k].positions[i]);
  }
  if (batch.names.empty() && batch.calibration_names.empty()) {
    out=std::move(batch); return reject("no_controlled_joints");
  }
  out=std::move(batch); error.clear(); return true;
}
}  // namespace force_control
