#pragma once

#include "force_control/trajectory_frames.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace force_control {

// Caller owns synchronization. Only valid samples refresh a joint's clock;
// grouping is a feedback dependency, never a requirement on target columns.
class JointFeedbackCache {
 public:
  explicit JointFeedbackCache(double timeout_sec = 0.1) { setTimeout(timeout_sec); }

  // Configuration changes preserve the last valid sample and its receipt time.
  void setTimeout(double timeout_sec) {
    if (!std::isfinite(timeout_sec) || timeout_sec < 1e-9 || timeout_sec > 1e8)
      throw std::invalid_argument("body_state_timeout_sec must be finite and in [1e-9, 1e8]");
    timeout_ns_ = static_cast<std::int64_t>(std::llround(timeout_sec * 1e9));
  }
  struct Sample {
    double position{NAN}, velocity{NAN}, effort{NAN};
    std::int64_t receipt_ns{0};
    transport::Time stamp;
    bool valid{false};
    bool velocity_measured{false};
  };

  bool observe(const transport::JointState& message, std::int64_t now) {
    if (message.name.empty() || message.name.size()!=message.position.size() ||
        (!message.velocity.empty() && message.velocity.size()!=message.name.size())) return false;
    std::unordered_set<std::string> seen;
    for (const auto& name:message.name)
      if (name.empty() || !seen.insert(name).second) return false;
    for (std::size_t i=0;i<message.name.size();++i) {
      const auto& name=message.name[i];
      auto& sample=samples_[name];
      const double velocity=message.velocity.empty()?0:message.velocity[i];
      const bool gripper=name=="Lgripper_Joint" || name=="Rgripper_Joint";
      if (!std::isfinite(message.position[i]) || (!gripper && !std::isfinite(velocity))) continue;
      sample={message.position[i],velocity,
          i<message.effort.size()?message.effort[i]:NAN,now,message.header.stamp,true,
          !message.velocity.empty() && std::isfinite(velocity)};
    }
    header_=message.header;
    return true;
  }

  bool fresh(const std::string& name, std::int64_t now) const {
    const auto it=samples_.find(name);
    return it!=samples_.end() && it->second.valid && now>=it->second.receipt_ns &&
        now-it->second.receipt_ns<=timeout_ns_;
  }

  bool healthy(const std::string& name, std::int64_t now) const {
    const auto& groups=feedbackGroups();
    for (std::size_t i=0;i<groups.size();++i) {
      for (const auto& member:groups[i]) if (member==name) {
        if (!groupFresh(groups[i],now)) return false;
        // Both arms use all three waist joints as dynamics context.
        return (i!=1 && i!=2) || groupFresh(groups[3],now);
      }
    }
    return fresh(name,now); // Non-robot names remain useful in standalone consumers.
  }

  transport::JointState snapshot(std::int64_t now, bool grouped=true) const {
    transport::JointState result;
    result.header=header_;
    for (const auto& entry:samples_) {
      const bool valid=grouped?healthy(entry.first,now):fresh(entry.first,now);
      result.name.push_back(entry.first);
      result.position.push_back(valid?entry.second.position:NAN);
      result.velocity.push_back(valid?entry.second.velocity:NAN);
      result.effort.push_back(valid?entry.second.effort:NAN);
    }
    return result;
  }

  const std::unordered_map<std::string,Sample>& samples() const { return samples_; }

 private:
  static const std::array<std::vector<std::string>,8>& feedbackGroups() {
    static const std::array<std::vector<std::string>,8> groups{{
      {"Head1_Joint"},
      {"Larm1_Joint","Larm2_Joint","Larm3_Joint","Larm4_Joint","Larm5_Joint","Larm6_Joint","Larm7_Joint"},
      {"Rarm1_Joint","Rarm2_Joint","Rarm3_Joint","Rarm4_Joint","Rarm5_Joint","Rarm6_Joint","Rarm7_Joint"},
      {"Waist1_Joint","Waist2_Joint","Waist3_Joint"},
      {"LFSteer_Joint","RFSteer_Joint","RRSteer_Joint","LRSteer_Joint",
       "LFHub_Joint","RFHub_Joint","RRHub_Joint","LRHub_Joint"},
      {"Lgripper_Joint"},{"Rgripper_Joint"},{"Head2_Joint"}
    }};
    return groups;
  }
  bool groupFresh(const std::vector<std::string>& group, std::int64_t now) const {
    for (const auto& name:group) if (!fresh(name,now)) return false;
    return true;
  }
  std::int64_t timeout_ns_;
  transport::Header header_;
  std::unordered_map<std::string,Sample> samples_;
};

}  // namespace force_control
