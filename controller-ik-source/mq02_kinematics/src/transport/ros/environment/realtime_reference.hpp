#pragma once
#include "preprocess/adapters/realtime_reference.h"
#include <sensor_msgs/msg/joint_state.hpp>
namespace embodied_robot_deploy {
RealtimeReferenceUpdateResult ApplyRealtimeReferenceMessage(
    const sensor_msgs::msg::JointState& message,
    const std::unordered_map<std::string, std::size_t>& indices,
    const RealtimeReferenceOptions& options, const rclcpp::Time& received,
    RealtimeReferenceCache& cache);
}
