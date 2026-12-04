#include "transport/ros/environment/realtime_reference.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>

using embodied_robot_deploy::ApplyRealtimeReferenceMessage;
using embodied_robot_deploy::RealtimeReferenceCache;
using embodied_robot_deploy::RealtimeReferenceOptions;
using embodied_robot_deploy::RealtimeReferenceRejection;

namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

bool contains(const embodied_robot_deploy::RealtimeReferenceUpdateResult& result,
              RealtimeReferenceRejection rejection)
{
    return std::find(result.rejections.begin(), result.rejections.end(), rejection) !=
           result.rejections.end();
}

}  // namespace

int main()
{
    const std::unordered_map<std::string, std::size_t> joints{{"joint_a", 0}, {"joint_b", 1}};
    RealtimeReferenceOptions options;
    options.map_frame_id = "map";
    options.max_xy_jump_m = 1.0;
    RealtimeReferenceCache cache;
    cache.joint_positions.resize(2);
    sensor_msgs::msg::JointState message;
    const rclcpp::Time first(1, 0, RCL_ROS_TIME);
    const rclcpp::Time second(2, 0, RCL_ROS_TIME);

    message.name = {"joint_a"};
    auto result = ApplyRealtimeReferenceMessage(message, joints, options, first, cache);
    require(!result.accepted && contains(result, RealtimeReferenceRejection::kMismatchedNameAndPositionCount),
            "mismatched fields must reject the entire message");
    require(!cache.has_valid_update && !cache.joint_positions[0], "rejection changed cache");

    // A bad field must not suppress valid fields in the same snapshot.
    message.name = {"joint_a", "joint_a", "joint_b", "unknown", "base_x"};
    message.position = {0.4, 0.8, std::numeric_limits<double>::quiet_NaN(), 1.0, 2.0};
    message.header.frame_id = "odom";
    result = ApplyRealtimeReferenceMessage(message, joints, options, first, cache);
    require(result.accepted && cache.joint_positions[0] == 0.4 && !cache.joint_positions[1] && !cache.base_x,
            "valid joint was not updated independently");
    require(contains(result, RealtimeReferenceRejection::kDuplicateName) &&
            contains(result, RealtimeReferenceRejection::kNonFiniteValue) &&
            contains(result, RealtimeReferenceRejection::kUnknownJoint) &&
            contains(result, RealtimeReferenceRejection::kInvalidBaseFrame), "missing field rejection");
    require(cache.has_valid_update && cache.last_valid_update == first, "valid update did not refresh timestamp");

    message.header.frame_id = "map";
    message.name = {"base_x", "base_y", "base_yaw"};
    message.position = {0.0, 0.0, 0.1};
    result = ApplyRealtimeReferenceMessage(message, joints, options, first, cache);
    require(result.accepted && cache.base_x == 0.0 && cache.base_y == 0.0, "initial base rejected");
    message.position = {1.0, 0.0, 0.2};
    result = ApplyRealtimeReferenceMessage(message, joints, options, second, cache);
    require(result.accepted && !contains(result, RealtimeReferenceRejection::kBaseXyJump) &&
            cache.base_x == 1.0, "jump equal to threshold rejected");

    message.name = {"base_x", "base_y", "base_yaw", "joint_b"};
    message.position = {3.0, 0.0, 0.3, 0.7};
    result = ApplyRealtimeReferenceMessage(message, joints, options, first, cache);
    require(result.accepted && contains(result, RealtimeReferenceRejection::kBaseXyJump) &&
            cache.base_x == 1.0 && cache.base_y == 0.0 && cache.base_yaw == 0.3 &&
            cache.joint_positions[1] == 0.7 && cache.last_valid_update == first,
            "XY jump must preserve XY while accepting other fields");

    message.name = {"base_x"};
    message.position = {10.0};
    result = ApplyRealtimeReferenceMessage(message, joints, options, second, cache);
    require(result.accepted && cache.base_x == 10.0, "single-axis update should bypass XY pair guard");

    message.name = {"unknown"};
    message.position = {1.0};
    result = ApplyRealtimeReferenceMessage(message, joints, options, first, cache);
    require(!result.accepted && cache.last_valid_update == second, "rejected update refreshed timestamp");
    return 0;
}
