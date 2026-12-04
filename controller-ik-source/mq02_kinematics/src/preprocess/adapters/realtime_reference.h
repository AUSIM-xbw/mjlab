#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <rclcpp/time.hpp>


namespace embodied_robot_deploy {

struct RealtimeReferenceCache {
    std::vector<std::optional<double>> joint_positions;
    std::optional<double> base_x;
    std::optional<double> base_y;
    std::optional<double> base_yaw;
    rclcpp::Time last_valid_update{0, 0, RCL_ROS_TIME};
    bool has_valid_update = false;
};

struct RealtimeReferenceOptions {
    std::string map_frame_id;
    bool require_map_frame = true;
    double max_xy_jump_m = 0.0;
};

enum class RealtimeReferenceRejection {
    kMismatchedNameAndPositionCount,
    kInvalidBaseFrame,
    kDuplicateName,
    kNonFiniteValue,
    kUnknownJoint,
    kBaseXyJump,
};

struct RealtimeReferenceUpdateResult {
    bool accepted = false;
    std::vector<RealtimeReferenceRejection> rejections;
};

// Valid fields update the cache independently. Rejected fields leave their previous
// cache entries unchanged; a message with at least one valid field refreshes the
// whole runtime-reference snapshot.
struct ReferenceSample {
    std::vector<std::string> name;
    std::vector<double> position;
    std::string frame_id;
};
RealtimeReferenceUpdateResult ApplyRealtimeReferenceSample(
    const ReferenceSample& message,
    const std::unordered_map<std::string, std::size_t>& active_joint_index_by_name,
    const RealtimeReferenceOptions& options,
    const rclcpp::Time& receive_time,
    RealtimeReferenceCache& cache);

}  // namespace embodied_robot_deploy
