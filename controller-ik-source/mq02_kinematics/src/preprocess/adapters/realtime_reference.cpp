#include "preprocess/adapters/realtime_reference.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <utility>

#include <Eigen/Dense>

namespace embodied_robot_deploy {

RealtimeReferenceUpdateResult ApplyRealtimeReferenceSample(
    const ReferenceSample& message,
    const std::unordered_map<std::string, std::size_t>& active_joint_index_by_name,
    const RealtimeReferenceOptions& options,
    const rclcpp::Time& receive_time,
    RealtimeReferenceCache& cache)
{
    RealtimeReferenceUpdateResult result;
    if (message.name.size() != message.position.size()) {
        result.rejections.push_back(
            RealtimeReferenceRejection::kMismatchedNameAndPositionCount);
        return result;
    }

    const auto is_base_name = [](const std::string& name) {
        return name == "base_x" || name == "base_y" || name == "base_yaw";
    };
    const bool has_base_field = std::any_of(
        message.name.begin(), message.name.end(), is_base_name);
    const bool valid_base_frame =
        !has_base_field || !options.require_map_frame || message.frame_id == options.map_frame_id;

    std::unordered_set<std::string> names_seen;
    std::vector<std::pair<std::size_t, double>> joint_updates;
    std::optional<double> base_x;
    std::optional<double> base_y;
    std::optional<double> base_yaw;

    for (std::size_t i = 0; i < message.name.size(); ++i) {
        const std::string& name = message.name[i];
        const double value = message.position[i];
        if (!names_seen.emplace(name).second) {
            result.rejections.push_back(RealtimeReferenceRejection::kDuplicateName);
            continue;
        }
        if (!std::isfinite(value)) {
            result.rejections.push_back(RealtimeReferenceRejection::kNonFiniteValue);
            continue;
        }
        if (is_base_name(name)) {
            if (!valid_base_frame) {
                result.rejections.push_back(RealtimeReferenceRejection::kInvalidBaseFrame);
            } else if (name == "base_x") {
                base_x = value;
            } else if (name == "base_y") {
                base_y = value;
            } else {
                base_yaw = value;
            }
            continue;
        }
        const auto joint = active_joint_index_by_name.find(name);
        if (joint == active_joint_index_by_name.end()) {
            result.rejections.push_back(RealtimeReferenceRejection::kUnknownJoint);
            continue;
        }
        joint_updates.emplace_back(joint->second, value);
    }

    if (options.max_xy_jump_m > 0.0 && base_x && base_y && cache.base_x && cache.base_y) {
        const Eigen::Vector2d jump(*base_x - *cache.base_x, *base_y - *cache.base_y);
        if (jump.norm() > options.max_xy_jump_m) {
            base_x.reset();
            base_y.reset();
            result.rejections.push_back(RealtimeReferenceRejection::kBaseXyJump);
        }
    }

    for (const auto& [index, value] : joint_updates) {
        cache.joint_positions[index] = value;
    }
    if (base_x) cache.base_x = base_x;
    if (base_y) cache.base_y = base_y;
    if (base_yaw) cache.base_yaw = base_yaw;

    result.accepted = !joint_updates.empty() || base_x.has_value() || base_y.has_value() ||
        base_yaw.has_value();
    if (result.accepted) {
        cache.last_valid_update = receive_time;
        cache.has_valid_update = true;
    }
    return result;
}

}  // namespace embodied_robot_deploy
