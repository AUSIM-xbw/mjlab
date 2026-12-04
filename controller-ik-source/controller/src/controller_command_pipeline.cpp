#include "controller_command_pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

void ControllerCommandPipeline::configure(
    double upper_body_velocity_deadzone,
    bool gripper_mapping_enabled,
    double gripper_input_min,
    double gripper_input_max,
    double gripper_output_min,
    double gripper_output_max,
    std::atomic<double>* gripper_command_velocity,
    std::atomic<double>* gripper_command_effort) {
    upper_body_velocity_deadzone_ = upper_body_velocity_deadzone;
    gripper_mapping_enabled_ = gripper_mapping_enabled;
    gripper_input_min_ = gripper_input_min;
    gripper_input_max_ = gripper_input_max;
    gripper_output_min_ = gripper_output_min;
    gripper_output_max_ = gripper_output_max;
    gripper_command_velocity_ = gripper_command_velocity;
    gripper_command_effort_ = gripper_command_effort;
}

void ControllerCommandPipeline::configureModelXSteer(const ModelXSteerConfig& config) {
    model_x_steer_controller_.configure(config);
}

bool ControllerCommandPipeline::applyModelXSteer(
    sensor_msgs::msg::JointState& body_cmd,
    const FeedbackSnapshot& feedback,
    bool model_active) {
    return model_x_steer_controller_.apply(body_cmd, feedback, model_active);
}

void ControllerCommandPipeline::applyUpperBodyVelocityDeadzone(
    sensor_msgs::msg::JointState& body_cmd,
    const std::unordered_set<std::string>* excluded_joints) const {
    if (upper_body_velocity_deadzone_ <= 0.0) return;
    if (body_cmd.velocity.size() != body_cmd.name.size()) return;

    auto is_non_upper = [](const std::string& name) {
        for (const auto& joint : kSteerJointNames) {
            if (name == joint) return true;
        }
        for (const auto& joint : kHubJointNames) {
            if (name == joint) return true;
        }
        return std::find(kGripperJointNames.begin(), kGripperJointNames.end(), name) !=
               kGripperJointNames.end();
    };

    for (size_t i = 0; i < body_cmd.name.size(); ++i) {
        if (excluded_joints && excluded_joints->count(body_cmd.name[i])) continue;
        if (is_non_upper(body_cmd.name[i])) continue;
        const double velocity = body_cmd.velocity[i];
        if (!std::isfinite(velocity)) continue;
        if (std::fabs(velocity) < upper_body_velocity_deadzone_) {
            body_cmd.velocity[i] = 0.0;
        }
    }
}

void ControllerCommandPipeline::applyGripperPositionMapping(
    sensor_msgs::msg::JointState& body_cmd) const {
    if (!gripper_mapping_enabled_) return;

    const double input_span = gripper_input_max_ - gripper_input_min_;
    if (std::abs(input_span) < 1e-9) return;
    const double output_span = gripper_output_max_ - gripper_output_min_;
    const double velocity_scale = output_span / input_span;
    const double clamp_min = std::min(gripper_input_min_, gripper_input_max_);
    const double clamp_max = std::max(gripper_input_min_, gripper_input_max_);

    auto is_gripper = [](const std::string& name) {
        return std::find(kGripperJointNames.begin(), kGripperJointNames.end(), name) !=
               kGripperJointNames.end();
    };

    for (size_t i = 0; i < body_cmd.name.size(); ++i) {
        if (!is_gripper(body_cmd.name[i])) continue;
        if (i < body_cmd.position.size() && std::isfinite(body_cmd.position[i])) {
            const double normalized = std::clamp(body_cmd.position[i], clamp_min, clamp_max);
            const double ratio = (normalized - gripper_input_min_) / input_span;
            body_cmd.position[i] = gripper_output_min_ + ratio * output_span;
        }
        if (i < body_cmd.velocity.size() && std::isfinite(body_cmd.velocity[i])) {
            body_cmd.velocity[i] *= velocity_scale;
        }
    }
}

void ControllerCommandPipeline::fixGripperVelocityAndEffort(
    sensor_msgs::msg::JointState& body_cmd,
    const std::unordered_set<std::string>* excluded_joints) const {
    if (body_cmd.effort.size() < body_cmd.name.size()) {
        body_cmd.effort.resize(body_cmd.name.size(), 0.0);
    }

    const double gripper_velocity = gripper_command_velocity_
        ? gripper_command_velocity_->load(std::memory_order_relaxed) : 90.0;
    const double gripper_effort = gripper_command_effort_
        ? gripper_command_effort_->load(std::memory_order_relaxed) : 1.0;
    auto is_gripper = [](const std::string& name) {
        return std::find(kGripperJointNames.begin(), kGripperJointNames.end(), name) !=
               kGripperJointNames.end();
    };

    for (size_t i = 0; i < body_cmd.name.size(); ++i) {
        if (excluded_joints && excluded_joints->count(body_cmd.name[i])) continue;
        if (is_gripper(body_cmd.name[i])) {
            body_cmd.velocity[i] = gripper_velocity;
            body_cmd.effort[i] = gripper_effort;
        } else {
            body_cmd.effort[i] = 0.0;
        }
    }
}

void ControllerCommandPipeline::filterUnknownJoints(
    sensor_msgs::msg::JointState& body_cmd,
    const std::unordered_set<std::string>* allowed_joints) const {
    std::unordered_set<std::string> known_joints;
    for (const auto& name : kRequiredBodyJoints) known_joints.insert(name);
    for (const auto& name : kSteerJointNames) known_joints.insert(name);
    for (const auto& name : kHubJointNames) known_joints.insert(name);

    std::vector<std::string> filtered_names;
    std::vector<double> filtered_positions;
    std::vector<double> filtered_velocities;
    std::vector<double> filtered_efforts;
    filtered_names.reserve(body_cmd.name.size());
    filtered_positions.reserve(body_cmd.position.size());
    filtered_velocities.reserve(body_cmd.velocity.size());
    filtered_efforts.reserve(body_cmd.effort.size());

    for (size_t i = 0; i < body_cmd.name.size(); ++i) {
        if (!known_joints.count(body_cmd.name[i]) ||
            (allowed_joints && !allowed_joints->count(body_cmd.name[i]))) continue;
        filtered_names.push_back(body_cmd.name[i]);
        if (i < body_cmd.position.size()) filtered_positions.push_back(body_cmd.position[i]);
        if (i < body_cmd.velocity.size()) filtered_velocities.push_back(body_cmd.velocity[i]);
        if (i < body_cmd.effort.size()) filtered_efforts.push_back(body_cmd.effort[i]);
    }

    body_cmd.name = std::move(filtered_names);
    body_cmd.position = std::move(filtered_positions);
    body_cmd.velocity = std::move(filtered_velocities);
    body_cmd.effort = std::move(filtered_efforts);
}

void ControllerCommandPipeline::sortForPublish(
    sensor_msgs::msg::JointState& body_cmd) {
    if (body_cmd.name.empty()) return;

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const size_t missing = std::numeric_limits<size_t>::max();
    static const auto canonical_rank = [] {
        std::unordered_map<std::string, size_t> result;
        result.reserve(kBodyCmdPublishJointOrder.size());
        for (size_t index = 0; index < kBodyCmdPublishJointOrder.size(); ++index) {
            result.emplace(kBodyCmdPublishJointOrder[index], index);
        }
        return result;
    }();

    auto& order = publish_order_scratch_;
    order.clear();
    order.reserve(body_cmd.name.size());
    auto& source_by_rank = publish_source_by_rank_scratch_;
    source_by_rank.assign(kBodyCmdPublishJointOrder.size(), missing);
    for (size_t index = 0; index < body_cmd.name.size(); ++index) {
        const auto rank = canonical_rank.find(body_cmd.name[index]);
        if (rank != canonical_rank.end()) {
            if (source_by_rank[rank->second] == missing) {
                source_by_rank[rank->second] = index;
            }
            continue;
        }
        const auto duplicate = std::find_if(
            order.begin(), order.end(), [&](size_t emitted_index) {
                return body_cmd.name[emitted_index] == body_cmd.name[index];
            });
        if (duplicate == order.end()) order.push_back(index);
    }
    const size_t unknown_count = order.size();
    order.reserve(body_cmd.name.size());
    for (size_t rank = 0; rank < source_by_rank.size(); ++rank) {
        if (source_by_rank[rank] != missing) {
            order.push_back(source_by_rank[rank]);
        }
    }
    std::rotate(order.begin(), order.begin() + unknown_count, order.end());

    auto& sorted = publish_sort_scratch_;
    sorted.header = body_cmd.header;
    sorted.name.clear();
    sorted.position.clear();
    sorted.velocity.clear();
    sorted.effort.clear();
    sorted.name.reserve(body_cmd.name.size());
    sorted.position.reserve(body_cmd.name.size());
    sorted.velocity.reserve(body_cmd.name.size());
    sorted.effort.reserve(body_cmd.name.size());
    for (const size_t index : order) {
        sorted.name.push_back(std::move(body_cmd.name[index]));
        sorted.position.push_back(index < body_cmd.position.size()
            ? body_cmd.position[index] : nan);
        sorted.velocity.push_back(index < body_cmd.velocity.size()
            ? body_cmd.velocity[index] : nan);
        sorted.effort.push_back(index < body_cmd.effort.size()
            ? body_cmd.effort[index] : nan);
    }
    std::swap(body_cmd, sorted);
}
