#include "mpc_common.h"

#include <algorithm>

std::optional<std::pair<double, double>> applyPositionLimitDeltas(
    double urdf_min,
    double urdf_max,
    double delta_lower,
    double delta_upper)
{
    if (!std::isfinite(urdf_min) || !std::isfinite(urdf_max) ||
        !std::isfinite(delta_lower) || !std::isfinite(delta_upper) ||
        urdf_min > urdf_max) {
        return std::nullopt;
    }
    const double comm_proxy_min = urdf_min + delta_lower;
    const double comm_proxy_max = urdf_max - delta_upper;
    if (!std::isfinite(comm_proxy_min) || !std::isfinite(comm_proxy_max) ||
        comm_proxy_min > comm_proxy_max) {
        return std::nullopt;
    }
    return std::make_pair(comm_proxy_min, comm_proxy_max);
}

std::optional<std::pair<double, double>> intersectPositionLimits(
    double comm_proxy_min,
    double comm_proxy_max,
    double mpc_min,
    double mpc_max)
{
    if (!std::isfinite(comm_proxy_min) || !std::isfinite(comm_proxy_max) ||
        !std::isfinite(mpc_min) || !std::isfinite(mpc_max) ||
        comm_proxy_min > comm_proxy_max || mpc_min > mpc_max) {
        return std::nullopt;
    }
    const double effective_min = std::max(comm_proxy_min, mpc_min);
    const double effective_max = std::min(comm_proxy_max, mpc_max);
    if (effective_min > effective_max) return std::nullopt;
    return std::make_pair(effective_min, effective_max);
}

const std::vector<std::string> kRequiredBodyJoints = {
    "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
    "Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint", "Larm5_Joint", "Larm6_Joint", "Larm7_Joint",
    "Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint", "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint",
    "Lgripper_Joint", "Rgripper_Joint",
    "Head1_Joint", "Head2_Joint"
};

const std::array<std::string, 3> kUpstreamChassisJointNames = {
    "base_x_joint", "base_y_joint", "base_yaw_joint"
};

const std::array<std::string, 2> kGripperJointNames = {
    "Lgripper_Joint", "Rgripper_Joint"
};

const std::array<std::string, 4> kSteerJointNames = {
    "LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint", "LRSteer_Joint"
};
const std::array<std::string, 4> kHubJointNames = {
    "LFHub_Joint", "RFHub_Joint", "RRHub_Joint", "LRHub_Joint"
};

const std::vector<std::string> kBodyCmdPublishJointOrder = {
    "Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint",
    "Larm5_Joint", "Larm6_Joint", "Larm7_Joint", "Lgripper_Joint",
    "Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint",
    "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint", "Rgripper_Joint",
    "LFSteer_Joint", "LFHub_Joint", "RFSteer_Joint", "RFHub_Joint",
    "RRSteer_Joint", "RRHub_Joint", "LRSteer_Joint", "LRHub_Joint",
    "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
    "Head1_Joint", "Head2_Joint"
};

const std::vector<std::string> kWbCanonicalJointOrder = {
    "base_x_joint", "base_y_joint", "base_yaw_joint",
    "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
    "Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint", "Larm5_Joint", "Larm6_Joint", "Larm7_Joint",
    "Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint", "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint",
    "Lgripper_Joint", "Rgripper_Joint",
    "Head1_Joint", "Head2_Joint"
};

double pointTimeSec(const trajectory_msgs::msg::JointTrajectoryPoint& point) {
    return point.time_from_start.sec + point.time_from_start.nanosec * 1e-9;
}

double normalizeAngle(double angle) {
    return std::atan2(std::sin(angle), std::cos(angle));
}

void holdChassisAtMeasuredSteer(
    sensor_msgs::msg::JointState& body_cmd,
    const std::unordered_map<std::string, size_t>& body_index,
    const std::unordered_map<std::string, double>& body_state_pos_map,
    std::array<double, 4>& last_steer_position_rad,
    std::array<double, 4>& last_steer_position_error_rad) {
    for (size_t i = 0; i < kSteerJointNames.size(); ++i) {
        const auto steer_it = body_index.find(kSteerJointNames[i]);
        const auto hub_it = body_index.find(kHubJointNames[i]);
        if (steer_it == body_index.end() || hub_it == body_index.end()) continue;

        double hold_position = last_steer_position_rad[i];
        const auto feedback_it = body_state_pos_map.find(kSteerJointNames[i]);
        if (feedback_it != body_state_pos_map.end() && std::isfinite(feedback_it->second)) {
            hold_position = feedback_it->second;
        }

        body_cmd.position[steer_it->second] = hold_position;
        body_cmd.velocity[steer_it->second] = 0.0;
        body_cmd.position[hub_it->second] = 0.0;
        body_cmd.velocity[hub_it->second] = 0.0;

        last_steer_position_rad[i] = hold_position;
        last_steer_position_error_rad[i] = 0.0;
    }
}

const char* workChainStateName(WorkChainState s) {
    switch (s) {
        case WorkChainState::IDLE:       return "IDLE";
        case WorkChainState::DDR_ACTIVE: return "DDR_ACTIVE";
        case WorkChainState::WB_ACTIVE:  return "WB_ACTIVE";
        case WorkChainState::VISERVO_ACTIVE: return "VISERVO_ACTIVE";
    }
    return "UNKNOWN";
}
