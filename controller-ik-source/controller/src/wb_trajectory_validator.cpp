#include "wb_trajectory_validator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace {
constexpr int64_t kSecondNs = 1000000000LL;
constexpr int64_t kMaxRelativeNs =
    int64_t(std::numeric_limits<int32_t>::max()) * kSecondNs + kSecondNs - 1;

int64_t pointNanoseconds(const trajectory_msgs::msg::JointTrajectoryPoint& point) {
    return int64_t(point.time_from_start.sec) * kSecondNs + point.time_from_start.nanosec;
}

bool trustedPointTimes(const trajectory_msgs::msg::JointTrajectory& trajectory,
                       int64_t min_interval, int64_t max_interval,
                       std::vector<int64_t>& relative, const char*& reason, size_t& bad_point) {
    const int64_t origin = pointNanoseconds(trajectory.points.front());
    int64_t previous = origin;
    for (size_t i = 0; i < trajectory.points.size(); ++i) {
        bad_point = i;
        const auto& point = trajectory.points[i];
        if (point.time_from_start.nanosec >= kSecondNs) {
            reason = "noncanonical_nanoseconds";
            return false;
        }
        const int64_t current = pointNanoseconds(point);
        if (i > 0) {
            if (current <= previous) {
                reason = "duplicate_or_reversed_time";
                return false;
            }
            const int64_t interval = current - previous;
            if (interval < min_interval || interval > max_interval) {
                reason = "interval_out_of_range";
                return false;
            }
        }
        if (current - origin > kMaxRelativeNs) {
            reason = "relative_time_overflow";
            return false;
        }
        relative[i] = current - origin;
        previous = current;
    }
    return true;
}

bool fixedPointTimes(size_t count, double dt, std::vector<int64_t>& relative) {
    // First upstream position is one fixed sampling period in the future.
    // Round absolute indices to avoid accumulating nanosecond rounding error.
    const long double period_ns = static_cast<long double>(dt) * kSecondNs;
    if (period_ns * count > kMaxRelativeNs) return false;
    for (size_t i = 0; i < count; ++i)
        relative[i] = std::llround(period_ns * (i + 1));
    return true;
}
} // namespace

bool WbTrajectoryValidator::clampInputPositions(
    trajectory_msgs::msg::JointTrajectory& trajectory) {
    if (!params_.callback_use_comm_proxy_position_limits) return true;
    // Validate the entire packet before changing any value. NaN is an ownership
    // (or calibration) sentinel, not a position target. Unknown metadata and
    // chassis columns retain their existing downstream validation semantics.
    for (const auto& point : trajectory.points) {
        if (point.positions.size() != trajectory.joint_names.size()) {
            RCLCPP_ERROR(logger_, "[WB input reject] position size mismatch before comm_proxy clamp");
            return false;
        }
        for (size_t j = 0; j < trajectory.joint_names.size(); ++j) {
            const auto& name = trajectory.joint_names[j];
            if (std::find(kRequiredBodyJoints.begin(), kRequiredBodyJoints.end(), name)
                == kRequiredBodyJoints.end() || std::isnan(point.positions[j])) continue;
            const auto limit = params_.callback_comm_proxy_position_limit_map.find(name);
            if (limit == params_.callback_comm_proxy_position_limit_map.end()) continue;
            if (!std::isfinite(point.positions[j]) ||
                !std::isfinite(limit->second.first) || !std::isfinite(limit->second.second) ||
                limit->second.first > limit->second.second) {
                RCLCPP_ERROR(logger_,
                    "[WB input reject] nonfinite position or missing/invalid comm_proxy limit for '%s'",
                    name.c_str());
                return false;
            }
        }
    }
    size_t count = 0;
    for (auto& point : trajectory.points) {
        for (size_t j = 0; j < trajectory.joint_names.size(); ++j) {
            const auto& name = trajectory.joint_names[j];
            if (std::find(kRequiredBodyJoints.begin(), kRequiredBodyJoints.end(), name)
                == kRequiredBodyJoints.end() || !std::isfinite(point.positions[j])) continue;
            const auto limit_it = params_.callback_comm_proxy_position_limit_map.find(name);
            if (limit_it == params_.callback_comm_proxy_position_limit_map.end()) continue;
            const auto& limit = limit_it->second;
            const double clamped = std::clamp(point.positions[j], limit.first, limit.second);
            count += clamped != point.positions[j];
            point.positions[j] = clamped;
        }
    }
    if (count) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000,
            "[WB input] comm_proxy position clamped before dispatch: %zu element(s)", count);
    }
    return true;
}

WbTrajectoryValidator::WbTrajectoryValidator(
    const WbParams& params,
    rclcpp::Clock::SharedPtr clock,
    rclcpp::Logger logger,
    const WbRelativeFrame* relative_frame,
    bool new_jerk_time_semantics)
    : params_(params), clock_(std::move(clock)), logger_(logger),
      relative_frame_(relative_frame),
      new_jerk_time_semantics_(new_jerk_time_semantics) {
    if (!new_jerk_time_semantics_) return;
    const double dt = params_.jerk_default_point_dt_sec;
    const double lo = params_.jerk_min_point_dt_sec;
    const double hi = params_.jerk_max_point_dt_sec;
    if (!std::isfinite(dt) || !std::isfinite(lo) || !std::isfinite(hi) ||
        lo < 1e-9 || lo > hi || dt < lo || dt > hi ||
        hi > std::numeric_limits<int32_t>::max() ||
        static_cast<long double>(dt) * kSecondNs * (std::max(1, params_.wb_T) - 1) > kMaxRelativeNs)
        throw std::invalid_argument("invalid WB jerk point-time policy parameters");
    RCLCPP_INFO(logger_, "[WB jerk time] source=%s default_dt=%.9f interval_range=[%.6f, %.6f] sec",
        params_.jerk_use_trajectory_time_intervals ? "trajectory_with_fallback" : "fixed_period",
        dt, lo, hi);
}

void WbTrajectoryValidator::preprocess(
    const trajectory_msgs::msg::JointTrajectory::SharedPtr& msg,
    std::shared_ptr<geometry_msgs::msg::Twist>& rm_ctrl_cmd_vel) {
    rm_ctrl_cmd_vel.reset();
    if (!msg->joint_names.empty() && !msg->points.empty()) {
        auto find_joint = [&](const std::string& joint_name) {
            return std::find(msg->joint_names.begin(), msg->joint_names.end(), joint_name);
        };
        const bool has_any_base =
            find_joint("base_x_joint") != msg->joint_names.end() ||
            find_joint("base_y_joint") != msg->joint_names.end() ||
            find_joint("base_yaw_joint") != msg->joint_names.end();
        const auto rm_x_it = find_joint("rm_ctrn_cmd_vel_x");
        const auto rm_y_it = find_joint("rm_ctrn_cmd_vel_y");
        const auto rm_yaw_it = find_joint("rm_ctrn_cmd_vel_yaw");
        const bool has_all_rm =
            rm_x_it != msg->joint_names.end() &&
            rm_y_it != msg->joint_names.end() &&
            rm_yaw_it != msg->joint_names.end();

        if (!has_any_base && has_all_rm) {
            const auto& first = msg->points.front();
            const size_t last_rm = std::max({
                static_cast<size_t>(std::distance(msg->joint_names.begin(), rm_x_it)),
                static_cast<size_t>(std::distance(msg->joint_names.begin(), rm_y_it)),
                static_cast<size_t>(std::distance(msg->joint_names.begin(), rm_yaw_it))});
            if (new_jerk_time_semantics_ ? first.velocities.size() > last_rm
                                         : first.velocities.size() == msg->joint_names.size()) {
                const size_t ix = static_cast<size_t>(
                    std::distance(msg->joint_names.begin(), rm_x_it));
                const size_t iy = static_cast<size_t>(
                    std::distance(msg->joint_names.begin(), rm_y_it));
                const size_t iyaw = static_cast<size_t>(
                    std::distance(msg->joint_names.begin(), rm_yaw_it));
                const double vx = first.velocities[ix];
                const double vy = first.velocities[iy];
                const double wz = first.velocities[iyaw];
                if (std::isfinite(vx) && std::isfinite(vy) && std::isfinite(wz)) {
                    rm_ctrl_cmd_vel = std::make_shared<geometry_msgs::msg::Twist>();
                    rm_ctrl_cmd_vel->linear.x = vx;
                    rm_ctrl_cmd_vel->linear.y = vy;
                    rm_ctrl_cmd_vel->angular.z = wz;
                    RCLCPP_INFO_THROTTLE(logger_, *clock_, 5000,
                        "[WB callback] rm_ctrl_cmd_vel enabled: vx=%.6f vy=%.6f wz=%.6f",
                        vx, vy, wz);
                } else {
                    RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000,
                        "[WB callback] rm_ctrl_cmd_vel disabled: non-finite first-point velocity.");
                }
            } else {
                RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000,
                    "[WB callback] rm_ctrl_cmd_vel disabled: first point velocity size=%zu, joint_names size=%zu.",
                    first.velocities.size(), msg->joint_names.size());
            }
        }
    }

    if (!new_jerk_time_semantics_ && params_.wb_immediate_control_enabled &&
        params_.wb_traj_lookahead_points > 0 &&
        !msg->points.empty()) {
        const auto original_first_time = msg->points.front().time_from_start;
        const size_t trim_idx = std::min(
            static_cast<size_t>(params_.wb_traj_lookahead_points),
            msg->points.size() - 1);
        if (trim_idx > 0) {
            msg->points.erase(
                msg->points.begin(),
                msg->points.begin() + static_cast<long>(trim_idx));
            msg->points.front().time_from_start = original_first_time;
            RCLCPP_INFO(logger_,
                "[WB callback] immediate_control trimmed trajectory: lookahead_points=%d kept_points=%zu.",
                params_.wb_traj_lookahead_points, msg->points.size());
        }
    }

    if (msg->points.size() == 1) {
        if (new_jerk_time_semantics_ && params_.jerk_use_trajectory_time_intervals &&
            msg->points.front().time_from_start.nanosec >= kSecondNs)
            RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000,
                "[WB jerk time] single-point noncanonical time ignored; expanding with default_dt=%.9f",
                params_.jerk_default_point_dt_sec);
        const auto base_point = msg->points.front();
        const double base_t = new_jerk_time_semantics_ ? 0.0 : pointTimeSec(base_point);
        const int total = std::max(1, params_.wb_T);
        msg->points.reserve(static_cast<size_t>(total));
        for (int k = 1; k < total; ++k) {
            trajectory_msgs::msg::JointTrajectoryPoint point = base_point;
            if (new_jerk_time_semantics_) {
                const int64_t t = std::llround(static_cast<long double>(k) *
                    params_.jerk_default_point_dt_sec * kSecondNs);
                point.time_from_start.sec = static_cast<int32_t>(t/1000000000LL);
                point.time_from_start.nanosec = static_cast<uint32_t>(t%1000000000LL);
            } else {
                const double t = base_t + static_cast<double>(k) * params_.wb_dt;
                point.time_from_start.sec = static_cast<int32_t>(t);
                point.time_from_start.nanosec = static_cast<uint32_t>(
                    (t - static_cast<double>(point.time_from_start.sec)) * 1e9);
            }
            msg->points.push_back(std::move(point));
        }
        if (new_jerk_time_semantics_) msg->points.front().time_from_start = {};
        RCLCPP_INFO(logger_,
            "[WB callback] single-point trajectory expanded to %zu points (point_dt=%.9f).",
            msg->points.size(), new_jerk_time_semantics_ ? params_.jerk_default_point_dt_sec : params_.wb_dt);
    }
}

bool WbTrajectoryValidator::normalize(
    const trajectory_msgs::msg::JointTrajectory::SharedPtr& msg,
    const std::shared_ptr<geometry_msgs::msg::Twist>& rm_ctrl_cmd_vel,
    WbTrajectoryValidationResult& result) {
    if (msg->joint_names.empty()) {
        RCLCPP_WARN(logger_, "[WB callback reject] joint_names empty.");
        return false;
    }
    if (msg->points.empty()) {
        RCLCPP_WARN(logger_, "[WB callback reject] points empty.");
        return false;
    }
    const size_t input_joint_num = msg->joint_names.size();
    std::vector<int64_t> normalized_times;
    const char* time_fallback_reason = nullptr;
    size_t bad_time_point = 0;
    if (new_jerk_time_semantics_) {
        std::unordered_set<std::string> unique;
        for (const auto& name : msg->joint_names)
            if (!unique.insert(name).second) {
                RCLCPP_WARN(logger_, "[WB callback reject] duplicate joint name: %s", name.c_str());
                return false;
            }
        normalized_times.resize(msg->points.size());
        const bool trusted = params_.jerk_use_trajectory_time_intervals &&
            trustedPointTimes(*msg, std::llround(params_.jerk_min_point_dt_sec * kSecondNs),
                std::llround(params_.jerk_max_point_dt_sec * kSecondNs), normalized_times,
                time_fallback_reason, bad_time_point);
        if (!trusted && !fixedPointTimes(msg->points.size(), params_.jerk_default_point_dt_sec,
                                         normalized_times)) {
            RCLCPP_WARN(logger_, "[WB callback reject] default point-time axis exceeds ROS duration range");
            return false;
        }
    }
    for (size_t i = 0; i < msg->points.size(); ++i) {
        if (msg->points[i].positions.size() != input_joint_num) {
            RCLCPP_WARN(logger_,
                "[WB callback reject] point[%zu].positions size=%zu, joint_names size=%zu.",
                i, msg->points[i].positions.size(), input_joint_num);
            return false;
        }
        if (!new_jerk_time_semantics_ && !msg->points[i].velocities.empty() &&
            msg->points[i].velocities.size() != input_joint_num) {
            RCLCPP_WARN(logger_,
                "[WB callback reject] point[%zu].velocities size mismatch.", i);
            return false;
        }
    }

    trajectory_msgs::msg::JointTrajectory normalized_traj;
    if (new_jerk_time_semantics_) {
        normalized_traj.header = msg->header;
        normalized_traj.joint_names = msg->joint_names;
        normalized_traj.points.resize(msg->points.size());
        for (size_t i=0; i<msg->points.size(); ++i) {
            normalized_traj.points[i].positions = msg->points[i].positions;
            auto& stamp = normalized_traj.points[i].time_from_start;
            stamp.sec = static_cast<int32_t>(normalized_times[i] / kSecondNs);
            stamp.nanosec = static_cast<uint32_t>(normalized_times[i] % kSecondNs);
        }
    } else normalized_traj = *msg;
    const bool has_base_x = std::find(
        normalized_traj.joint_names.begin(), normalized_traj.joint_names.end(),
        "base_x_joint") != normalized_traj.joint_names.end();
    const bool has_base_y = std::find(
        normalized_traj.joint_names.begin(), normalized_traj.joint_names.end(),
        "base_y_joint") != normalized_traj.joint_names.end();
    const bool has_base_yaw = std::find(
        normalized_traj.joint_names.begin(), normalized_traj.joint_names.end(),
        "base_yaw_joint") != normalized_traj.joint_names.end();
    const bool has_any_base = has_base_x || has_base_y || has_base_yaw;
    const bool has_base_all = has_base_x && has_base_y && has_base_yaw;
    if (has_any_base && !has_base_all) {
        std::vector<size_t> base_indices;
        for (size_t i = 0; i < normalized_traj.joint_names.size(); ++i) {
            const auto& joint_name = normalized_traj.joint_names[i];
            if (std::find(kUpstreamChassisJointNames.begin(),
                          kUpstreamChassisJointNames.end(),
                          joint_name) != kUpstreamChassisJointNames.end()) {
                base_indices.push_back(i);
            }
        }
        std::sort(base_indices.begin(), base_indices.end(), std::greater<size_t>());
        auto erase_at = [](std::vector<double>& values, size_t index) {
            if (index < values.size()) {
                values.erase(values.begin() + static_cast<long>(index));
            }
        };
        for (size_t index : base_indices) {
            normalized_traj.joint_names.erase(
                normalized_traj.joint_names.begin() + static_cast<long>(index));
            for (auto& point : normalized_traj.points) {
                erase_at(point.positions, index);
                erase_at(point.velocities, index);
                erase_at(point.accelerations, index);
            }
        }
        RCLCPP_WARN(logger_,
            "[WB callback] stripped incomplete base joints (has_base_x=%d has_base_y=%d has_base_yaw=%d); chassis will not participate in OSQP.",
            static_cast<int>(has_base_x), static_cast<int>(has_base_y),
            static_cast<int>(has_base_yaw));
    }

    {
        std::unordered_map<std::string, size_t> source_indices;
        for (size_t i = 0; i < normalized_traj.joint_names.size(); ++i) {
            source_indices[normalized_traj.joint_names[i]] = i;
        }
        std::vector<std::string> new_names;
        std::vector<size_t> selected_indices;
        new_names.reserve(normalized_traj.joint_names.size());
        selected_indices.reserve(normalized_traj.joint_names.size());
        std::vector<std::string> nan_dropped;
        for (const auto& joint_name : kWbCanonicalJointOrder) {
            const auto it = source_indices.find(joint_name);
            if (it == source_indices.end()) continue;
            const size_t source_index = it->second;
            bool has_nan = false;
            for (const auto& point : normalized_traj.points) {
                if (source_index < point.positions.size() &&
                    !std::isfinite(point.positions[source_index])) {
                    has_nan = true;
                    break;
                }
                if (source_index < point.velocities.size() &&
                    !std::isfinite(point.velocities[source_index])) {
                    has_nan = true;
                    break;
                }
            }
            if (has_nan) {
                nan_dropped.push_back(joint_name);
                continue;
            }
            new_names.push_back(joint_name);
            selected_indices.push_back(source_index);
        }
        if (!nan_dropped.empty()) {
            std::string list;
            for (const auto& name : nan_dropped) {
                if (!list.empty()) list += ", ";
                list += name;
            }
            RCLCPP_WARN(logger_,
                "[WB callback] %zu joint(s) dropped due to NaN in pos/vel: [%s]",
                nan_dropped.size(), list.c_str());
        }
        const size_t dropped = normalized_traj.joint_names.size() - new_names.size();
        if (dropped > 0) {
            RCLCPP_WARN(logger_,
                "[WB callback] dropped %zu joint(s) not in canonical order during re-sort.",
                dropped);
        }
        normalized_traj.joint_names = std::move(new_names);
        for (auto& point : normalized_traj.points) {
            std::vector<double> positions;
            std::vector<double> velocities;
            std::vector<double> accelerations;
            positions.reserve(selected_indices.size());
            if (!point.velocities.empty()) velocities.reserve(selected_indices.size());
            if (!point.accelerations.empty()) accelerations.reserve(selected_indices.size());
            for (size_t source_index : selected_indices) {
                positions.push_back(source_index < point.positions.size()
                    ? point.positions[source_index] : 0.0);
                if (!point.velocities.empty()) {
                    velocities.push_back(source_index < point.velocities.size()
                        ? point.velocities[source_index] : 0.0);
                }
                if (!point.accelerations.empty()) {
                    accelerations.push_back(source_index < point.accelerations.size()
                        ? point.accelerations[source_index] : 0.0);
                }
            }
            point.positions = std::move(positions);
            point.velocities = std::move(velocities);
            point.accelerations = std::move(accelerations);
        }
    }

    const size_t joint_num = normalized_traj.joint_names.size();
    if (joint_num == 0) {
        RCLCPP_WARN(logger_,
            "[WB callback reject] all joints dropped after normalization (NaN/unknown), reject trajectory.");
        return false;
    }

    enum class ClampKind { Position, Velocity, Acceleration };
    struct ClampEvent {
        ClampKind kind{ClampKind::Position};
        size_t point_index{0};
        std::string joint;
        double raw{0.0};
        double clamped{0.0};
        double lower{0.0};
        double upper{0.0};
    };
    std::vector<ClampEvent> clamp_events;
    for (size_t i = 0; i < normalized_traj.points.size(); ++i) {
        auto& point = normalized_traj.points[i];
        if (point.positions.size() != joint_num) {
            RCLCPP_ERROR(logger_,
                "[WB callback reject] normalized point[%zu].positions size=%zu mismatch joint_names size=%zu.",
                i, point.positions.size(), joint_num);
            return false;
        }
        if (!point.velocities.empty() && point.velocities.size() != joint_num) {
            RCLCPP_ERROR(logger_,
                "[WB callback reject] normalized point[%zu].velocities size=%zu mismatch joint_names size=%zu.",
                i, point.velocities.size(), joint_num);
            return false;
        }
        if (!point.accelerations.empty() && point.accelerations.size() != joint_num) {
            RCLCPP_ERROR(logger_,
                "[WB callback reject] normalized point[%zu].accelerations size=%zu mismatch joint_names size=%zu.",
                i, point.accelerations.size(), joint_num);
            return false;
        }
        for (size_t j = 0; j < joint_num; ++j) {
            const auto& joint_name = normalized_traj.joint_names[j];
            if (std::find(kUpstreamChassisJointNames.begin(),
                          kUpstreamChassisJointNames.end(),
                          joint_name) != kUpstreamChassisJointNames.end()) {
                continue;
            }
            const auto limit_it = params_.body_joint_limit_map.find(joint_name);
            if (limit_it == params_.body_joint_limit_map.end()) {
                RCLCPP_ERROR(logger_,
                    "[WB callback reject] joint '%s' not found in body_joint_limit_map_, reject trajectory.",
                    joint_name.c_str());
                return false;
            }
            const auto& limit = limit_it->second;
            double position_min = limit.q_min;
            double position_max = limit.q_max;
            if (params_.callback_use_comm_proxy_position_limits) {
                const auto callback_limit_it =
                    params_.callback_comm_proxy_position_limit_map.find(joint_name);
                if (callback_limit_it !=
                    params_.callback_comm_proxy_position_limit_map.end()) {
                    position_min = callback_limit_it->second.first;
                    position_max = callback_limit_it->second.second;
                }
            }
            const double position = point.positions[j];
            if (position < position_min || position > position_max) {
                const double clamped = std::clamp(position, position_min, position_max);
                point.positions[j] = clamped;
                clamp_events.push_back({
                    ClampKind::Position, i, joint_name, position, clamped,
                    position_min, position_max});
            }
            if (!point.velocities.empty()) {
                const double velocity = point.velocities[j];
                const double maximum = std::max(1e-9, limit.dq_max);
                if (std::fabs(velocity) > maximum + 1e-6) {
                    const double clamped = std::clamp(velocity, -maximum, maximum);
                    point.velocities[j] = clamped;
                    clamp_events.push_back({
                        ClampKind::Velocity, i, joint_name, velocity, clamped,
                        -maximum, maximum});
                }
            }
            if (!point.accelerations.empty()) {
                const double acceleration = point.accelerations[j];
                const double maximum = std::max(1e-9, limit.ddq_max);
                if (std::fabs(acceleration) > maximum + 1e-6) {
                    const double clamped = std::clamp(acceleration, -maximum, maximum);
                    point.accelerations[j] = clamped;
                    clamp_events.push_back({
                        ClampKind::Acceleration, i, joint_name, acceleration, clamped,
                        -maximum, maximum});
                }
            }
        }
    }

    if (!clamp_events.empty()) {
        struct JointAggregate {
            size_t count = 0;
            double worst_raw = 0.0;
            double worst_excess = -1.0;
            double lower = 0.0;
            double upper = 0.0;
        };
        auto summarize = [&](ClampKind kind, const char* label) {
            std::unordered_map<std::string, JointAggregate> per_joint;
            size_t total = 0;
            for (const auto& event : clamp_events) {
                if (event.kind != kind) continue;
                ++total;
                auto& aggregate = per_joint[event.joint];
                ++aggregate.count;
                const double excess = event.raw < event.lower
                    ? event.lower - event.raw : event.raw - event.upper;
                if (excess > aggregate.worst_excess) {
                    aggregate.worst_excess = excess;
                    aggregate.worst_raw = event.raw;
                }
                aggregate.lower = event.lower;
                aggregate.upper = event.upper;
            }
            if (per_joint.empty()) return;
            std::string detail;
            for (const auto& [joint, aggregate] : per_joint) {
                if (!detail.empty()) detail += "; ";
                char buffer[256];
                std::snprintf(buffer, sizeof(buffer),
                    "%s x%zu worst_raw=%.6f lim=[%.6f, %.6f]",
                    joint.c_str(), aggregate.count, aggregate.worst_raw,
                    aggregate.lower, aggregate.upper);
                detail += buffer;
            }
            RCLCPP_WARN(logger_,
                "[WB callback] %s out-of-limit clamped (accepted): %zu element(s) across %zu joint(s): %s",
                label, total, per_joint.size(), detail.c_str());
        };
        summarize(ClampKind::Position, "position");
        summarize(ClampKind::Velocity, "velocity");
        summarize(ClampKind::Acceleration, "acceleration");
    }

    result = WbTrajectoryValidationResult();
    result.now_sec = clock_->now().seconds();
    const double input_start_sec = pointTimeSec(normalized_traj.points.front());
    if (new_jerk_time_semantics_) {
        // Every jerk reference now owns one valid, zero-based time axis.
        // Disabled mode never inspects raw input times; only timing failures
        // cause whole-packet fallback. All other admission rules remain above.
        result.start_sec = result.now_sec;
        if (time_fallback_reason)
            RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000,
                "[WB jerk time] fallback reason=%s point=%zu points=%zu default_dt=%.9f sec",
                time_fallback_reason, bad_time_point, normalized_traj.points.size(),
                params_.jerk_default_point_dt_sec);
    } else {
        // Preserve the legacy velocity-WB clock contract.
        result.start_sec = std::abs(input_start_sec-result.now_sec)>100.0
            ? result.now_sec : input_start_sec;
    }

    result.runtime.traj = std::move(normalized_traj);
    result.runtime.rm_ctrl_cmd_vel = rm_ctrl_cmd_vel;
    for (size_t i = 0; i < result.runtime.traj.joint_names.size(); ++i) {
        result.runtime.joint_name_to_index[result.runtime.traj.joint_names[i]] = i;
    }
    result.runtime.body_joint_names.reserve(msg->joint_names.size());
    for (const auto& joint_name : result.runtime.traj.joint_names) {
        if (std::find(kUpstreamChassisJointNames.begin(),
                      kUpstreamChassisJointNames.end(),
                      joint_name) == kUpstreamChassisJointNames.end()) {
            result.runtime.body_joint_names.push_back(joint_name);
        }
    }

    result.path_has_base = std::all_of(
        kUpstreamChassisJointNames.begin(), kUpstreamChassisJointNames.end(),
        [&result](const std::string& joint_name) {
            return result.runtime.joint_name_to_index.count(joint_name) != 0;
        });
    result.whole_body_base_path.header.frame_id = "map";
    result.whole_body_base_path.header.stamp = clock_->now();
    result.whole_body_base_path.poses.reserve(result.runtime.traj.points.size());
    const size_t base_x_index = result.path_has_base
        ? result.runtime.joint_name_to_index["base_x_joint"] : 0;
    const size_t base_y_index = result.path_has_base
        ? result.runtime.joint_name_to_index["base_y_joint"] : 0;
    const size_t base_yaw_index = result.path_has_base
        ? result.runtime.joint_name_to_index["base_yaw_joint"] : 0;
    for (const auto& point : result.runtime.traj.points) {
        if (!result.path_has_base || point.positions.size() <=
            std::max({base_x_index, base_y_index, base_yaw_index})) {
            continue;
        }
        geometry_msgs::msg::PoseStamped pose;
        pose.header = result.whole_body_base_path.header;
        MPCState path_pose;
        path_pose.x = point.positions[base_x_index];
        path_pose.y = point.positions[base_y_index];
        path_pose.theta = point.positions[base_yaw_index];
        if (relative_frame_) path_pose = relative_frame_->relativePoseToGlobal(path_pose);
        pose.pose.position.x = path_pose.x;
        pose.pose.position.y = path_pose.y;
        tf2::Quaternion orientation;
        orientation.setRPY(0.0, 0.0, path_pose.theta);
        pose.pose.orientation = tf2::toMsg(orientation);
        result.whole_body_base_path.poses.push_back(std::move(pose));
    }
    return true;
}

bool WbTrajectoryValidator::validateIk(
    const trajectory_msgs::msg::JointTrajectory& input,
    trajectory_msgs::msg::JointTrajectory& output) {
    if (input.joint_names.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[wb_ik] validateWbIkJointTrajectory: joint_names empty, reject");
        return false;
    }
    if (input.points.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[wb_ik] validateWbIkJointTrajectory: points empty, reject");
        return false;
    }

    const auto& point = input.points.front();
    const size_t joint_count = input.joint_names.size();
    if (point.positions.size() != joint_count) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[wb_ik] validateWbIkJointTrajectory: positions size=%zu != joint_names size=%zu, reject",
            point.positions.size(), joint_count);
        return false;
    }
    const bool has_velocity = !point.velocities.empty();
    if (has_velocity && point.velocities.size() != joint_count) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[wb_ik] validateWbIkJointTrajectory: velocities size=%zu != joint_names size=%zu, reject",
            point.velocities.size(), joint_count);
        return false;
    }

    output = trajectory_msgs::msg::JointTrajectory();
    output.header = input.header;
    trajectory_msgs::msg::JointTrajectoryPoint output_point;
    output_point.time_from_start = point.time_from_start;
    std::string nan_dropped;
    std::string no_limit_dropped;
    for (size_t i = 0; i < joint_count; ++i) {
        const auto& joint_name = input.joint_names[i];
        const double position = point.positions[i];
        if (!std::isfinite(position)) {
            if (!nan_dropped.empty()) nan_dropped += ", ";
            nan_dropped += joint_name;
            continue;
        }
        const auto limit_it = params_.body_joint_limit_map.find(joint_name);
        if (limit_it == params_.body_joint_limit_map.end()) {
            if (!no_limit_dropped.empty()) no_limit_dropped += ", ";
            no_limit_dropped += joint_name;
            continue;
        }
        output.joint_names.push_back(joint_name);
        output_point.positions.push_back(std::clamp(
            position, limit_it->second.q_min, limit_it->second.q_max));
        const double velocity = has_velocity && std::isfinite(point.velocities[i])
            ? point.velocities[i] : 0.0;
        output_point.velocities.push_back(velocity);
    }

    if (!nan_dropped.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[wb_ik] validateWbIkJointTrajectory: dropped NaN/Inf joints: [%s]",
            nan_dropped.c_str());
    }
    if (!no_limit_dropped.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000,
            "[wb_ik] validateWbIkJointTrajectory: dropped joints without limit entry: [%s]",
            no_limit_dropped.c_str());
    }
    if (output.joint_names.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[wb_ik] validateWbIkJointTrajectory: all joints dropped (NaN/no-limit), reject");
        return false;
    }
    output.points.push_back(std::move(output_point));
    return true;
}
