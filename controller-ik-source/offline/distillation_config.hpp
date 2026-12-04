#pragma once

#include "common/robot_model/global_params.h"
#include "force_control/discrete_trajectory.h"
#include "force_control/forcectrl_core.hpp"
#include "force_control/trajectory_frames.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mz2603_offline {
namespace fc = force_control;
using TimeNs = fc::TimeNs;

constexpr std::size_t kMpcJoints = 17;
constexpr std::size_t kBodyJoints = 19;
constexpr std::size_t kWaistRollAxis = 2;
constexpr std::size_t kRollHeldJoints = kMpcJoints - 1;
constexpr TimeNs kNanosPerSecond = 1'000'000'000;
constexpr TimeNs kControlPeriodNs = 5'000'000;
constexpr TimeNs kMaxControlPeriodNs = 80'000'000;

inline bool validControlPeriod(TimeNs period) {
  return period > 0 && period <= kMaxControlPeriodNs && period % kControlPeriodNs == 0;
}

inline const std::vector<std::string>& bodyNames() {
  static const auto names = [] {
    auto result = whole_body::actuatedBodyJointNames();
    result.insert(result.end(), whole_body::kHeadJointNames.begin(),
                  whole_body::kHeadJointNames.end());
    return result;
  }();
  return names;
}

constexpr std::size_t rollHeldAxis(std::size_t axis) {
  return axis < kWaistRollAxis ? axis : axis + 1;
}

inline const char* rollHeldJointName(std::int32_t index) {
  if (index < 0 || static_cast<std::size_t>(index) >= kRollHeldJoints) return nullptr;
  return bodyNames()[rollHeldAxis(index)].c_str();
}

inline void expandRollHeld(const double* compact, double* model) {
  model[kWaistRollAxis] = 0.0;
  for (std::size_t i = 0; i < kRollHeldJoints; ++i)
    model[rollHeldAxis(i)] = compact[i];
}

template <typename T>
inline void selectRollHeld(const T* model, T* compact) {
  for (std::size_t i = 0; i < kRollHeldJoints; ++i)
    compact[i] = model[rollHeldAxis(i)];
}

inline std::array<double, 2 * kMpcJoints> expandRollHeldLimits(const double* limits) {
  std::array<double, 2 * kMpcJoints> model{};
  for (std::size_t i = 0; i < kRollHeldJoints; ++i)
    std::copy_n(limits + 2 * i, 2, model.begin() + 2 * rollHeldAxis(i));
  return model;
}

inline std::size_t bodyIndex(const std::string& name) {
  const auto& names = bodyNames();
  const auto it = std::find(names.begin(), names.end(), name);
  return static_cast<std::size_t>(it - names.begin());
}

inline TimeNs ns(double seconds) {
  if (!std::isfinite(seconds) || std::abs(seconds) > 1e8)
    throw std::invalid_argument("Invalid controller time");
  return static_cast<TimeNs>(std::llround(seconds * kNanosPerSecond));
}

inline fc::transport::Time stamp(TimeNs time) {
  return {static_cast<std::int32_t>(time / kNanosPerSecond),
          static_cast<std::uint32_t>(time % kNanosPerSecond)};
}

inline TimeNs stampNs(fc::transport::Time value) {
  return TimeNs(value.sec) * kNanosPerSecond + value.nanosec;
}

inline auto steadyTime(TimeNs time) {
  return std::chrono::steady_clock::time_point(std::chrono::nanoseconds(time));
}

// Mode-specific entries override the leaves of trajectory_mpc.common.
inline YAML::Node overlay(const YAML::Node& common, const YAML::Node& mode) {
  if (!common.IsMap() || !mode.IsMap()) return YAML::Clone(mode);
  auto result = YAML::Clone(common);
  for (const auto& item : mode) {
    const auto key = item.first.as<std::string>();
    const YAML::Node previous = common[key];
    result[key] = previous ? overlay(previous, item.second) : YAML::Clone(item.second);
  }
  return result;
}

inline fc::TrajectoryConfig teleopConfig(const YAML::Node& params,
                                         const double* urdf_limits) {
  const auto profiles = params["trajectory_mpc"];
  const YAML::Node merged = overlay(profiles["common"], profiles["teleop"]);
  const auto timing = merged["timing"];
  fc::TrajectoryConfig result;
  result.control_period_sec = timing["control_period_sec"].as<double>();
  result.input_period_sec = timing["input_period_sec"].as<double>();
  result.prediction_period_sec = timing["prediction_period_sec"].as<double>();
  result.prediction_horizon_sec = timing["prediction_horizon_sec"].as<double>();
  result.preview_buffer_margin_sec = timing["preview_buffer_margin_sec"].as<double>();
  result.sample_time_mode = timing["sample_time_mode"].as<std::string>();
  result.stamp_tolerance_sec = timing["stamp_tolerance_sec"].as<double>(0.002);
  result.missing_sample_policy = timing["missing_sample_policy"].as<std::string>("brake");
  result.sample_wait_tolerance_sec = timing["sample_wait_tolerance_sec"].as<double>(0.002);
  result.control_frequency_hz = 1.0 / result.control_period_sec;
  result.body_state_timeout_sec = merged["body_state_timeout_sec"].as<double>();
  result.target_timeout_sec = merged["target_timeout_sec"].as<double>();
  result.connect_time_theshold = merged["connect_time_theshold"].as<double>();
  result.batch_max_points = merged["max_points"].as<std::size_t>();
  const auto tuning = merged["acceleration_mpc"];
  auto& mpc = result.acceleration_mpc;
  mpc.dt2_ns = ns(result.control_period_sec);
  mpc.position_weight = tuning["position_weight"].as<double>();
  mpc.velocity_weight = tuning["velocity_weight"].as<double>();
  mpc.acceleration_weight = tuning["acceleration_weight"].as<double>();
  mpc.acceleration_change_weight = tuning["acceleration_change_weight"].as<double>();
  mpc.max_horizon_steps = tuning["max_horizon_steps"].as<int>();
  mpc.max_iterations = tuning["max_iterations"].as<int>();
  mpc.tolerance = tuning["tolerance"].as<double>();
  mpc.time_limit_sec = tuning["time_limit_sec"].as<double>();
  const auto groups = merged["active_joint_groups"].as<std::vector<std::string>>();
  for (const auto& name : groups) {
    const auto yaml = merged["groups"][name];
    fc::GroupConfig group;
    group.name = name;
    group.target_timeout_sec = result.target_timeout_sec;
    group.joints = yaml["joints"].as<std::vector<std::string>>();
    const auto delay = yaml["playback_delay_sec"].as<double>(-1);
    if (delay != -1) group.playback_delay_sec = delay;
    const auto type = yaml["type"].as<std::string>();
    if (type == "linear_position") group.type = fc::GroupType::kLinearPosition;
    else if (type == "passthrough") group.type = fc::GroupType::kPassthrough;
    else if (type != "acceleration_limited")
      throw std::invalid_argument("Unknown trajectory group type " + type);

    if (group.type == fc::GroupType::kAccelerationLimited) {
      for (const auto& joint : group.joints) {
        const auto axis = bodyIndex(joint);
        if (axis >= kMpcJoints)
          throw std::invalid_argument("Unexpected MPC joint " + joint);
        const auto config = merged["joints"][joint];
        fc::JointMpcConfig joint_config;
        joint_config.limits.max_velocity = config["max_velocity"].as<double>();
        joint_config.limits.max_acceleration = config["max_acceleration"].as<double>();
        joint_config.stopping_distance_enabled =
            config["stopping_distance_enabled"].as<bool>(false);
        if (joint_config.stopping_distance_enabled) {
          const auto margin = config["stopping_position_margin"].as<double>(0.0);
          joint_config.position_bounds = fc::PositionBounds{
            urdf_limits[2 * axis] + margin, urdf_limits[2 * axis + 1] - margin};
        }
        group.joint_configs.push_back(joint_config);
      }
    }
    result.active_groups.push_back(std::move(group));
  }
  return result;
}

struct JointMpc {
  std::size_t axis;
  std::optional<fc::PositionBounds> bounds;
  fc::AccelerationMpc solver;
};

inline std::vector<JointMpc> jointMpcAxes(const fc::TrajectoryConfig& config,
                                        bool hold_roll = false) {
  std::vector<JointMpc> axes;
  const auto count = hold_roll ? kRollHeldJoints : kMpcJoints;
  axes.reserve(count);
  std::array<bool, kMpcJoints> present{};
  for (const auto& group : config.active_groups) {
    for (std::size_t i = 0; i < group.joint_configs.size(); ++i) {
      const auto axis = bodyIndex(group.joints[i]);
      if (axis >= kMpcJoints || present[axis])
        throw std::invalid_argument(
            "Unexpected or duplicate MPC joint " + group.joints[i]);
      present[axis] = true;
      if (hold_roll && axis == kWaistRollAxis) continue;
      const auto& joint = group.joint_configs[i];
      axes.push_back(
          {axis, joint.position_bounds,
           fc::AccelerationMpc(joint.solverConfig(config.acceleration_mpc))});
    }
  }
  if (axes.size() != count)
    throw std::invalid_argument("Missing MZ2603 waist or arm MPC joints");
  return axes;
}

inline fc::ForcectrlConfig forceConfig(const YAML::Node& params, const char* urdf) {
  const auto config = params["forcectrl_processor"];
  fc::ForcectrlConfig result;
  result.enabled = config["enabled"].as<bool>();
  result.dynamics_mode = config["dynamics_mode"].as<std::string>();
  if (!result.enabled || result.dynamics_mode != fc::kTargetFeedforwardMode)
    throw std::invalid_argument("Offline runtime requires enabled target_feedforward");
  result.urdf_path = urdf;
  const auto waist = config["waist_feedforward"];
  result.waist_feedforward_enabled = waist["enabled"].as<bool>();
  result.waist_spring_total_force_n = waist["spring_total_force_n"].as<double>();
  const auto calibration = config["dynamics_calibration"];
  result.dynamics_calibration_enabled = calibration["enabled"].as<bool>();
  for (const auto& pair : calibration["inertial_parameters"])
    result.inertial_parameters.emplace(pair.first.as<std::string>(),
                                       pair.second.as<std::array<double, 10>>());
  return result;
}

}  // namespace mz2603_offline
