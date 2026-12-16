#pragma once

#include "force_control/acceleration_mpc.h"
#include "force_control/joint_tracking_gains.h"

#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace rclcpp { class Node; }

namespace force_control {

inline constexpr char kTargetFeedforwardMode[] = "target_feedforward";

enum class GroupType { kAccelerationLimited, kPassthrough, kLinearPosition };

struct JointMotionLimits {
  double max_velocity{0.0};
  double max_acceleration{0.0};
};

struct JointMpcConfig {
  JointMotionLimits limits{};
  bool stopping_distance_enabled{false};
  // Fixed physical joint limits from URDF, optionally inset by a nonnegative
  // stopping_position_margin. Never derived from incoming IK targets.
  std::optional<PositionBounds> position_bounds;

  [[nodiscard]] AccelerationMpcConfig solverConfig(AccelerationMpcConfig tuning) const {
    tuning.max_velocity = limits.max_velocity;
    tuning.max_acceleration = limits.max_acceleration;
    tuning.stopping_distance_enabled = stopping_distance_enabled;
    return tuning;
  }
};

struct GroupConfig {
  std::string name;
  GroupType type{GroupType::kAccelerationLimited};
  std::vector<std::string> joints;
  std::vector<JointMpcConfig> joint_configs;
  double target_timeout_sec{0.3};
  // All shared group types; unset inherits the profile playback delay.
  std::optional<double> playback_delay_sec;
};

struct TrajectoryConfig {
  bool batch_joint_selection{false};  // Batch-only independent joint ownership.
  double connect_time_theshold{0.02};  // seconds; batch splice requires STRICTLY greater
  std::size_t batch_max_points{4096};
  // Temporary diagnostics: disabled by default, bounded for the process lifetime.
  std::string reference_trace_path;
  std::size_t reference_trace_max_rows{20000};
  std::size_t reference_trace_stride{1};
  double control_frequency_hz{50.0};
  double input_period_sec{0.02};
  double control_period_sec{0.02};
  // Unset preserves the legacy input-period grid and three-input-period horizon.
  // Explicit independent values are supported by timestamp_buffered mode.
  std::optional<double> prediction_period_sec;
  std::optional<double> prediction_horizon_sec;
  // timestamp_buffered uses real relative stamps and duration-based lookahead.
  // header_stamp and arrival_index retain their legacy fixed-period semantics.
  std::string sample_time_mode{"header_stamp"};
  double stamp_tolerance_sec{0.002};
  // repeat_last uses receipt-clock slots; strict header_stamp keeps its existing
  // gap rejection semantics. Defaults preserve other robot profiles.
  std::string missing_sample_policy{"brake"};
  double sample_wait_tolerance_sec{0.002};
  // timestamp_buffered uses relative source stamps, never fixed arrival slots.
  // Start after prediction_horizon + this reserve of real data; receipt clock owns watchdogs.
  double preview_buffer_margin_sec{0.02};
  double target_timeout_sec{0.3};
  double body_state_timeout_sec{0.1};
  AccelerationMpcConfig acceleration_mpc;
  std::vector<GroupConfig> active_groups;
};

struct TrajectoryProfile {
  TrajectoryConfig trajectory;
  // Signed seconds in [-30,30]: reference time = ROS now - delay.
  // Negative values preview future targets; actual knots must be connectable.
  double playback_delay_sec{0.095};
};

struct TrajectoryProfiles {
  TrajectoryProfile teleop, model;
  bool independent{true};  // False only for an unchanged legacy YAML.
};

struct MomentumObserverConfig {
  double observer_bandwidth_hz{3.0};
  double reset_dt_sec{0.10};
};

struct ResidualCompensationConfig {
  bool enabled{false};
  double compensation_gain{0.5};
  double max_torque_fraction_of_effort_limit{0.20};
  double max_rate_fraction_of_effort_limit_per_sec{2.0};
};

struct ForcectrlConfig {
  bool enabled{false};
  std::string dynamics_mode{"gravity"};
  std::string urdf_path;
  // Pinocchio dynamic parameters in each supporting joint frame:
  // [m, mx, my, mz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz].
  bool dynamics_calibration_enabled{false};
  std::unordered_map<std::string, std::array<double, 10>> inertial_parameters;
  std::vector<std::string> context_joints;
  // Selects the waist q/v used by arm dynamics. Unset preserves the arm defaults.
  std::optional<bool> use_target_waist_context;
  bool waist_feedforward_enabled{false};
  double waist_spring_total_force_n{0.0};  // Combined axial force of both gas springs.
  double body_state_timeout_sec{0.1};
  // Applies to timestamped acceleration-MPC frames. Other producing chains keep
  // dynamics_mode until they explicitly adopt this reference contract.
  bool computed_torque_enabled{false};
  double max_tracking_state_age_sec{0.1};
  std::unordered_map<std::string, JointTrackingGains> joint_gains;
  MomentumObserverConfig momentum_observer;
  ResidualCompensationConfig residual_compensation;
};

// ROS/configuration boundary. Algorithm classes consume parsed configs only.
[[nodiscard]] std::string resolveConfiguredPath(const std::string& configured_path);

class ForceConfigLoader {
 public:
  // Shared with the publisher startup path; canonical name wins over dt2_sec.
  static double loadControlPeriod(rclcpp::Node& node, const std::string& prefix);

  static TrajectoryConfig loadTrajectory(
      rclcpp::Node& node,
      const std::string& prefix,
      double control_frequency_hz,
      const std::string& body_state_topic);

  static TrajectoryConfig loadBatchTrajectory(rclcpp::Node& node, double control_frequency_hz,
                                               const std::string& body_state_topic);

  static TrajectoryProfiles loadTrajectoryProfiles(
      rclcpp::Node& node, const std::string& body_state_topic);

  static ForcectrlConfig loadProcessor(
      rclcpp::Node& node,
      const std::string& prefix,
      double control_frequency_hz,
      std::optional<bool> force_mode = std::nullopt);
};

}  // namespace force_control
