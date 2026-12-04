#include "force_control/config.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <urdf/model.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <utility>

namespace force_control {

std::string resolveConfiguredPath(const std::string& configured_path) {
  constexpr char kPackagePrefix[] = "package://";
  if (configured_path.rfind(kPackagePrefix, 0) != 0U) {
    return configured_path;
  }
  const std::string package_path = configured_path.substr(sizeof(kPackagePrefix) - 1U);
  const std::size_t slash_position = package_path.find('/');
  if (slash_position == std::string::npos || slash_position == 0U ||
      slash_position + 1U >= package_path.size()) {
    throw std::runtime_error("Invalid package URI: " + configured_path);
  }
  const std::string package_name = package_path.substr(0U, slash_position);
  const std::string relative_path = package_path.substr(slash_position + 1U);
  return (std::filesystem::path(
              ament_index_cpp::get_package_share_directory(package_name)) /
          relative_path).lexically_normal().string();
}

namespace {

bool hasTrajectoryProfiles(rclcpp::Node& node) {
  const auto& overrides = node.get_node_parameters_interface()->get_parameter_overrides();
  return std::any_of(overrides.begin(), overrides.end(), [](const auto& item) {
    return item.first.rfind("trajectory_mpc.", 0) == 0;
  }) || node.has_parameter("trajectory_mpc.teleop.timing.control_period_sec");
}

std::string trajectoryPrefix(rclcpp::Node& node, const std::string& prefix) {
  return prefix == "viservo.force_control" && hasTrajectoryProfiles(node)
      ? "trajectory_mpc.teleop" : prefix;
}

bool configuredParameter(rclcpp::Node& node, const std::string& key) {
  return node.has_parameter(key) ||
      node.get_node_parameters_interface()->get_parameter_overrides().count(key) != 0;
}

class PrefixedParameterReader {
 public:
  PrefixedParameterReader(rclcpp::Node& node, std::string prefix)
      : node_(node), prefix_(std::move(prefix)) {}

  template <typename T>
  T declare(const std::string& name, const T& default_value) {
    const std::string key = prefix_ + "." + name;
    if (node_.has_parameter(key)) return node_.get_parameter(key).get_value<T>();
    if ((prefix_ == "trajectory_mpc.teleop" || prefix_ == "trajectory_mpc.model") &&
        !configuredParameter(node_, key)) {
      const std::string common_key = "trajectory_mpc.common." + name;
      // Only explicit common values are inherited. Declaring absent common
      // defaults here would leak TELEOP-derived defaults into MODEL.
      if (configuredParameter(node_, common_key)) {
        const T value = node_.has_parameter(common_key)
            ? node_.get_parameter(common_key).get_value<T>()
            : node_.declare_parameter<T>(common_key, default_value);
        return node_.declare_parameter<T>(key, value);
      }
    }
    return node_.declare_parameter<T>(key, default_value);
  }

 private:
  rclcpp::Node& node_;
  std::string prefix_;
};

std::string loadUrdfPath(rclcpp::Node& node) {
  constexpr char kParameter[] = "urdf_path";
  if (node.has_parameter(kParameter)) {
    return node.get_parameter(kParameter).get_value<std::string>();
  }
  return node.declare_parameter<std::string>(
      kParameter, "/robot/config/robot_description.urdf");
}

const std::vector<std::string> kKnownGroupOrder = {
    "left_arm",
    "right_arm",
    "left_gripper",
    "right_gripper",
    "waist",
    "waist1",
    "waist2",
    "waist3",
    "head1",
    "head2",
};

std::unordered_map<std::string, std::vector<std::string>> defaultGroups() {
  return {
      {"left_arm",
       {"Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint",
        "Larm5_Joint", "Larm6_Joint", "Larm7_Joint"}},
      {"right_arm",
       {"Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint",
        "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint"}},
      {"left_gripper", {"Lgripper_Joint"}},
      {"right_gripper", {"Rgripper_Joint"}},
      {"waist", {"Waist1_Joint", "Waist2_Joint", "Waist3_Joint"}},
      {"waist1", {"Waist1_Joint"}},
      {"waist2", {"Waist2_Joint"}},
      {"waist3", {"Waist3_Joint"}},
      {"head1", {"Head1_Joint"}},
      {"head2", {"Head2_Joint"}},
  };
}

GroupType parseGroupType(const std::string& value) {
  if (value == "acceleration_limited") {
    return GroupType::kAccelerationLimited;
  }
  if (value == "passthrough") {
    return GroupType::kPassthrough;
  }
  if (value == "linear_position") return GroupType::kLinearPosition;
  throw std::runtime_error("Unknown group type: " + value);
}

bool finitePositive(const double value) {
  return std::isfinite(value) && value > 0.0;
}

bool finiteUnitInterval(const double value) {
  return std::isfinite(value) && value > 0.0 && value <= 1.0;
}

}  // namespace

double ForceConfigLoader::loadControlPeriod(rclcpp::Node& node, const std::string& prefix) {
  PrefixedParameterReader reader(node, trajectoryPrefix(node, prefix));
  const double legacy = reader.declare<double>("timing.dt2_sec", 0.02);
  return reader.declare<double>("timing.control_period_sec", legacy);
}

TrajectoryConfig ForceConfigLoader::loadTrajectory(
    rclcpp::Node& node, const std::string& prefix,
    const double control_frequency_hz, const std::string& body_state_topic) {
  PrefixedParameterReader reader(node, trajectoryPrefix(node, prefix));
  TrajectoryConfig config;
  config.control_frequency_hz = control_frequency_hz;
  const double legacy_input = reader.declare<double>("timing.dt1_sec", 0.02);
  config.input_period_sec = reader.declare<double>("timing.input_period_sec", legacy_input);
  config.control_period_sec = loadControlPeriod(node, prefix);
  config.prediction_period_sec = reader.declare<double>(
      "timing.prediction_period_sec", config.input_period_sec);
  config.prediction_horizon_sec = reader.declare<double>(
      "timing.prediction_horizon_sec", 3 * config.input_period_sec);
  config.sample_time_mode = reader.declare<std::string>("timing.sample_time_mode", "header_stamp");
  config.stamp_tolerance_sec = reader.declare<double>("timing.stamp_tolerance_sec", 0.002);
  config.missing_sample_policy = reader.declare<std::string>("timing.missing_sample_policy", "brake");
  config.sample_wait_tolerance_sec = reader.declare<double>("timing.sample_wait_tolerance_sec", 0.002);
  config.preview_buffer_margin_sec = reader.declare<double>("timing.preview_buffer_margin_sec", 0.02);
  config.target_timeout_sec = reader.declare<double>("target_timeout_sec", 0.3);
  config.body_state_timeout_sec = reader.declare<double>("body_state_timeout_sec", 0.1);
  auto& m = config.acceleration_mpc;
  m.position_weight = reader.declare<double>("acceleration_mpc.position_weight", 50.0);
  m.velocity_weight = reader.declare<double>("acceleration_mpc.velocity_weight", 10.0);
  m.acceleration_weight = reader.declare<double>("acceleration_mpc.acceleration_weight", 0.02);
  m.acceleration_change_weight = reader.declare<double>("acceleration_mpc.acceleration_change_weight", 0.10);
  m.max_horizon_steps = static_cast<int>(reader.declare<int64_t>("acceleration_mpc.max_horizon_steps", 128));
  m.max_iterations = static_cast<int>(reader.declare<int64_t>("acceleration_mpc.max_iterations", 1000));
  m.tolerance = reader.declare<double>("acceleration_mpc.tolerance", 1e-6);
  m.time_limit_sec = reader.declare<double>("acceleration_mpc.time_limit_sec", 0.0025);
  if (!finitePositive(config.input_period_sec) || !finitePositive(config.control_period_sec) ||
      config.input_period_sec < 1e-6 || config.control_period_sec < 1e-6 ||
      config.input_period_sec > 10.0 || config.control_period_sec > 10.0 ||
      !finitePositive(*config.prediction_period_sec) || *config.prediction_period_sec < 1e-6 ||
      *config.prediction_period_sec > 10.0 ||
      !finitePositive(*config.prediction_horizon_sec) || *config.prediction_horizon_sec < 1e-6 ||
      *config.prediction_horizon_sec > 30.0 ||
      !finitePositive(control_frequency_hz) ||
      std::abs(control_frequency_hz * config.control_period_sec - 1.0) > 1e-6 ||
      !finitePositive(config.target_timeout_sec) || !finitePositive(config.body_state_timeout_sec) ||
      body_state_topic.empty() || !std::isfinite(config.stamp_tolerance_sec) ||
      config.stamp_tolerance_sec < 0.0 || config.stamp_tolerance_sec >= .5 * config.input_period_sec ||
      (config.sample_time_mode != "header_stamp" && config.sample_time_mode != "arrival_index" &&
       config.sample_time_mode != "timestamp_buffered") ||
      !std::isfinite(config.preview_buffer_margin_sec) || config.preview_buffer_margin_sec < 0 ||
      config.preview_buffer_margin_sec > 1.0 ||
      (config.missing_sample_policy != "brake" && config.missing_sample_policy != "repeat_last") ||
      !std::isfinite(config.sample_wait_tolerance_sec) || config.sample_wait_tolerance_sec < 0 ||
      (config.missing_sample_policy == "repeat_last" &&
       (config.sample_time_mode != "arrival_index" ||
        config.sample_wait_tolerance_sec >= config.input_period_sec))) {
    throw std::runtime_error("Invalid force timing: dt2 must match publish_rate, dt1/dt2 > 0, valid sample clock required");
  }
  const auto dt1 = static_cast<int64_t>(std::llround(config.input_period_sec * 1e9));
  m.dt2_ns = static_cast<int64_t>(std::llround(config.control_period_sec * 1e9));
  const auto prediction_dt = static_cast<int64_t>(std::llround(*config.prediction_period_sec * 1e9));
  const auto horizon = static_cast<int64_t>(std::llround(*config.prediction_horizon_sec * 1e9));
  if (m.dt2_ns > horizon)
    throw std::runtime_error("prediction_horizon_sec must cover control_period_sec");
  if (config.sample_time_mode != "timestamp_buffered" &&
      (prediction_dt != dt1 || horizon != 3 * dt1))
    throw std::runtime_error("Independent prediction timing requires timestamp_buffered mode");
  try {
    (void)AccelerationMpc::predictionTimeGrid(0, horizon, prediction_dt, m.dt2_ns, m.max_horizon_steps);
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(error.what());
  }
  // Validate solver tuning even for a passthrough-only profile.
  AccelerationMpc validate(m);
  const auto active = reader.declare<std::vector<std::string>>(
      "active_joint_groups", {"left_arm", "right_arm", "left_gripper", "right_gripper"});
  if (active.empty()) throw std::runtime_error("active_joint_groups must not be empty");
  const auto defaults = defaultGroups();
  std::unordered_map<std::string, GroupConfig> groups;
  for (const auto& name : kKnownGroupOrder) {
    GroupConfig group;
    group.name = name;
    std::string default_type = "acceleration_limited";
    if (name.find("gripper") != std::string::npos) default_type = "passthrough";
    if (name == "head1" || name == "head2") default_type = "linear_position";
    group.type = parseGroupType(reader.declare<std::string>("groups." + name + ".type", default_type));
    group.joints = reader.declare<std::vector<std::string>>("groups." + name + ".joints", defaults.at(name));
    group.target_timeout_sec = config.target_timeout_sec;
    const auto delay = reader.declare<double>("groups." + name + ".playback_delay_sec", -1.0);
    if (!std::isfinite(delay) || delay < -1.0 || (delay < 0 && delay != -1.0) || delay > 30.0)
      throw std::runtime_error("invalid group playback_delay_sec: " + name);
    if (delay >= 0) {
      group.playback_delay_sec = delay;
    }
    std::unordered_set<std::string> seen;
    if (group.joints.empty()) throw std::runtime_error("empty group " + name);
    for (const auto& joint : group.joints) {
      if (joint.empty() || !seen.insert(joint).second) throw std::runtime_error("duplicate/empty joint in " + name);
    }
    groups.emplace(name, std::move(group));
  }
  std::unordered_set<std::string> active_names, active_joints;
  std::optional<urdf::Model> joint_limit_model;
  for (const auto& name : active) {
    if (!groups.count(name) || !active_names.insert(name).second) throw std::runtime_error("unknown/duplicate active group " + name);
    auto group = groups.at(name);
    if (config.sample_time_mode == "timestamp_buffered" && group.type == GroupType::kAccelerationLimited &&
        *config.prediction_horizon_sec + config.preview_buffer_margin_sec >= group.target_timeout_sec)
      throw std::runtime_error("Timestamp preview startup coverage must be below target timeout");
    for (const auto& joint : group.joints) {
      if (!active_joints.insert(joint).second) throw std::runtime_error("joint in multiple active groups: " + joint);
      if (group.type != GroupType::kAccelerationLimited) continue;
      JointMpcConfig joint_config;
      const bool waist = joint.rfind("Waist", 0) == 0;
      joint_config.limits.max_velocity = reader.declare<double>("joints." + joint + ".max_velocity", waist ? 0.0 : 3.0);
      joint_config.limits.max_acceleration = reader.declare<double>("joints." + joint + ".max_acceleration", waist ? 0.0 : 30.0);
      joint_config.stopping_distance_enabled = reader.declare<bool>("joints." + joint + ".stopping_distance_enabled", false);
      const double margin = reader.declare<double>("joints." + joint + ".stopping_position_margin", 0.0);
      if (!std::isfinite(margin) || margin < 0.0)
        throw std::runtime_error("invalid stopping position margin: " + joint);
      if (joint_config.stopping_distance_enabled) {
        if (!joint_limit_model) {
          // Use the same model path as the downstream dynamics processor.
          const auto path = resolveConfiguredPath(loadUrdfPath(node));
          joint_limit_model.emplace();
          if (!joint_limit_model->initFile(path))
            throw std::runtime_error("cannot load stopping joint limits from URDF: " + path);
        }
        const auto model_joint = joint_limit_model->getJoint(joint);
        if (!model_joint || !model_joint->limits ||
            (model_joint->type != urdf::Joint::REVOLUTE && model_joint->type != urdf::Joint::PRISMATIC))
          throw std::runtime_error("stopping requires a bounded URDF joint: " + joint);
        const auto& limits = *model_joint->limits;
        const PositionBounds bounds{limits.lower + margin, limits.upper - margin};
        if (!std::isfinite(bounds.lower) || !std::isfinite(bounds.upper) || bounds.lower >= bounds.upper)
          throw std::runtime_error("invalid/inverted stopping joint limits: " + joint);
        joint_config.position_bounds = bounds;
        RCLCPP_INFO(node.get_logger(), "Stopping joint limits %s: [%.6f, %.6f], margin %.6f",
                    joint.c_str(), bounds.lower, bounds.upper, margin);
      }
      if (!finitePositive(joint_config.limits.max_velocity) || !finitePositive(joint_config.limits.max_acceleration)) {
        throw std::runtime_error("invalid velocity/acceleration limits: " + joint);
      }
      group.joint_configs.push_back(joint_config);
    }
    config.active_groups.push_back(std::move(group));
  }
  return config;
}

ForcectrlConfig ForceConfigLoader::loadProcessor(
    rclcpp::Node& node,
    const std::string& prefix,
    const double control_frequency_hz,
    std::optional<bool> force_mode) {
  PrefixedParameterReader reader(node, prefix);
  ForcectrlConfig config{};
  config.enabled = reader.declare<bool>("enabled", true) && force_mode.value_or(true);
  config.dynamics_mode = reader.declare<std::string>(
      "dynamics_mode", "gravity");
  // RK3588 将设备对应的模型固定挂载到此路径；参数仍可覆盖，便于仿真和离线测试。
  config.urdf_path = loadUrdfPath(node);
  config.dynamics_calibration_enabled = reader.declare<bool>(
      "dynamics_calibration.enabled", false);
  config.context_joints = reader.declare<std::vector<std::string>>(
      "context_joints",
      {"Waist1_Joint", "Waist2_Joint", "Waist3_Joint"});
  constexpr char kWaistContextParameter[] = "use_target_waist_context";
  if (configuredParameter(node, prefix + "." + kWaistContextParameter)) {
    config.use_target_waist_context = reader.declare<bool>(kWaistContextParameter, false);
  }
  config.waist_feedforward_enabled = reader.declare<bool>("waist_feedforward.enabled", false);
  config.waist_spring_total_force_n = reader.declare<double>(
      "waist_feedforward.spring_total_force_n", 0.0);
  config.body_state_timeout_sec = reader.declare<double>(
      "body_state_timeout_sec", 0.1);
  config.computed_torque_enabled = reader.declare<bool>(
      "computed_torque.enabled", false);
  config.max_tracking_state_age_sec = reader.declare<double>(
      "computed_torque.max_state_age_sec", config.body_state_timeout_sec);
  config.momentum_observer.observer_bandwidth_hz = reader.declare<double>(
      "momentum_observer.observer_bandwidth_hz", 3.0);
  config.momentum_observer.reset_dt_sec = reader.declare<double>(
      "momentum_observer.reset_dt_sec", 0.10);
  config.residual_compensation.enabled = reader.declare<bool>(
      "residual_compensation.enabled", false);
  config.residual_compensation.compensation_gain = reader.declare<double>(
      "residual_compensation.compensation_gain", 0.5);
  config.residual_compensation.max_torque_fraction_of_effort_limit =
      reader.declare<double>(
          "residual_compensation.max_torque_fraction_of_effort_limit", 0.20);
  config.residual_compensation.max_rate_fraction_of_effort_limit_per_sec =
      reader.declare<double>(
          "residual_compensation.max_rate_fraction_of_effort_limit_per_sec", 2.0);

  if (!config.enabled) {
    return config;
  }

  const bool uses_feedback = config.dynamics_mode != kTargetFeedforwardMode;
  if (uses_feedback && (config.computed_torque_enabled || config.waist_feedforward_enabled) &&
      !finitePositive(config.max_tracking_state_age_sec)) {
    throw std::runtime_error("computed_torque.max_state_age_sec must be finite and positive");
  }
  if (uses_feedback && config.computed_torque_enabled) {
    JointTrackingGains defaults;
    defaults.ki = reader.declare<double>("computed_torque.ki", defaults.ki);
    defaults.iq_min = reader.declare<double>("computed_torque.iq_min", defaults.iq_min);
    defaults.iq_max = reader.declare<double>("computed_torque.iq_max", defaults.iq_max);
    for (const char side : {'L','R'}) for (int i=1;i<=7;++i) {
      const std::string joint=std::string(1,side)+"arm"+std::to_string(i)+"_Joint";
      JointTrackingGains g;
      const double missing=std::numeric_limits<double>::quiet_NaN();
      const std::string joint_prefix = "joints." + joint + ".";
      g.ki = reader.declare<double>(joint_prefix + "ki", defaults.ki);
      g.iq_min = reader.declare<double>(joint_prefix + "iq_min", defaults.iq_min);
      g.iq_max = reader.declare<double>(joint_prefix + "iq_max", defaults.iq_max);
      g.kp=reader.declare<double>("joints."+joint+".kp",missing);
      g.kd=reader.declare<double>("joints."+joint+".kd",missing);
      g.max_command_acceleration=reader.declare<double>(
          "joints."+joint+".max_command_acceleration",missing);
      if (!std::isfinite(g.kp) || g.kp<0 || !std::isfinite(g.kd) || g.kd<0 ||
          !finitePositive(g.max_command_acceleration) || !g.validIntegralParameters())
        throw std::runtime_error("missing/invalid computed torque gains for "+joint);
      config.joint_gains.emplace(joint,g);
    }
  }

  if (config.dynamics_calibration_enabled) {
    for (const char side : {'L', 'R'}) {
      for (int number = 1; number <= 7; ++number) {
        const std::string joint =
            std::string(1, side) + "arm" + std::to_string(number) + "_Joint";
        const auto values = reader.declare<std::vector<double>>(
            "dynamics_calibration.inertial_parameters." + joint, {});
        if (values.size() != 10U ||
            !std::all_of(values.begin(), values.end(),
                         [](double value) { return std::isfinite(value); }) ||
            values[0] <= 0.0) {
          throw std::runtime_error(
              "invalid forcectrl_processor dynamics calibration for " + joint +
              ": expected 10 finite values and positive mass");
        }
        std::array<double, 10> parameters{};
        std::copy(values.begin(), values.end(), parameters.begin());
        config.inertial_parameters.emplace(joint, parameters);
      }
    }
  }

  if (!finitePositive(control_frequency_hz)) {
    throw std::runtime_error(
        "forcectrl_processor requires a finite positive control frequency");
  }
  if (config.dynamics_mode != "gravity" &&
      config.dynamics_mode != "bias" &&
      config.dynamics_mode != "full_dynamics" &&
      config.dynamics_mode != "full_dynamics_actual_velocity" &&
      config.dynamics_mode != kTargetFeedforwardMode) {
    throw std::runtime_error(
        "forcectrl_processor.dynamics_mode must be gravity, bias, "
        "full_dynamics, full_dynamics_actual_velocity, or target_feedforward");
  }
  if (!finitePositive(config.body_state_timeout_sec)) {
    throw std::runtime_error(
        "forcectrl_processor.body_state_timeout_sec must be finite and > 0");
  }
  if (config.urdf_path.empty()) {
    throw std::runtime_error("urdf_path must not be empty");
  }
  config.urdf_path = resolveConfiguredPath(config.urdf_path);

  std::unordered_set<std::string> context_seen;
  for (const auto& joint : config.context_joints) {
    if (joint.empty() || !context_seen.insert(joint).second) {
      throw std::runtime_error(
          "invalid forcectrl_processor context joint: " + joint);
    }
  }

  const auto& observer = config.momentum_observer;
  const auto& residual = config.residual_compensation;
  if (residual.enabled &&
      (!finitePositive(observer.observer_bandwidth_hz) ||
       observer.observer_bandwidth_hz >= 0.5 * control_frequency_hz ||
       !finitePositive(observer.reset_dt_sec) ||
       !std::isfinite(residual.compensation_gain) ||
       residual.compensation_gain < 0.0 ||
       residual.compensation_gain > 1.0 ||
       !finiteUnitInterval(residual.max_torque_fraction_of_effort_limit) ||
       !finitePositive(residual.max_rate_fraction_of_effort_limit_per_sec))) {
    throw std::runtime_error(
        "invalid forcectrl_processor residual/observer configuration");
  }

  return config;
}

}  // namespace force_control

namespace force_control {
namespace {
TrajectoryConfig loadBatchAt(rclcpp::Node& node, const std::string& trajectory_prefix,
    const std::string& batch_prefix, double frequency, const std::string& body_topic) {
  auto config=ForceConfigLoader::loadTrajectory(node,trajectory_prefix,frequency,body_topic);
  PrefixedParameterReader reader(node,batch_prefix);
  config.connect_time_theshold=reader.declare<double>("connect_time_theshold",0.02);
  const auto capacity=reader.declare<int64_t>("max_points",4096);
  if (!std::isfinite(config.connect_time_theshold) || config.connect_time_theshold<0 ||
      config.connect_time_theshold>30 || capacity<2 || capacity>100000 ||
      config.sample_time_mode!="timestamp_buffered")
    throw std::runtime_error("Invalid batch trajectory: threshold seconds in [0,30], max_points in [2,100000], timestamp_buffered required");
  config.batch_max_points=capacity;
  config.batch_joint_selection=true;
  config.reference_trace_path=reader.declare<std::string>("reference_trace.path", "");
  const auto rows=reader.declare<int64_t>("reference_trace.max_rows",20000);
  const auto stride=reader.declare<int64_t>("reference_trace.stride",1);
  if (rows<1 || rows>100000 || stride<1 || stride>1000)
    throw std::runtime_error("Invalid batch reference trace: max_rows in [1,100000], stride in [1,1000]");
  config.reference_trace_max_rows=rows;
  config.reference_trace_stride=stride;
  return config;
}

TrajectoryProfile loadProfile(rclcpp::Node& node, const std::string& prefix,
    const std::string& body_topic, bool legacy=false) {
  const auto trajectory_prefix=legacy ? "viservo.force_control" : prefix;
  const auto batch_prefix=legacy ? "batch_trajectory" : prefix;
  try {
    const double period=ForceConfigLoader::loadControlPeriod(node,trajectory_prefix);
    auto config=loadBatchAt(node,trajectory_prefix,batch_prefix,1.0/period,body_topic);
    const double horizon=config.prediction_horizon_sec.value_or(3*config.input_period_sec);
    const double default_delay=std::max(horizon+config.preview_buffer_margin_sec,
        period+config.connect_time_theshold+config.input_period_sec)+config.input_period_sec;
    PrefixedParameterReader reader(node,batch_prefix);
    const double delay=reader.declare<double>(
        legacy ? "shared_timeline.playback_delay_sec" : "playback_delay_sec",default_delay);
    // Signed reference-clock offset: future-dated batches can supply preview
    // even when delay is zero/negative. Actual knots govern splice admission.
    if (!std::isfinite(delay) || std::abs(delay)>30)
      throw std::runtime_error("playback_delay_sec must be finite and in [-30, 30] seconds");
    return {std::move(config),delay};
  } catch (const std::exception& error) {
    throw std::runtime_error(prefix+": "+error.what());
  }
}
}  // namespace

TrajectoryConfig ForceConfigLoader::loadBatchTrajectory(rclcpp::Node& node,
    double frequency, const std::string& body_topic) {
  const auto prefix=trajectoryPrefix(node,"viservo.force_control");
  return loadBatchAt(node,prefix,prefix=="viservo.force_control" ? "batch_trajectory" : prefix,
                     frequency,body_topic);
}

TrajectoryProfiles ForceConfigLoader::loadTrajectoryProfiles(
    rclcpp::Node& node, const std::string& body_topic) {
  if (!hasTrajectoryProfiles(node)) {
    const auto profile=loadProfile(node,"legacy trajectory",body_topic,true);
    return {profile,profile,false};
  }
  // A partially migrated YAML must not silently mix new and legacy settings.
  const auto& overrides=node.get_node_parameters_interface()->get_parameter_overrides();
  for (const auto& item:overrides) {
    if (item.first.rfind("viservo.force_control.",0)==0 ||
        (item.first.rfind("batch_trajectory.",0)==0 && item.first!="batch_trajectory.enabled"))
      throw std::runtime_error("trajectory_mpc profiles cannot be mixed with legacy tuning: "+item.first);
  }
  for (const auto* mode:{"teleop","model"}) {
    const std::string prefix=std::string("trajectory_mpc.")+mode;
    const bool present=std::any_of(overrides.begin(),overrides.end(),[&](const auto& item) {
      return item.first.rfind(prefix+".",0)==0;
    }) || !node.list_parameters({prefix},0).names.empty();
    if (!present) throw std::runtime_error(prefix+" is required when trajectory_mpc profiles are configured");
    const std::string key=prefix+".timing.control_period_sec";
    if (!configuredParameter(node,key) &&
        !configuredParameter(node,"trajectory_mpc.common.timing.control_period_sec"))
      throw std::runtime_error(key+" or trajectory_mpc.common.timing.control_period_sec is required");
  }
  return {loadProfile(node,"trajectory_mpc.teleop",body_topic),
          loadProfile(node,"trajectory_mpc.model",body_topic),true};
}
}
