// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#include "ik_config_sections.h"
#include <morphilog.h>
#include "kinematic_waist.h"
#include "kinematic_utils.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <yaml-cpp/yaml.h>
#include <Eigen/Geometry>

namespace ik::express_core {
//
// Created by robot on 2025/12/16.
//

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif













namespace
{

int loadIntOrDefault(const YAML::Node & node, const char * key, int defaultValue)
{
  return node[key] ? node[key].as<int>() : defaultValue;
}

YAML::Node waistAxisNode(
  const YAML::Node & config, const char * preferredKey,
  const char * legacyKey)
{
  const YAML::Node preferred = config[preferredKey];
  return preferred ? preferred : config[legacyKey];
}

float loadWaistAxisFloat(
  const YAML::Node & config,
  const char * preferredKey,
  const char * legacyKey,
  const char * field,
  float defaultValue)
{
  const YAML::Node axis = waistAxisNode(config, preferredKey, legacyKey);
  if (!axis || !axis[field]) {
    return defaultValue;
  }
  return axis[field].as<float>();
}

float loadWaistAxisSearchFloat(
  const YAML::Node & config,
  const char * preferredKey,
  const char * legacyKey,
  const char * searchField,
  const char * legacyField,
  float defaultValue)
{
  const YAML::Node axis = waistAxisNode(config, preferredKey, legacyKey);
  if (!axis) {
    return defaultValue;
  }
  if (axis[searchField]) {
    return axis[searchField].as<float>();
  }
  if (axis[legacyField]) {
    return axis[legacyField].as<float>();
  }
  return defaultValue;
}

float loadNestedFloatOrDefault(
  const YAML::Node & config,
  const char * parentKey,
  const char * key,
  float defaultValue)
{
  const YAML::Node parent = config[parentKey];
  if (!parent || !parent[key]) {
    return defaultValue;
  }
  return parent[key].as<float>();
}

float loadNestedFloatOrDefault(
  const YAML::Node & config,
  const char * parentKey,
  const char * preferredKey,
  const char * legacyKey,
  float defaultValue)
{
  const YAML::Node parent = config[parentKey];
  if (!parent) {
    return defaultValue;
  }
  if (parent[preferredKey]) {
    return parent[preferredKey].as<float>();
  }
  if (parent[legacyKey]) {
    return parent[legacyKey].as<float>();
  }
  return defaultValue;
}

float loadNestedFloatOrDefault(
  const YAML::Node & config,
  const char * parentKey,
  const char * keyA,
  const char * keyB,
  const char * keyC,
  float defaultValue)
{
  const YAML::Node parent = config[parentKey];
  if (!parent) {
    return defaultValue;
  }
  if (parent[keyA]) {
    return parent[keyA].as<float>();
  }
  if (parent[keyB]) {
    return parent[keyB].as<float>();
  }
  if (parent[keyC]) {
    return parent[keyC].as<float>();
  }
  return defaultValue;
}

template<typename Derived>
std::string formatEigenValue(const Eigen::MatrixBase<Derived> & value)
{
  std::ostringstream oss;
  oss << value;
  return oss.str();
}

Eigen::Matrix4f translation(float px, float py, float pz)
{
  Eigen::Matrix4f trans = Eigen::Matrix4f::Identity();
  trans(0, 3) = px;
  trans(1, 3) = py;
  trans(2, 3) = pz;
  return trans;
}

Eigen::Matrix4f rotY(float theta, float px, float py, float pz)
{
  Eigen::Matrix4f rot = Eigen::Matrix4f::Identity();
  rot.row(0) << std::cos(theta), 0, std::sin(theta), px;
  rot.row(1) << 0, 1, 0, py;
  rot.row(2) << -std::sin(theta), 0, std::cos(theta), pz;
  return rot;
}

Eigen::Matrix4f rotX(float theta)
{
  Eigen::Matrix4f rot = Eigen::Matrix4f::Identity();
  rot.block<3, 3>(0, 0) = Eigen::AngleAxisf(theta, Eigen::Vector3f::UnitX()).toRotationMatrix();
  return rot;
}

Eigen::Matrix4f rotZ(float theta, float px, float py, float pz)
{
  Eigen::Matrix4f rot = Eigen::Matrix4f::Identity();
  rot.row(0) << std::cos(theta), -std::sin(theta), 0, px;
  rot.row(1) << std::sin(theta), std::cos(theta), 0, py;
  rot.row(2) << 0, 0, 1, pz;
  return rot;
}

}  // namespace

void WaistKinematic::init(const std::string& yamlFilePath)
{
    init(loadIkConfigSection(yamlFilePath));
}

void WaistKinematic::init(const YAML::Node& config)
{
  try {
    const std::string type = config["waist_type"] ? config["waist_type"].as<std::string>() : "lift";
    if (type != "lift" && type != "rotation") {
      throw std::invalid_argument("waist_type must be lift or rotation");
    }
    waistType = type == "rotation" ? WaistType::kRotation : WaistType::kLift;

    // left shoulder
    std::vector<float> _leftWaistTshoulderX =
      config["left_waist_T_shoulder"]["x"].as<std::vector<float>>();
    std::vector<float> _leftWaistTshoulderY =
      config["left_waist_T_shoulder"]["y"].as<std::vector<float>>();
    std::vector<float> _leftWaistTshoulderZ =
      config["left_waist_T_shoulder"]["z"].as<std::vector<float>>();
    std::vector<float> _leftWaistTshoulderP =
      config["left_waist_T_shoulder"]["p"].as<std::vector<float>>();

    leftWaistTshoulder = Eigen::Matrix4f::Identity();
    leftWaistTshoulder.block<3, 1>(0, 0) << Eigen::Map<const Eigen::VectorXf>(
      _leftWaistTshoulderX.data(), _leftWaistTshoulderX.size());
    leftWaistTshoulder.block<3, 1>(0, 1) << Eigen::Map<const Eigen::VectorXf>(
      _leftWaistTshoulderY.data(), _leftWaistTshoulderY.size());
    leftWaistTshoulder.block<3, 1>(0, 2) << Eigen::Map<const Eigen::VectorXf>(
      _leftWaistTshoulderZ.data(), _leftWaistTshoulderZ.size());
    leftWaistTshoulder.block<3, 1>(0, 3) << Eigen::Map<const Eigen::VectorXf>(
      _leftWaistTshoulderP.data(), _leftWaistTshoulderP.size());
    rawLeftWaistTshoulder = leftWaistTshoulder;

    LOG_INFO("leftWaistTshoulder:\n%s", formatEigenValue(leftWaistTshoulder).c_str());

    // right shoulder
    std::vector<float> _rightWaistTshoulderX =
      config["right_waist_T_shoulder"]["x"].as<std::vector<float>>();
    std::vector<float> _rightWaistTshoulderY =
      config["right_waist_T_shoulder"]["y"].as<std::vector<float>>();
    std::vector<float> _rightWaistTshoulderZ =
      config["right_waist_T_shoulder"]["z"].as<std::vector<float>>();
    std::vector<float> _rightWaistTshoulderP =
      config["right_waist_T_shoulder"]["p"].as<std::vector<float>>();

    rightWaistTshoulder = Eigen::Matrix4f::Identity();
    rightWaistTshoulder.block<3, 1>(0, 0) << Eigen::Map<const Eigen::VectorXf>(
      _rightWaistTshoulderX.data(), _rightWaistTshoulderX.size());
    rightWaistTshoulder.block<3, 1>(0, 1) << Eigen::Map<const Eigen::VectorXf>(
      _rightWaistTshoulderY.data(), _rightWaistTshoulderY.size());
    rightWaistTshoulder.block<3, 1>(0, 2) << Eigen::Map<const Eigen::VectorXf>(
      _rightWaistTshoulderZ.data(), _rightWaistTshoulderZ.size());
    rightWaistTshoulder.block<3, 1>(0, 3) << Eigen::Map<const Eigen::VectorXf>(
      _rightWaistTshoulderP.data(), _rightWaistTshoulderP.size());
    rawRightWaistTshoulder = rightWaistTshoulder;

    LOG_INFO("rightWaistTshoulder:\n%s", formatEigenValue(rightWaistTshoulder).c_str());
    // waist range

    baseXLowerBound = loadWaistAxisFloat(
      config, "base_x", "base_x", "lower_bound", baseXLowerBound);
    baseXUpperBound = loadWaistAxisFloat(
      config, "base_x", "base_x", "upper_bound", baseXUpperBound);
    baseXSearchLowerBound = loadWaistAxisSearchFloat(
      config, "base_x", "base_x", "search_lower_bound", "lower_bound", baseXSearchLowerBound);
    baseXSearchUpperBound = loadWaistAxisSearchFloat(
      config, "base_x", "base_x", "search_upper_bound", "upper_bound", baseXSearchUpperBound);
    baseXSearchStep = loadWaistAxisFloat(
      config, "base_x", "base_x", "search_step", baseXSearchStep);

    baseYLowerBound = loadWaistAxisFloat(
      config, "base_y", "base_y", "lower_bound", baseYLowerBound);
    baseYUpperBound = loadWaistAxisFloat(
      config, "base_y", "base_y", "upper_bound", baseYUpperBound);
    baseYSearchLowerBound = loadWaistAxisSearchFloat(
      config, "base_y", "base_y", "search_lower_bound", "lower_bound", baseYSearchLowerBound);
    baseYSearchUpperBound = loadWaistAxisSearchFloat(
      config, "base_y", "base_y", "search_upper_bound", "upper_bound", baseYSearchUpperBound);
    baseYSearchStep = loadWaistAxisFloat(
      config, "base_y", "base_y", "search_step", baseYSearchStep);

    baseYawLowerBound = loadWaistAxisFloat(
      config, "base_yaw", "base_yaw", "lower_bound", baseYawLowerBound);
    baseYawUpperBound = loadWaistAxisFloat(
      config, "base_yaw", "base_yaw", "upper_bound", baseYawUpperBound);
    baseYawSearchLowerBound = loadWaistAxisSearchFloat(
      config, "base_yaw", "base_yaw", "search_lower_bound", "lower_bound", baseYawSearchLowerBound);
    baseYawSearchUpperBound = loadWaistAxisSearchFloat(
      config, "base_yaw", "base_yaw", "search_upper_bound", "upper_bound", baseYawSearchUpperBound);
    baseYawSearchStep = loadWaistAxisFloat(
      config, "base_yaw", "base_yaw", "search_step", baseYawSearchStep);

    heightLowerBound = loadWaistAxisFloat(
      config, "waist_height", "height", "lower_bound", heightLowerBound);
    heightUpperBound = loadWaistAxisFloat(
      config, "waist_height", "height", "upper_bound", heightUpperBound);
    heightSearchLowerBound = loadWaistAxisSearchFloat(
      config, "waist_height", "height", "search_lower_bound", "lower_bound", heightSearchLowerBound);
    heightSearchUpperBound = loadWaistAxisSearchFloat(
      config, "waist_height", "height", "search_upper_bound", "upper_bound", heightSearchUpperBound);
    heightSearchStep = loadWaistAxisFloat(
      config, "waist_height", "height", "search_step", heightSearchStep);

    pitchLowerBound = loadWaistAxisFloat(
      config, "waist_pitch", "pitch", "lower_bound", pitchLowerBound);
    pitchUpperBound = loadWaistAxisFloat(
      config, "waist_pitch", "pitch", "upper_bound", pitchUpperBound);
    pitchSearchLowerBound = loadWaistAxisSearchFloat(
      config, "waist_pitch", "pitch", "search_lower_bound", "lower_bound", pitchSearchLowerBound);
    pitchSearchUpperBound = loadWaistAxisSearchFloat(
      config, "waist_pitch", "pitch", "search_upper_bound", "upper_bound", pitchSearchUpperBound);
    pitchSearchStep = loadWaistAxisFloat(
      config, "waist_pitch", "pitch", "search_step", pitchSearchStep);

    yawLowerBound = loadWaistAxisFloat(
      config, "waist_yaw", "yaw", "lower_bound", yawLowerBound);
    yawUpperBound = loadWaistAxisFloat(
      config, "waist_yaw", "yaw", "upper_bound", yawUpperBound);
    yawSearchLowerBound = loadWaistAxisSearchFloat(
      config, "waist_yaw", "yaw", "search_lower_bound", "lower_bound", yawSearchLowerBound);
    yawSearchUpperBound = loadWaistAxisSearchFloat(
      config, "waist_yaw", "yaw", "search_upper_bound", "upper_bound", yawSearchUpperBound);
    yawSearchStep = loadWaistAxisFloat(
      config, "waist_yaw", "yaw", "search_step", yawSearchStep);

    if (const auto motion=config["waist_motion"]) {
      if (!motion.IsMap()) throw std::invalid_argument("waist_motion must be a map");
      if (motion["enabled"]) waistMotion.enabled=motion["enabled"].as<bool>();
      if (motion["local_samples"]) waistMotion.local_samples=motion["local_samples"].as<int>();
      if (motion["yaw_time_normalization"])
        waistMotion.yaw_time_normalization=motion["yaw_time_normalization"].as<bool>();
      if (motion["pitch_time_normalization"])
        waistMotion.pitch_time_normalization=motion["pitch_time_normalization"].as<bool>();
#define LOAD_MOTION(name) if (motion[#name]) waistMotion.name=motion[#name].as<float>();
      LOAD_MOTION(nominal_dt) LOAD_MOTION(min_dt) LOAD_MOTION(reset_gap) LOAD_MOTION(min_step)
      LOAD_MOTION(pitch_acceleration_reference) LOAD_MOTION(yaw_acceleration_reference)
      LOAD_MOTION(pitch_acceleration_weight) LOAD_MOTION(yaw_acceleration_weight)
      LOAD_MOTION(position_cost_scale)
      LOAD_MOTION(yaw_reference_dt) LOAD_MOTION(pitch_reference_dt)
#undef LOAD_MOTION
      if (const auto ret=motion["pitch_return"]) {
        if (!ret.IsMap()) throw std::invalid_argument("pitch_return must be a map");
        if (ret["enabled"]) waistMotion.pitch_return.enabled=ret["enabled"].as<bool>();
#define LOAD_RETURN(name) if (ret[#name]) waistMotion.pitch_return.name=ret[#name].as<float>();
        LOAD_RETURN(slow_distance) LOAD_RETURN(acceleration_multiplier)
        LOAD_RETURN(max_return_speed) LOAD_RETURN(slowdown_time_constant)
        LOAD_RETURN(speed_reference) LOAD_RETURN(speed_weight)
        LOAD_RETURN(proposal_deceleration) LOAD_RETURN(direction_blend_speed)
#undef LOAD_RETURN
      }
      waistMotion.validate();
    }
    maxWaistSample = std::max(
      1, loadIntOrDefault(
        config, "max_waist_sample", maxWaistSample));
    if (const auto parallel = config["parallel_waist_sampling"]) {
      if (!parallel.IsMap()) throw std::invalid_argument("parallel_waist_sampling must be a map");
      if (parallel["enabled"]) parallelWaistSampling = parallel["enabled"].as<bool>();
      if (parallel["workers"]) waistSamplingWorkers = parallel["workers"].as<int>();
      if (waistSamplingWorkers < 1 || waistSamplingWorkers > 12)
        throw std::invalid_argument("parallel_waist_sampling.workers must be in [1, 12]");
    }

    waistHeuristicWeights.position_error = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_weights",
      "position_error",
      waistHeuristicWeights.position_error);
    waistHeuristicWeights.orientation_error = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_weights",
      "orientation_error",
      waistHeuristicWeights.orientation_error);
    waistHeuristicWeights.base_delta = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_weights",
      "base_delta",
      waistHeuristicWeights.base_delta);
    waistHeuristicWeights.waist_delta = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_weights",
      "waist_delta",
      waistHeuristicWeights.waist_delta);
    waistHeuristicWeights.waist_target = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_weights",
      "waist_target",
      "waist_zero",
      waistHeuristicWeights.waist_target);
    try {
      waistHeuristicWeights.waist_yaw_target_scale = loadNestedFloatOrDefault(
        config, "waist_heuristic_weights", "waist_yaw_target_scale", 1.0f);
    } catch (const YAML::Exception&) {
      throw std::invalid_argument("waist_yaw_target_scale must be a finite nonnegative number");
    }
    const auto yawWeight = config["waist_heuristic_weights"]["waist_yaw_target_weight"];
    if (yawWeight) {
      try {
        waistHeuristicWeights.waist_yaw_target_weight = yawWeight.as<float>();
      } catch (const YAML::Exception&) {
        throw std::invalid_argument("waist_yaw_target_weight must be a finite nonnegative number");
      }
      if (!std::isfinite(*waistHeuristicWeights.waist_yaw_target_weight) ||
          *waistHeuristicWeights.waist_yaw_target_weight < 0.0f)
        throw std::invalid_argument("waist_yaw_target_weight must be a finite nonnegative number");
    }
    waistHeuristicWeights.manipulability = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_weights",
      "manipulability",
      waistHeuristicWeights.manipulability);
    const auto dynamic = config["waist_target_dynamic"];
    if (dynamic) {
      if (!dynamic.IsMap()) throw std::invalid_argument("waist_target_dynamic must be a map");
      if (dynamic["enabled"]) waistTargetDynamic.enabled = dynamic["enabled"].as<bool>();
      waistTargetDynamic.near_distance = loadNestedFloatOrDefault(config, "waist_target_dynamic", "near_distance", waistTargetDynamic.near_distance);
      waistTargetDynamic.far_distance = loadNestedFloatOrDefault(config, "waist_target_dynamic", "far_distance", waistTargetDynamic.far_distance);
      waistTargetDynamic.min_weight = loadNestedFloatOrDefault(config, "waist_target_dynamic", "min_weight", waistTargetDynamic.min_weight);
      waistTargetDynamic.max_weight = loadNestedFloatOrDefault(config, "waist_target_dynamic", "max_weight", waistTargetDynamic.max_weight);
    }
    waistTargetDynamic.validate();
    waistHeuristicWeights.arm_delta = loadNestedFloatOrDefault(
      config, "waist_heuristic_weights", "arm_delta", waistHeuristicWeights.arm_delta);
    const auto jointWeightsParent = config["waist_heuristic_weights"];
    if (jointWeightsParent && jointWeightsParent["arm_joint_delta"]) {
      const auto armJointWeights = jointWeightsParent["arm_joint_delta"];
      if (!armJointWeights.IsSequence() || armJointWeights.size()!=7)
        throw std::invalid_argument("arm_joint_delta must contain seven J1..J7 weights");
      for (std::size_t i=0;i<7;++i)
        waistHeuristicWeights.arm_joint_delta[i]=armJointWeights[i].as<float>();
    }
    for (float weight : waistHeuristicWeights.arm_joint_delta)
      if (!std::isfinite(weight) || weight<0.0f)
        throw std::invalid_argument("arm_joint_delta weights must be finite and nonnegative");
    waistHeuristicWeights.left_theta_target = loadNestedFloatOrDefault(
      config, "waist_heuristic_weights", "left_theta_target", waistHeuristicWeights.left_theta_target);
    waistHeuristicWeights.right_theta_target = loadNestedFloatOrDefault(
      config, "waist_heuristic_weights", "right_theta_target", waistHeuristicWeights.right_theta_target);
    waistHeuristicWeights.left_theta_delta = loadNestedFloatOrDefault(
      config, "waist_heuristic_weights", "left_theta_delta", waistHeuristicWeights.left_theta_delta);
    waistHeuristicWeights.right_theta_delta = loadNestedFloatOrDefault(
      config, "waist_heuristic_weights", "right_theta_delta", waistHeuristicWeights.right_theta_delta);
    {
      const YAML::Node weightsNode = config["waist_heuristic_weights"];
      if (weightsNode && weightsNode["base_invert_enable"]) {
        waistHeuristicWeights.enable_base_invert =
          weightsNode["base_invert_enable"].as<bool>();
      }
    }
    waistHeuristicWeights.base_invert = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_weights",
      "base_invert_weight",
      waistHeuristicWeights.base_invert);
    for (float weight : {waistHeuristicWeights.position_error, waistHeuristicWeights.orientation_error,
                         waistHeuristicWeights.base_delta, waistHeuristicWeights.waist_delta,
                         waistHeuristicWeights.waist_target, waistHeuristicWeights.waist_yaw_target_scale,
                         waistHeuristicWeights.manipulability,
                         waistHeuristicWeights.base_invert, waistHeuristicWeights.arm_delta,
                         waistHeuristicWeights.left_theta_target, waistHeuristicWeights.right_theta_target,
                         waistHeuristicWeights.left_theta_delta, waistHeuristicWeights.right_theta_delta}) {
      if (!std::isfinite(weight) || weight < 0.0f)
        throw std::invalid_argument("waist_heuristic_weights must be finite and nonnegative");
    }

    if (config["waist_heuristic_targets"] && config["waist_heuristic_targets"]["yaw_from_hand_midpoint"]) {
      try {
        yawTargetFromHandMidpoint_ = config["waist_heuristic_targets"]["yaw_from_hand_midpoint"].as<bool>();
      } catch (const YAML::Exception&) {
        throw std::invalid_argument("waist_heuristic_targets.yaw_from_hand_midpoint must be a boolean");
      }
    }
    if (config["waist_heuristic_targets"] && config["waist_heuristic_targets"]["yaw_midpoint_source"]) {
      const auto source = config["waist_heuristic_targets"]["yaw_midpoint_source"].as<std::string>();
      if (source != "target_pose" && source != "measured_wrist")
        throw std::invalid_argument("yaw_midpoint_source must be target_pose or measured_wrist");
      yawMidpointUsesMeasuredWrists_ = source == "measured_wrist";
    }
    waistHeuristicTargets.waist_height = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_targets",
      "waistHeightTarget",
      "waist_height_target",
      "waist_height",
      waistHeuristicTargets.waist_height);
    waistHeuristicTargets.waist_pitch = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_targets",
      "waistPitchTarget",
      "waist_pitch_target",
      "waist_pitch",
      waistHeuristicTargets.waist_pitch);
    waistHeuristicTargets.waist_yaw = loadNestedFloatOrDefault(
      config,
      "waist_heuristic_targets",
      "waistYawTarget",
      "waist_yaw_target",
      "waist_yaw",
      waistHeuristicTargets.waist_yaw);
    waistHeuristicTargets.left_theta = loadNestedFloatOrDefault(
      config, "waist_heuristic_targets", "leftThetaTarget", "left_theta_target", waistHeuristicTargets.left_theta);
    waistHeuristicTargets.right_theta = loadNestedFloatOrDefault(
      config, "waist_heuristic_targets", "rightThetaTarget", "right_theta_target", waistHeuristicTargets.right_theta);
    if (!std::isfinite(waistHeuristicTargets.left_theta) || !std::isfinite(waistHeuristicTargets.right_theta))
      throw std::invalid_argument("theta targets must be finite");

    if (config["base_link_Z_waist"]) {
      baseLinkZWaist = config["base_link_Z_waist"].as<float>();
    }
    if (config["base_link_X_waist"]) baseLinkXWaist = config["base_link_X_waist"].as<float>();
    if (config["pitch_roll_axis_distance"]) pitchRollAxisDistance = config["pitch_roll_axis_distance"].as<float>();
    if (!std::isfinite(baseLinkZWaist) || !std::isfinite(baseLinkXWaist) ||
        !std::isfinite(pitchRollAxisDistance)) {
      throw std::invalid_argument("waist geometry must be finite");
    }

    // waist joint direction
    waistJointDirection = config["waist_joint_direction"].as<std::vector<int>>();
    // waist joint name
    waistJointName = config["joint_names"].as<std::vector<std::string>>();


    LOG_INFO("Waist Kinematic Yaml File Load Finish!");
    LOG_INFO(
      "Waist heuristic weights: position_error=%f, orientation_error=%f, base_delta=%f, waist_delta=%f, waist_target=%f, manipulability=%f",
      waistHeuristicWeights.position_error,
      waistHeuristicWeights.orientation_error,
      waistHeuristicWeights.base_delta,
      waistHeuristicWeights.waist_delta,
      waistHeuristicWeights.waist_target,
      waistHeuristicWeights.manipulability);
    LOG_INFO(
      "Waist heuristic targets: waistHeightTarget=%f, waistPitchTarget=%f, waistYawTarget=%f",
      waistHeuristicTargets.waist_height,
      waistHeuristicTargets.waist_pitch,
      waistHeuristicTargets.waist_yaw);
    LOG_INFO(
      "Base invert penalty: enable=%d, weight=%f",
      waistHeuristicWeights.enable_base_invert ? 1 : 0,
      waistHeuristicWeights.base_invert);
  } catch (const YAML::Exception & e) {
    throw std::runtime_error("Invalid waist configuration: " + std::string(e.what()));
  }
}

void WaistKinematic::setShoulderOffsets(float leftOffset, float rightOffset)
{
  if (!std::isfinite(leftOffset) || !std::isfinite(rightOffset)) {
    throw std::invalid_argument("waist shoulder offsets must be finite");
  }
  leftWaistTshoulder = rawLeftWaistTshoulder * rotY(leftOffset, 0, 0, 0);
  rightWaistTshoulder = rawRightWaistTshoulder * rotY(rightOffset, 0, 0, 0);
  // At literal zero waist coordinates both waist types reduce to this
  // translation. Do not clamp to runtime limits or follow a sampled posture.
  const Eigen::Vector3f origin(baseLinkXWaist, 0, baseLinkZWaist);
  zeroWaistShoulders = {origin + leftWaistTshoulder.block<3,1>(0,3),
                       origin + rightWaistTshoulder.block<3,1>(0,3)};
}

ik::WaistFeedbackGeometry WaistKinematic::feedbackGeometry() const {
    ik::WaistFeedbackGeometry g;
    g.lift=!isRotationWaist(); g.base_x=baseLinkXWaist; g.base_z=baseLinkZWaist;
    g.pitch_roll_distance=pitchRollAxisDistance;
    g.shoulders={leftWaistTshoulder.cast<double>(),rightWaistTshoulder.cast<double>()};
    for (int i=0;i<3;++i) g.direction[i]=waistJointDirection.at(i);
    return g;
}

void WaistKinematic::forward(
  float & baseX, float & baseY, float & baseYaw,
  float & height, float & pitch, float & yaw,
  Eigen::Matrix4f & leftBodyTshoulder,
  Eigen::Matrix4f & rightBodyTshoulder,
  Eigen::Matrix4f & bodyTwaist)
{

  auto clampAxis = [](float & value, float lowerBound, float upperBound, const char * name) {
      if (value > upperBound) {
        LOG_INFO("%s over upperbound: %f", name, value);
        value = upperBound;
      }

      if (value < lowerBound) {
        LOG_INFO("%s over lowerbound: %f", name, value);
        value = lowerBound;
      }
    };

  clampAxis(height, heightLowerBound, heightUpperBound, "height");
  clampAxis(pitch, pitchLowerBound, pitchUpperBound, "pitch");
  clampAxis(yaw, yawLowerBound, yawUpperBound, "yaw");

  const Eigen::Matrix4f bodyTbase =
    translation(baseX, baseY, 0.0f) *
    rotZ(baseYaw, 0, 0, 0);
  if (isRotationWaist()) {
    bodyTwaist = bodyTbase *
      translation(baseLinkXWaist, 0, baseLinkZWaist - pitchRollAxisDistance) *
      rotZ(height, 0, 0, 0) * rotY(pitch, 0, 0, 0) *
      translation(0, 0, pitchRollAxisDistance) * rotX(yaw);
  } else {
    bodyTwaist = bodyTbase * translation(baseLinkXWaist, 0, height + baseLinkZWaist) *
      rotY(pitch, 0, 0, 0) * rotZ(yaw, 0, 0, 0);
  }

  leftBodyTshoulder = bodyTwaist * leftWaistTshoulder;
  rightBodyTshoulder = bodyTwaist * rightWaistTshoulder;
}

void WaistKinematic::forward(
  float & height, float & pitch, float & yaw,
  Eigen::Matrix4f & leftBodyTshoulder,
  Eigen::Matrix4f & rightBodyTshoulder,
  Eigen::Matrix4f & bodyTwaist)
{
  float baseX = 0.0f;
  float baseY = 0.0f;
  float baseYaw = 0.0f;
  forward(baseX, baseY, baseYaw, height, pitch, yaw, leftBodyTshoulder, rightBodyTshoulder, bodyTwaist);
}

bool WaistKinematic::setRuntimeWaistLimits(
  float heightLower, float heightUpper,
  float pitchLower, float pitchUpper,
  float yawLower, float yawUpper)
{
  const bool finite =
    std::isfinite(heightLower) && std::isfinite(heightUpper) &&
    std::isfinite(pitchLower) && std::isfinite(pitchUpper) &&
    std::isfinite(yawLower) && std::isfinite(yawUpper);
  if (!finite || heightLower > heightUpper || pitchLower > pitchUpper || yawLower > yawUpper) {
    return false;
  }
  heightLowerBound = heightLower;
  heightUpperBound = heightUpper;
  pitchLowerBound = pitchLower;
  pitchUpperBound = pitchUpper;
  yawLowerBound = yawLower;
  yawUpperBound = yawUpper;
  return true;
}
}  // namespace ik::express_core
