#include "parallel_joint_kinematics/config_loader.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace parallel_joint_kinematics
{
namespace
{

YAML::Node required(const YAML::Node & parent, const char * key)
{
  const YAML::Node node = parent[key];
  if (!node || node.IsNull()) {
    throw std::invalid_argument(std::string("missing YAML field '") + key + "'");
  }
  return node;
}

Eigen::Vector3d vector3(const YAML::Node & node, const std::string & field)
{
  if (!node.IsSequence() || node.size() != 3U) {
    throw std::invalid_argument(field + " must be a sequence of 3 numbers");
  }
  Eigen::Vector3d value;
  for (int index = 0; index < 3; ++index) {
    value[index] = node[static_cast<std::size_t>(index)].as<double>();
  }
  return value;
}

Eigen::Vector2d vector2(const YAML::Node & node, const std::string & field)
{
  if (!node.IsSequence() || node.size() != 2U) {
    throw std::invalid_argument(field + " must be a sequence of 2 numbers");
  }
  Eigen::Vector2d value;
  for (int index = 0; index < 2; ++index) {
    value[index] = node[static_cast<std::size_t>(index)].as<double>();
  }
  return value;
}

template<typename Destination, typename Parser>
Destination fixedArray(const YAML::Node & node, const std::string & field, Parser parser)
{
  if (!node.IsSequence() || node.size() != Destination{}.size()) {
    throw std::invalid_argument(field + " must contain exactly two entries");
  }
  Destination result;
  for (std::size_t index = 0; index < result.size(); ++index) {
    result[index] = parser(node[index], field + "[" + std::to_string(index) + "]");
  }
  return result;
}

std::array<std::string, kCoordinateCount> names2(
  const YAML::Node & node, const std::string & field)
{
  return fixedArray<std::array<std::string, kCoordinateCount>>(
    node, field, [](const YAML::Node & value, const std::string & name) {
      const std::string parsed = value.as<std::string>();
      if (parsed.empty()) {
        throw std::invalid_argument(name + " must not be empty");
      }
      return parsed;
    });
}

}  // namespace

ParallelJointConfig loadConfigYaml(const std::string & path)
{
  // Startup-only path: parse the external mechanism description into the
  // strongly typed configuration shared by both IK and FK.
  const YAML::Node root = YAML::LoadFile(path);
  const int schema_version = required(root, "schema_version").as<int>();
  if (schema_version != 1) {
    throw std::invalid_argument("unsupported geometry schema_version: " +
      std::to_string(schema_version));
  }

  const YAML::Node units = required(root, "units");
  if (required(units, "length").as<std::string>() != "m" ||
    required(units, "angle").as<std::string>() != "rad")
  {
    throw std::invalid_argument("geometry YAML units must be length=m and angle=rad");
  }

  // Keep YAML parsing here so the solver core remains independent of yaml-cpp.
  ParallelJointConfig config;
  config.name = required(root, "name").as<std::string>();
  config.coordinate_names = names2(required(root, "coordinate_names"), "coordinate_names");
  config.coordinate_ranges = fixedArray<std::array<Eigen::Vector2d, kCoordinateCount>>(
    required(root, "coordinate_ranges"), "coordinate_ranges", vector2);
  config.motor_names = names2(required(root, "motor_names"), "motor_names");
  config.motor_origins_zero = fixedArray<ParallelJointConfig::Vector3Array>(
    required(root, "motor_origins_zero"), "motor_origins_zero", vector3);
  config.motor_axes_zero = fixedArray<ParallelJointConfig::Vector3Array>(
    required(root, "motor_axes_zero"), "motor_axes_zero", vector3);
  config.crank_points_zero = fixedArray<ParallelJointConfig::Vector3Array>(
    required(root, "crank_points_zero"), "crank_points_zero", vector3);
  config.rod_points_zero = fixedArray<ParallelJointConfig::Vector3Array>(
    required(root, "rod_points_zero"), "rod_points_zero", vector3);
  config.rod_lengths = fixedArray<std::array<double, kActuatorCount>>(
    required(root, "rod_lengths"), "rod_lengths", [](const YAML::Node & value, const std::string &) {
      return value.as<double>();
    });

  const YAML::Node axes = required(root, "platform_axes");
  if (!axes.IsSequence() || axes.size() != kCoordinateCount) {
    throw std::invalid_argument("platform_axes must contain exactly two entries");
  }
  for (std::size_t index = 0; index < kCoordinateCount; ++index) {
    const YAML::Node axis = axes[index];
    config.platform_axes[index].name = required(axis, "name").as<std::string>();
    config.platform_axes[index].point = vector3(
      required(axis, "point"), "platform_axes[" + std::to_string(index) + "].point");
    config.platform_axes[index].direction = vector3(
      required(axis, "direction"), "platform_axes[" + std::to_string(index) + "].direction");
  }

  config.motor_attachment = attachmentFromString(
    required(root, "motor_attachment").as<std::string>());
  config.rod_attachment = attachmentFromString(
    required(root, "rod_attachment").as<std::string>());
  if (root["geometry_tolerance"]) {
    config.geometry_tolerance = root["geometry_tolerance"].as<double>();
  }
  // Reject incomplete or physically inconsistent geometry before a solver is
  // exposed to the ROS callbacks.
  config.validate();
  return config;
}

}  // namespace parallel_joint_kinematics
