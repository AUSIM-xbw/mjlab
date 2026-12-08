#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

#include <Eigen/Core>

namespace parallel_joint_kinematics
{

inline constexpr std::size_t kCoordinateCount = 2;
inline constexpr std::size_t kActuatorCount = 2;

enum class Attachment
{
  kBase,
  kPlatform,
};

const char * toString(Attachment attachment) noexcept;
Attachment attachmentFromString(std::string_view value);

struct RevoluteAxis
{
  std::string name;
  Eigen::Vector3d point{Eigen::Vector3d::Zero()};
  Eigen::Vector3d direction{Eigen::Vector3d::Zero()};
};

struct ParallelJointConfig
{
  using Vector3Array = std::array<Eigen::Vector3d, kActuatorCount>;

  std::string name;
  std::array<std::string, kCoordinateCount> coordinate_names;
  // Each vector is [minimum, maximum], in radians.
  std::array<Eigen::Vector2d, kCoordinateCount> coordinate_ranges;

  std::array<std::string, kActuatorCount> motor_names;
  Vector3Array motor_origins_zero;
  Vector3Array motor_axes_zero;
  Vector3Array crank_points_zero;
  Vector3Array rod_points_zero;
  std::array<double, kActuatorCount> rod_lengths;

  // Ordered from the base toward the terminal platform. Axis i is expressed
  // in the zero-pose frame and is carried by all preceding axes.
  std::array<RevoluteAxis, kCoordinateCount> platform_axes;

  Attachment motor_attachment{Attachment::kBase};
  Attachment rod_attachment{Attachment::kPlatform};
  double geometry_tolerance{1e-9};

  // Throws std::invalid_argument when the mechanism is internally
  // inconsistent. Runtime pose failures are reported by solver result types.
  void validate() const;
};

}  // namespace parallel_joint_kinematics
