#include "parallel_joint_kinematics/config.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace parallel_joint_kinematics
{

const char * toString(Attachment attachment) noexcept
{
  switch (attachment) {
    case Attachment::kBase:
      return "base";
    case Attachment::kPlatform:
      return "platform";
  }
  return "unknown";
}

Attachment attachmentFromString(std::string_view value)
{
  if (value == "base") {
    return Attachment::kBase;
  }
  if (value == "platform") {
    return Attachment::kPlatform;
  }
  throw std::invalid_argument(
    "attachment must be either 'base' or 'platform', got '" + std::string(value) + "'");
}

void ParallelJointConfig::validate() const
{
  const auto fail = [](const std::string & message) {
      throw std::invalid_argument("Invalid parallel-joint configuration: " + message);
    };

  if (name.empty()) {
    fail("name must not be empty");
  }
  if (!std::isfinite(geometry_tolerance) || geometry_tolerance < 0.0) {
    fail("geometry_tolerance must be finite and non-negative");
  }
  for (std::size_t i = 0; i < kCoordinateCount; ++i) {
    if (coordinate_names[i].empty()) {
      fail("coordinate_names must contain non-empty names");
    }
    if (!coordinate_ranges[i].allFinite() ||
      !(coordinate_ranges[i][0] < coordinate_ranges[i][1]))
    {
      fail("each coordinate range must be finite and increasing");
    }
    if (platform_axes[i].name.empty()) {
      fail("platform axis names must not be empty");
    }
    if (!platform_axes[i].point.allFinite() || !platform_axes[i].direction.allFinite()) {
      fail("platform axis points and directions must be finite");
    }
    if (platform_axes[i].direction.norm() < 1e-12) {
      fail("platform axis directions must be non-zero");
    }
  }
  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    if (motor_names[i].empty()) {
      fail("motor_names must contain non-empty names");
    }
    if (!motor_origins_zero[i].allFinite() || !motor_axes_zero[i].allFinite() ||
      !crank_points_zero[i].allFinite() || !rod_points_zero[i].allFinite())
    {
      fail("all actuator geometry points and axes must be finite");
    }
    if (motor_axes_zero[i].norm() < 1e-12) {
      fail("motor axes must be non-zero");
    }
    if (!std::isfinite(rod_lengths[i]) || rod_lengths[i] <= 0.0) {
      fail("rod lengths must be finite and positive");
    }

    const Eigen::Vector3d crank = crank_points_zero[i] - motor_origins_zero[i];
    const double crank_length = crank.norm();
    if (!std::isfinite(crank_length) || crank_length < 1e-12) {
      fail("crank lengths must be positive");
    }
    const Eigen::Vector3d motor_axis = motor_axes_zero[i].normalized();
    if (std::abs(motor_axis.dot(crank)) > geometry_tolerance) {
      std::ostringstream stream;
      stream << "motor origin " << i
             << " must be the perpendicular projection of its zero crank point";
      fail(stream.str());
    }

    const double zero_rod_length = (rod_points_zero[i] - crank_points_zero[i]).norm();
    if (std::abs(zero_rod_length - rod_lengths[i]) > geometry_tolerance) {
      std::ostringstream stream;
      stream << "rod length " << i
             << " does not close at the zero platform and motor pose";
      fail(stream.str());
    }
  }

  if (motor_attachment == rod_attachment) {
    fail("motor and rod endpoints must be attached to opposite bodies");
  }
}

}  // namespace parallel_joint_kinematics
