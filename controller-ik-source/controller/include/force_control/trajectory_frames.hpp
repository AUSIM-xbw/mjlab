#pragma once

#include "force_control/force_control_frame.h"

#ifndef FORCE_CONTROL_STANDALONE
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#endif

namespace force_control {
namespace transport {

#ifdef FORCE_CONTROL_STANDALONE
// In-process equivalents of the fields consumed by the trajectory executor.
struct Time {
  std::int32_t sec{0};
  std::uint32_t nanosec{0};
};
struct Header {
  Time stamp;
};
struct JointState {
  Header header;
  std::vector<std::string> name;
  std::vector<double> position, velocity, effort;
};
struct JointTrajectory {
  struct Point {
    Time time_from_start;
    std::vector<double> positions, velocities, effort;
  };
  Header header;
  std::vector<std::string> joint_names;
  std::vector<Point> points;
};
#else
using Time = builtin_interfaces::msg::Time;
using Header = std_msgs::msg::Header;
using JointState = sensor_msgs::msg::JointState;
using JointTrajectory = trajectory_msgs::msg::JointTrajectory;
#endif

}  // namespace transport

struct TrajectoryOutput {
  struct Acceleration {
    std::vector<std::string> name;
    std::vector<double> value;
  };

  transport::JointState command;
  Acceleration acceleration;
  ForceControlFrame reference;
};

}  // namespace force_control
