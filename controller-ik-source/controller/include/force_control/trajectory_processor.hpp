#pragma once

#include "force_control/config.hpp"
#include "force_control/trajectory_frames.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <variant>
#include <vector>

// Stable controller-facing façade for the complete trajectory subsystem.
// Callers submit the same external inputs, toggle ownership, and request one
// output frame. Cubic interpolation and acceleration MPC live in ROS-free modules.
class TrajectoryProcessor {
 public:
  using Input = std::variant<
      trajectory_msgs::msg::JointTrajectory,
      sensor_msgs::msg::JointState>;

  using Output = force_control::TrajectoryOutput;

  struct SolveFailure {
    std::string joint;
    force_control::AccelerationMpcStatus status;
    force_control::AccelerationMpcDiagnostics solver;
  };
  // Owning snapshots from the last processed frame, before brake replaces a
  // failed solve. Copy under the processor lock; format outside control work.
  std::vector<SolveFailure> solveFailures() const;

  using SteadyNow = std::function<std::int64_t()>;

  TrajectoryProcessor(
      force_control::TrajectoryConfig config,
      rclcpp::Clock::SharedPtr ros_clock,
      rclcpp::Logger logger,
      SteadyNow steady_now = {});
  ~TrajectoryProcessor();

  TrajectoryProcessor(const TrajectoryProcessor&) = delete;
  TrajectoryProcessor& operator=(const TrajectoryProcessor&) = delete;

  // Business API: input, lifecycle, output.
  void submit(Input input);
  // Batch admission and optional sibling-backend admission form one transaction.
  // Called only after activation/feedback seeding; never rebases each packet.
  bool submitBatch(const trajectory_msgs::msg::JointTrajectory& message,
                   const std::function<bool()>& admit_other = {});
  // Negative until the last batch knot is executed, positive during terminal hold.
  std::optional<double> batchTimePastEndSec();
  void requestBatchStop();
  bool batchStopComplete();
  void setActive(bool active);
  [[nodiscard]] Output process();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
