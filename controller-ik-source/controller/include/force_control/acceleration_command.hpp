#pragma once

#include "force_control/forcectrl_processor.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace force_control {

// One trajectory's upper-body command state. The caller serializes reset and step.
class AccelerationCommand {
 public:
  AccelerationCommand(const TrajectoryConfig& trajectory, ForcectrlConfig force);

  // Seed a trajectory from named positions, with zero initial velocity.
  void reset(const sensor_msgs::msg::JointState& initial_state);

  // Advance by dt_ns and compute feedforward using the applied acceleration.
  // A rejected step leaves the trajectory at its previous endpoint.
  [[nodiscard]] sensor_msgs::msg::JointState step(const JointAccelerationFrame& input,
                                                 std::int64_t dt_ns);

 private:
  struct Joint {
    std::string name;
    std::optional<PositionBounds> bounds;
    AccelerationMpc solver;
  };

  std::vector<Joint> joints_;
  std::vector<PlanningState> state_;
  std::unique_ptr<ForcectrlProcessor> force_;
};

}  // namespace force_control
