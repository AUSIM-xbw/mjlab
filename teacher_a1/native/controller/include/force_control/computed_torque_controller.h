#pragma once
#include "force_control/joint_tracking_gains.h"

#include <Eigen/Core>
#include <pinocchio/multibody/fwd.hpp>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace force_control {

struct TorqueTrackingInput {
  // Measured state is used for tracking error; target q/v evaluate dynamics.
  Eigen::VectorXd q_actual, v_actual;
  Eigen::VectorXd q_target, v_target, a_target;
  // Context joints are driven by another controller. The caller supplies the
  // model q/v/a; this core does not estimate or choose their reference source.
  Eigen::VectorXd q_context, v_context, a_context;
};

struct ComputedTorqueResult {
  bool valid{false};
  Eigen::VectorXd a_unlimited, a_command;
  Eigen::VectorXd torque_unlimited, torque;
};

// ROS-free core. Uses the calibrated immutable model; owns mutable Pinocchio Data.
// Supported controlled/context joints have nq=nv=1 (bounded revolute/prismatic).
class ComputedTorqueController {
 public:
  ComputedTorqueController(
      std::shared_ptr<const pinocchio::Model> model,
      const std::vector<std::string>& controlled,
      const std::vector<std::string>& context,
      const std::unordered_map<std::string, JointTrackingGains>& gains);
  ~ComputedTorqueController();
  ComputedTorqueResult compute(const TorqueTrackingInput& input) noexcept;
  // The processor shares one iq vector across whole-arm and single-arm evaluations.
  // An empty mask selects all joints. Commit the supplied slice only on success.
  ComputedTorqueResult compute(const TorqueTrackingInput& input, Eigen::Ref<Eigen::VectorXd> iq,
                               const std::vector<bool>& targeted) noexcept;
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace force_control
