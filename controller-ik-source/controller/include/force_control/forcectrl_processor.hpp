#pragma once

#include "force_control/forcectrl_core.hpp"

#include <sensor_msgs/msg/joint_state.hpp>

#include <functional>

namespace force_control {

// Controller-level force-control post processor.
// Writes arm effort and, when configured, waist feedforward into body_cmd.
class ForcectrlProcessor {
 public:
  using SteadyNow = std::function<std::int64_t()>;
  explicit ForcectrlProcessor(ForcectrlConfig config, SteadyNow now = {});
  ~ForcectrlProcessor();

  ForcectrlProcessor(const ForcectrlProcessor&) = delete;
  ForcectrlProcessor& operator=(const ForcectrlProcessor&) = delete;
  ForcectrlProcessor(ForcectrlProcessor&&) noexcept;
  ForcectrlProcessor& operator=(ForcectrlProcessor&&) noexcept;

  [[nodiscard]] bool usesTargetFeedforward() const noexcept;

  // Feedback must already use joint-side position/velocity units. Hardware
  // reduction ratios are applied once by the controller's body_state ingress.
  void observeBodyState(const sensor_msgs::msg::JointState& body_state) noexcept;
  // Caller serializes with process(): start a new producer session after an FSM stop transition.
  void resetReference() noexcept;
  // Target feedforward rejects invalid references before writing the command.
  bool process(
      sensor_msgs::msg::JointState& body_cmd,
      const BodyCmdAux& aux,
      ForceTorqueDiagnostics* diagnostics = nullptr) noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace force_control
