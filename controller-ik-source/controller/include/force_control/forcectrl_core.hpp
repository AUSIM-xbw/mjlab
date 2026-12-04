#pragma once

#include "force_control/config.hpp"
#include "force_control/force_control_frame.h"

#include <Eigen/Geometry>

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace force_control {

struct JointAccelerationFrame {
  std::vector<std::string> name;
  std::vector<double> acceleration;

  [[nodiscard]] bool empty() const noexcept {
    return name.empty() && acceleration.empty();
  }
  [[nodiscard]] bool hasConsistentSizes() const noexcept {
    return name.size() == acceleration.size();
  }
};

struct BodyCmdAux {
  JointAccelerationFrame acceleration;
  // The producer sets required even on invalid frames. Missing/malformed data
  // must not silently fall back to legacy feedforward.
  bool tracking_reference_required{false};
  std::optional<ForceControlFrame> tracking_reference;
};

struct ForceTorqueDiagnostic {
  std::string name;
  double a_unlimited{0}, a_command{0}, torque_unlimited{0}, torque_command{0};
};
struct ForceTorqueDiagnostics {
  std::vector<ForceTorqueDiagnostic> joints;
};

// The production target-feedforward path, shared by the ROS and offline callers.
struct JointCommandView {
  const std::vector<std::string>& name;
  const std::vector<double>& position;
  const std::vector<double>& velocity;
  std::vector<double>& effort;
};

class TargetFeedforward {
 public:
  explicit TargetFeedforward(const ForcectrlConfig& config);
  ~TargetFeedforward();

  void resetReference() noexcept;
  bool process(JointCommandView command, const BodyCmdAux& aux,
               ForceTorqueDiagnostics* diagnostics = nullptr) noexcept;
  static const std::vector<std::string>& jointNames();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

class ComputedTorqueController;

namespace detail {

enum class DynamicsMode;
struct ContextReference;
struct DynamicsState;
struct TorqueResult;

// The concrete dynamics view and this class's member functions are defined in the .cpp.
template <typename DynamicsView>
class DynamicsFeedforward {
 public:
  DynamicsFeedforward(
      DynamicsMode mode,
      std::vector<std::string> controlled_joints,
      std::vector<std::string> context_joints,
      DynamicsView dynamics);

  void configureTracking(const ForcectrlConfig& config);
  TorqueResult compute(
      const std::vector<double>& command_position,
      const std::vector<double>& command_velocity,
      const std::vector<double>* command_acceleration,
      const DynamicsState& state,
      const ContextReference* context_reference,
      Eigen::Ref<Eigen::VectorXd> iq,
      const std::vector<bool>& targeted) const noexcept;

 private:
  DynamicsMode mode_;
  std::vector<std::string> controlled_joints_;
  std::vector<std::string> context_joints_;
  mutable DynamicsView dynamics_;
  Eigen::VectorXd effort_limits_;
  std::unique_ptr<ComputedTorqueController> tracking_;
};

struct MomentumEstimate {
  Eigen::VectorXd residual;
  double dt_sec{0.0};
  bool valid{false};
};

struct CompensationResult {
  Eigen::VectorXd torque;
  bool valid{false};
};

class ResidualTorqueCompensator {
 public:
  ResidualTorqueCompensator(
      ResidualCompensationConfig config, Eigen::VectorXd effort_limits);

  [[nodiscard]] CompensationResult update(const MomentumEstimate& estimate) noexcept;

 private:
  ResidualCompensationConfig config_;
  Eigen::VectorXd effort_limits_;
  Eigen::VectorXd compensation_;
};

class WaistGasSpring {
 public:
  WaistGasSpring(const std::string& urdf_path, double total_force_n);

  // Generalized torque supplied by the springs, ordered [pitch, roll].
  // Unavailable for non-finite feedback or poses outside the linkage workspace.
  [[nodiscard]] std::optional<Eigen::Vector2d> torque(double pitch, double roll) const;

 private:
  struct Side {
    Eigen::Vector3d crank;
    Eigen::Vector3d swing;
    Eigen::Vector3d anchor;
    Eigen::Vector3d upper;
    Eigen::Vector3d slide;
    double rod_length{0.0};
    double stroke_min{0.0};
    double stroke_max{0.0};
    double crank_branch{1.0};
  };

  [[nodiscard]] std::optional<double> totalLength(double pitch, double roll) const;

  Eigen::Isometry3d pitch_origin_;
  Eigen::Isometry3d roll_origin_;
  Eigen::Vector3d pitch_axis_;
  Eigen::Vector3d roll_axis_;
  std::array<Side, 2> sides_;
  double force_per_spring_n_;
};

}  // namespace detail
}  // namespace force_control
