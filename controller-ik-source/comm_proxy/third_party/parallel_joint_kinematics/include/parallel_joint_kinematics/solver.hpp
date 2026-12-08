#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "parallel_joint_kinematics/config.hpp"

namespace parallel_joint_kinematics
{

enum class KinematicsStatus
{
  kSuccess,
  kInvalidInput,
  kOutOfRange,
  kUnreachable,
  kSingular,
  kNoConvergence,
  kNumericalFailure,
  kConfigurationError,
};

const char * toString(KinematicsStatus status) noexcept;

struct ResultMetadata
{
  KinematicsStatus status{KinematicsStatus::kNumericalFailure};
  std::string message;
  std::int64_t elapsed_ns{0};

  [[nodiscard]] bool ok() const noexcept
  {
    return status == KinematicsStatus::kSuccess;
  }

  [[nodiscard]] double elapsedSeconds() const noexcept
  {
    return static_cast<double>(elapsed_ns) * 1e-9;
  }

  [[nodiscard]] double elapsedMilliseconds() const noexcept
  {
    return static_cast<double>(elapsed_ns) * 1e-6;
  }
};

struct InverseKinematicsOptions
{
  std::optional<Eigen::Vector2d> reference_motor_positions;
  bool enforce_limits{true};
};

struct InverseKinematicsResult : ResultMetadata
{
  Eigen::Vector2d motor_positions{Eigen::Vector2d::Constant(
    std::numeric_limits<double>::quiet_NaN())};
  Eigen::Vector2d closure_error{Eigen::Vector2d::Constant(
    std::numeric_limits<double>::quiet_NaN())};
};

struct ForwardKinematicsOptions
{
  std::optional<Eigen::Vector2d> initial_guess;
  int max_iterations{80};
  // Applied to 0.5 * (squared rod length error), so units are m^2.
  double residual_tolerance{1e-9};
};

struct ForwardKinematicsResult : ResultMetadata
{
  Eigen::Vector2d coordinates{Eigen::Vector2d::Constant(
    std::numeric_limits<double>::quiet_NaN())};
  Eigen::Vector2d residual{Eigen::Vector2d::Constant(
    std::numeric_limits<double>::quiet_NaN())};
  int iterations{0};
  bool converged{false};

  [[nodiscard]] double residualNorm() const noexcept
  {
    return residual.norm();
  }
};

struct JacobianResult : ResultMetadata
{
  Eigen::Matrix2d jacobian{Eigen::Matrix2d::Constant(
    std::numeric_limits<double>::quiet_NaN())};
};

struct PlatformAxisStates
{
  std::array<Eigen::Vector3d, kCoordinateCount> points;
  std::array<Eigen::Vector3d, kCoordinateCount> directions;
};

class TwoActuatorParallelJointSolver
{
public:
  using Vector3Array = std::array<Eigen::Vector3d, kActuatorCount>;

  explicit TwoActuatorParallelJointSolver(ParallelJointConfig config);

  [[nodiscard]] const ParallelJointConfig & config() const noexcept;

  [[nodiscard]] Eigen::Isometry3d platformTransform(
    const Eigen::Vector2d & coordinates) const;
  [[nodiscard]] Eigen::Matrix3d rotation(const Eigen::Vector2d & coordinates) const;
  [[nodiscard]] PlatformAxisStates platformAxisStates(
    const Eigen::Vector2d & coordinates) const;

  [[nodiscard]] Vector3Array rodPoints(const Eigen::Vector2d & coordinates) const;
  [[nodiscard]] Vector3Array motorAxisPoints(
    const Eigen::Vector2d & coordinates) const;
  [[nodiscard]] Vector3Array motorAxesWorld(
    const Eigen::Vector2d & coordinates) const;
  [[nodiscard]] Vector3Array motorPoints(
    const Eigen::Vector2d & motor_positions,
    const Eigen::Vector2d & coordinates = Eigen::Vector2d::Zero()) const;

  // Signed rod-length errors in meters.
  [[nodiscard]] Eigen::Vector2d closureError(
    const Eigen::Vector2d & coordinates,
    const Eigen::Vector2d & motor_positions) const;

  // Analytic chain: platform coordinates -> two motor crank angles.
  [[nodiscard]] InverseKinematicsResult inverseKinematics(
    const Eigen::Vector2d & coordinates,
    const InverseKinematicsOptions & options = {}) const;

  // Iterative chain: two motor crank angles -> platform coordinates.
  [[nodiscard]] ForwardKinematicsResult forwardKinematics(
    const Eigen::Vector2d & motor_positions,
    const ForwardKinematicsOptions & options = {}) const;

  [[nodiscard]] JacobianResult platformConstraintJacobian(
    const Eigen::Vector2d & coordinates,
    const Eigen::Vector2d & motor_positions) const;

  // Returns d(motor positions) / d(platform coordinates).
  [[nodiscard]] JacobianResult motorJacobian(
    const Eigen::Vector2d & coordinates,
    const std::optional<Eigen::Vector2d> & motor_positions = std::nullopt) const;

private:
  using PointDerivatives =
    std::array<Eigen::Matrix<double, 3, kCoordinateCount>, kActuatorCount>;

  struct SeedSolveResult
  {
    Eigen::Vector2d coordinates{Eigen::Vector2d::Zero()};
    Eigen::Vector2d residual{Eigen::Vector2d::Zero()};
    int iterations{0};
    bool converged{false};
  };

  [[nodiscard]] static Eigen::Isometry3d axisTransform(
    const Eigen::Vector3d & point,
    const Eigen::Vector3d & unit_axis,
    double angle);
  [[nodiscard]] static double wrapToPi(double angle) noexcept;
  [[nodiscard]] static double unwrapNear(double angle, double reference) noexcept;

  [[nodiscard]] Vector3Array pointsForAttachment(
    const Vector3Array & points_zero,
    Attachment attachment,
    const Eigen::Vector2d & coordinates) const;
  [[nodiscard]] PointDerivatives pointDerivatives(
    const Vector3Array & points_world,
    Attachment attachment,
    const Eigen::Vector2d & coordinates) const;
  [[nodiscard]] Eigen::Vector2d constraintResidual(
    const Eigen::Vector2d & coordinates,
    const Eigen::Vector2d & motor_positions) const;
  [[nodiscard]] Eigen::Matrix2d platformConstraintJacobianRaw(
    const Eigen::Vector2d & coordinates,
    const Eigen::Vector2d & motor_positions) const;
  [[nodiscard]] SeedSolveResult solveFromSeed(
    const Eigen::Vector2d & motor_positions,
    const Eigen::Vector2d & seed,
    const ForwardKinematicsOptions & options) const;
  [[nodiscard]] std::vector<Eigen::Vector2d> seedCandidates(
    const Eigen::Vector2d & motor_positions,
    const std::optional<Eigen::Vector2d> & initial_guess) const;
  [[nodiscard]] Eigen::Vector2d clampToLimits(const Eigen::Vector2d & value) const;
  [[nodiscard]] bool coordinatesWithinLimits(
    const Eigen::Vector2d & coordinates) const noexcept;

  ParallelJointConfig config_;
  Vector3Array crank_vectors_zero_;
  std::array<double, kActuatorCount> crank_lengths_;
};

// Stateful facade for in-process users such as comm_proxy. It owns branch
// tracking and the FK seed, so callers only exchange joint and motor vectors.
class ParallelJointSolver final
{
public:
  explicit ParallelJointSolver(const std::string & config_yaml_path);
  explicit ParallelJointSolver(ParallelJointConfig config);

  [[nodiscard]] const ParallelJointConfig & config() const noexcept;

  [[nodiscard]] InverseKinematicsResult inverseKinematics(
    const Eigen::Vector2d & joint_state);
  [[nodiscard]] InverseKinematicsResult previewInverseKinematics(
    const Eigen::Vector2d & joint_state);
  void commitState(
    const Eigen::Vector2d & joint_state,
    const Eigen::Vector2d & motor_state);
  [[nodiscard]] ForwardKinematicsResult forwardKinematics(
    const Eigen::Vector2d & motor_state);

  // Returns d(motor positions) / d(platform coordinates) at an explicitly
  // supplied state.  Both vectors use the solver's native ordering.
  [[nodiscard]] JacobianResult motorJacobian(
    const Eigen::Vector2d & joint_state,
    const Eigen::Vector2d & motor_state);

  void reset();

private:
  TwoActuatorParallelJointSolver solver_;
  std::mutex state_mutex_;
  std::optional<Eigen::Vector2d> last_motor_state_;
  std::optional<Eigen::Vector2d> last_joint_state_;
};

}  // namespace parallel_joint_kinematics
