#include "parallel_joint_kinematics/solver.hpp"

#include "parallel_joint_kinematics/config_loader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/LU>

namespace parallel_joint_kinematics
{
namespace
{

constexpr double kVectorEpsilon = 1e-12;
constexpr double kTransmissionEpsilon = 1e-10;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

using Clock = std::chrono::steady_clock;

std::int64_t elapsedNanoseconds(const Clock::time_point started)
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count();
}

Eigen::Vector2d nanVector2()
{
  return Eigen::Vector2d::Constant(std::numeric_limits<double>::quiet_NaN());
}

Eigen::Matrix2d nanMatrix2()
{
  return Eigen::Matrix2d::Constant(std::numeric_limits<double>::quiet_NaN());
}

bool finiteVector(const Eigen::Vector2d & value)
{
  return value.allFinite();
}

std::string coordinateDescription(
  const std::array<std::string, kCoordinateCount> & names,
  const Eigen::Vector2d & coordinates)
{
  std::ostringstream stream;
  stream << names[0] << "=" << coordinates[0] << ", "
         << names[1] << "=" << coordinates[1];
  return stream.str();
}

}  // namespace

const char * toString(KinematicsStatus status) noexcept
{
  switch (status) {
    case KinematicsStatus::kSuccess:
      return "success";
    case KinematicsStatus::kInvalidInput:
      return "invalid_input";
    case KinematicsStatus::kOutOfRange:
      return "out_of_range";
    case KinematicsStatus::kUnreachable:
      return "unreachable";
    case KinematicsStatus::kSingular:
      return "singular";
    case KinematicsStatus::kNoConvergence:
      return "no_convergence";
    case KinematicsStatus::kNumericalFailure:
      return "numerical_failure";
    case KinematicsStatus::kConfigurationError:
      return "configuration_error";
  }
  return "unknown";
}

TwoActuatorParallelJointSolver::TwoActuatorParallelJointSolver(ParallelJointConfig config)
: config_(std::move(config))
{
  // Normalize and cache geometry once. Runtime IK/FK calls only consume this
  // validated in-memory model and never read YAML themselves.
  config_.validate();

  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    const double motor_axis_norm = config_.motor_axes_zero[i].norm();
    const double platform_axis_norm = config_.platform_axes[i].direction.norm();
    config_.motor_axes_zero[i] /= motor_axis_norm;
    config_.platform_axes[i].direction /= platform_axis_norm;
    crank_vectors_zero_[i] = config_.crank_points_zero[i] - config_.motor_origins_zero[i];
    crank_lengths_[i] = crank_vectors_zero_[i].norm();
    // Preserve the exact zero-pose geometry (CAD values can be rounded while
    // the nominal rod length is specified to fewer digits).
    config_.rod_lengths[i] =
      (config_.rod_points_zero[i] - config_.crank_points_zero[i]).norm();
  }
}

const ParallelJointConfig & TwoActuatorParallelJointSolver::config() const noexcept
{
  return config_;
}

Eigen::Isometry3d TwoActuatorParallelJointSolver::axisTransform(
  const Eigen::Vector3d & point,
  const Eigen::Vector3d & unit_axis,
  const double angle)
{
  const Eigen::Matrix3d rotation = Eigen::AngleAxisd(angle, unit_axis).toRotationMatrix();
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.linear() = rotation;
  transform.translation() = point - rotation * point;
  return transform;
}

Eigen::Isometry3d TwoActuatorParallelJointSolver::platformTransform(
  const Eigen::Vector2d & coordinates) const
{
  if (!finiteVector(coordinates)) {
    throw std::invalid_argument("platform coordinates must be finite");
  }
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  for (std::size_t i = 0; i < kCoordinateCount; ++i) {
    transform = transform * axisTransform(
      config_.platform_axes[i].point,
      config_.platform_axes[i].direction,
      coordinates[static_cast<Eigen::Index>(i)]);
  }
  return transform;
}

Eigen::Matrix3d TwoActuatorParallelJointSolver::rotation(
  const Eigen::Vector2d & coordinates) const
{
  return platformTransform(coordinates).linear();
}

PlatformAxisStates TwoActuatorParallelJointSolver::platformAxisStates(
  const Eigen::Vector2d & coordinates) const
{
  if (!finiteVector(coordinates)) {
    throw std::invalid_argument("platform coordinates must be finite");
  }
  PlatformAxisStates states;
  Eigen::Isometry3d prefix = Eigen::Isometry3d::Identity();
  for (std::size_t i = 0; i < kCoordinateCount; ++i) {
    states.points[i] = prefix * config_.platform_axes[i].point;
    states.directions[i] = prefix.linear() * config_.platform_axes[i].direction;
    prefix = prefix * axisTransform(
      config_.platform_axes[i].point,
      config_.platform_axes[i].direction,
      coordinates[static_cast<Eigen::Index>(i)]);
  }
  return states;
}

TwoActuatorParallelJointSolver::Vector3Array
TwoActuatorParallelJointSolver::pointsForAttachment(
  const Vector3Array & points_zero,
  const Attachment attachment,
  const Eigen::Vector2d & coordinates) const
{
  if (attachment == Attachment::kBase) {
    return points_zero;
  }
  const Eigen::Isometry3d transform = platformTransform(coordinates);
  Vector3Array points;
  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    points[i] = transform * points_zero[i];
  }
  return points;
}

TwoActuatorParallelJointSolver::Vector3Array
TwoActuatorParallelJointSolver::rodPoints(const Eigen::Vector2d & coordinates) const
{
  return pointsForAttachment(config_.rod_points_zero, config_.rod_attachment, coordinates);
}

TwoActuatorParallelJointSolver::Vector3Array
TwoActuatorParallelJointSolver::motorAxisPoints(
  const Eigen::Vector2d & coordinates) const
{
  return pointsForAttachment(
    config_.motor_origins_zero, config_.motor_attachment, coordinates);
}

TwoActuatorParallelJointSolver::Vector3Array
TwoActuatorParallelJointSolver::motorAxesWorld(
  const Eigen::Vector2d & coordinates) const
{
  Vector3Array axes;
  if (config_.motor_attachment == Attachment::kBase) {
    axes = config_.motor_axes_zero;
    return axes;
  }
  const Eigen::Matrix3d platform_rotation = rotation(coordinates);
  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    axes[i] = platform_rotation * config_.motor_axes_zero[i];
  }
  return axes;
}

TwoActuatorParallelJointSolver::Vector3Array
TwoActuatorParallelJointSolver::motorPoints(
  const Eigen::Vector2d & motor_positions,
  const Eigen::Vector2d & coordinates) const
{
  if (!finiteVector(motor_positions) || !finiteVector(coordinates)) {
    throw std::invalid_argument("motor positions and platform coordinates must be finite");
  }
  Vector3Array local_points;
  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    local_points[i] = config_.motor_origins_zero[i] +
      Eigen::AngleAxisd(
      motor_positions[static_cast<Eigen::Index>(i)], config_.motor_axes_zero[i]).toRotationMatrix() *
      crank_vectors_zero_[i];
  }
  return pointsForAttachment(local_points, config_.motor_attachment, coordinates);
}

Eigen::Vector2d TwoActuatorParallelJointSolver::closureError(
  const Eigen::Vector2d & coordinates,
  const Eigen::Vector2d & motor_positions) const
{
  const Vector3Array rods = rodPoints(coordinates);
  const Vector3Array motors = motorPoints(motor_positions, coordinates);
  Eigen::Vector2d error;
  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    error[static_cast<Eigen::Index>(i)] =
      (rods[i] - motors[i]).norm() - config_.rod_lengths[i];
  }
  return error;
}

TwoActuatorParallelJointSolver::PointDerivatives
TwoActuatorParallelJointSolver::pointDerivatives(
  const Vector3Array & points_world,
  const Attachment attachment,
  const Eigen::Vector2d & coordinates) const
{
  PointDerivatives derivatives;
  for (auto & derivative : derivatives) {
    derivative.setZero();
  }
  if (attachment == Attachment::kBase) {
    return derivatives;
  }
  const PlatformAxisStates states = platformAxisStates(coordinates);
  for (std::size_t point_index = 0; point_index < kActuatorCount; ++point_index) {
    for (std::size_t coordinate_index = 0; coordinate_index < kCoordinateCount;
      ++coordinate_index)
    {
      derivatives[point_index].col(static_cast<Eigen::Index>(coordinate_index)) =
        states.directions[coordinate_index].cross(
        points_world[point_index] - states.points[coordinate_index]);
    }
  }
  return derivatives;
}

Eigen::Vector2d TwoActuatorParallelJointSolver::constraintResidual(
  const Eigen::Vector2d & coordinates,
  const Eigen::Vector2d & motor_positions) const
{
  const Vector3Array rods = rodPoints(coordinates);
  const Vector3Array motors = motorPoints(motor_positions, coordinates);
  Eigen::Vector2d residual;
  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    const double squared_error = (rods[i] - motors[i]).squaredNorm() -
      config_.rod_lengths[i] * config_.rod_lengths[i];
    residual[static_cast<Eigen::Index>(i)] = 0.5 * squared_error;
  }
  return residual;
}

Eigen::Matrix2d TwoActuatorParallelJointSolver::platformConstraintJacobianRaw(
  const Eigen::Vector2d & coordinates,
  const Eigen::Vector2d & motor_positions) const
{
  const Vector3Array rods = rodPoints(coordinates);
  const Vector3Array motors = motorPoints(motor_positions, coordinates);
  const PointDerivatives rod_derivatives = pointDerivatives(
    rods, config_.rod_attachment, coordinates);
  const PointDerivatives motor_derivatives = pointDerivatives(
    motors, config_.motor_attachment, coordinates);
  Eigen::Matrix2d jacobian;
  for (std::size_t row = 0; row < kActuatorCount; ++row) {
    const Eigen::Vector3d rod_vector = rods[row] - motors[row];
    for (std::size_t column = 0; column < kCoordinateCount; ++column) {
      jacobian(
        static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
        rod_vector.dot(rod_derivatives[row].col(static_cast<Eigen::Index>(column)) -
        motor_derivatives[row].col(static_cast<Eigen::Index>(column)));
    }
  }
  return jacobian;
}

double TwoActuatorParallelJointSolver::wrapToPi(const double angle) noexcept
{
  double wrapped = std::fmod(angle + kPi, kTwoPi);
  if (wrapped < 0.0) {
    wrapped += kTwoPi;
  }
  return wrapped - kPi;
}

double TwoActuatorParallelJointSolver::unwrapNear(
  const double angle, const double reference) noexcept
{
  return reference + wrapToPi(angle - reference);
}

bool TwoActuatorParallelJointSolver::coordinatesWithinLimits(
  const Eigen::Vector2d & coordinates) const noexcept
{
  if (!finiteVector(coordinates)) {
    return false;
  }
  for (std::size_t i = 0; i < kCoordinateCount; ++i) {
    const Eigen::Vector2d range = config_.coordinate_ranges[i];
    if (coordinates[static_cast<Eigen::Index>(i)] < range[0] ||
      coordinates[static_cast<Eigen::Index>(i)] > range[1])
    {
      return false;
    }
  }
  return true;
}

Eigen::Vector2d TwoActuatorParallelJointSolver::clampToLimits(
  const Eigen::Vector2d & value) const
{
  Eigen::Vector2d result;
  for (std::size_t i = 0; i < kCoordinateCount; ++i) {
    const Eigen::Vector2d range = config_.coordinate_ranges[i];
    result[static_cast<Eigen::Index>(i)] = std::clamp(
      value[static_cast<Eigen::Index>(i)], range[0], range[1]);
  }
  return result;
}

InverseKinematicsResult TwoActuatorParallelJointSolver::inverseKinematics(
  const Eigen::Vector2d & coordinates,
  const InverseKinematicsOptions & options) const
{
  const auto started = Clock::now();
  InverseKinematicsResult result;
  result.motor_positions = nanVector2();
  result.closure_error = nanVector2();

  if (!finiteVector(coordinates)) {
    result.status = KinematicsStatus::kInvalidInput;
    result.message = "platform coordinates must be finite";
    result.elapsed_ns = elapsedNanoseconds(started);
    return result;
  }
  if (options.reference_motor_positions && !finiteVector(*options.reference_motor_positions)) {
    result.status = KinematicsStatus::kInvalidInput;
    result.message = "reference motor positions must be finite";
    result.elapsed_ns = elapsedNanoseconds(started);
    return result;
  }
  if (options.enforce_limits && !coordinatesWithinLimits(coordinates)) {
    result.status = KinematicsStatus::kOutOfRange;
    result.message = "platform coordinates are outside configured limits";
    result.elapsed_ns = elapsedNanoseconds(started);
    return result;
  }

  const Eigen::Vector2d reference = options.reference_motor_positions.value_or(
    Eigen::Vector2d::Zero());
  // Resolve all configured base/platform attachments into the current world
  // pose before solving the two independent crank circles.
  const Vector3Array rods = rodPoints(coordinates);
  const Vector3Array origins = motorAxisPoints(coordinates);
  const Vector3Array axes = motorAxesWorld(coordinates);
  const Vector3Array zero_cranks = pointsForAttachment(
    config_.crank_points_zero, config_.motor_attachment, coordinates);

  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    const double crank_length = crank_lengths_[i];
    const Eigen::Vector3d basis_1 = (zero_cranks[i] - origins[i]) / crank_length;
    const Eigen::Vector3d basis_2 = axes[i].cross(basis_1);
    const Eigen::Vector3d offset = rods[i] - origins[i];
    const Eigen::Vector2d projection(offset.dot(basis_1), offset.dot(basis_2));
    const double projection_norm = projection.norm();
    if (!std::isfinite(projection_norm) || projection_norm < kVectorEpsilon) {
      result.status = KinematicsStatus::kSingular;
      result.message = config_.motor_names[i] +
        " has no unique crank-plane projection";
      result.elapsed_ns = elapsedNanoseconds(started);
      return result;
    }
    const double target_projection =
      (offset.squaredNorm() + crank_length * crank_length -
      config_.rod_lengths[i] * config_.rod_lengths[i]) / (2.0 * crank_length);
    double cosine = target_projection / projection_norm;
    constexpr double reachability_tolerance = 1e-10;
    if (!std::isfinite(cosine) || cosine < -1.0 - reachability_tolerance ||
      cosine > 1.0 + reachability_tolerance)
    {
      result.status = KinematicsStatus::kUnreachable;
      result.message = config_.motor_names[i] + " cannot reach " +
        coordinateDescription(config_.coordinate_names, coordinates);
      result.elapsed_ns = elapsedNanoseconds(started);
      return result;
    }
    cosine = std::clamp(cosine, -1.0, 1.0);
    // The circle-line intersection has two assembly branches. Select the one
    // nearest the previous motor state to keep a continuous command stream.
    const double phase = std::atan2(projection[1], projection[0]);
    const double half_angle = std::acos(cosine);
    const double candidate_plus = unwrapNear(phase + half_angle, reference[i]);
    const double candidate_minus = unwrapNear(phase - half_angle, reference[i]);
    result.motor_positions[static_cast<Eigen::Index>(i)] =
      std::abs(candidate_plus - reference[i]) <= std::abs(candidate_minus - reference[i]) ?
      candidate_plus : candidate_minus;
  }

  // Re-evaluate the physical rod lengths after the analytic branch selection.
  result.closure_error = closureError(coordinates, result.motor_positions);
  if (!result.closure_error.allFinite()) {
    result.status = KinematicsStatus::kNumericalFailure;
    result.message = "inverse kinematics produced non-finite closure error";
  } else if (result.closure_error.cwiseAbs().maxCoeff() > 1e-9) {
    result.status = KinematicsStatus::kNumericalFailure;
    result.message = "inverse kinematics selected an inconsistent crank branch";
  } else {
    result.status = KinematicsStatus::kSuccess;
    result.message = "ok";
  }
  result.elapsed_ns = elapsedNanoseconds(started);
  return result;
}

JacobianResult TwoActuatorParallelJointSolver::platformConstraintJacobian(
  const Eigen::Vector2d & coordinates,
  const Eigen::Vector2d & motor_positions) const
{
  const auto started = Clock::now();
  JacobianResult result;
  result.jacobian = nanMatrix2();
  if (!finiteVector(coordinates) || !finiteVector(motor_positions)) {
    result.status = KinematicsStatus::kInvalidInput;
    result.message = "platform coordinates and motor positions must be finite";
  } else {
    result.jacobian = platformConstraintJacobianRaw(coordinates, motor_positions);
    if (result.jacobian.allFinite()) {
      result.status = KinematicsStatus::kSuccess;
      result.message = "ok";
    } else {
      result.status = KinematicsStatus::kNumericalFailure;
      result.message = "platform constraint Jacobian is non-finite";
    }
  }
  result.elapsed_ns = elapsedNanoseconds(started);
  return result;
}

JacobianResult TwoActuatorParallelJointSolver::motorJacobian(
  const Eigen::Vector2d & coordinates,
  const std::optional<Eigen::Vector2d> & motor_positions) const
{
  const auto started = Clock::now();
  JacobianResult result;
  result.jacobian = nanMatrix2();
  if (!finiteVector(coordinates) ||
    (motor_positions && !finiteVector(*motor_positions)))
  {
    result.status = KinematicsStatus::kInvalidInput;
    result.message = "platform coordinates and motor positions must be finite";
    result.elapsed_ns = elapsedNanoseconds(started);
    return result;
  }

  Eigen::Vector2d motors;
  if (motor_positions) {
    motors = *motor_positions;
  } else {
    InverseKinematicsOptions ik_options;
    const InverseKinematicsResult ik = inverseKinematics(coordinates, ik_options);
    if (!ik.ok()) {
      result.status = ik.status;
      result.message = ik.message;
      result.elapsed_ns = elapsedNanoseconds(started);
      return result;
    }
    motors = ik.motor_positions;
  }

  const Vector3Array rods = rodPoints(coordinates);
  const Vector3Array crank_points = motorPoints(motors, coordinates);
  const Vector3Array origins = motorAxisPoints(coordinates);
  const Vector3Array axes = motorAxesWorld(coordinates);
  Eigen::Vector2d motor_constraint_derivative;
  const Eigen::Matrix2d platform_jacobian = platformConstraintJacobianRaw(
    coordinates, motors);
  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    const Eigen::Vector3d rod_vector = rods[i] - crank_points[i];
    const Eigen::Vector3d motor_tangent = axes[i].cross(crank_points[i] - origins[i]);
    motor_constraint_derivative[static_cast<Eigen::Index>(i)] =
      -rod_vector.dot(motor_tangent);
  }
  if (motor_constraint_derivative.cwiseAbs().minCoeff() < kTransmissionEpsilon) {
    result.status = KinematicsStatus::kSingular;
    result.message = "motor transmission is singular at this pose";
    result.elapsed_ns = elapsedNanoseconds(started);
    return result;
  }
  for (std::size_t i = 0; i < kActuatorCount; ++i) {
    result.jacobian.row(static_cast<Eigen::Index>(i)) =
      -platform_jacobian.row(static_cast<Eigen::Index>(i)) /
      motor_constraint_derivative[static_cast<Eigen::Index>(i)];
  }
  if (!result.jacobian.allFinite()) {
    result.status = KinematicsStatus::kNumericalFailure;
    result.message = "motor Jacobian is non-finite";
  } else {
    result.status = KinematicsStatus::kSuccess;
    result.message = "ok";
  }
  result.elapsed_ns = elapsedNanoseconds(started);
  return result;
}

std::vector<Eigen::Vector2d> TwoActuatorParallelJointSolver::seedCandidates(
  const Eigen::Vector2d & motor_positions,
  const std::optional<Eigen::Vector2d> & initial_guess) const
{
  // The previous successful pose is first so live FK normally follows the
  // current assembly branch; the remaining seeds recover cold starts.
  const Eigen::Vector2d lower(
    config_.coordinate_ranges[0][0], config_.coordinate_ranges[1][0]);
  const Eigen::Vector2d upper(
    config_.coordinate_ranges[0][1], config_.coordinate_ranges[1][1]);
  const Eigen::Vector2d midpoint = 0.5 * (lower + upper);
  std::vector<Eigen::Vector2d> candidates;
  if (initial_guess) {
    // FK estimates measured state. The mechanism can coast slightly beyond
    // configured command limits, so preserve the last measured pose instead
    // of forcing the seed back into the IK command envelope.
    candidates.push_back(*initial_guess);
  }

  try {
    const JacobianResult zero_jacobian = motorJacobian(
      Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero());
    if (zero_jacobian.ok()) {
      const Eigen::FullPivLU<Eigen::Matrix2d> decomposition(zero_jacobian.jacobian);
      if (decomposition.rank() == 2) {
        candidates.push_back(clampToLimits(decomposition.solve(motor_positions)));
      }
    }
  } catch (const std::exception &) {
    // A singular zero-pose Jacobian is a valid configuration; other seeds can
    // still recover the pose.
  }

  candidates.push_back(Eigen::Vector2d::Zero());
  candidates.push_back(midpoint);
  candidates.push_back(lower);
  candidates.push_back(upper);
  candidates.emplace_back(lower[0], upper[1]);
  candidates.emplace_back(upper[0], lower[1]);

  std::vector<Eigen::Vector2d> unique;
  for (const Eigen::Vector2d & candidate : candidates) {
    bool duplicate = false;
    for (const Eigen::Vector2d & previous : unique) {
      if ((candidate - previous).cwiseAbs().maxCoeff() <= 1e-12) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      unique.push_back(candidate);
    }
  }
  return unique;
}

TwoActuatorParallelJointSolver::SeedSolveResult
TwoActuatorParallelJointSolver::solveFromSeed(
  const Eigen::Vector2d & motor_positions,
  const Eigen::Vector2d & seed,
  const ForwardKinematicsOptions & options) const
{
  Eigen::Vector2d pose = seed;
  double damping = 1e-8;
  Eigen::Vector2d best_pose = pose;
  Eigen::Vector2d best_residual = constraintResidual(pose, motor_positions);
  double best_norm = best_residual.norm();
  int iterations_completed = 0;

  for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
    iterations_completed = iteration;
    const Eigen::Vector2d residual = constraintResidual(pose, motor_positions);
    const double residual_norm = residual.norm();
    if (!std::isfinite(residual_norm)) {
      break;
    }
    if (residual_norm < best_norm) {
      best_pose = pose;
      best_residual = residual;
      best_norm = residual_norm;
    }
    if (residual_norm <= options.residual_tolerance) {
      return SeedSolveResult{pose, residual, iteration, true};
    }

    const Eigen::Matrix2d jacobian = platformConstraintJacobianRaw(pose, motor_positions);
    if (!jacobian.allFinite()) {
      break;
    }
    // Damped Gauss-Newton/LM step for the two squared rod-length constraints.
    const Eigen::Matrix2d normal_matrix =
      jacobian.transpose() * jacobian + damping * Eigen::Matrix2d::Identity();
    const Eigen::LDLT<Eigen::Matrix2d> decomposition(normal_matrix);
    if (decomposition.info() != Eigen::Success) {
      break;
    }
    Eigen::Vector2d step = decomposition.solve(-jacobian.transpose() * residual);
    if (!step.allFinite()) {
      break;
    }
    const double step_norm = step.norm();
    if (step_norm > 0.25) {
      step *= 0.25 / step_norm;
    }

    // Backtracking accepts only residual-reducing steps. Failed steps increase
    // damping so the update becomes more conservative near singular regions.
    bool accepted = false;
    constexpr std::array<double, 5> scales{{1.0, 0.5, 0.25, 0.125, 0.0625}};
    for (const double scale : scales) {
      // FK estimates measured state and therefore must not clamp iterations
      // to the IK command envelope.
      const Eigen::Vector2d trial_pose = pose + scale * step;
      if ((trial_pose - pose).cwiseAbs().maxCoeff() <= 1e-14) {
        continue;
      }
      const Eigen::Vector2d trial_residual = constraintResidual(trial_pose, motor_positions);
      if (trial_residual.norm() < residual_norm) {
        pose = trial_pose;
        damping = std::max(damping * 0.3, 1e-12);
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      damping *= 10.0;
      if (damping > 1e8) {
        break;
      }
    }
  }

  return SeedSolveResult{best_pose, best_residual, iterations_completed,
    best_norm <= options.residual_tolerance};
}

ForwardKinematicsResult TwoActuatorParallelJointSolver::forwardKinematics(
  const Eigen::Vector2d & motor_positions,
  const ForwardKinematicsOptions & options) const
{
  const auto started = Clock::now();
  ForwardKinematicsResult result;
  result.coordinates = nanVector2();
  result.residual = nanVector2();

  if (!finiteVector(motor_positions)) {
    result.status = KinematicsStatus::kInvalidInput;
    result.message = "motor positions must be finite";
    result.elapsed_ns = elapsedNanoseconds(started);
    return result;
  }
  if (options.initial_guess && !finiteVector(*options.initial_guess)) {
    result.status = KinematicsStatus::kInvalidInput;
    result.message = "initial guess must be finite";
    result.elapsed_ns = elapsedNanoseconds(started);
    return result;
  }
  if (options.max_iterations <= 0 || !std::isfinite(options.residual_tolerance) ||
    options.residual_tolerance <= 0.0)
  {
    result.status = KinematicsStatus::kInvalidInput;
    result.message = "max_iterations must be positive and residual_tolerance finite positive";
    result.elapsed_ns = elapsedNanoseconds(started);
    return result;
  }

  // Try the branch-tracking seed first, then deterministic fallback seeds.
  const std::vector<Eigen::Vector2d> candidates = seedCandidates(
    motor_positions, options.initial_guess);
  if (candidates.empty()) {
    result.status = KinematicsStatus::kNoConvergence;
    result.message = "no valid forward-kinematics seeds";
    result.elapsed_ns = elapsedNanoseconds(started);
    return result;
  }

  bool have_best = false;
  bool have_converged = false;
  SeedSolveResult best;
  double best_norm = std::numeric_limits<double>::infinity();
  double best_branch_distance = std::numeric_limits<double>::infinity();
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    const SeedSolveResult candidate = solveFromSeed(
      motor_positions, candidates[index], options);
    const double candidate_norm = candidate.residual.norm();
    if (!std::isfinite(candidate_norm)) {
      continue;
    }

    if (candidate.converged) {
      // coordinate_ranges only identify the intended periodic assembly branch
      // at cold start; they never constrain the FK result. Once running, the
      // previous pose is the branch reference.
      const double branch_distance = options.initial_guess ?
        (candidate.coordinates - *options.initial_guess).squaredNorm() :
        (candidate.coordinates - clampToLimits(candidate.coordinates)).squaredNorm();
      if (!have_converged || branch_distance < best_branch_distance - 1e-12 ||
        (std::abs(branch_distance - best_branch_distance) <= 1e-12 &&
        candidate_norm < best_norm))
      {
        best = candidate;
        best_norm = candidate_norm;
        best_branch_distance = branch_distance;
      }
      have_best = true;
      have_converged = true;
      if (index == 0 && options.initial_guess) {
        break;
      }
    } else if (!have_converged && (!have_best || candidate_norm < best_norm)) {
      best = candidate;
      best_norm = candidate_norm;
      have_best = true;
    }
  }

  result.coordinates = best.coordinates;
  result.residual = best.residual;
  result.iterations = best.iterations;
  result.converged = best.converged;
  result.status = best.converged ? KinematicsStatus::kSuccess : KinematicsStatus::kNoConvergence;
  result.message = best.converged ? "ok" : "forward kinematics did not converge";
  result.elapsed_ns = elapsedNanoseconds(started);
  return result;
}

ParallelJointSolver::ParallelJointSolver(const std::string & config_yaml_path)
: ParallelJointSolver(loadConfigYaml(config_yaml_path))
{}

ParallelJointSolver::ParallelJointSolver(ParallelJointConfig config)
: solver_(std::move(config))
{}

const ParallelJointConfig & ParallelJointSolver::config() const noexcept
{
  return solver_.config();
}

InverseKinematicsResult ParallelJointSolver::inverseKinematics(
  const Eigen::Vector2d & joint_state)
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  InverseKinematicsOptions options;
  options.reference_motor_positions = last_motor_state_;
  InverseKinematicsResult result = solver_.inverseKinematics(joint_state, options);
  if (result.ok()) {
    last_joint_state_ = joint_state;
    last_motor_state_ = result.motor_positions;
  }
  return result;
}

InverseKinematicsResult ParallelJointSolver::previewInverseKinematics(
  const Eigen::Vector2d & joint_state)
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  InverseKinematicsOptions options;
  options.reference_motor_positions = last_motor_state_;
  return solver_.inverseKinematics(joint_state, options);
}

void ParallelJointSolver::commitState(
  const Eigen::Vector2d & joint_state,
  const Eigen::Vector2d & motor_state)
{
  if (!joint_state.allFinite() || !motor_state.allFinite()) {
    return;
  }
  std::lock_guard<std::mutex> lock(state_mutex_);
  last_joint_state_ = joint_state;
  last_motor_state_ = motor_state;
}

ForwardKinematicsResult ParallelJointSolver::forwardKinematics(
  const Eigen::Vector2d & motor_state)
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  ForwardKinematicsOptions options;
  options.initial_guess = last_joint_state_;
  ForwardKinematicsResult result = solver_.forwardKinematics(motor_state, options);
  if (result.ok()) {
    last_joint_state_ = result.coordinates;
    last_motor_state_ = motor_state;
  }
  return result;
}

JacobianResult ParallelJointSolver::motorJacobian(
  const Eigen::Vector2d & joint_state,
  const Eigen::Vector2d & motor_state)
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  return solver_.motorJacobian(joint_state, motor_state);
}

void ParallelJointSolver::reset()
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  last_motor_state_.reset();
  last_joint_state_.reset();
}

}  // namespace parallel_joint_kinematics
