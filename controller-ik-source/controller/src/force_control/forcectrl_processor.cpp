#include "force_control/forcectrl_core.hpp"

#ifndef FORCE_CONTROL_TARGET_ONLY
#include "force_control/forcectrl_processor.hpp"
#include "force_control/joint_feedback_cache.hpp"
#endif
#include "force_control/computed_torque_controller.h"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <boost/math/special_functions/beta.hpp>

#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial/inertia.hpp>
#include <urdf_parser/urdf_parser.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace force_control {
namespace detail {

enum class DynamicsMode {
  kGravity,
  kBias,
  kFullDynamics,
  kFullDynamicsActualVelocity,
};

struct ContextReference {
  bool computed_torque{false};
  std::vector<double> position;
  std::vector<double> velocity;
};

struct DynamicsState {
  bool structurally_valid{true};
  std::vector<double> position;
  std::vector<double> velocity;
  std::vector<double> effort;
  std::vector<double> context_position;
  std::vector<double> context_velocity;
  double receipt_time_sec{0.0};

  [[nodiscard]] bool hasConsistentSizes(
      const std::size_t controlled_count,
      const std::size_t context_count) const noexcept {
    return structurally_valid &&
           position.size() == controlled_count &&
           velocity.size() == controlled_count &&
           effort.size() == controlled_count &&
           context_position.size() == context_count &&
           context_velocity.size() == context_count;
  }
};

struct TorqueResult {
  Eigen::VectorXd torque;
  Eigen::VectorXd a_unlimited, a_command, torque_unlimited;
  bool valid{false};
};

}  // namespace detail

namespace {

using detail::ContextReference;
using detail::DynamicsMode;
using detail::DynamicsState;
using detail::MomentumEstimate;
using detail::ResidualTorqueCompensator;
using detail::TorqueResult;
using detail::WaistGasSpring;

constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kMinTorqueLimit = 0.0;

const std::vector<std::string>& leftArmJoints() {
  static const std::vector<std::string> joints = {
      "Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint",
      "Larm5_Joint", "Larm6_Joint", "Larm7_Joint"};
  return joints;
}

const std::vector<std::string>& rightArmJoints() {
  static const std::vector<std::string> joints = {
      "Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint",
      "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint"};
  return joints;
}

const std::vector<std::string>& controlledArmJoints() {
  static const std::vector<std::string> joints = [] {
    std::vector<std::string> out = leftArmJoints();
    out.insert(out.end(), rightArmJoints().begin(), rightArmJoints().end());
    return out;
  }();
  return joints;
}

constexpr std::size_t kWaistJointCount = 3;
constexpr std::size_t kWaistPitchIndex = 1;
constexpr std::size_t kWaistRollIndex = 2;

const std::vector<std::string>& waistJoints() {
  static const std::vector<std::string> joints = {
      "Waist1_Joint", "Waist2_Joint", "Waist3_Joint"};
  return joints;
}

const std::vector<std::string>& upperBodyJoints() {
  static const std::vector<std::string> joints = [] {
    auto names = controlledArmJoints();
    names.insert(names.end(), waistJoints().begin(), waistJoints().end());
    return names;
  }();
  return joints;
}

DynamicsMode parseMode(const std::string& mode) {
  if (mode == "gravity") return DynamicsMode::kGravity;
  if (mode == "bias") return DynamicsMode::kBias;
  if (mode == "full_dynamics") return DynamicsMode::kFullDynamics;
  if (mode == "full_dynamics_actual_velocity") {
    return DynamicsMode::kFullDynamicsActualVelocity;
  }
  throw std::invalid_argument("unsupported forcectrl dynamics mode: " + mode);
}

struct MomentumObserverTerms {
  Eigen::VectorXd momentum;
  Eigen::VectorXd coriolis_transpose_velocity_minus_gravity;
};

void validateOneDofJoint(
    const pinocchio::Model& model,
    const std::string& name,
    const char* role) {
  if (!model.existJointName(name)) {
    throw std::runtime_error(std::string("URDF missing ") + role + " joint: " + name);
  }
  const auto joint_id = model.getJointId(name);
  const auto& joint = model.joints[joint_id];
  if (joint.nq() != 1 || joint.nv() != 1) {
    throw std::runtime_error(
        std::string("URDF ") + role + " joint '" + name + "' is not 1-DoF");
  }
}

std::shared_ptr<const pinocchio::Model> buildValidatedModel(
    const ForcectrlConfig& config,
    const std::vector<std::string>& controlled_joint_names,
    const std::vector<std::string>& context_joint_names) {
  const auto& urdf_path = config.urdf_path;
  namespace fs = std::filesystem;
  std::error_code error_code;
  if (!fs::is_regular_file(urdf_path, error_code)) {
    throw std::runtime_error("URDF not found or not a regular file: " + urdf_path);
  }

  auto model = std::make_shared<pinocchio::Model>();
  try {
    pinocchio::urdf::buildModel(urdf_path, *model);
  } catch (const std::exception& exception) {
    throw std::runtime_error(
        "URDF failed pinocchio parse: " + urdf_path + " (" + exception.what() + ")");
  }

  // Keep the device URDF's kinematic tree and limits; override only the
  // calibrated arm inertias before any Pinocchio Data/view is constructed.
  if (config.dynamics_calibration_enabled) {
    if (config.inertial_parameters.size() != controlled_joint_names.size()) {
      throw std::runtime_error("incomplete arm dynamics calibration");
    }
    for (const auto& name : controlled_joint_names) {
      validateOneDofJoint(*model, name, "calibrated");
      const auto parameters = config.inertial_parameters.find(name);
      if (parameters == config.inertial_parameters.end()) {
        throw std::runtime_error("missing arm dynamics calibration: " + name);
      }
      const auto& values = parameters->second;
      const double mass = values[0];
      if (!(mass > 0.0) || !std::all_of(
              values.begin(), values.end(),
              [](double value) { return std::isfinite(value); })) {
        throw std::runtime_error("invalid arm dynamics calibration: " + name);
      }
      const Eigen::Vector3d first_moment(values[1], values[2], values[3]);
      const Eigen::Vector3d center = first_moment / mass;
      Eigen::Matrix3d inertia_at_origin;
      inertia_at_origin << values[4], values[5], values[7],
                           values[5], values[6], values[8],
                           values[7], values[8], values[9];
      const Eigen::Matrix3d inertia_at_center = inertia_at_origin -
          mass * (center.squaredNorm() * Eigen::Matrix3d::Identity() -
                  center * center.transpose());
      const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(inertia_at_center);
      if (eig.info() != Eigen::Success || eig.eigenvalues().minCoeff() <= 0.0 ||
          eig.eigenvalues()[2] > eig.eigenvalues()[0] + eig.eigenvalues()[1] + 1e-10) {
        throw std::runtime_error("nonphysical arm dynamics calibration: " + name);
      }
      Eigen::Matrix<double, 10, 1> dynamic_parameters;
      for (int index = 0; index < 10; ++index) {
        dynamic_parameters[index] = values[static_cast<std::size_t>(index)];
      }
      model->inertias[model->getJointId(name)] =
          pinocchio::Inertia::FromDynamicParameters(dynamic_parameters);
    }
  }

  std::unordered_set<std::string> context_names;
  for (const auto& name : context_joint_names) {
    if (!context_names.insert(name).second) {
      throw std::runtime_error("Duplicate model context joint: " + name);
    }
    validateOneDofJoint(*model, name, "model context");
  }

  std::unordered_set<std::string> controlled_names;
  for (const auto& name : controlled_joint_names) {
    if (!controlled_names.insert(name).second) {
      throw std::runtime_error("Duplicate controlled joint: " + name);
    }
    if (context_names.count(name) != 0U) {
      throw std::runtime_error(
          "URDF joint '" + name + "' cannot be both controlled and model context");
    }
    validateOneDofJoint(*model, name, "controlled");
    const auto joint_id = model->getJointId(name);
    const auto& inertia = model->inertias[joint_id];
    if (!(inertia.mass() > 0.0) || !std::isfinite(inertia.mass())) {
      throw std::runtime_error(
          "URDF joint '" + name + "' child link has invalid mass");
    }
  }

  pinocchio::Data data(*model);
  const Eigen::VectorXd q = pinocchio::neutral(*model);
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(model->nv);
  const Eigen::VectorXd tau = pinocchio::rnea(*model, data, q, zero, zero);
  if (!tau.allFinite()) {
    throw std::runtime_error(
        "URDF produces non-finite RNEA torques at neutral pose: " + urdf_path);
  }
  return model;
}

// Private dynamics view. Immutable model is shared; mutable Pinocchio Data is per-view.
class PinocchioDynamics {
 public:
  std::shared_ptr<const pinocchio::Model> model() const { return model_; }
  PinocchioDynamics(
      const ForcectrlConfig& config,
      const std::vector<std::string>& controlled_joint_names,
      const std::vector<std::string>& context_joint_names)
      : PinocchioDynamics(
            buildValidatedModel(
                config, controlled_joint_names, context_joint_names),
            controlled_joint_names,
            context_joint_names) {}

  PinocchioDynamics createView(
      const std::vector<std::string>& controlled_joint_names,
      const std::vector<std::string>& context_joint_names) const {
    return PinocchioDynamics(model_, controlled_joint_names, context_joint_names);
  }

  Eigen::VectorXd computeGravity(
      const Eigen::VectorXd& q,
      const Eigen::VectorXd& q_context) const {
    Eigen::VectorXd q_full = pinocchio::neutral(*model_);
    writeConfiguration(q, q_context, q_full);
    return extractControlled(
        pinocchio::computeGeneralizedGravity(*model_, *data_, q_full));
  }

  Eigen::VectorXd computeRnea(
      const Eigen::VectorXd& q,
      const Eigen::VectorXd& q_context,
      const Eigen::VectorXd& dq,
      const Eigen::VectorXd& ddq,
      const Eigen::VectorXd* dq_context,
      const Eigen::VectorXd* ddq_context = nullptr) const {
    Eigen::VectorXd q_full = pinocchio::neutral(*model_);
    Eigen::VectorXd dq_full = Eigen::VectorXd::Zero(model_->nv);
    Eigen::VectorXd ddq_full = Eigen::VectorXd::Zero(model_->nv);
    writeConfiguration(q, q_context, q_full);
    if (dq_context != nullptr) {
      for (std::size_t i = 0; i < context_v_indices_.size(); ++i) {
        dq_full[context_v_indices_[i]] = (*dq_context)[i];
      }
    }
    if (ddq_context != nullptr) {
      for (std::size_t i = 0; i < context_v_indices_.size(); ++i) {
        ddq_full[context_v_indices_[i]] = (*ddq_context)[i];
      }
    }
    for (Eigen::Index index = 0; index < dq.size(); ++index) {
      const auto i = static_cast<std::size_t>(index);
      dq_full[controlled_v_indices_[i]] = dq[index];
      ddq_full[controlled_v_indices_[i]] = ddq[index];
    }
    return extractControlled(
        pinocchio::rnea(*model_, *data_, q_full, dq_full, ddq_full));
  }

  MomentumObserverTerms computeMomentumObserverTerms(
      const Eigen::VectorXd& q,
      const Eigen::VectorXd& q_context,
      const Eigen::VectorXd& dq,
      const Eigen::VectorXd& dq_context) const {
    if (q.size() != static_cast<Eigen::Index>(controlled_q_indices_.size()) ||
        dq.size() != static_cast<Eigen::Index>(controlled_v_indices_.size()) ||
        q_context.size() != static_cast<Eigen::Index>(context_q_indices_.size()) ||
        dq_context.size() != static_cast<Eigen::Index>(context_v_indices_.size())) {
      throw std::invalid_argument(
          "momentum observer state dimensions do not match configured joints");
    }

    Eigen::VectorXd q_full = pinocchio::neutral(*model_);
    Eigen::VectorXd dq_full = Eigen::VectorXd::Zero(model_->nv);
    for (Eigen::Index index = 0; index < q_context.size(); ++index) {
      const auto i = static_cast<std::size_t>(index);
      q_full[context_q_indices_[i]] = q_context[index];
      dq_full[context_v_indices_[i]] = dq_context[index];
    }
    for (Eigen::Index index = 0; index < q.size(); ++index) {
      const auto i = static_cast<std::size_t>(index);
      q_full[controlled_q_indices_[i]] = q[index];
      dq_full[controlled_v_indices_[i]] = dq[index];
    }

    Eigen::MatrixXd mass_matrix = pinocchio::crba(*model_, *data_, q_full);
    mass_matrix.triangularView<Eigen::StrictlyLower>() =
        mass_matrix.transpose().triangularView<Eigen::StrictlyLower>();
    const Eigen::VectorXd momentum_full = mass_matrix * dq_full;
    const Eigen::MatrixXd coriolis =
        pinocchio::computeCoriolisMatrix(*model_, *data_, q_full, dq_full);
    const Eigen::VectorXd gravity =
        pinocchio::computeGeneralizedGravity(*model_, *data_, q_full);

    MomentumObserverTerms terms;
    terms.momentum = extractControlled(momentum_full);
    terms.coriolis_transpose_velocity_minus_gravity =
        extractControlled(coriolis.transpose() * dq_full - gravity);
    return terms;
  }

  Eigen::VectorXd controlledEffortLimits() const {
    Eigen::VectorXd limits(static_cast<Eigen::Index>(controlled_v_indices_.size()));
    for (std::size_t i = 0; i < controlled_v_indices_.size(); ++i) {
      // Software torque cap; keep the URDF model's physical limits unchanged.
      limits[static_cast<Eigen::Index>(i)] = model_->effortLimit[controlled_v_indices_[i]];
    }
    return limits;
  }

 private:
  PinocchioDynamics(
      std::shared_ptr<const pinocchio::Model> model,
      const std::vector<std::string>& controlled_joint_names,
      const std::vector<std::string>& context_joint_names)
      : model_(std::move(model)), data_(std::make_unique<pinocchio::Data>(*model_)) {
    std::unordered_set<std::string> context_names;
    for (const auto& name : context_joint_names) {
      if (!context_names.insert(name).second) {
        throw std::runtime_error("Duplicate model context joint: " + name);
      }
      validateOneDofJoint(*model_, name, "model context");
      const auto joint_id = model_->getJointId(name);
      context_q_indices_.push_back(static_cast<int>(model_->joints[joint_id].idx_q()));
      context_v_indices_.push_back(static_cast<int>(model_->joints[joint_id].idx_v()));
    }

    std::unordered_set<std::string> controlled_names;
    for (const auto& name : controlled_joint_names) {
      if (!controlled_names.insert(name).second) {
        throw std::runtime_error("Duplicate controlled joint: " + name);
      }
      if (context_names.count(name) != 0U) {
        throw std::runtime_error(
            "Joint '" + name + "' cannot be both controlled and model context");
      }
      validateOneDofJoint(*model_, name, "controlled");
      const auto joint_id = model_->getJointId(name);
      const auto& joint = model_->joints[joint_id];
      controlled_q_indices_.push_back(static_cast<int>(joint.idx_q()));
      controlled_v_indices_.push_back(static_cast<int>(joint.idx_v()));
    }
  }

  void writeConfiguration(
      const Eigen::VectorXd& q,
      const Eigen::VectorXd& q_context,
      Eigen::VectorXd& q_full) const {
    if (q.size() != static_cast<Eigen::Index>(controlled_q_indices_.size()) ||
        q_context.size() != static_cast<Eigen::Index>(context_q_indices_.size())) {
      throw std::invalid_argument("dynamics configuration dimensions do not match joints");
    }
    for (Eigen::Index index = 0; index < q_context.size(); ++index) {
      q_full[context_q_indices_[static_cast<std::size_t>(index)]] = q_context[index];
    }
    for (Eigen::Index index = 0; index < q.size(); ++index) {
      q_full[controlled_q_indices_[static_cast<std::size_t>(index)]] = q[index];
    }
  }

  Eigen::VectorXd extractControlled(const Eigen::VectorXd& full) const {
    Eigen::VectorXd out(static_cast<Eigen::Index>(controlled_v_indices_.size()));
    for (std::size_t i = 0; i < controlled_v_indices_.size(); ++i) {
      out[static_cast<Eigen::Index>(i)] = full[controlled_v_indices_[i]];
    }
    return out;
  }

  std::shared_ptr<const pinocchio::Model> model_;
  std::unique_ptr<pinocchio::Data> data_;
  std::vector<int> controlled_q_indices_;
  std::vector<int> controlled_v_indices_;
  std::vector<int> context_q_indices_;
  std::vector<int> context_v_indices_;
};

bool fillFiniteVector(
    const std::vector<double>& values,
    Eigen::VectorXd& output) {
  output = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(values.size()));
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (!std::isfinite(values[i])) return false;
    output[static_cast<Eigen::Index>(i)] = values[i];
  }
  return true;
}

DynamicsState sliceState(
    const DynamicsState& full,
    const std::size_t offset,
    const std::size_t count) {
  DynamicsState out;
  out.structurally_valid = full.structurally_valid;
  if (offset + count > full.position.size() ||
      offset + count > full.velocity.size() ||
      offset + count > full.effort.size()) {
    return out;
  }
  out.position.assign(full.position.begin() + static_cast<std::ptrdiff_t>(offset),
                      full.position.begin() + static_cast<std::ptrdiff_t>(offset + count));
  out.velocity.assign(full.velocity.begin() + static_cast<std::ptrdiff_t>(offset),
                      full.velocity.begin() + static_cast<std::ptrdiff_t>(offset + count));
  out.effort.assign(full.effort.begin() + static_cast<std::ptrdiff_t>(offset),
                    full.effort.begin() + static_cast<std::ptrdiff_t>(offset + count));
  out.context_position = full.context_position;
  out.context_velocity = full.context_velocity;
  out.receipt_time_sec = full.receipt_time_sec;
  return out;
}

class MomentumObserver {
 public:
  MomentumObserver(
      MomentumObserverConfig config,
      std::vector<std::string> controlled_joints,
      std::vector<std::string> context_joints,
      PinocchioDynamics dynamics)
      : config_(std::move(config)),
        controlled_joints_(std::move(controlled_joints)),
        context_joints_(std::move(context_joints)),
        dynamics_(std::move(dynamics)),
        observer_state_z_(Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(controlled_joints_.size()))),
        estimated_residual_(Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(controlled_joints_.size()))),
        previous_beta_(Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(controlled_joints_.size()))) {}

  void update(const DynamicsState& state) noexcept {
    estimate_.valid = false;
    estimate_.dt_sec = 0.0;
    estimate_.residual = Eigen::VectorXd::Zero(
        static_cast<Eigen::Index>(controlled_joints_.size()));

    if (!state.hasConsistentSizes(controlled_joints_.size(), context_joints_.size()) ||
        !std::isfinite(state.receipt_time_sec)) {
      invalidate();
      return;
    }

    Eigen::VectorXd q;
    Eigen::VectorXd dq;
    Eigen::VectorXd tau_actual;
    Eigen::VectorXd q_context;
    Eigen::VectorXd dq_context;
    if (!fillFiniteVector(state.position, q) ||
        !fillFiniteVector(state.velocity, dq) ||
        !fillFiniteVector(state.effort, tau_actual) ||
        !fillFiniteVector(state.context_position, q_context) ||
        !fillFiniteVector(state.context_velocity, dq_context)) {
      invalidate();
      return;
    }

    try {
      const auto terms = dynamics_.computeMomentumObserverTerms(
          q, q_context, dq, dq_context);
      if (terms.momentum.size() != tau_actual.size() ||
          terms.coriolis_transpose_velocity_minus_gravity.size() != tau_actual.size() ||
          !terms.momentum.allFinite() ||
          !terms.coriolis_transpose_velocity_minus_gravity.allFinite()) {
        invalidate();
        return;
      }

      const Eigen::VectorXd beta =
          tau_actual + terms.coriolis_transpose_velocity_minus_gravity;
      if (!beta.allFinite()) {
        invalidate();
        return;
      }

      if (!initialized_) {
        initialize(terms.momentum, beta, state.receipt_time_sec);
        estimate_.valid = true;
        return;
      }

      const double dt = state.receipt_time_sec - previous_time_sec_;
      if (!(dt > 0.0) || !std::isfinite(dt) || dt > config_.reset_dt_sec) {
        initialize(terms.momentum, beta, state.receipt_time_sec);
        estimate_.valid = true;
        return;
      }

      observer_state_z_.noalias() += dt * (previous_beta_ - estimated_residual_);
      const double observer_gain = kTwoPi * config_.observer_bandwidth_hz;
      estimated_residual_.noalias() =
          observer_gain * (observer_state_z_ - terms.momentum);
      if (!estimated_residual_.allFinite()) {
        invalidate();
        return;
      }

      previous_beta_ = beta;
      previous_time_sec_ = state.receipt_time_sec;
      estimate_.residual = estimated_residual_;
      estimate_.dt_sec = dt;
      estimate_.valid = true;
    } catch (...) {
      invalidate();
    }
  }

  [[nodiscard]] const MomentumEstimate& estimate() const noexcept {
    return estimate_;
  }

 private:
  void initialize(
      const Eigen::VectorXd& momentum,
      const Eigen::VectorXd& beta,
      const double time_sec) noexcept {
    observer_state_z_ = momentum;
    estimated_residual_.setZero();
    previous_beta_ = beta;
    previous_time_sec_ = time_sec;
    initialized_ = true;
    estimate_.residual = estimated_residual_;
    estimate_.dt_sec = 0.0;
  }

  void invalidate() noexcept {
    observer_state_z_.setZero();
    estimated_residual_.setZero();
    previous_beta_.setZero();
    previous_time_sec_ = 0.0;
    initialized_ = false;
    estimate_.residual = estimated_residual_;
    estimate_.dt_sec = 0.0;
    estimate_.valid = false;
  }

  MomentumObserverConfig config_;
  std::vector<std::string> controlled_joints_;
  std::vector<std::string> context_joints_;
  PinocchioDynamics dynamics_;
  Eigen::VectorXd observer_state_z_;
  Eigen::VectorXd estimated_residual_;
  Eigen::VectorXd previous_beta_;
  double previous_time_sec_{0.0};
  bool initialized_{false};
  MomentumEstimate estimate_;
};

}  // namespace

namespace detail {

template <typename DynamicsView>
void DynamicsFeedforward<DynamicsView>::configureTracking(const ForcectrlConfig& config) {
  if (config.computed_torque_enabled)
    tracking_ = std::make_unique<ComputedTorqueController>(
        dynamics_.model(), controlled_joints_, context_joints_, config.joint_gains);
}

template <typename DynamicsView>
DynamicsFeedforward<DynamicsView>::DynamicsFeedforward(
    DynamicsMode mode,
    std::vector<std::string> controlled_joints,
    std::vector<std::string> context_joints,
    DynamicsView dynamics)
    : mode_(mode),
      controlled_joints_(std::move(controlled_joints)),
      context_joints_(std::move(context_joints)),
      dynamics_(std::move(dynamics)),
      effort_limits_(dynamics_.controlledEffortLimits()) {
  if (effort_limits_.size() !=
          static_cast<Eigen::Index>(controlled_joints_.size()) ||
      !effort_limits_.allFinite()) {
    throw std::runtime_error("invalid URDF effort limits for forcectrl joints");
  }
  for (Eigen::Index i = 0; i < effort_limits_.size(); ++i) {
    if (effort_limits_[i] < kMinTorqueLimit) {
      throw std::runtime_error("negative URDF effort limit for forcectrl joint");
    }
  }
}

template <typename DynamicsView>
TorqueResult DynamicsFeedforward<DynamicsView>::compute(
    const std::vector<double>& command_position,
    const std::vector<double>& command_velocity,
    const std::vector<double>* command_acceleration,
    const DynamicsState& state,
    const ContextReference* context_reference, Eigen::Ref<Eigen::VectorXd> iq,
    const std::vector<bool>& targeted) const noexcept {
  TorqueResult result;
  result.torque = Eigen::VectorXd::Zero(
      static_cast<Eigen::Index>(controlled_joints_.size()));
  if (!state.hasConsistentSizes(controlled_joints_.size(), context_joints_.size())) {
    return result;
  }

  Eigen::VectorXd q_actual;
  Eigen::VectorXd q_context;
  if (!fillFiniteVector(state.position, q_actual) ||
      !fillFiniteVector(state.context_position, q_context)) {
    return result;
  }

  try {
    Eigen::VectorXd torque;
    Eigen::VectorXd dq_context;
    const Eigen::VectorXd* context_velocity = nullptr;
    if (context_reference != nullptr) {
      if (!fillFiniteVector(context_reference->position, q_context) ||
          !fillFiniteVector(context_reference->velocity, dq_context)) return result;
      context_velocity = &dq_context;
    }
    if (context_reference != nullptr && context_reference->computed_torque) {
      if (!tracking_ || command_acceleration == nullptr) return result;
      TorqueTrackingInput input;
      input.q_actual = q_actual;
      // Planned context acceleration remains excluded.
      input.a_context = Eigen::VectorXd::Zero(q_context.size());
      input.q_context = std::move(q_context);
      input.v_context = std::move(dq_context);
      if (!fillFiniteVector(state.velocity, input.v_actual) ||
          !fillFiniteVector(command_position, input.q_target) ||
          !fillFiniteVector(command_velocity, input.v_target) ||
          !fillFiniteVector(*command_acceleration, input.a_target)) return result;
      auto tracked = tracking_->compute(input, iq, targeted);
      if (!tracked.valid) return result;
      torque = std::move(tracked.torque);
      result.a_unlimited = std::move(tracked.a_unlimited);
      result.a_command = std::move(tracked.a_command);
      result.torque_unlimited = std::move(tracked.torque_unlimited);
    } else if (mode_ == DynamicsMode::kGravity) {
      torque = dynamics_.computeGravity(q_actual, q_context);
    } else if (mode_ == DynamicsMode::kBias || command_acceleration == nullptr) {
      // Full-dynamics modes fall back to bias when the producing control chain
      // has no acceleration capability for this tick.
      Eigen::VectorXd dq_actual;
      if (!fillFiniteVector(state.velocity, dq_actual)) return result;
      torque = dynamics_.computeRnea(
          q_actual, q_context, dq_actual, Eigen::VectorXd::Zero(q_actual.size()),
          context_velocity);
    } else {
      Eigen::VectorXd dq_command;
      Eigen::VectorXd ddq_command;
      if (command_position.size() != controlled_joints_.size() ||
          !fillFiniteVector(command_velocity, dq_command) ||
          !fillFiniteVector(*command_acceleration, ddq_command)) {
        return result;
      }
      if (mode_ == DynamicsMode::kFullDynamicsActualVelocity) {
        Eigen::VectorXd dq_actual;
        if (!fillFiniteVector(state.velocity, dq_actual)) return result;
        torque = dynamics_.computeRnea(q_actual, q_context, dq_actual, ddq_command,
                                       context_velocity);
      } else {
        Eigen::VectorXd q_command;
        if (!fillFiniteVector(command_position, q_command)) return result;
        torque = dynamics_.computeRnea(q_command, q_context, dq_command, ddq_command,
                                       context_velocity);
      }
    }

    if (torque.size() != effort_limits_.size() || !torque.allFinite()) {
      return result;
    }
    for (Eigen::Index i = 0; i < torque.size(); ++i) {
      torque[i] = std::clamp(torque[i], -effort_limits_[i], effort_limits_[i]);
    }
    result.torque = std::move(torque);
    result.valid = true;
  } catch (...) {
    result.valid = false;
  }
  return result;
}

}  // namespace detail

namespace {

using DynamicsFeedforward = detail::DynamicsFeedforward<PinocchioDynamics>;

struct ArmDomain {
  std::vector<std::string> joints;
  std::size_t state_offset{0U};
  Eigen::VectorXd effort_limits;
  DynamicsFeedforward dynamics;
  MomentumObserver observer;
  ResidualTorqueCompensator compensator;

  ArmDomain(
      std::vector<std::string> joint_names,
      const std::size_t offset,
      DynamicsMode mode,
      const std::vector<std::string>& context_joints,
      PinocchioDynamics dynamics_view,
      PinocchioDynamics observer_view,
      MomentumObserverConfig observer_config,
      ResidualCompensationConfig residual_config,
      const ForcectrlConfig& config)
      : joints(std::move(joint_names)),
        state_offset(offset),
        effort_limits(dynamics_view.controlledEffortLimits()),
        dynamics(mode, joints, context_joints, std::move(dynamics_view)),
        observer(
            std::move(observer_config), joints, context_joints,
            std::move(observer_view)),
        compensator(std::move(residual_config), effort_limits) {
    dynamics.configureTracking(config);
  }
};

using JointIndex = std::unordered_map<std::string, std::size_t>;
using FrameOrder = std::pair<std::uint64_t, std::uint64_t>;

JointIndex indexByName(const std::vector<std::string>& names) {
  JointIndex result;
  result.reserve(names.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    result.emplace(names[i], i);
  }
  return result;
}

double derivativeOrZero(const std::vector<double>& values, std::size_t index) {
  if (index >= values.size() || std::isnan(values[index])) return 0.0;
  return values[index];
}

// Fitted on 66.41 with roll fixed at zero.
constexpr double kZeroPitchRad = 0.0003817037133890293;
constexpr double kFullEngagementPitchRad = 0.025;
constexpr double kEngagementAlpha = 4.191686553598485;
constexpr double kEngagementBeta = 10.116712843697588;
constexpr double kDifferenceStepRad = 1e-5;

Eigen::Vector3d urdfVector(const urdf::Vector3& value) {
  return {value.x, value.y, value.z};
}

urdf::JointConstSharedPtr requireSpringJoint(
    const urdf::ModelInterface& model, const std::string& name) {
  auto joint = model.getJoint(name);
  if (!joint) throw std::invalid_argument("waist spring URDF missing joint: " + name);
  return joint;
}

Eigen::Isometry3d urdfJointOrigin(const urdf::Joint& joint) {
  const auto& pose = joint.parent_to_joint_origin_transform;
  Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
  result.translation() = urdfVector(pose.position);
  result.linear() = Eigen::Quaterniond(pose.rotation.w, pose.rotation.x,
      pose.rotation.y, pose.rotation.z).normalized().toRotationMatrix();
  return result;
}

}  // namespace

detail::ResidualTorqueCompensator::ResidualTorqueCompensator(
    ResidualCompensationConfig config,
    Eigen::VectorXd effort_limits)
    : config_(std::move(config)),
      effort_limits_(std::move(effort_limits)),
      compensation_(Eigen::VectorXd::Zero(effort_limits_.size())) {}

detail::CompensationResult detail::ResidualTorqueCompensator::update(
    const MomentumEstimate& estimate) noexcept {
  CompensationResult result;
  result.torque = Eigen::VectorXd::Zero(compensation_.size());
  if (!config_.enabled) {
    compensation_.setZero();
    return result;
  }
  if (!estimate.valid || estimate.residual.size() != compensation_.size() ||
      !estimate.residual.allFinite()) {
    compensation_.setZero();
    return result;
  }
  if (!(estimate.dt_sec > 0.0) || !std::isfinite(estimate.dt_sec)) {
    compensation_.setZero();
    result.torque = compensation_;
    result.valid = true;
    return result;
  }

  Eigen::VectorXd target = config_.compensation_gain * estimate.residual;
  for (Eigen::Index index = 0; index < target.size(); ++index) {
    const double torque_limit =
        config_.max_torque_fraction_of_effort_limit * effort_limits_[index];
    target[index] = std::clamp(target[index], -torque_limit, torque_limit);

    const double max_delta =
        config_.max_rate_fraction_of_effort_limit_per_sec *
        effort_limits_[index] * estimate.dt_sec;
    compensation_[index] = std::clamp(
        target[index], compensation_[index] - max_delta,
        compensation_[index] + max_delta);
  }
  if (!compensation_.allFinite()) {
    compensation_.setZero();
    return result;
  }
  result.torque = compensation_;
  result.valid = true;
  return result;
}

detail::WaistGasSpring::WaistGasSpring(const std::string& urdf_path, double total_force_n)
    : force_per_spring_n_(0.5 * total_force_n) {
  const auto model = urdf::parseURDFFile(urdf_path);
  if (!model || model->getName().rfind("MZ2603", 0) != 0) {
    throw std::invalid_argument("waist spring compensation requires a valid MZ2603 URDF");
  }
  const auto pitch = requireSpringJoint(*model, waistJoints()[kWaistPitchIndex]);
  const auto roll = requireSpringJoint(*model, waistJoints()[kWaistRollIndex]);
  pitch_origin_ = urdfJointOrigin(*pitch);
  roll_origin_ = urdfJointOrigin(*roll);
  pitch_axis_ = urdfVector(pitch->axis).normalized();
  roll_axis_ = urdfVector(roll->axis).normalized();
  if (!pitch_origin_.matrix().allFinite() || !roll_origin_.matrix().allFinite() ||
      !pitch_axis_.allFinite() || !roll_axis_.allFinite() ||
      pitch_axis_.squaredNorm() < 0.5 || roll_axis_.squaredNorm() < 0.5) {
    throw std::invalid_argument("invalid MZ2603 waist axis or origin");
  }

  const std::array<std::string, 2> prefixes = {"waist_left_", "waist_right_"};
  const std::array<std::string, 6> geometry_joints = {
      "crank_joint", "rod_swing_x_joint", "rod_base_anchor_joint",
      "spring_upper_joint", "spring_slide_joint", "rod_tip_joint"};
  const bool has_geometry = std::any_of(prefixes.begin(), prefixes.end(), [&](const auto& prefix) {
    return std::any_of(geometry_joints.begin(), geometry_joints.end(), [&](const auto& name) {
      return static_cast<bool>(model->getJoint(prefix + name));
    });
  });
  if (!has_geometry && model->getName() == "MZ2603_V1.0") {
    // The original V1.0 URDF omits the passive linkage. V1.0.1 adds its CAD
    // geometry in the same waist01/waist03 frames and with the same driver axes.
    sides_ = {{
        {{0.081, 0.074, 0.0}, {-0.021, -0.03, 0.0519615242270663},
         {0.0519613038344096, 0.0600003010606795, 0.0426512203932097},
         {0.112, 0.2689, 0.052}, {0.0, -0.2204, -0.00783270440699363}, 0.079, -0.1, 0.1},
        {{-0.081, 0.074, 0.0}, {0.021, -0.03, 0.0519615242270663},
         {0.051961744619022, -0.0599996989377014, 0.0426507796085973},
         {-0.112, 0.2689, 0.052}, {0.0, -0.2204, -0.00783270440699363}, 0.079, -0.1, 0.1},
    }};
  } else {
    const auto position = [](const urdf::Joint& joint) {
      return urdfVector(joint.parent_to_joint_origin_transform.position);
    };
    for (std::size_t side = 0; side < sides_.size(); ++side) {
      const auto joint = [&](const std::string& suffix) {
        return requireSpringJoint(*model, prefixes[side] + suffix);
      };
      const auto crank = joint("crank_joint");
      const auto swing = joint("rod_swing_x_joint");
      const auto slide = joint("spring_slide_joint");
      const double rod_length = position(*joint("rod_tip_joint")).norm();
      if (!urdfVector(crank->axis).isApprox(Eigen::Vector3d::UnitX()) ||
          !urdfVector(swing->axis).isApprox(Eigen::Vector3d::UnitX()) ||
          !slide->limits || !(rod_length > 0.0) || !std::isfinite(rod_length) ||
          !std::isfinite(slide->limits->lower) || !std::isfinite(slide->limits->upper) ||
          slide->limits->lower > slide->limits->upper) {
        throw std::invalid_argument("invalid waist spring linkage: " + prefixes[side]);
      }
      sides_[side] = {position(*crank), position(*swing),
                      position(*joint("rod_base_anchor_joint")),
                      position(*joint("spring_upper_joint")), position(*slide),
                      rod_length, slide->limits->lower, slide->limits->upper};
    }
  }

  const Eigen::Isometry3d torso_T_yaw_at_zero = (pitch_origin_ * roll_origin_).inverse();
  for (auto& side : sides_) {
    const Eigen::Vector3d delta = torso_T_yaw_at_zero * side.anchor - side.crank;
    // At CAD zero, phase minus the offset is nearer zero when sin(phase) is positive.
    // Keep that root for every pose so the length derivative cannot cross assembly branches.
    side.crank_branch = side.swing.cross(delta).x() > 0.0 ? -1.0 : 1.0;
  }
}

std::optional<double> detail::WaistGasSpring::totalLength(double pitch, double roll) const {
  const Eigen::Isometry3d yaw_T_torso =
      pitch_origin_ * Eigen::AngleAxisd(pitch, pitch_axis_) *
      roll_origin_ * Eigen::AngleAxisd(roll, roll_axis_);
  const auto torso_T_yaw = yaw_T_torso.inverse();
  double length = 0.0;
  for (const auto& side : sides_) {
    // Close the rod/crank loop in the torso frame using the CAD zero branch.
    const Eigen::Vector3d delta = torso_T_yaw * side.anchor - side.crank;
    const auto& swing = side.swing;
    const double cosine = delta.y() * swing.y() + delta.z() * swing.z();
    const double sine = swing.cross(delta).x();
    const double radius = std::hypot(cosine, sine);
    const double rhs = 0.5 * (delta.squaredNorm() + swing.squaredNorm() -
        2.0 * delta.x() * swing.x() - side.rod_length * side.rod_length);
    if (!(radius > 1e-12) || !(std::abs(rhs) <= radius + 1e-10)) return std::nullopt;
    const double phase = std::atan2(sine, cosine);
    const double offset = std::acos(std::clamp(rhs / radius, -1.0, 1.0));
    const Eigen::AngleAxisd rotation(
        phase + side.crank_branch * offset, Eigen::Vector3d::UnitX());
    if (std::abs((rotation.inverse() * delta - swing).norm() - side.rod_length) > 1e-7) {
      return std::nullopt;
    }

    const Eigen::Vector3d lower = side.crank + rotation * (side.upper + side.slide - side.crank);
    const double spring_length = (lower - side.upper).norm();
    const double stroke = spring_length - side.slide.norm();
    if (!(stroke >= side.stroke_min && stroke <= side.stroke_max)) return std::nullopt;
    length += spring_length;
  }
  return length;
}

std::optional<Eigen::Vector2d> detail::WaistGasSpring::torque(double pitch, double roll) const {
  if (!std::isfinite(pitch) || !std::isfinite(roll)) return std::nullopt;
  if (pitch <= kZeroPitchRad) return Eigen::Vector2d(0.0, 0.0);

  const auto pitch_plus = totalLength(pitch + kDifferenceStepRad, roll);
  const auto pitch_minus = totalLength(pitch - kDifferenceStepRad, roll);
  const auto roll_plus = totalLength(pitch, roll + kDifferenceStepRad);
  const auto roll_minus = totalLength(pitch, roll - kDifferenceStepRad);
  if (!pitch_plus || !pitch_minus || !roll_plus || !roll_minus) return std::nullopt;

  const double engagement = pitch >= kFullEngagementPitchRad ? 1.0 : boost::math::ibeta(
      kEngagementAlpha, kEngagementBeta,
      (pitch - kZeroPitchRad) / (kFullEngagementPitchRad - kZeroPitchRad));
  // Virtual work uses the axial spring force at this pose times dL/dq.
  const double scale = engagement * force_per_spring_n_ / (2.0 * kDifferenceStepRad);
  Eigen::Vector2d result(scale * (*pitch_plus - *pitch_minus), scale * (*roll_plus - *roll_minus));
  if (!result.allFinite()) return std::nullopt;
  return result;
}

namespace {

std::optional<WaistGasSpring> makeWaistGasSpring(const ForcectrlConfig& config) {
  const double force = config.waist_spring_total_force_n;
  if (!std::isfinite(force) || force < 0.0) {
    throw std::invalid_argument("waist_feedforward.spring_total_force_n must be finite and nonnegative");
  }
  if (force == 0.0) return std::nullopt;
  return std::optional<WaistGasSpring>(std::in_place, config.urdf_path, force);
}

}  // namespace

class TargetFeedforward::Impl {
 public:
  explicit Impl(const ForcectrlConfig& config)
      : dynamics_(PinocchioDynamics(config, controlledArmJoints(), waistJoints())
                      .createView(upperBodyJoints(), {})),
        limits_(dynamics_.controlledEffortLimits()),
        output_count_(config.waist_feedforward_enabled
                          ? upperBodyJoints().size() : controlledArmJoints().size()),
        spring_(config.waist_feedforward_enabled ? makeWaistGasSpring(config) : std::nullopt) {
    if (!limits_.allFinite() || (limits_.array() < kMinTorqueLimit).any() ||
        (config.waist_feedforward_enabled &&
         (limits_.tail(kWaistJointCount).array() <= 0.0).any())) {
      throw std::invalid_argument("invalid URDF effort limits for target feedforward");
    }
  }

  void resetReference() noexcept { last_frame_.reset(); }

  bool process(JointCommandView command, const BodyCmdAux& aux,
               ForceTorqueDiagnostics* diagnostics) noexcept {
    try {
      const auto* frame = aux.tracking_reference ? &*aux.tracking_reference : nullptr;
      if (!frame && aux.tracking_reference_required) return false;
      if (frame && (!frame->hasConsistentSizes() || frame->velocity.size() != frame->name.size() ||
                    (last_frame_ && FrameOrder{frame->epoch, frame->sequence} < *last_frame_))) {
        return false;
      }
      const auto& names = frame ? frame->name : aux.acceleration.name;
      const auto& acceleration = frame ? frame->acceleration : aux.acceleration.acceleration;
      if (acceleration.empty() || acceleration.size() != names.size()) return false;
      const auto reference_indices = indexByName(names);
      const auto command_indices = indexByName(command.name);
      if (reference_indices.size() != names.size() || command_indices.size() != command.name.size())
        return false;

      const auto& joints = upperBodyJoints();
      Eigen::VectorXd q(joints.size()), v(joints.size()), a(joints.size());
      std::vector<std::size_t> slots(joints.size());
      for (std::size_t i = 0; i < joints.size(); ++i) {
        const auto target = command_indices.find(joints[i]);
        const auto reference = reference_indices.find(joints[i]);
        if (target == command_indices.end() || reference == reference_indices.end()) return false;
        const auto index = target->second;
        const auto ref_index = reference->second;
        if (index >= command.position.size() || index >= command.velocity.size()) return false;
        q[i] = command.position[index];
        v[i] = command.velocity[index];
        a[i] = acceleration[ref_index];
        if (!std::isfinite(q[i]) || !std::isfinite(v[i]) || !std::isfinite(a[i]) ||
            (frame && (q[i] != frame->position[ref_index] || v[i] != frame->velocity[ref_index]))) {
          return false;
        }
        slots[i] = index;
      }

      auto torque = dynamics_.computeRnea(q, Eigen::VectorXd{}, v, a, nullptr);
      if (spring_) {
        const auto waist = controlledArmJoints().size();
        const auto pitch = waist + kWaistPitchIndex;
        const auto roll = waist + kWaistRollIndex;
        if (const auto compensation = spring_->torque(q[pitch], q[roll])) {
          torque[pitch] -= compensation->x();
          torque[roll] -= compensation->y();
        }
      }
      if (!torque.allFinite()) return false;

      if (diagnostics) diagnostics->joints.reserve(output_count_);
      for (std::size_t i = 0; i < output_count_; ++i) {
        const double raw = torque[i];
        torque[i] = std::clamp(raw, -limits_[i], limits_[i]);
        if (diagnostics) diagnostics->joints.push_back({joints[i], a[i], a[i], raw, torque[i]});
      }
      if (command.effort.size() < command.name.size()) {
        command.effort.resize(command.name.size(), 0.0);
      }
      for (std::size_t i = 0; i < output_count_; ++i) {
        command.effort[slots[i]] = torque[i];
      }
      if (frame) last_frame_ = FrameOrder{frame->epoch, frame->sequence};
      return true;
    } catch (...) {
      if (diagnostics) diagnostics->joints.clear();
      return false;
    }
  }

 private:
  PinocchioDynamics dynamics_;
  Eigen::VectorXd limits_;
  std::size_t output_count_;
  std::optional<WaistGasSpring> spring_;
  std::optional<FrameOrder> last_frame_;
};

TargetFeedforward::TargetFeedforward(const ForcectrlConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}
TargetFeedforward::~TargetFeedforward() = default;

void TargetFeedforward::resetReference() noexcept { impl_->resetReference(); }

const std::vector<std::string>& TargetFeedforward::jointNames() {
  return upperBodyJoints();
}

bool TargetFeedforward::process(JointCommandView command, const BodyCmdAux& aux,
                                ForceTorqueDiagnostics* diagnostics) noexcept {
  return impl_->process(command, aux, diagnostics);
}

#ifndef FORCE_CONTROL_TARGET_ONLY
class ForcectrlProcessor::Impl {
 public:
  bool usesTargetFeedforward() const noexcept { return static_cast<bool>(target_); }
  void resetReference() noexcept {
    if (target_) target_->resetReference();
    if (runtime_) runtime_->resetReference();
  }
  explicit Impl(ForcectrlConfig config, ForcectrlProcessor::SteadyNow now) {
    if (!config.enabled) return;
    if (config.dynamics_mode == kTargetFeedforwardMode)
      target_ = std::make_unique<TargetFeedforward>(config);
    else
      runtime_ = std::make_unique<Runtime>(config, std::move(now));
  }

  void observeBodyState(const sensor_msgs::msg::JointState& message) noexcept {
    if (!runtime_) return;
    runtime_->observeBodyState(message);
  }

  bool process(
      sensor_msgs::msg::JointState& body_cmd,
      const BodyCmdAux& aux, ForceTorqueDiagnostics* diagnostics) noexcept {
    if (diagnostics) diagnostics->joints.clear();
    if (target_) {
      const JointCommandView command{body_cmd.name, body_cmd.position,
                                     body_cmd.velocity, body_cmd.effort};
      return target_->process(command, aux, diagnostics);
    }
    if (runtime_) runtime_->process(body_cmd, aux, diagnostics);
    return true;
  }

 private:
  class Runtime {
   public:
    explicit Runtime(const ForcectrlConfig& config, ForcectrlProcessor::SteadyNow now)
        : config_(config),
          mode_(parseMode(config.dynamics_mode)),
          full_model_(
              config, controlledArmJoints(), config.context_joints),
          full_domain_(
              controlledArmJoints(), 0U, mode_, config.context_joints,
              full_model_.createView(controlledArmJoints(), config.context_joints),
              full_model_.createView(controlledArmJoints(), config.context_joints),
              config.momentum_observer, config.residual_compensation, config),
          left_domain_(
              leftArmJoints(), 0U, mode_, config.context_joints,
              full_model_.createView(leftArmJoints(), config.context_joints),
              full_model_.createView(leftArmJoints(), config.context_joints),
              config.momentum_observer, config.residual_compensation, config),
          right_domain_(
              rightArmJoints(), leftArmJoints().size(), mode_, config.context_joints,
              full_model_.createView(rightArmJoints(), config.context_joints),
              full_model_.createView(rightArmJoints(), config.context_joints),
              config.momentum_observer, config.residual_compensation, config),
          controlled_index_(indexByName(controlledArmJoints())),
          context_index_(indexByName(config.context_joints)),
          now_(now ? std::move(now) : ForcectrlProcessor::SteadyNow([] {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
          })), feedback_(config.body_state_timeout_sec) {
      if ((config.computed_torque_enabled || config.waist_feedforward_enabled) &&
          (!(config.max_tracking_state_age_sec > 0) || !std::isfinite(config.max_tracking_state_age_sec)))
        throw std::invalid_argument("computed_torque.max_state_age_sec must be finite and positive");
      if (config.waist_feedforward_enabled) {
        waist_dynamics_.emplace(full_model_.createView(waistJoints(), controlledArmJoints()));
        waist_effort_limits_ = waist_dynamics_->controlledEffortLimits();
        if (!waist_effort_limits_.allFinite() || (waist_effort_limits_.array() <= 0.0).any()) {
          throw std::invalid_argument("invalid URDF effort limits for waist feedforward");
        }
        waist_gas_spring_ = makeWaistGasSpring(config);
      }
    }

    void observeBodyState(const sensor_msgs::msg::JointState& message) noexcept {
      const auto now=now_();
      DynamicsState state;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!feedback_.observe(message,now)) return;
        state=decodeState(feedback_.snapshot(now,false));
      }
      state.receipt_time_sec = now * 1e-9;

      Eigen::VectorXd full_comp;
      Eigen::VectorXd left_comp;
      Eigen::VectorXd right_comp;
      if (config_.residual_compensation.enabled) {
        // In V1 the residual compensator is the only MomentumObserver consumer.
        // Keep the observer dormant when compensation is disabled so the refactor
        // does not add three Pinocchio observer evaluations per body-state sample.
        // A future compliance controller can extend this single ownership gate.
        std::lock_guard<std::mutex> observer_lock(observer_mutex_);
        full_domain_.observer.update(state);
        auto full_result =
            full_domain_.compensator.update(full_domain_.observer.estimate());

        const DynamicsState left = sliceState(state, 0U, leftArmJoints().size());
        left_domain_.observer.update(left);
        auto left_result =
            left_domain_.compensator.update(left_domain_.observer.estimate());

        const DynamicsState right = sliceState(
            state, leftArmJoints().size(), rightArmJoints().size());
        right_domain_.observer.update(right);
        auto right_result =
            right_domain_.compensator.update(right_domain_.observer.estimate());

        if (full_result.valid) full_comp = std::move(full_result.torque);
        if (left_result.valid) left_comp = std::move(left_result.torque);
        if (right_result.valid) right_comp = std::move(right_result.torque);
      }

      {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        latest_state_ = std::move(state);
        has_state_ = true;
        full_compensation_ = std::move(full_comp);
        left_compensation_ = std::move(left_comp);
        right_compensation_ = std::move(right_comp);
      }
    }

    void process(
        sensor_msgs::msg::JointState& body_cmd,
        const BodyCmdAux& aux, ForceTorqueDiagnostics* diagnostics) noexcept {
      try {
        if (body_cmd.name.empty()) return;
        if (body_cmd.effort.size() < body_cmd.name.size()) {
          body_cmd.effort.resize(body_cmd.name.size(), 0.0);
        }

        const auto now_ns = now_();
        DynamicsState state;
        sensor_msgs::msg::JointState measured;
        bool arm_velocities_measured = false;
        Eigen::VectorXd full_comp;
        Eigen::VectorXd left_comp;
        Eigen::VectorXd right_comp;
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          if (!has_state_) {
            failClosedArmEffort(body_cmd);
            return;
          }
          // Recheck each original valid-sample time even if other joints or
          // NaN-only feedback messages have arrived more recently.
          measured = feedback_.snapshot(now_ns, false);
          state = decodeState(measured);
          state.receipt_time_sec = latest_state_.receipt_time_sec;
          if (waist_dynamics_) {
            const auto& samples = feedback_.samples();
            const auto& arms = controlledArmJoints();
            arm_velocities_measured = std::all_of(arms.begin(), arms.end(),
                [&samples](const std::string& name) {
                  const auto sample = samples.find(name);
                  return sample != samples.end() && sample->second.velocity_measured;
                });
          }
          full_comp = full_compensation_;
          left_comp = left_compensation_;
          right_comp = right_compensation_;
        }
        const double now = now_ns * 1e-9;
        if (!std::isfinite(state.receipt_time_sec) ||
            now < state.receipt_time_sec ||
            now - state.receipt_time_sec > config_.body_state_timeout_sec) {
          failClosedArmEffort(body_cmd);
          return;
        }

        auto command_index = indexByName(body_cmd.name);
        if (command_index.size() != body_cmd.name.size()) {
          failClosedArmEffort(body_cmd); return;
        }
        if (arm_velocities_measured) {
          processWaistEffort(body_cmd, command_index, aux, measured, state, now_ns);
        }
        std::optional<ContextReference> context_reference;
        const bool tracking = config_.computed_torque_enabled &&
            (aux.tracking_reference_required || aux.tracking_reference.has_value());
        const bool partial_targets=tracking && aux.tracking_reference && aux.tracking_reference->partial_targets;
        if (tracking) {
          if (!aux.tracking_reference ||
              now - state.receipt_time_sec > config_.max_tracking_state_age_sec) {
            failClosedArmEffort(body_cmd); return;
          }
          const auto& frame = *aux.tracking_reference;
          const bool use_target = config_.use_target_waist_context.value_or(true);
          const auto frame_index = validateTrackingFrame(
              frame, body_cmd, command_index, last_frame_, /*require_arm_velocity=*/true,
              [this, use_target](const std::string& name) {
                return controlled_index_.count(name) ||
                    (use_target && context_index_.count(name));
              });
          if (!frame_index) {
            failClosedArmEffort(body_cmd); return;
          }
          context_reference = ContextReference{true, state.context_position,
              std::vector<double>(config_.context_joints.size(), 0.0)};
          if (use_target && !applyTargetContext(
                  body_cmd, command_index, *context_reference, &*frame_index)) {
            failClosedArmEffort(body_cmd); return;
          }
          if (partial_targets) {
            // The publication pipeline pads missing joints with NaN. Ownership
            // is defined by the immutable producer frame, not those padding
            // entries (nor a cached command filled by a downstream adapter).
            for (const auto& name:controlledArmJoints()) {
              if (frame_index->count(name)) continue;
              const auto it=command_index.find(name);
              if (it==command_index.end()) continue;
              const auto i=it->second;
              if (i<body_cmd.position.size()) body_cmd.position[i]=NAN;
              if (i<body_cmd.velocity.size()) body_cmd.velocity[i]=NAN;
              if (i<body_cmd.effort.size()) body_cmd.effort[i]=NAN;
              command_index.erase(it);
            }
          }
          last_frame_ = std::make_pair(frame.epoch, frame.sequence);
        } else if (config_.use_target_waist_context.value_or(false)) {
          context_reference = ContextReference{false, state.context_position,
              std::vector<double>(config_.context_joints.size(), 0.0)};
          applyTargetContext(body_cmd, command_index, *context_reference);
        }
        std::unordered_map<std::string, double> acceleration;
        const auto& acceleration_names = tracking ? aux.tracking_reference->name : aux.acceleration.name;
        const auto& acceleration_values = tracking ? aux.tracking_reference->acceleration : aux.acceleration.acceleration;
        bool acceleration_capability = !acceleration_names.empty();
        bool acceleration_frame_valid = acceleration_names.size() == acceleration_values.size();
        if (acceleration_capability && acceleration_frame_valid) {
          acceleration.reserve(acceleration_names.size());
          for (std::size_t i = 0; i < acceleration_names.size(); ++i) {
            if (!acceleration.emplace(
                    acceleration_names[i], acceleration_values[i]).second) {
              acceleration_frame_valid = false;
              break;
            }
          }
        }

        DomainCommand full_cmd;
        const bool full_command_valid = buildDomainCommand(
            full_domain_, body_cmd, command_index, acceleration,
            acceleration_capability, acceleration_frame_valid, full_cmd, partial_targets ? &state : nullptr);
        if (full_command_valid) {
          TorqueResult torque = computeDomain(full_domain_, state, full_cmd,
              context_reference ? &*context_reference : nullptr);
          if (torque.valid) {
            addCompensation(torque.torque, full_comp);
            writeDomainTorque(full_domain_, body_cmd, command_index, torque.torque);
            recordDiagnostics(full_domain_, torque, body_cmd, command_index, diagnostics);
            return;
          }
        }

        // Mixed A/B/C or partial body_cmd: preserve the old per-arm fault isolation.
        processDomain(
            left_domain_, sliceState(state, 0U, leftArmJoints().size()),
            body_cmd, command_index, acceleration, acceleration_capability,
            acceleration_frame_valid, left_comp,
            context_reference ? &*context_reference : nullptr, diagnostics, partial_targets);
        processDomain(
            right_domain_,
            sliceState(state, leftArmJoints().size(), rightArmJoints().size()),
            body_cmd, command_index, acceleration, acceleration_capability,
            acceleration_frame_valid, right_comp,
            context_reference ? &*context_reference : nullptr, diagnostics, partial_targets);
      } catch (...) {
        failClosedArmEffort(body_cmd);
      }
    }

    void resetReference() noexcept {
      last_frame_.reset();
      last_waist_frame_.reset();
      iq_.setZero();
    }

   private:
    bool applyTargetContext(
        const sensor_msgs::msg::JointState& command, const JointIndex& command_index,
        ContextReference& context, const JointIndex* frame_index = nullptr) const {
      for (std::size_t i = 0; i < config_.context_joints.size(); ++i) {
        const auto& joint = config_.context_joints[i];
        const auto target = command_index.find(joint);
        if (target != command_index.end() && target->second < command.position.size()) {
          const auto j = target->second;
          const double dq = derivativeOrZero(command.velocity, j);
          if (std::isfinite(command.position[j]) && std::isfinite(dq)) {
            context.position[i] = command.position[j];
            context.velocity[i] = dq;
            continue;
          }
        }
        if (frame_index && frame_index->count(joint)) return false;
      }
      return true;
    }

    template <typename UsesReference>
    std::optional<JointIndex> validateTrackingFrame(
        const ForceControlFrame& frame, const sensor_msgs::msg::JointState& command,
        const JointIndex& command_index, const std::optional<FrameOrder>& last_frame,
        bool require_arm_velocity, UsesReference uses_reference) const {
      if (!frame.hasConsistentSizes() ||
          (last_frame && FrameOrder{frame.epoch, frame.sequence} < *last_frame)) {
        return std::nullopt;
      }
      auto indices = indexByName(frame.name);
      if (indices.size() != frame.name.size()) return std::nullopt;
      for (const auto& [name, j] : indices) {
        if (!uses_reference(name)) continue;
        const auto ci = command_index.find(name);
        if (ci == command_index.end()) return std::nullopt;
        const auto i = ci->second;
        if (i >= command.position.size()) return std::nullopt;
        // Invalid joints remain invalid at domain validation; any finite q/v
        // changed after generation must never be paired with the original a.
        const auto same=[](double a,double b) {
          return a==b || (std::isnan(a) && std::isnan(b));
        };
        if (!same(command.position[i], frame.position[j])) return std::nullopt;
        if (require_arm_velocity && controlled_index_.count(name)) {
          if (i >= command.velocity.size() || frame.velocity.empty() ||
              !same(command.velocity[i], frame.velocity[j])) return std::nullopt;
        } else if (derivativeOrZero(command.velocity, i) != derivativeOrZero(frame.velocity, j)) {
          return std::nullopt;
        }
      }
      return indices;
    }

    void processWaistEffort(
        sensor_msgs::msg::JointState& command, const JointIndex& command_index,
        const BodyCmdAux& aux, const sensor_msgs::msg::JointState& measured,
        const DynamicsState& state, std::int64_t now_ns) noexcept {
      try {
        const auto& joints = waistJoints();
        const auto* frame = aux.tracking_reference ? &*aux.tracking_reference : nullptr;
        std::optional<JointIndex> frame_index;
        if (frame) {
          if (now_ns * 1e-9 - state.receipt_time_sec > config_.max_tracking_state_age_sec) return;
          frame_index = validateTrackingFrame(
              *frame, command, command_index, last_waist_frame_, /*require_arm_velocity=*/false,
              [this, &joints](const std::string& name) {
                return controlled_index_.count(name) ||
                    std::find(joints.begin(), joints.end(), name) != joints.end();
              });
          if (!frame_index) return;
        } else if (aux.tracking_reference_required) {
          return;
        }

        JointIndex sidecar_index;
        if (!aux.acceleration.acceleration.empty()) {
          if (aux.acceleration.hasConsistentSizes()) {
            sidecar_index = indexByName(aux.acceleration.name);
          }
          if (sidecar_index.size() != aux.acceleration.acceleration.size()) {
            if (!frame) return;
            sidecar_index.clear();
          }
        }
        const auto accelerationFor = [&](const std::string& name) {
          if (frame_index) {
            const auto timed = frame_index->find(name);
            if (timed != frame_index->end()) {
              return derivativeOrZero(frame->acceleration, timed->second);
            }
          }
          const auto untimed = sidecar_index.find(name);
          return untimed == sidecar_index.end() ? 0.0 :
              derivativeOrZero(aux.acceleration.acceleration, untimed->second);
        };

        Eigen::VectorXd q(joints.size());
        Eigen::VectorXd dq(joints.size());
        Eigen::VectorXd ddq(joints.size());
        std::array<std::optional<std::size_t>, kWaistJointCount> targets{};
        for (std::size_t i = 0; i < joints.size(); ++i) {
          const auto target = command_index.find(joints[i]);
          if (target != command_index.end() && target->second < command.position.size()) {
            const auto j = target->second;
            const double velocity = derivativeOrZero(command.velocity, j);
            const double acceleration = accelerationFor(joints[i]);
            if (std::isfinite(command.position[j]) && std::isfinite(velocity) &&
                std::isfinite(acceleration)) {
              q[i] = command.position[j];
              dq[i] = velocity;
              ddq[i] = acceleration;
              targets[i] = j;
              continue;
            }
          }
          // An uncommanded axis still contributes to the waist model.
          const auto feedback = std::find(measured.name.begin(), measured.name.end(), joints[i]);
          if (feedback == measured.name.end()) return;
          const auto j = static_cast<std::size_t>(feedback - measured.name.begin());
          if (!std::isfinite(measured.position[j]) || !std::isfinite(measured.velocity[j])) return;
          q[i] = measured.position[j];
          dq[i] = measured.velocity[j];
          ddq[i] = 0.0;
        }
        if (std::none_of(targets.begin(), targets.end(),
                [](const auto& target) { return target.has_value(); })) return;

        Eigen::VectorXd q_arms;
        Eigen::VectorXd dq_arms;
        if (!fillFiniteVector(state.position, q_arms) || !fillFiniteVector(state.velocity, dq_arms)) return;
        Eigen::VectorXd ddq_arms = Eigen::VectorXd::Zero(q_arms.size());
        const auto& arms = controlledArmJoints();
        for (std::size_t i = 0; i < arms.size(); ++i) {
          const auto& name = arms[i];
          // A partial frame can have padded command entries for unowned joints.
          // Keep the measured fallback for those joints.
          if (frame && frame->partial_targets && !frame_index->count(name)) continue;
          const auto target = command_index.find(name);
          if (target == command_index.end() || target->second >= command.position.size()) continue;
          const auto j = target->second;
          const double position = command.position[j];
          const double velocity = derivativeOrZero(command.velocity, j);
          const double acceleration = accelerationFor(name);
          if (!std::isfinite(position) || !std::isfinite(velocity) || !std::isfinite(acceleration)) continue;
          q_arms[i] = position;
          dq_arms[i] = velocity;
          ddq_arms[i] = acceleration;
        }
        auto torque = waist_dynamics_->computeRnea(q, q_arms, dq, ddq, &dq_arms, &ddq_arms);
        if (waist_gas_spring_ && (targets[kWaistPitchIndex] || targets[kWaistRollIndex])) {
          const auto measuredPosition = [&](std::size_t axis) {
            const auto feedback = std::find(measured.name.begin(), measured.name.end(), joints[axis]);
            if (feedback == measured.name.end()) return std::numeric_limits<double>::quiet_NaN();
            return measured.position[static_cast<std::size_t>(feedback - measured.name.begin())];
          };
          const auto spring = waist_gas_spring_->torque(
              measuredPosition(kWaistPitchIndex), measuredPosition(kWaistRollIndex));
          if (spring) {
            torque[kWaistPitchIndex] -= spring->x();
            torque[kWaistRollIndex] -= spring->y();
          }
        }
        if (!torque.allFinite()) return;
        for (std::size_t i = 0; i < targets.size(); ++i) {
          if (targets[i]) {
            command.effort[*targets[i]] = std::clamp(
                torque[i], -waist_effort_limits_[i], waist_effort_limits_[i]);
          }
        }
        if (frame) last_waist_frame_ = FrameOrder{frame->epoch, frame->sequence};
      } catch (...) {
        // The arm effort computation can continue with the original waist effort.
      }
    }

    static void recordDiagnostics(
        const ArmDomain& domain, const TorqueResult& result,
        const sensor_msgs::msg::JointState& command,
        const std::unordered_map<std::string,std::size_t>& indices,
        ForceTorqueDiagnostics* diagnostics) {
      if (!diagnostics || result.a_command.size()!=static_cast<Eigen::Index>(domain.joints.size()))
        return;
      for (std::size_t i=0;i<domain.joints.size();++i)
        if (indices.count(domain.joints[i])) diagnostics->joints.push_back({domain.joints[i],result.a_unlimited[i],
            result.a_command[i],result.torque_unlimited[i],
            command.effort[indices.at(domain.joints[i])]});
    }

    struct DomainCommand {
      std::vector<double> position;
      std::vector<double> velocity;
      std::vector<double> acceleration;
      std::vector<bool> targeted;  // Empty for complete commands.
      bool has_acceleration{false};
    };

    DynamicsState decodeState(const sensor_msgs::msg::JointState& message) const {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      DynamicsState state;
      state.position.assign(controlledArmJoints().size(), nan);
      state.velocity.assign(controlledArmJoints().size(), nan);
      state.effort.assign(controlledArmJoints().size(), nan);
      state.context_position.assign(config_.context_joints.size(), nan);
      state.context_velocity.assign(config_.context_joints.size(), nan);

      std::unordered_set<std::string> seen_relevant;
      seen_relevant.reserve(controlled_index_.size() + context_index_.size());
      for (std::size_t i = 0; i < message.name.size(); ++i) {
        const auto controlled = controlled_index_.find(message.name[i]);
        const auto context = context_index_.find(message.name[i]);
        if (controlled == controlled_index_.end() &&
            context == context_index_.end()) {
          continue;
        }
        if (!seen_relevant.insert(message.name[i]).second) {
          // ForcectrlProcessor owns its own input validation and never relies on
          // MpcController callback ordering to reject malformed state frames.
          state.structurally_valid = false;
          return state;
        }
        if (controlled != controlled_index_.end()) {
          const std::size_t out = controlled->second;
          if (i < message.position.size()) state.position[out] = message.position[i];
          if (i < message.velocity.size()) state.velocity[out] = message.velocity[i];
          if (i < message.effort.size()) state.effort[out] = message.effort[i];
          continue;
        }
        const std::size_t out = context->second;
        if (i < message.position.size()) state.context_position[out] = message.position[i];
        if (i < message.velocity.size()) state.context_velocity[out] = message.velocity[i];
      }
      return state;
    }

    bool buildDomainCommand(
        const ArmDomain& domain,
        const sensor_msgs::msg::JointState& body_cmd,
        const std::unordered_map<std::string, std::size_t>& command_index,
        const std::unordered_map<std::string, double>& acceleration,
        const bool acceleration_capability,
        const bool acceleration_frame_valid,
        DomainCommand& out, const DynamicsState* partial_state=nullptr) const {
      out = {};
      out.position.reserve(domain.joints.size());
      out.velocity.reserve(domain.joints.size());

      for (const auto& joint : domain.joints) {
        const auto found = command_index.find(joint);
        if (partial_state) out.targeted.push_back(found != command_index.end());
        if (found == command_index.end()) {
          // Complete the internal dynamics state using feedback, not a target.
          // q_target=q_measured and v_target=v_measured contribute no PD error.
          // This joint is absent from body_cmd and receives no output torque.
          const auto j=out.position.size();
          if (!partial_state || j>=partial_state->position.size() || j>=partial_state->velocity.size() ||
              !std::isfinite(partial_state->position[j]) || !std::isfinite(partial_state->velocity[j])) return false;
          out.position.push_back(partial_state->position[j]);
          out.velocity.push_back(partial_state->velocity[j]);
          continue;
        }
        const std::size_t i = found->second;
        if (i >= body_cmd.position.size() || i >= body_cmd.velocity.size() ||
            !std::isfinite(body_cmd.position[i]) ||
            !std::isfinite(body_cmd.velocity[i])) {
          return false;
        }
        out.position.push_back(body_cmd.position[i]);
        out.velocity.push_back(body_cmd.velocity[i]);

      }

      if (!acceleration_capability) {
        out.has_acceleration = false;
        return true;
      }
      if (!acceleration_frame_valid) return false;

      std::size_t acceleration_count = 0U;
      out.acceleration.reserve(domain.joints.size());
      for (const auto& joint : domain.joints) {
        const auto a = acceleration.find(joint);
        if (a == acceleration.end()) {
          if (partial_state && !command_index.count(joint)) {
            out.acceleration.push_back(0); ++acceleration_count;
          }
          continue;
        }
        ++acceleration_count;
        if (!std::isfinite(a->second)) return false;
        out.acceleration.push_back(a->second);
      }
      if (acceleration_count == 0U) {
        out.acceleration.clear();
        out.has_acceleration = false;
        return true;
      }
      if (acceleration_count != domain.joints.size()) {
        return false;
      }
      out.has_acceleration = true;
      return true;
    }

    TorqueResult computeDomain(
        ArmDomain& domain,
        const DynamicsState& state,
        const DomainCommand& command,
        const ContextReference* context_reference) noexcept {
      const std::vector<double>* acceleration =
          command.has_acceleration ? &command.acceleration : nullptr;
      return domain.dynamics.compute(
          command.position, command.velocity, acceleration, state, context_reference,
          iq_.segment(domain.state_offset, domain.joints.size()), command.targeted);
    }

    void processDomain(
        ArmDomain& domain,
        const DynamicsState& state,
        sensor_msgs::msg::JointState& body_cmd,
        const std::unordered_map<std::string, std::size_t>& command_index,
        const std::unordered_map<std::string, double>& acceleration,
        const bool acceleration_capability,
        const bool acceleration_frame_valid,
        const Eigen::VectorXd& compensation,
        const ContextReference* context_reference,
        ForceTorqueDiagnostics* diagnostics, bool partial_targets=false) {
      DomainCommand command;
      if (!buildDomainCommand(
              domain, body_cmd, command_index, acceleration,
              acceleration_capability, acceleration_frame_valid, command, partial_targets ? &state : nullptr)) {
        markDomainNaN(domain, body_cmd, command_index);
        return;
      }
      TorqueResult torque = computeDomain(domain, state, command, context_reference);
      if (!torque.valid) {
        markDomainNaN(domain, body_cmd, command_index);
        return;
      }
      addCompensation(torque.torque, compensation);
      writeDomainTorque(domain, body_cmd, command_index, torque.torque);
      recordDiagnostics(domain, torque, body_cmd, command_index, diagnostics);
    }

    static void addCompensation(
        Eigen::VectorXd& torque,
        const Eigen::VectorXd& compensation) noexcept {
      if (compensation.size() == torque.size() && compensation.allFinite()) {
        torque += compensation;
      }
    }

    static void writeDomainTorque(
        const ArmDomain& domain,
        sensor_msgs::msg::JointState& body_cmd,
        const std::unordered_map<std::string, std::size_t>& command_index,
        const Eigen::VectorXd& torque) noexcept {
      const std::size_t count = std::min<std::size_t>(
          domain.joints.size(), static_cast<std::size_t>(torque.size()));
      for (std::size_t i = 0; i < count; ++i) {
        const auto found = command_index.find(domain.joints[i]);
        if (found != command_index.end() && found->second < body_cmd.effort.size()) {
          const auto& limits = domain.effort_limits;
          double value = torque[static_cast<Eigen::Index>(i)];
          if (static_cast<Eigen::Index>(i) < limits.size()) {
            value = std::clamp(value, -limits[static_cast<Eigen::Index>(i)],
                               limits[static_cast<Eigen::Index>(i)]);
          }
          body_cmd.effort[found->second] = value;
        }
      }
    }

    static void markDomainNaN(
        const ArmDomain& domain,
        sensor_msgs::msg::JointState& body_cmd,
        const std::unordered_map<std::string, std::size_t>& command_index) noexcept {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      for (const auto& joint : domain.joints) {
        const auto found = command_index.find(joint);
        if (found != command_index.end() && found->second < body_cmd.effort.size()) {
          body_cmd.effort[found->second] = nan;
        }
      }
    }

    static void failClosedArmEffort(sensor_msgs::msg::JointState& body_cmd) noexcept {
      if (body_cmd.effort.size() < body_cmd.name.size()) {
        body_cmd.effort.resize(body_cmd.name.size(), 0.0);
      }
      const double nan = std::numeric_limits<double>::quiet_NaN();
      const std::unordered_set<std::string> controlled(
          controlledArmJoints().begin(), controlledArmJoints().end());
      for (std::size_t i = 0; i < body_cmd.name.size(); ++i) {
        if (controlled.count(body_cmd.name[i]) != 0U) body_cmd.effort[i] = nan;
      }
    }

    Eigen::VectorXd iq_ = Eigen::VectorXd::Zero(controlledArmJoints().size());
    ForcectrlConfig config_;
    DynamicsMode mode_;
    PinocchioDynamics full_model_;
    std::optional<PinocchioDynamics> waist_dynamics_;
    std::optional<WaistGasSpring> waist_gas_spring_;
    Eigen::VectorXd waist_effort_limits_;
    ArmDomain full_domain_;
    ArmDomain left_domain_;
    ArmDomain right_domain_;
    std::unordered_map<std::string, std::size_t> controlled_index_;
    std::unordered_map<std::string, std::size_t> context_index_;
    ForcectrlProcessor::SteadyNow now_;
    std::optional<FrameOrder> last_frame_;
    std::optional<FrameOrder> last_waist_frame_;

    std::mutex observer_mutex_;
    std::mutex state_mutex_;
    DynamicsState latest_state_;
    JointFeedbackCache feedback_;
    bool has_state_{false};
    Eigen::VectorXd full_compensation_;
    Eigen::VectorXd left_compensation_;
    Eigen::VectorXd right_compensation_;
  };

  std::unique_ptr<TargetFeedforward> target_;
  std::unique_ptr<Runtime> runtime_;
};

ForcectrlProcessor::ForcectrlProcessor(ForcectrlConfig config, SteadyNow now)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(now))) {}
ForcectrlProcessor::~ForcectrlProcessor() = default;
ForcectrlProcessor::ForcectrlProcessor(ForcectrlProcessor&&) noexcept = default;
ForcectrlProcessor& ForcectrlProcessor::operator=(ForcectrlProcessor&&) noexcept = default;

bool ForcectrlProcessor::usesTargetFeedforward() const noexcept {
  return impl_->usesTargetFeedforward();
}

void ForcectrlProcessor::observeBodyState(
    const sensor_msgs::msg::JointState& body_state) noexcept {
  impl_->observeBodyState(body_state);
}

void ForcectrlProcessor::resetReference() noexcept {
  impl_->resetReference();
}

bool ForcectrlProcessor::process(
    sensor_msgs::msg::JointState& body_cmd,
    const BodyCmdAux& aux, ForceTorqueDiagnostics* diagnostics) noexcept {
  return impl_->process(body_cmd, aux, diagnostics);
}
#endif

}  // namespace force_control
