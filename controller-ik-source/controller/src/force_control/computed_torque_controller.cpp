#include "force_control/computed_torque_controller.h"
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace force_control {
class ComputedTorqueController::Impl {
 public:
  Impl(std::shared_ptr<const pinocchio::Model> model,
       const std::vector<std::string>& controlled,
       const std::vector<std::string>& context,
       const std::unordered_map<std::string, JointTrackingGains>& gains)
      : model_(std::move(model)), data_(*model_), iq_(Eigen::VectorXd::Zero(controlled.size())) {
    if (controlled.empty()) throw std::invalid_argument("empty torque joint set");
    std::unordered_set<std::string> seen;
    auto indices = [&](const auto& names, auto& qi, auto& vi) {
      for (const auto& name : names) {
        if (!seen.insert(name).second || !model_->existJointName(name))
          throw std::invalid_argument("duplicate/unknown torque model joint: " + name);
        const auto& j = model_->joints[model_->getJointId(name)];
        if (j.nq() != 1 || j.nv() != 1)
          throw std::invalid_argument("torque joint must have nq=nv=1: " + name);
        qi.push_back(j.idx_q()); vi.push_back(j.idx_v());
      }
    };
    indices(controlled, qi_, vi_);
    indices(context, cq_, cv_);
    for (std::size_t i = 0; i < controlled.size(); ++i) {
      const auto it = gains.find(controlled[i]);
      if (it == gains.end()) throw std::invalid_argument("missing torque gains: " + controlled[i]);
      const auto g = it->second;
      // Match the processor's software cap without modifying the shared model.
      const double limit = model_->effortLimit[vi_[i]];
      if (!std::isfinite(g.kp) || g.kp < 0 || !std::isfinite(g.kd) || g.kd < 0 ||
          !g.validIntegralParameters() || !std::isfinite(g.max_command_acceleration) || g.max_command_acceleration <= 0 ||
          !std::isfinite(limit) || limit <= 0)
        throw std::invalid_argument("invalid torque gains/limits: " + controlled[i]);
      gains_.push_back(g); limits_.push_back(limit);
    }
  }

  ComputedTorqueResult compute(const TorqueTrackingInput& in, Eigen::Ref<Eigen::VectorXd> iq,
                               const std::vector<bool>& targeted) noexcept {
    ComputedTorqueResult out;
    auto valid = [](const Eigen::VectorXd& x, std::size_t n) {
      return x.size() == static_cast<Eigen::Index>(n) && x.allFinite();
    };
    const auto n = qi_.size(), nc = cq_.size();
    if (!valid(in.q_actual,n) || !valid(in.v_actual,n) || !valid(in.q_target,n) ||
        !valid(in.v_target,n) || !valid(in.a_target,n) || !valid(in.q_context,nc) ||
        !valid(in.v_context,nc) || !valid(in.a_context,nc)) return out;
    if (iq.size() != static_cast<Eigen::Index>(n) || (!targeted.empty() && targeted.size() != n))
      return out;
    try {
      Eigen::VectorXd next_iq = iq;
      auto q = pinocchio::neutral(*model_);
      Eigen::VectorXd v = Eigen::VectorXd::Zero(model_->nv);
      Eigen::VectorXd a = Eigen::VectorXd::Zero(model_->nv);
      out.a_unlimited.resize(n); out.a_command.resize(n);
      for (std::size_t i=0; i<n; ++i) {
        // Bounded revolute angles are not wrapped: a wrap could choose a path
        // through a joint limit. Continuous nq=2 joints are rejected at setup.
        double raw = in.a_target[i];
        if (targeted.empty() || targeted[i]) {
          const auto& g = gains_[i];
          const double error_q = in.q_target[i] - in.q_actual[i];
          const double error_v = in.v_target[i] - in.v_actual[i];
          next_iq[i] = std::clamp(iq[i] + error_q, g.iq_min, g.iq_max);
          raw += g.kp * error_q;
          raw += g.kd * error_v;
          raw += g.ki * next_iq[i];
        }
        if (!std::isfinite(raw)) return {};
        out.a_unlimited[i] = raw;
        out.a_command[i] = std::clamp(raw, -gains_[i].max_command_acceleration,
                                         gains_[i].max_command_acceleration);
        // Evaluate M, Coriolis/centrifugal and gravity terms at the target
        // state. Measured q/v enter only the feedback correction above.
        q[qi_[i]]=in.q_target[i]; v[vi_[i]]=in.v_target[i]; a[vi_[i]]=out.a_command[i];
      }
      for (std::size_t i=0; i<nc; ++i) {
        q[cq_[i]]=in.q_context[i]; v[cv_[i]]=in.v_context[i]; a[cv_[i]]=in.a_context[i];
      }
      const Eigen::VectorXd tau = pinocchio::rnea(*model_,data_,q,v,a);
      if (!tau.allFinite()) return {};
      out.torque_unlimited.resize(n); out.torque.resize(n);
      for (std::size_t i=0; i<n; ++i) {
        out.torque_unlimited[i]=tau[vi_[i]];
        out.torque[i]=std::clamp(tau[vi_[i]],-limits_[i],limits_[i]);
      }
      iq = next_iq;
      out.valid=true;
    } catch (...) { out.valid=false; }
    return out;
  }
  std::shared_ptr<const pinocchio::Model> model_;
  pinocchio::Data data_;
  Eigen::VectorXd iq_;
  std::vector<int> qi_,vi_,cq_,cv_;
  std::vector<JointTrackingGains> gains_;
  std::vector<double> limits_;
};
ComputedTorqueController::ComputedTorqueController(
    std::shared_ptr<const pinocchio::Model> model,
    const std::vector<std::string>& controlled, const std::vector<std::string>& context,
    const std::unordered_map<std::string,JointTrackingGains>& gains) {
  if (!model) throw std::invalid_argument("missing torque model");
  impl_=std::make_unique<Impl>(std::move(model),controlled,context,gains);
}
ComputedTorqueController::~ComputedTorqueController()=default;
ComputedTorqueResult ComputedTorqueController::compute(const TorqueTrackingInput& input) noexcept {
  return impl_->compute(input, impl_->iq_, {});
}
ComputedTorqueResult ComputedTorqueController::compute(const TorqueTrackingInput& input,
    Eigen::Ref<Eigen::VectorXd> iq, const std::vector<bool>& targeted) noexcept {
  return impl_->compute(input, iq, targeted);
}
}  // namespace force_control
