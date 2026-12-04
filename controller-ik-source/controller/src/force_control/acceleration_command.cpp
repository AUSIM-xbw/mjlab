#include "force_control/acceleration_command.hpp"

#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace force_control {
namespace {

std::unordered_map<std::string, double> valuesByJoint(
    const std::vector<std::string>& names, const std::vector<double>& values) {
  if (names.size() != values.size())
    throw std::invalid_argument("joint name and value counts differ");
  std::unordered_map<std::string, double> result;
  result.reserve(names.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (!result.emplace(names[i], values[i]).second)
      throw std::invalid_argument("duplicate joint: " + names[i]);
  }
  return result;
}

double jointValue(const std::unordered_map<std::string, double>& values,
                  const std::string& name) {
  const auto value = values.find(name);
  if (value == values.end() || !std::isfinite(value->second))
    throw std::invalid_argument("missing or non-finite value for joint: " + name);
  return value->second;
}

}  // namespace

AccelerationCommand::AccelerationCommand(const TrajectoryConfig& trajectory,
                                         ForcectrlConfig force) {
  const double period_sec = trajectory.control_period_sec;
  if (!std::isfinite(period_sec) || period_sec <= 0.0 || period_sec > 1e8)
    throw std::invalid_argument("invalid configured control period");
  auto tuning = trajectory.acceleration_mpc;
  tuning.dt2_ns = std::llround(period_sec * 1e9);
  std::unordered_set<std::string> names;
  for (const auto& group : trajectory.active_groups) {
    if (group.type != GroupType::kAccelerationLimited) continue;
    if (group.joints.size() != group.joint_configs.size())
      throw std::invalid_argument("missing per-joint MPC limits");
    for (std::size_t i = 0; i < group.joints.size(); ++i) {
      const auto& name = group.joints[i];
      if (name.empty() || !names.insert(name).second)
        throw std::invalid_argument("empty or duplicate trajectory joint: " + name);
      const auto& joint = group.joint_configs[i];
      const auto& bounds = joint.position_bounds;
      if (joint.stopping_distance_enabled &&
          (!bounds || !std::isfinite(bounds->lower) || !std::isfinite(bounds->upper) ||
           bounds->lower >= bounds->upper))
        throw std::invalid_argument("invalid stopping position limits: " + name);
      joints_.push_back({name, bounds, AccelerationMpc(joint.solverConfig(tuning))});
    }
  }
  if (joints_.empty()) throw std::invalid_argument("no acceleration-controlled joints");
  if (force.enabled) {
    if (force.dynamics_mode != kTargetFeedforwardMode)
      throw std::invalid_argument("acceleration command requires target_feedforward");
    force_ = std::make_unique<ForcectrlProcessor>(std::move(force));
  }
}

void AccelerationCommand::reset(const sensor_msgs::msg::JointState& initial_state) {
  const auto positions = valuesByJoint(initial_state.name, initial_state.position);
  std::vector<PlanningState> start;
  start.reserve(joints_.size());
  for (const auto& joint : joints_)
    start.push_back({0, jointValue(positions, joint.name), 0.0});
  state_ = std::move(start);
}

sensor_msgs::msg::JointState AccelerationCommand::step(
    const JointAccelerationFrame& input, std::int64_t dt_ns) {
  if (state_.empty()) throw std::logic_error("call reset before stepping a trajectory");
  if (dt_ns <= 0) throw std::invalid_argument("step duration must be positive");
  if (input.name.size() != joints_.size())
    throw std::invalid_argument("acceleration must contain every controlled joint");
  const auto acceleration = valuesByJoint(input.name, input.acceleration);

  sensor_msgs::msg::JointState command;
  command.name.reserve(joints_.size());
  command.position.reserve(joints_.size());
  command.velocity.reserve(joints_.size());
  command.effort.resize(joints_.size(), 0.0);
  std::vector<double> applied;
  applied.reserve(joints_.size());
  std::vector<PlanningState> next;
  next.reserve(joints_.size());
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    const auto& joint = joints_[i];
    const auto result = joint.solver.applyAcceleration(
        state_[i], jointValue(acceleration, joint.name), joint.bounds, dt_ns);
    if (result.status != AccelerationMpcStatus::kSolved)
      throw std::invalid_argument("cannot integrate joint " + joint.name + ": " +
                                  result.diagnostics.failure_reason);
    next.push_back(result.next);
    command.name.push_back(joint.name);
    command.position.push_back(result.next.q);
    command.velocity.push_back(result.next.v);
    applied.push_back(result.acceleration);
  }
  if (force_) {
    const BodyCmdAux aux{{command.name, std::move(applied)}, false, std::nullopt};
    if (!force_->process(command, aux))
      throw std::invalid_argument("target feedforward rejected the command");
  }
  state_ = std::move(next);
  return command;
}

}  // namespace force_control
