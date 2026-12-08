#include "adapter/parallel_mechanism_control_adapter.h"
#include "data/motor_cache.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

ParallelMechanismControlAdapter::ParallelMechanismControlAdapter(
    const ParallelMechanismConfig& config,
    const YAML::Node& geometry,
    const MotorTopology& topology,
    const UnifiedMotorState& motor_info)
    : config_(config),
      group_(PhysicalGroup::Waist),
      solver_(std::make_unique<ParallelMechanismAdapter>(geometry))
{
    if (config_.name.empty() ||
        config_.structural_joints[0].empty() || config_.structural_joints[1].empty() ||
        config_.actuator_joints[0].empty() || config_.actuator_joints[1].empty() ||
        config_.structural_joints[0] == config_.structural_joints[1] ||
        config_.actuator_joints[0] == config_.actuator_joints[1]) {
        throw std::invalid_argument("parallel mechanism needs two distinct structural and actuator names");
    }
    for (std::size_t i = 0; i < 2; ++i) {
        const auto slot = topology.findByJointName(config_.actuator_joints[i]);
        if (!slot.has_value()) {
            throw std::invalid_argument("unknown parallel actuator '" + config_.actuator_joints[i] + "'");
        }
        if (i == 0) group_ = slot->group;
        if (slot->group != group_) {
            throw std::invalid_argument("parallel actuators must belong to the same physical group");
        }
        slots_[i] = slot->motor_index;
    }
    if (slots_[0] == slots_[1]) {
        throw std::invalid_argument("parallel actuators resolve to the same motor slot");
    }
    const auto* first_motor = motor_info.getMotorState(config_.actuator_joints[0]);
    const auto* second_motor = motor_info.getMotorState(config_.actuator_joints[1]);
    if (first_motor == nullptr || second_motor == nullptr) {
        throw std::invalid_argument("parallel actuator motor configuration is missing");
    }
    if (first_motor->mode_id != second_motor->mode_id) {
        throw std::invalid_argument(
            "parallel actuators must use the same run_mode: '" +
            config_.actuator_joints[0] + "' and '" + config_.actuator_joints[1] + "'");
    }
    control_mode_ = first_motor->mode_id;
    if (control_mode_ != ControlMode::POS &&
        control_mode_ != ControlMode::VEL &&
        control_mode_ != ControlMode::TOR &&
        control_mode_ != ControlMode::MIT) {
        throw std::invalid_argument(
            "parallel actuators only support POS, VEL, TOR, or MIT run_mode");
    }
    solver_->setActuatorOrder({config_.actuator_joints[0], config_.actuator_joints[1]});
}

ParallelMechanismControlAdapter::ParallelMechanismControlAdapter(
    const ParallelMotorPair& pair,
    const MotorTopology& topology)
    : group_(pair.group),
      slots_(pair.slots)
{
    config_.name = "motor_pair";
    if (slots_[0] == slots_[1] ||
        slots_[0] < 0 || slots_[0] >= topology.motorCount(group_) ||
        slots_[1] < 0 || slots_[1] >= topology.motorCount(group_)) {
        throw std::invalid_argument("invalid parallel motor pair slots");
    }
}

std::optional<std::size_t> ParallelMechanismControlAdapter::structuralIndex(
    const std::string& joint_name) const
{
    for (std::size_t i = 0; i < 2; ++i) {
        if (config_.structural_joints[i] == joint_name) return i;
    }
    return std::nullopt;
}

std::optional<std::size_t> ParallelMechanismControlAdapter::actuatorIndex(
    PhysicalGroup group,
    int slot) const
{
    if (group != group_) return std::nullopt;
    for (std::size_t i = 0; i < 2; ++i) {
        if (slots_[i] == slot) return i;
    }
    return std::nullopt;
}

void ParallelMechanismControlAdapter::setRuntimeControlMode(ControlMode mode)
{
    if (mode != ControlMode::POS && mode != ControlMode::VEL &&
        mode != ControlMode::TOR && mode != ControlMode::MIT && mode != ControlMode::QUERY)
        throw std::invalid_argument("unsupported parallel runtime mode");
    if (control_mode_ != mode) {
        control_mode_ = mode;
        resetCommandTracking();
    }
}

bool ParallelMechanismControlAdapter::prepareCommand(
    const std::array<ParallelWaistAxisCommand, 2>& input,
    PreparedParallelCommand& prepared,
    std::string* error,
    const std::optional<std::array<double, 2>>& measured_actuator_position)
{
    if (!solver_) {
        if (error) *error = "parallel geometry is unavailable";
        return false;
    }
    if (control_mode_ == ControlMode::QUERY) { prepared = {}; return true; }
    ParallelWaistAxisCommand first;
    ParallelWaistAxisCommand second;
    if (!tracker_.resolveForMode(
            input[0], input[1], control_mode_, first, second, error)) {
        return false;
    }

    std::array<double, 2> actuator_position{{0.0, 0.0}};
    std::array<double, 2> actuator_velocity{{0.0, 0.0}};
    std::array<double, 2> actuator_effort{{0.0, 0.0}};
    if (control_mode_ == ControlMode::POS) {
        if (!solver_->inverseRollPitch(
                first.pos, second.pos,
                actuator_position[0], actuator_position[1], error)) {
            return false;
        }
    } else if (control_mode_ == ControlMode::VEL || control_mode_ == ControlMode::MIT) {
        if (!solver_->structuralVelocityToActuator(
                {first.pos, second.pos}, {first.vel, second.vel},
                actuator_position, actuator_velocity, error)) {
            return false;
        }
        if (control_mode_ == ControlMode::MIT) {
            if (!measured_actuator_position.has_value()) {
                if (error) *error = "MIT command requires synchronized actuator feedback";
                return false;
            }
            // Position and its derivative use the target pose. Feedforward
            // effort uses J(measured)^-T so virtual work holds at the actual
            // mechanism pose, independently of the position tracking error.
            std::array<double, 2> measured_structural_position{};
            if (!solver_->structuralEffortToActuator(
                    *measured_actuator_position, {first.effort, second.effort},
                    measured_structural_position, actuator_effort, error)) {
                return false;
            }
        }
    } else {
        if (!measured_actuator_position.has_value()) {
            if (error) *error = "TOR command requires synchronized actuator feedback";
            return false;
        }
        std::array<double, 2> measured_structural_position{};
        if (!solver_->structuralEffortToActuator(
                *measured_actuator_position, {first.effort, second.effort},
                measured_structural_position, actuator_effort, error)) {
            return false;
        }
        actuator_position = *measured_actuator_position;
        first.pos = static_cast<float>(measured_structural_position[0]);
        second.pos = static_cast<float>(measured_structural_position[1]);
    }

    prepared.structural_targets = {first, second};
    prepared.raw_actuator_positions = actuator_position;
    prepared.actuator_positions = {
        control_mode_ == ControlMode::TOR ? 0.0f : static_cast<float>(actuator_position[0]),
        control_mode_ == ControlMode::TOR ? 0.0f : static_cast<float>(actuator_position[1])};
    prepared.actuator_velocities = {
        static_cast<float>(actuator_velocity[0]), static_cast<float>(actuator_velocity[1])};
    prepared.actuator_efforts = {
        static_cast<float>(actuator_effort[0]), static_cast<float>(actuator_effort[1])};
    return true;
}

BodyCommandPair ParallelMechanismControlAdapter::motorCommandPair(
    const PreparedParallelCommand& prepared) const
{
    return {
        {group_, slots_[0]}, prepared.actuator_positions[0],
        prepared.actuator_velocities[0], prepared.actuator_efforts[0],
        {group_, slots_[1]}, prepared.actuator_positions[1],
        prepared.actuator_velocities[1], prepared.actuator_efforts[1]};
}

void ParallelMechanismControlAdapter::commitCommand(const PreparedParallelCommand& prepared)
{
    if (control_mode_ == ControlMode::QUERY) return;
    if (!solver_) throw std::logic_error("parallel geometry is unavailable");
    if (control_mode_ != ControlMode::TOR) {
        solver_->commitInverseTarget(
            prepared.structural_targets[0].pos,
            prepared.structural_targets[1].pos,
            prepared.raw_actuator_positions[0],
            prepared.raw_actuator_positions[1]);
    }
    tracker_.commit(prepared.structural_targets[0], prepared.structural_targets[1]);
}

void ParallelMechanismControlAdapter::resetCommandTracking()
{
    tracker_.reset();
}

ParallelStructuralState ParallelMechanismControlAdapter::forwardState(
    const std::array<double, 2>& motor_position,
    const std::array<double, 2>& motor_velocity,
    const std::array<double, 2>& motor_effort,
    const std::array<bool, 2>& feedback_available)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    ParallelStructuralState state{{nan, nan}, {nan, nan}, {nan, nan}, {}};
    if (!solver_) {
        state.error = "parallel geometry is unavailable";
        return state;
    }
    if (!feedback_available[0] || !feedback_available[1]) {
        state.error = "feedback incomplete";
        return state;
    }

    if (!solver_->actuatorStateToStructural(
            motor_position, motor_velocity, motor_effort,
            state.position, state.velocity, state.effort, &state.error)) {
        return state;
    }
    return state;
}

bool ParallelMechanismControlAdapter::readSynchronizedFeedback(
    const MotorTopology& topology,
    const MotorCache& motor_cache,
    std::chrono::steady_clock::time_point now,
    ParallelActuatorFeedback& feedback) const
{
    const std::vector<uint8_t> ids{
        topology.protocolMotorId(group_, slots_[0]),
        topology.protocolMotorId(group_, slots_[1])};
    const auto snapshots = motor_cache.getMotorSnapshots(topology.canId(group_), ids, now);
    for (std::size_t index = 0; index < 2; ++index) {
        feedback.position[index] = snapshots[index].pos;
        feedback.velocity[index] = snapshots[index].vel;
        feedback.effort[index] = snapshots[index].tor;
    }
    return snapshots[0].fresh && snapshots[1].fresh &&
        snapshots[0].update_time == snapshots[1].update_time;
}

bool ParallelMechanismControlAdapter::readFrameFeedback(
    const MotorTopology& topology,
    const MotorCache& motor_cache,
    std::chrono::steady_clock::time_point now,
    std::vector<float>& current_pos,
    std::vector<float>& current_vel) const
{
    ParallelActuatorFeedback feedback;
    const bool pair_feedback_ok = readSynchronizedFeedback(
        topology, motor_cache, now, feedback);
    for (int pair_index = 0; pair_index < 2; ++pair_index) {
        const int slot = slots_[static_cast<std::size_t>(pair_index)];
        current_pos[static_cast<std::size_t>(slot)] =
            static_cast<float>(feedback.position[static_cast<std::size_t>(pair_index)]);
        current_vel[static_cast<std::size_t>(slot)] =
            static_cast<float>(feedback.velocity[static_cast<std::size_t>(pair_index)]);
    }
    return pair_feedback_ok;
}

bool ParallelMechanismControlAdapter::applyFrameSafetyAndSlew(
    MotorCommandModel& first,
    MotorCommandModel& second,
    bool feedback_ok,
    ParallelMotorSlewState first_slew,
    ParallelMotorSlewState second_slew,
    std::chrono::steady_clock::time_point now) const
{
    const bool first_active = first.enabled && first.mode != ControlMode::QUERY;
    const bool second_active = second.enabled && second.mode != ControlMode::QUERY;
    const bool modes_match = first.mode == second.mode;
    const bool supported = first.mode == ControlMode::POS ||
        first.mode == ControlMode::VEL || first.mode == ControlMode::TOR ||
        first.mode == ControlMode::MIT;
    if (!first_active && !second_active) return false;

    if (first_active != second_active || !modes_match || !supported) {
        first.enabled = true;
        first.mode = ControlMode::QUERY;
        first.vel = 0.0f;
        first.tor = 0.0f;
        first.force_stop = true;
        second.enabled = true;
        second.mode = ControlMode::QUERY;
        second.vel = 0.0f;
        second.tor = 0.0f;
        second.force_stop = true;
        return true;
    }

    if (first.mode == ControlMode::MIT &&
        (!feedback_ok || first.force_stop || second.force_stop)) {
        // Zero torque alone would leave the MIT position/velocity loops active.
        // Stop both drives together when their mapped command is unsafe.
        for (auto* command : {&first, &second}) {
            command->mode = ControlMode::QUERY;
            command->pos = command->vel = command->tor = 0.0f;
            command->kp = command->kd = 0.0f;
            command->force_stop = true;
        }
    } else if (!feedback_ok) {
        if (first.mode == ControlMode::POS) {
            first.mode = ControlMode::QUERY;
        } else if (first.mode == ControlMode::VEL) {
            first.vel = 0.0f;
        } else {
            first.tor = 0.0f;
        }
        first.force_stop = true;
        if (second.mode == ControlMode::POS) {
            second.mode = ControlMode::QUERY;
        } else if (second.mode == ControlMode::VEL) {
            second.vel = 0.0f;
        } else {
            second.tor = 0.0f;
        }
        second.force_stop = true;
    }

    if (first.mode != ControlMode::VEL || second.mode != ControlMode::VEL) {
        first_slew.last_velocity = 0.0f;
        first_slew.last_time = now;
        first_slew.valid = false;
        second_slew.last_velocity = 0.0f;
        second_slew.last_time = now;
        second_slew.valid = false;
        return true;
    }

    // Keep the original paired force-stop and shared slew scale calculation.
    const bool force_stop = first.force_stop || second.force_stop;
    if (force_stop) {
        first.force_stop = true;
        second.force_stop = true;
    }
    float scale = 1.0f;
    const std::array<MotorCommandModel*, 2> commands{{&first, &second}};
    std::array<ParallelMotorSlewState, 2> slew{{first_slew, second_slew}};
    for (std::size_t index = 0; index < 2; ++index) {
        auto& state = slew[index];
        auto& command = *commands[index];
        if (!state.valid) {
            state.last_velocity = 0.0f;
            state.last_time = now;
            state.valid = true;
            if (!force_stop && command.acceleration_limit > 0.0f) {
                scale = 0.0f;
            }
        }
        if (!force_stop && command.acceleration_limit > 0.0f && now > state.last_time) {
            const float dt = std::chrono::duration<float>(now - state.last_time).count();
            const float delta = command.vel - state.last_velocity;
            const float max_delta = command.acceleration_limit * dt;
            if (std::abs(delta) > max_delta && std::abs(delta) > 0.0f) {
                scale = std::min(scale, max_delta / std::abs(delta));
            }
        }
    }
    for (std::size_t index = 0; index < 2; ++index) {
        auto& state = slew[index];
        auto& command = *commands[index];
        if (force_stop) {
            command.vel = 0.0f;
        } else {
            const float previous = state.last_velocity;
            command.vel = previous + scale * (command.vel - previous);
        }
        state.last_velocity = command.vel;
        state.last_time = now;
    }
    return true;
}
