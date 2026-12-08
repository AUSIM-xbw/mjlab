#include "data/command_cache.h"
#include "data/common_utils.h"
#include "data/velocity_position_servo.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {

constexpr float kBodyCommandPredictionPeriodSeconds = 0.02f;
constexpr float kWaist1PredictionPeriodSeconds = 0.05f;

struct DataCollectionJointTarget {
    const char* joint_name;
    const DataCollectionJointConfig DataCollectionJointConfigSet::*config_member;
};

constexpr std::array<DataCollectionJointTarget, 5> kDataCollectionJointTargets{{
    {"Waist1_Joint", &DataCollectionJointConfigSet::waist1},
    {"Waist2_Joint", &DataCollectionJointConfigSet::waist2},
    {"Waist3_Joint", &DataCollectionJointConfigSet::waist3},
    {"Head1_Joint", &DataCollectionJointConfigSet::head1},
    {"Head2_Joint", &DataCollectionJointConfigSet::head2},
}};

bool isPositionLimitProtectedMotor(const std::string& joint_name, const MotorState* motor_state)
{
    if (motor_state == nullptr) return false;
    return motor_state->motor_type == "Encos" ||
           joint_name == "Waist1_Joint" ||
           joint_name == "Waist2_Joint" ||
           joint_name == "Waist3_Joint";
}

enum class PositionLimitBoundary {
    None,
    Lower,
    Upper,
};

PositionLimitBoundary findLimitBoundary(float current_pos, float vel, float prediction_period, float limit_min, float limit_max)
{
    const float predicted_pos = current_pos + vel * prediction_period;
    if (vel < 0.0f && predicted_pos < limit_min) return PositionLimitBoundary::Lower;
    if (vel > 0.0f && predicted_pos > limit_max) return PositionLimitBoundary::Upper;
    return PositionLimitBoundary::None;
}

float predictionPeriodForJoint(
    const std::string& joint_name,
    const PositionLimitPredictionConfig& config)
{
    if (joint_name == "Waist1_Joint") {
        return config.waist1_period_seconds.value_or(kWaist1PredictionPeriodSeconds);
    }
    return config.body_command_period_seconds.value_or(kBodyCommandPredictionPeriodSeconds);
}

float limitBoundaryValue(PositionLimitBoundary boundary, float limit_min, float limit_max)
{
    if (boundary == PositionLimitBoundary::Lower) return limit_min;
    if (boundary == PositionLimitBoundary::Upper) return limit_max;
    return 0.0f;
}

const DataCollectionJointConfig* findDataCollectionConfig(
    const std::string& joint_name,
    const DataCollectionJointConfigSet& data_collection_config)
{
    for (const auto& target : kDataCollectionJointTargets) {
        if (joint_name == target.joint_name) {
            return &(data_collection_config.*(target.config_member));
        }
    }
    return nullptr;
}

}  // namespace

CommandCache::CommandCache(
    const MotorTopology& topology,
    const DataCollectionJointConfigSet& data_collection_config,
    const PositionLimitPredictionConfig& position_limit_prediction_config,
    const GripperCommandConfig& gripper_command_config)
    : topology_(topology),
      groups_(5),
      parallel_motor_slots_(5),
      data_collection_config_(data_collection_config),
      position_limit_prediction_config_(position_limit_prediction_config),
      gripper_command_config_(gripper_command_config)
{
    for (int group_index = 0; group_index < static_cast<int>(groups_.size()); ++group_index) {
        const PhysicalGroup group = static_cast<PhysicalGroup>(group_index);
        auto& state = groups_[group_index];
        const int motor_count = topology_.motorCount(group);
        parallel_motor_slots_[group_index].resize(motor_count, false);
        state.motor_id.resize(motor_count, 0U);
        state.motor_config.resize(motor_count);
        state.operations.resize(motor_count);
        state.pos.resize(motor_count, 0.0f);
        state.vel.resize(motor_count, 0.0f);
        state.tor.resize(motor_count, 0.0f);
        state.default_kp.resize(motor_count, 0.0f);
        state.default_kd.resize(motor_count, 0.0f);
        state.default_vel_limit.resize(motor_count, 0.0f);
        state.pos_limit_min.resize(motor_count, 0.0f);
        state.pos_limit_max.resize(motor_count, 0.0f);
        state.velocity_servo_kp.resize(motor_count, 0.0f);
        state.velocity_servo_kd.resize(motor_count, 0.0f);
        state.velocity_servo_position_deadband.resize(motor_count, 0.0f);
        state.velocity_servo_target_delta_threshold.resize(motor_count, 0.0f);
        state.velocity_servo_max_target_step.resize(motor_count, 0.0f);
        state.velocity_servo_acceleration_limit.resize(motor_count, 0.0f);
        state.velocity_servo_target_stable.resize(motor_count, false);
        state.default_mode_id.resize(motor_count, ControlMode::QUERY);
        state.position_limit_enabled.resize(motor_count, false);
        state.is_gripper_motor.resize(motor_count, false);
        state.gripper_ros_closed.resize(motor_count, std::numeric_limits<float>::quiet_NaN());
        state.gripper_ros_open.resize(motor_count, std::numeric_limits<float>::quiet_NaN());
        state.gripper_spi_closed.resize(motor_count, std::numeric_limits<float>::quiet_NaN());
        state.gripper_spi_open.resize(motor_count, std::numeric_limits<float>::quiet_NaN());
        state.data_collection_enabled.resize(motor_count, false);
        state.data_collection_pos.resize(motor_count, std::numeric_limits<float>::quiet_NaN());
        state.has_control.resize(motor_count, false);
        state.command_revision.resize(motor_count, 0);
        state.velocity_hold.resize(motor_count, false);
        state.safety_stop.resize(motor_count, false);
        state.invert_direction.resize(motor_count, false);
    }
}

void CommandCache::setParallelMotorSlots(const std::vector<MotorSlot>& slots)
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& group : parallel_motor_slots_) {
        std::fill(group.begin(), group.end(), false);
    }
    operation_pairs_.clear();
    for (size_t i = 0; i + 1 < slots.size(); i += 2)
        operation_pairs_.emplace_back(slots[i], slots[i + 1]);
    for (const auto& slot : slots) {
        if (isValidIndex(slot.group, slot.motor_index)) {
            parallel_motor_slots_[toIndex(slot.group)][slot.motor_index] = true;
        }
    }
}

void CommandCache::initializeDefaults(const UnifiedMotorState& motor_info)
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (int group_index = 0; group_index < static_cast<int>(groups_.size()); ++group_index) {
        const PhysicalGroup group = static_cast<PhysicalGroup>(group_index);
        auto& state = groups_[group_index];
        for (int i = 0; i < topology_.motorCount(group); ++i) {
            const std::string& joint_name = topology_.jointName(group, i);
            const auto* motor_state = motor_info.getMotorState(joint_name);
            state.motor_config[i] = motor_state ? *motor_state : MotorState{};
            state.motor_id[i] = motor_state ? static_cast<uint8_t>(motor_state->motor_id) : 0U;
            state.default_kp[i] = motor_state ? motor_state->kp : 0.0f;
            state.default_kd[i] = motor_state ? motor_state->kd : 0.0f;
            state.default_vel_limit[i] = motor_state ? motor_state->vel_limit : 0.0f;
            state.pos_limit_min[i] = motor_state ? motor_state->limit_l : 0.0f;
            state.pos_limit_max[i] = motor_state ? motor_state->limit_r : 0.0f;
            state.velocity_servo_kp[i] = motor_state ? motor_state->velocity_servo_kp : 0.0f;
            state.velocity_servo_kd[i] = motor_state ? motor_state->velocity_servo_kd : 0.0f;
            state.velocity_servo_position_deadband[i] =
                motor_state ? motor_state->velocity_servo_position_deadband : 0.0f;
            state.velocity_servo_target_delta_threshold[i] =
                motor_state ? motor_state->velocity_servo_target_delta_threshold : 0.0f;
            state.velocity_servo_max_target_step[i] =
                motor_state ? motor_state->velocity_servo_max_target_step : 0.0f;
            state.velocity_servo_acceleration_limit[i] =
                motor_state ? motor_state->velocity_servo_acceleration_limit : 0.0f;
            state.default_mode_id[i] = motor_state ? motor_state->mode_id : ControlMode::QUERY;
            state.position_limit_enabled[i] = isPositionLimitProtectedMotor(joint_name, motor_state);
            state.is_gripper_motor[i] =
                (group == PhysicalGroup::LeftArm || group == PhysicalGroup::RightArm) && CommonUtils::isGripperMotor(i);
            state.gripper_ros_closed[i] = motor_state ? motor_state->limit_l : std::numeric_limits<float>::quiet_NaN();
            state.gripper_ros_open[i] = motor_state ? motor_state->limit_r : std::numeric_limits<float>::quiet_NaN();
            state.gripper_spi_closed[i] = motor_state ? motor_state->gripper_spi_closed : std::numeric_limits<float>::quiet_NaN();
            state.gripper_spi_open[i] = motor_state ? motor_state->gripper_spi_open : std::numeric_limits<float>::quiet_NaN();
            state.invert_direction[i] = motor_state ? motor_state->invert_direction : false;
            const auto* data_collection_config = findDataCollectionConfig(joint_name, data_collection_config_);
            state.data_collection_enabled[i] = data_collection_config ? data_collection_config->enabled : false;
            state.data_collection_pos[i] =
                data_collection_config ? data_collection_config->position : std::numeric_limits<float>::quiet_NaN();
        }
    }
}

std::optional<float> CommandCache::configuredHeadEffortNoLock(const MotorSlot& slot) const
{
    if (slot.group != PhysicalGroup::Head || !isValidIndex(slot.group, slot.motor_index)) return std::nullopt;
    const auto* config = findDataCollectionConfig(topology_.jointName(slot.group, slot.motor_index), data_collection_config_);
    const auto& state = groups_[toIndex(slot.group)];
    const auto& motor = state.motor_config[slot.motor_index];
    if (!config || config->enabled || config->effort_source != HeadEffortSource::Config ||
        motor.motor_type != "DaMiao" || state.default_mode_id[slot.motor_index] != ControlMode::PVT) return std::nullopt;
    return motor.current_limit / motor.pvt_max_current;
}

float CommandCache::resolveBodyCommandEffort(const MotorSlot& slot, float upstream_effort) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return configuredHeadEffortNoLock(slot).value_or(upstream_effort);
}

bool CommandCache::applyBodyCommand(const MotorSlot& slot, float pos, float vel, float tor)
{
    std::lock_guard<std::mutex> lock(mutex_);
    const bool updated = updateMotorCommandNoLock(slot.group, slot.motor_index, pos, vel, tor);
    if (updated) {
        markGroupCommandReceivedNoLock(slot.group);
    }
    return updated;
}

bool CommandCache::applyBodyCommandPair(
    const MotorSlot& first_slot,
    float first_pos,
    float first_vel,
    float first_tor,
    const MotorSlot& second_slot,
    float second_pos,
    float second_vel,
    float second_tor,
    std::string* error)
{
    return applyBodyCommandPairs({
        {first_slot, first_pos, first_vel, first_tor,
         second_slot, second_pos, second_vel, second_tor}}, error);
}

bool CommandCache::applyBodyCommandPairs(
    const std::vector<BodyCommandPair>& pairs,
    std::string* error)
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& pair : pairs) {
        if (!isValidIndex(pair.first_slot.group, pair.first_slot.motor_index) ||
            !isValidIndex(pair.second_slot.group, pair.second_slot.motor_index)) {
            if (error) *error = "invalid paired motor slot";
            return false;
        }
    }

    auto validate_target = [this, error](
                               const MotorSlot& slot,
                               float pos,
                               float vel,
                               float tor) {
        auto& state = groups_[toIndex(slot.group)];
        if (state.body_commands_blocked) {
            if (error) *error = "arm commands are blocked pending feedback";
            return false;
        }
        const ControlMode mode = state.default_mode_id[slot.motor_index];
        if (!std::isfinite(pos) || !std::isfinite(vel) || !std::isfinite(tor)) {
            if (error) *error = "paired motor target contains NaN or Inf";
            return false;
        }
        if (mode == ControlMode::TOR) {
            return true;
        }
        const float stored_pos = state.invert_direction[slot.motor_index] ? -pos : pos;
        if (state.position_limit_enabled[slot.motor_index] &&
            (stored_pos < state.pos_limit_min[slot.motor_index] ||
             stored_pos > state.pos_limit_max[slot.motor_index])) {
            if (error) {
                *error = topology_.jointName(slot.group, slot.motor_index) +
                    " IK target " + std::to_string(stored_pos) +
                    " is outside motor limits [" +
                    std::to_string(state.pos_limit_min[slot.motor_index]) + ", " +
                    std::to_string(state.pos_limit_max[slot.motor_index]) + "]";
            }
            return false;
        }
        const float max_step = state.velocity_servo_max_target_step[slot.motor_index];
        if (state.has_control[slot.motor_index] && max_step > 0.0f &&
            std::isfinite(state.pos[slot.motor_index]) &&
            std::abs(stored_pos - state.pos[slot.motor_index]) > max_step) {
            if (error) {
                *error = topology_.jointName(slot.group, slot.motor_index) +
                    " target jump " +
                    std::to_string(std::abs(stored_pos - state.pos[slot.motor_index])) +
                    " exceeds configured maximum " + std::to_string(max_step);
            }
            return false;
        }
        return true;
    };

    for (const auto& pair : pairs) {
        if (!validate_target(pair.first_slot, pair.first_pos, pair.first_vel, pair.first_tor) ||
            !validate_target(pair.second_slot, pair.second_pos, pair.second_vel, pair.second_tor)) {
            return false;
        }
    }

    for (const auto& pair : pairs) {
        updateMotorCommandNoLock(
            pair.first_slot.group, pair.first_slot.motor_index,
            pair.first_pos, pair.first_vel, pair.first_tor);
        updateMotorCommandNoLock(
            pair.second_slot.group, pair.second_slot.motor_index,
            pair.second_pos, pair.second_vel, pair.second_tor);
        markGroupCommandReceivedNoLock(pair.first_slot.group);
        if (pair.second_slot.group != pair.first_slot.group) {
            markGroupCommandReceivedNoLock(pair.second_slot.group);
        }
    }
    return true;
}

bool CommandCache::forceStopBodyCommandPair(
    const MotorSlot& first_slot,
    const MotorSlot& second_slot,
    std::string* error)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isValidIndex(first_slot.group, first_slot.motor_index) ||
        !isValidIndex(second_slot.group, second_slot.motor_index) ||
        (first_slot.group == second_slot.group &&
         first_slot.motor_index == second_slot.motor_index)) {
        if (error) *error = "invalid paired motor slot for safety stop";
        return false;
    }

    const auto stop_motor = [this](const MotorSlot& slot) {
        auto& state = groups_[toIndex(slot.group)];
        const auto index = static_cast<std::size_t>(slot.motor_index);
        state.has_control[index] = true;
        state.velocity_hold[index] = false;
        state.velocity_servo_target_stable[index] = false;
        state.vel[index] = 0.0f;
        state.tor[index] = 0.0f;
        state.safety_stop[index] = true;
        auto& operation = state.operations[index];
        ++state.command_revision[index];
        operation.source = MotorCommandSource::Body;

        operation.hold_valid = false;
        operation.error_code = "PARALLEL_SAFETY_STOP";
        markGroupCommandReceivedNoLock(slot.group);
    };
    stop_motor(first_slot);
    stop_motor(second_slot);
    return true;
}

bool CommandCache::holdBodyCommand(const MotorSlot& slot)
{
    std::lock_guard<std::mutex> lock(mutex_);
    const bool updated = holdMotorCommandNoLock(slot.group, slot.motor_index);
    if (updated) {
        markGroupCommandReceivedNoLock(slot.group);
    }
    return updated;
}

void CommandCache::clearGroupCommands(PhysicalGroup group)
{
    std::lock_guard<std::mutex> lock(mutex_);
    clearGroupCommandsNoLock(group);
}

void CommandCache::setArmCommandsBlocked(bool blocked)
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto group : {PhysicalGroup::LeftArm, PhysicalGroup::RightArm}) {
        clearGroupCommandsNoLock(group);
        groups_[toIndex(group)].body_commands_blocked = blocked;
    }
}

void CommandCache::clearGroupCommandsNoLock(PhysicalGroup group)
{
    if (static_cast<size_t>(toIndex(group)) >= groups_.size()) return;
    auto& state = groups_[toIndex(group)];
    std::fill(state.pos.begin(), state.pos.end(), 0.0f);
    std::fill(state.vel.begin(), state.vel.end(), 0.0f);
    std::fill(state.tor.begin(), state.tor.end(), 0.0f);
    for (auto& revision : state.command_revision) ++revision;
    std::fill(state.has_control.begin(), state.has_control.end(), false);
    std::fill(state.velocity_hold.begin(), state.velocity_hold.end(), false);
    std::fill(state.safety_stop.begin(), state.safety_stop.end(), false);
    std::fill(state.velocity_servo_target_stable.begin(), state.velocity_servo_target_stable.end(), false);
    for (auto& operation : state.operations) {
        if (operation.source == MotorCommandSource::Operation) {

            operation.hold_valid = false;
            operation.error_code = "COMMANDS_CLEARED";
        }
    }
    state.has_group_command = false;
}

bool CommandCache::updateMotorCommand(PhysicalGroup group, int motor_index, float pos, float vel, float tor)
{
    std::lock_guard<std::mutex> lock(mutex_);
    return updateMotorCommandNoLock(group, motor_index, pos, vel, tor);
}

void CommandCache::setQueryOnlyMode(bool enabled)
{
    std::lock_guard<std::mutex> lock(mutex_);
    query_only_mode_ = enabled;
    if (enabled) {
        timeout_stop_mode_ = false;
    }
}

bool CommandCache::isQueryOnlyMode() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return query_only_mode_;
}

void CommandCache::setTimeoutStopMode(bool enabled)
{
    std::lock_guard<std::mutex> lock(mutex_);
    timeout_stop_mode_ = enabled;
    if (enabled) {
        query_only_mode_ = false;
    }
}

bool CommandCache::updateMotorCommandNoLock(PhysicalGroup group, int motor_index, float pos, float vel, float tor)
{
    if (!isValidIndex(group, motor_index)) return false;
    auto& state = groups_[toIndex(group)];
    if (state.body_commands_blocked) return false;

    const auto configured_effort = configuredHeadEffortNoLock({group, motor_index});
    if (configured_effort) tor = *configured_effort;
    if (!std::isfinite(pos) || !std::isfinite(vel) || !std::isfinite(tor)) return false;

    // Apply direction inversion if configured
    if (state.invert_direction[motor_index]) {
        pos = -pos;
        vel = -vel;
        if (!configured_effort) tor = -tor;
    }

    const bool target_stable =
        state.has_control[motor_index] &&
        std::isfinite(pos) &&
        std::isfinite(state.pos[motor_index]) &&
        std::abs(pos - state.pos[motor_index]) <=
            state.velocity_servo_target_delta_threshold[motor_index];

    ++state.command_revision[motor_index];
    state.has_control[motor_index] = true;
    state.velocity_hold[motor_index] = false;
    state.safety_stop[motor_index] = false;
    state.velocity_servo_target_stable[motor_index] = target_stable;
    state.pos[motor_index] = pos;
    state.vel[motor_index] = vel;
    state.tor[motor_index] = tor;
    // /body_cmd always remains a valid writer, including during a mode override.
    auto& operation = state.operations[motor_index];
    operation.source = MotorCommandSource::Body;

    operation.hold_valid = false;
    operation.error_code.clear();
    return true;
}

bool CommandCache::holdMotorCommandNoLock(PhysicalGroup group, int motor_index)
{
    if (!isValidIndex(group, motor_index)) return false;

    auto& state = groups_[toIndex(group)];
    if (state.body_commands_blocked) return false;
    auto& operation = state.operations[motor_index];
    if (operation.source == MotorCommandSource::Operation) {
        // Preserve the normal NaN/hold semantics when switching writers.
        if (state.default_mode_id[motor_index] != ControlMode::VEL &&
            !operation.hold_valid) return false;
        state.pos[motor_index] = operation.hold_position;
        if (state.is_gripper_motor[motor_index]) {
            state.pos[motor_index] = CommonUtils::spiToRosGripperPos(state.pos[motor_index],
                state.gripper_ros_closed[motor_index], state.gripper_ros_open[motor_index],
                state.gripper_spi_closed[motor_index], state.gripper_spi_open[motor_index]);
        }
        state.vel[motor_index] = 0.0f;
        state.tor[motor_index] = 0.0f;
        state.has_control[motor_index] = true;
        ++state.command_revision[motor_index];
        operation.source = MotorCommandSource::Body;

        operation.hold_valid = false;
        operation.error_code.clear();
    }
    if (state.default_mode_id[motor_index] == ControlMode::VEL) {
        state.has_control[motor_index] = true;
        state.velocity_hold[motor_index] = true;
        state.vel[motor_index] = 0.0f;
        return true;
    }
    return state.has_control[motor_index];
}

void CommandCache::markGroupCommandReceived(PhysicalGroup group)
{
    std::lock_guard<std::mutex> lock(mutex_);
    markGroupCommandReceivedNoLock(group);
}

void CommandCache::markGroupCommandReceivedNoLock(PhysicalGroup group)
{
    groups_[toIndex(group)].has_group_command = true;
}

bool CommandCache::hasGroupCommand(PhysicalGroup group) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return groups_[toIndex(group)].has_group_command;
}

bool CommandCache::hasAnyCommand() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return hasAnyCommandNoLock();
}

bool CommandCache::hasAnyCommandNoLock() const
{
    for (const auto& group_state : groups_) {
        if (group_state.has_group_command) {
            return true;
        }
    }
    return false;
}

ResolvedMotorCommand CommandCache::resolve(
    PhysicalGroup group,
    int motor_index,
    float current_pos,
    float current_vel,
    std::chrono::steady_clock::time_point now) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return resolveNoLock(group, motor_index, current_pos, current_vel, now);
}

std::vector<ResolvedMotorCommand> CommandCache::resolveGroup(
    PhysicalGroup group,
    const std::vector<float>& current_pos,
    const std::vector<float>& current_vel,
    std::chrono::steady_clock::time_point now) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    const int motor_count = topology_.motorCount(group);
    std::vector<ResolvedMotorCommand> commands;
    commands.reserve(static_cast<size_t>(motor_count));
    for (int i = 0; i < motor_count; ++i) {
        const float pos = i < static_cast<int>(current_pos.size())
            ? current_pos[static_cast<size_t>(i)]
            : std::numeric_limits<float>::quiet_NaN();
        const float vel = i < static_cast<int>(current_vel.size())
            ? current_vel[static_cast<size_t>(i)]
            : std::numeric_limits<float>::quiet_NaN();
        commands.push_back(resolveNoLock(group, i, pos, vel, now));
    }
    return commands;
}

bool CommandCache::isValidIndex(PhysicalGroup group, int motor_index) const
{
    return motor_index >= 0 && motor_index < topology_.motorCount(group);
}

ResolvedMotorCommand CommandCache::resolveNoLock(
    PhysicalGroup group,
    int motor_index,
    float current_pos,
    float current_vel,
    std::chrono::steady_clock::time_point now) const
{
    ResolvedMotorCommand resolved;
    if (!isValidIndex(group, motor_index)) return resolved;

    const auto& state = groups_[toIndex(group)];
    resolved.motor_id = state.motor_id[motor_index];
    if (state.body_commands_blocked) return resolved;
    if (state.operations[motor_index].source == MotorCommandSource::Operation) {
        return resolveMotorOperationNoLock({group, motor_index}, current_pos, current_vel, now);
    }
    resolved.kp = state.default_kp[motor_index];
    resolved.kd = state.default_kd[motor_index];
    resolved.velocity_limit = state.default_vel_limit[motor_index];
    resolved.acceleration_limit = state.velocity_servo_acceleration_limit[motor_index];

    if (query_only_mode_) {
        resolved.enabled = true;
        resolved.mode = ControlMode::QUERY;
        return resolved;
    }

    if (timeout_stop_mode_) {
        resolved.enabled = true;
        const bool parallel_motor =
            parallel_motor_slots_[toIndex(group)][motor_index];
        if ((group == PhysicalGroup::Waist || parallel_motor) &&
            state.default_mode_id[motor_index] == ControlMode::VEL) {
            resolved.mode = ControlMode::VEL;
            resolved.vel = 0.0f;
            resolved.force_stop = true;
        } else if (parallel_motor &&
                   state.default_mode_id[motor_index] == ControlMode::TOR) {
            resolved.mode = ControlMode::TOR;
            resolved.tor = 0.0f;
            resolved.force_stop = true;
        } else {
            resolved.mode = ControlMode::QUERY;
        }
        return resolved;
    }

    if (state.safety_stop[motor_index]) {
        resolved.enabled = true;
        resolved.force_stop = true;
        if (state.default_mode_id[motor_index] == ControlMode::VEL) {
            resolved.mode = ControlMode::VEL;
            resolved.vel = 0.0f;
        } else if (state.default_mode_id[motor_index] == ControlMode::TOR) {
            resolved.mode = ControlMode::TOR;
            resolved.tor = 0.0f;
        } else {
            // Position control cannot be trusted after its structural target
            // was rejected. Query feedback until a new paired target succeeds.
            resolved.mode = ControlMode::QUERY;
        }
        return resolved;
    }

    const bool fixed_target = state.data_collection_enabled[motor_index] &&
        std::isfinite(state.data_collection_pos[motor_index]);
    const bool fixed_velocity_target = fixed_target &&
        state.default_mode_id[motor_index] == ControlMode::VEL;
    const bool fixed_mit_target = fixed_target &&
        state.default_mode_id[motor_index] == ControlMode::MIT;
    if (fixed_target && state.default_mode_id[motor_index] == ControlMode::PVT &&
        state.motor_config[motor_index].motor_type == "DaMiao") {
        // PVT's T field is a nonnegative current ratio, not signed torque.
        // Startup validation checks the configured speed and current bounds.
        const auto& config = state.motor_config[motor_index];
        resolved.enabled = true;
        resolved.mode = ControlMode::PVT;
        resolved.pos = state.data_collection_pos[motor_index] *
            (state.invert_direction[motor_index] ? -1.0f : 1.0f);
        resolved.vel = state.default_vel_limit[motor_index];
        resolved.tor = config.current_limit / config.pvt_max_current;
        return resolved;
    }
    if (fixed_target && !fixed_velocity_target && !fixed_mit_target) {
        resolved.enabled = true;
        resolved.mode = ControlMode::POS;
        resolved.pos = state.data_collection_pos[motor_index];
        resolved.vel = state.default_vel_limit[motor_index];
        return resolved;
    }

    if (!state.has_control[motor_index] && !fixed_velocity_target && !fixed_mit_target) return resolved;

    resolved.enabled = true;
    resolved.mode = state.default_mode_id[motor_index];
    resolved.pos = state.pos[motor_index];
    resolved.vel = state.vel[motor_index];
    resolved.tor = state.tor[motor_index];
    if (fixed_velocity_target || fixed_mit_target) {
        // Keep the configured VEL/MIT mode for a stationary joint target.
        // Use its normal servo/gains with zero velocity and torque feedforward.
        resolved.pos = state.data_collection_pos[motor_index] *
            (state.invert_direction[motor_index] ? -1.0f : 1.0f);
        resolved.vel = 0.0f;
        resolved.tor = 0.0f;
    }
    if (state.is_gripper_motor[motor_index] &&
        resolved.mode != ControlMode::MIT &&
        gripper_command_config_.mode == GripperCommandMode::Fixed) {
        resolved.vel = gripper_command_config_.fixed_velocity;
        resolved.tor = gripper_command_config_.fixed_effort;
    }
    resolved.gripper_ros_closed = state.gripper_ros_closed[motor_index];
    resolved.gripper_ros_open = state.gripper_ros_open[motor_index];
    resolved.gripper_spi_closed = state.gripper_spi_closed[motor_index];
    resolved.gripper_spi_open = state.gripper_spi_open[motor_index];

    if (resolved.mode == ControlMode::VEL &&
        !state.is_gripper_motor[motor_index] &&
        state.velocity_hold[motor_index]) {
        resolved.vel = 0.0f;
        resolved.force_stop = true;
    } else if (resolved.mode == ControlMode::VEL && !state.is_gripper_motor[motor_index]) {
        const float target_pos = resolved.pos;
        const float target_vel = resolved.vel;
        resolved.vel = computeVelocityPositionServoCommand(
            target_pos,
            target_vel,
            current_pos,
            current_vel,
            state.velocity_servo_kp[motor_index],
            state.velocity_servo_kd[motor_index],
            state.default_vel_limit[motor_index],
            state.velocity_servo_position_deadband[motor_index],
            fixed_velocity_target || state.velocity_servo_target_stable[motor_index]);
    }

    if (state.operations[motor_index].override_active && resolved.mode == ControlMode::POS &&
        state.motor_config[motor_index].motor_type == "Encos")
        resolved.vel = state.default_vel_limit[motor_index];
    if (!state.position_limit_enabled[motor_index]) {
        return resolved;
    }

    if (state.is_gripper_motor[motor_index]) {
        // Body positions/feedback are normalized, but POS/VEL speed is in
        // motor units. Convert only for prediction; preserve the wire speed.
        if (resolved.mode == ControlMode::POS) {
            resolved.pos = std::clamp(resolved.pos,
                state.pos_limit_min[motor_index], state.pos_limit_max[motor_index]);
        } else if (resolved.mode == ControlMode::VEL) {
            const float velocity = CommonUtils::spiToRosGripperVel(resolved.vel,
                state.gripper_ros_closed[motor_index], state.gripper_ros_open[motor_index],
                state.gripper_spi_closed[motor_index], state.gripper_spi_open[motor_index]);
            if (findLimitBoundary(current_pos, velocity,
                    predictionPeriodForJoint(topology_.jointName(group, motor_index), position_limit_prediction_config_),
                    state.pos_limit_min[motor_index], state.pos_limit_max[motor_index]) != PositionLimitBoundary::None) {
                resolved.vel = 0;
                resolved.force_stop = true;
            }
        }
        return resolved;
    }

    const PositionLimitBoundary boundary = findLimitBoundary(
        current_pos,
        resolved.vel,
        predictionPeriodForJoint(
            topology_.jointName(group, motor_index),
            position_limit_prediction_config_),
        state.pos_limit_min[motor_index],
        state.pos_limit_max[motor_index]);

    if (resolved.mode == ControlMode::POS) {
        if (boundary != PositionLimitBoundary::None) {
            resolved.pos = limitBoundaryValue(
                boundary,
                state.pos_limit_min[motor_index],
                state.pos_limit_max[motor_index]);
        }
        resolved.vel = state.default_vel_limit[motor_index];
    } else if (resolved.mode == ControlMode::VEL && boundary != PositionLimitBoundary::None) {
        resolved.vel = 0.0f;
        resolved.force_stop = true;
    }
    return resolved;
}
