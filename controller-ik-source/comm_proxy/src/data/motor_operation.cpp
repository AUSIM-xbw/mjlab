#include "data/command_cache.h"
#include "data/common_utils.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

std::optional<ControlMode> motorOperationMode(const std::string& name)
{
    for (const auto mode : {ControlMode::POS, ControlMode::VEL, ControlMode::TOR,
                            ControlMode::MIT, ControlMode::PVT, ControlMode::QUERY}) {
        if (name == motorOperationModeName(mode)) return mode;
    }
    return std::nullopt;
}

const char* motorOperationModeName(ControlMode mode)
{
    switch (mode) {
    case ControlMode::POS: return "POS";
    case ControlMode::VEL: return "VEL";
    case ControlMode::TOR: return "TOR";
    case ControlMode::MIT: return "MIT";
    case ControlMode::PVT: return "PVT";
    case ControlMode::QUERY: return "QUERY";
    }
    return "UNKNOWN";
}

const char* motorCommandSourceName(MotorCommandSource source)
{
    return source == MotorCommandSource::Body ? "BODY_CMD" : "MOTOR_OPERATION";
}

namespace {
bool inRange(float p, float low, float high)
{
    return std::isfinite(p) && std::isfinite(low) && std::isfinite(high) && low < high &&
           p >= low && p <= high;
}

bool supportedMode(ControlMode mode, const MotorState& config)
{
    if (config.motor_type != "Encos" && config.motor_type != "DaMiao" &&
        config.motor_type != "DaYan" && config.motor_type != "TaiHu") return false;
    if (mode == ControlMode::QUERY || mode == ControlMode::POS || mode == ControlMode::VEL) return true;
    return (config.motor_type == "Encos" || config.motor_type == "DaMiao") &&
        mode == ControlMode::MIT;
}

std::pair<float, float> operationLimits(const MotorState& config, bool gripper)
{
    if (gripper) return {std::min(config.gripper_spi_closed, config.gripper_spi_open),
                         std::max(config.gripper_spi_closed, config.gripper_spi_open)};
    return {config.limit_l, config.limit_r};
}

float operationPosition(const MotorState& config, bool gripper, double position)
{
    if (gripper) return CommonUtils::rosToSpiGripperPos(position, config.limit_l, config.limit_r,
                                                      config.gripper_spi_closed, config.gripper_spi_open);
    return position * (config.invert_direction ? -1.0f : 1.0f);
}



void stopOperation(MotorOperationState& state, const MotorCacheSnapshot& feedback,
                   const std::string& reason)
{
    state.source = MotorCommandSource::Operation;
    state.hold_valid = feedback.fresh && feedback.errcode == 0 && std::isfinite(feedback.pos);
    state.hold_position = state.hold_valid ? feedback.pos : 0;
    state.error_code = reason;
}
}

std::string CommandCache::validateMotorOperation(const MotorOperationRequest& request) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return validateMotorOperationNoLock(request);
}

std::string CommandCache::validateMotorOperationNoLock(const MotorOperationRequest& r) const
{
    const bool switching = r.type == MotorOperationType::SwitchMode;
    if (!switching && r.type != MotorOperationType::SetPosLimit &&
        r.type != MotorOperationType::RestoreMode && r.type != MotorOperationType::SetZero) return "INVALID_TYPE";
    if (r.joint_names.empty()) return "EMPTY_JOINTS";
    if (switching ? !motorOperationMode(r.mode).has_value() : !r.mode.empty()) return "INVALID_MODE";
    std::unordered_set<std::string> seen;
    for (const auto& name : r.joint_names) {
        if (!seen.insert(name).second) return "DUPLICATE_JOINT";
        const auto slot = topology_.findByJointName(name);
        if (!slot)
            return "UNSUPPORTED_JOINT";
        const auto& group = groups_[toIndex(slot->group)];
        const auto i = slot->motor_index;
        const auto& config = group.motor_config[i];
        if (r.type == MotorOperationType::SetZero) {
            if (config.motor_type != "Encos" && config.motor_type != "DaMiao" &&
                config.motor_type != "DaYan" && config.motor_type != "TaiHu") return "UNSUPPORTED_JOINT";
            if (!std::isfinite(config.zero_effort_limit) || config.zero_effort_limit <= 0 ||
                (config.motor_type == "TaiHu" &&
                 (!std::isfinite(config.position_resolution) || config.position_resolution <= 0)))
                return "MISSING_SAFETY_CONFIG";
            continue;
        }
        if (!supportedMode(ControlMode::QUERY, config)) return "UNSUPPORTED_JOINT";
        if (switching && parallel_motor_slots_[toIndex(slot->group)][i] &&
            *motorOperationMode(r.mode) != ControlMode::POS &&
            *motorOperationMode(r.mode) != ControlMode::VEL &&
            *motorOperationMode(r.mode) != ControlMode::MIT &&
            *motorOperationMode(r.mode) != ControlMode::QUERY) return "UNSUPPORTED_MODE";
        const auto [low, high] = operationLimits(config, group.is_gripper_motor[i]);
        if (!std::isfinite(config.vel_limit) || config.vel_limit <= 0 ||
            !std::isfinite(config.operation_effort_limit) || config.operation_effort_limit <= 0 ||
            !inRange(low, config.protocol_position_min, config.protocol_position_max) ||
            !inRange(high, config.protocol_position_min, config.protocol_position_max) ||
            low >= high) return "MISSING_SAFETY_CONFIG";
        if (switching && !supportedMode(*motorOperationMode(r.mode), config)) return "UNSUPPORTED_MODE";
        if (switching && *motorOperationMode(r.mode) == ControlMode::MIT &&
            (!std::isfinite(config.calibration_kp) || !std::isfinite(config.calibration_kd)))
            return "MISSING_CALIBRATION_GAINS";
    }
    if (r.type != MotorOperationType::SetZero) {
        for (const auto& pair : operation_pairs_) {
            const bool first = seen.count(topology_.jointName(pair.first.group, pair.first.motor_index));
            const bool second = seen.count(topology_.jointName(pair.second.group, pair.second.motor_index));
            if (first != second) return "PARALLEL_PAIR_REQUIRED";
        }
    }
    return {};
}

MotorOperationStatus CommandCache::motorOperationStatusNoLock(const MotorSlot& slot) const
{
    const auto& group = groups_[toIndex(slot.group)];
    const auto& state = group.operations[slot.motor_index];
    const bool normal = state.source == MotorCommandSource::Body;
    auto effective_mode = normal ? group.default_mode_id[slot.motor_index] : state.mode;
    if (!normal && !state.hold_valid &&
        (state.mode == ControlMode::POS || state.mode == ControlMode::PVT || state.mode == ControlMode::MIT))
        effective_mode = ControlMode::VEL;
    return {topology_.jointName(slot.group, slot.motor_index), state.override_active, state.source,
            effective_mode,
            normal ? group.position_limit_enabled[slot.motor_index] : state.limit_enabled,
            state.error_code};
}

std::vector<MotorOperationStatus> CommandCache::motorOperationStatus() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<MotorOperationStatus> result;
    for (const auto group : {PhysicalGroup::LeftArm, PhysicalGroup::RightArm,
                             PhysicalGroup::Chassis, PhysicalGroup::Head, PhysicalGroup::Waist}) {
        for (int i = 0; i < topology_.motorCount(group); ++i)
            result.push_back(motorOperationStatusNoLock({group, i}));
    }
    return result;
}

bool CommandCache::isDamiaoMotor(const MotorSlot& slot) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return groups_[toIndex(slot.group)].motor_config[slot.motor_index].motor_type == "DaMiao";
}

ControlMode CommandCache::configuredMotorMode(const MotorSlot& slot) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return groups_[toIndex(slot.group)].default_mode_id[slot.motor_index];
}

bool CommandCache::hasMotorOperations() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& group : groups_) {
        for (const auto& op : group.operations) if (op.override_active || op.source == MotorCommandSource::Operation) return true;
    }
    return false;
}

bool CommandCache::hasMotorOperationOutput(const MotorSlot& slot) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return isValidIndex(slot.group, slot.motor_index) &&
        groups_[toIndex(slot.group)].operations[slot.motor_index].source == MotorCommandSource::Operation;
}

void CommandCache::stopMotorOperations(const std::string& reason, const std::vector<std::string>& names) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t g = 0; g < groups_.size(); ++g) {
        auto& group = groups_[g];
        for (size_t i = 0; i < group.operations.size(); ++i) {
            auto& op = group.operations[i];
            const auto& name = topology_.jointName(static_cast<PhysicalGroup>(g), i);
            if (op.source == MotorCommandSource::Operation &&
                (names.empty() || std::find(names.begin(), names.end(), name) != names.end()))
                stopOperation(op, {}, reason);
        }
    }
}

MotorOperationResult CommandCache::applyMotorOperation(
    const MotorOperationRequest& r, const std::vector<MotorCacheSnapshot>& feedback, bool transactional)
{
    std::lock_guard<std::mutex> lock(mutex_);
    MotorOperationResult result;
    const auto finish = [&](const std::string& error) {
        result.success = error.empty();
        result.error_code = error;
        result.message = error.empty() ? "Host policy applied; no driver mode readback or arrival confirmation" : error;
        for (const auto& name : r.joint_names) {
            const auto slot = topology_.findByJointName(name);
            if (slot) result.joints.push_back(motorOperationStatusNoLock(*slot));
        }
        return result;
    };
    if (const auto error = validateMotorOperationNoLock(r); !error.empty()) return finish(error);
    // Hardware writes run through a separate acknowledged SPI transaction.
    if (r.type == MotorOperationType::SetZero) return finish("HARDWARE_OPERATION_REQUIRED");
    if (feedback.size() != r.joint_names.size()) return finish("INVALID_CONTEXT");

    std::vector<MotorSlot> slots;
    std::string error;
    for (size_t j = 0; j < r.joint_names.size(); ++j) {
        const auto slot = *topology_.findByJointName(r.joint_names[j]);
        slots.push_back(slot);
        const auto& group = groups_[toIndex(slot.group)];
        const int i = slot.motor_index;
        const auto& op = group.operations[i];
        const auto& config = group.motor_config[i];
        const auto& fb = feedback[j];
        const bool gripper = group.is_gripper_motor[i];
        const auto [low, high] = operationLimits(config, gripper);
        if (r.type != MotorOperationType::SwitchMode && !op.override_active) {
            error = "NO_MODE_OVERRIDE"; break;
        }
        if (!fb.fresh || fb.errcode != 0 || !std::isfinite(fb.pos) || !std::isfinite(fb.vel) ||
            !std::isfinite(fb.tor)) { error = "FEEDBACK_UNAVAILABLE"; break; }
        if (std::abs(fb.tor) > config.operation_effort_limit) { error = "EFFORT_LIMIT"; break; }
        const auto mode = r.type == MotorOperationType::SwitchMode ? *motorOperationMode(r.mode) :
            r.type == MotorOperationType::RestoreMode ? op.original_mode : op.mode;
        const bool limits = r.type == MotorOperationType::SetPosLimit ? r.pos_limit_enabled :
            r.type == MotorOperationType::RestoreMode ? op.original_limit_enabled :
            group.position_limit_enabled[i];
        // Restore the validated startup policy, including existing PVT/TOR
        // configurations that this Action does not expose as new modes.
        if (r.type != MotorOperationType::RestoreMode && !supportedMode(mode, config)) {
            error = "UNSUPPORTED_MODE"; break;
        }
        if (!inRange(fb.pos, config.protocol_position_min, config.protocol_position_max)) {
            error = "PROTOCOL_POSITION_RANGE"; break;
        }
        if (limits && !inRange(fb.pos, low, high)) {
            error = "POSITION_OUTSIDE_LIMIT"; break;
        }
        if (r.type == MotorOperationType::SetPosLimit && limits &&
            op.source == MotorCommandSource::Body && group.has_control[i] &&
            !inRange(gripper ? operationPosition(config, true, group.pos[i]) : group.pos[i], low, high)) {
            error = "TARGET_OUTSIDE_LIMIT"; break;
        }
    }
    if (!error.empty()) {
        // A failed restore/re-enable must stop the previous motion, without
        // partially updating configuration. Invalid ordinary commands don't mutate it.
        if (!transactional && (r.type == MotorOperationType::RestoreMode || r.type == MotorOperationType::SetPosLimit)) {
            for (size_t j = 0; j < r.joint_names.size(); ++j) {
                const auto slot = *topology_.findByJointName(r.joint_names[j]);
                auto& op = groups_[toIndex(slot.group)].operations[slot.motor_index];
                if (op.override_active) stopOperation(op, feedback[j], error);
            }
        }
        return finish(error);
    }
    if (transactional) {
        if (!pending_motor_operation_.empty()) return finish("BUSY");
        for (const auto& slot : slots) {
            const auto& group = groups_[toIndex(slot.group)];
            const auto i = slot.motor_index;
            pending_motor_operation_.push_back({slot, group.operations[i], group.default_mode_id[i],
                group.default_kp[i], group.default_kd[i], group.position_limit_enabled[i],
                group.has_control[i], group.command_revision[i]});
        }
    }
    for (size_t j = 0; j < slots.size(); ++j) {
        const auto slot = slots[j];
        auto& group = groups_[toIndex(slot.group)];
        const int i = slot.motor_index;
        auto& op = group.operations[i];
        switch (r.type) {
        case MotorOperationType::SetZero:
            break; // Returned above; never treat a cache update as a zero write.
        case MotorOperationType::SwitchMode:
            if (!op.override_active) {
                op.original_mode = group.default_mode_id[i];
                op.original_limit_enabled = group.position_limit_enabled[i];
                op.limit_enabled = op.original_limit_enabled;
            }
            stopOperation(op, feedback[j], {});
            op.mode = *motorOperationMode(r.mode);
            op.override_active = true;
            group.default_mode_id[i] = op.mode;
            group.default_kp[i] = op.mode == ControlMode::MIT ? group.motor_config[i].calibration_kp : group.motor_config[i].kp;
            group.default_kd[i] = op.mode == ControlMode::MIT ? group.motor_config[i].calibration_kd : group.motor_config[i].kd;
            group.has_control[i] = false;
            break;
        case MotorOperationType::SetPosLimit:
            if (op.limit_enabled != r.pos_limit_enabled) {
                stopOperation(op, feedback[j], {});
                op.limit_enabled = r.pos_limit_enabled;
                group.position_limit_enabled[i] = op.limit_enabled;
                group.has_control[i] = false;
            }
            break;
        case MotorOperationType::RestoreMode:
            stopOperation(op, feedback[j], {});
            op.mode = op.original_mode;
            op.limit_enabled = op.original_limit_enabled;
            op.override_active = false;
            group.default_mode_id[i] = op.mode;
            group.default_kp[i] = group.motor_config[i].kp;
            group.default_kd[i] = group.motor_config[i].kd;
            group.position_limit_enabled[i] = op.limit_enabled;
            group.has_control[i] = false;
            break;
        }
    }
    return finish({});
}

void CommandCache::commitMotorOperation()
{
    std::lock_guard<std::mutex> lock(mutex_);
    pending_motor_operation_.clear();
}

bool CommandCache::rollbackMotorOperation()
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_motor_operation_.empty()) return false;
    for (const auto& saved : pending_motor_operation_) {
        auto& group = groups_[toIndex(saved.slot.group)];
        const auto i = saved.slot.motor_index;
        const auto current = group.operations[i];
        group.default_mode_id[i] = saved.mode;
        group.default_kp[i] = saved.kp;
        group.default_kd[i] = saved.kd;
        group.position_limit_enabled[i] = saved.limit_enabled;
        group.operations[i] = saved.operation;
        // New body commands and explicit clears must not be overwritten by an
        // older snapshot. Mode/gain/limit policy is independent of those targets.
        if (group.command_revision[i] == saved.command_revision) {
            group.has_control[i] = saved.has_control;
        } else {
            group.operations[i].source = current.source;
            group.operations[i].hold_valid = current.hold_valid;
            group.operations[i].hold_position = current.hold_position;
            group.operations[i].error_code = current.error_code;
        }
    }
    pending_motor_operation_.clear();
    return true;
}

void CommandCache::refreshMotorOperationFeedback(PhysicalGroup group,
    const std::vector<MotorCacheSnapshot>& feedback, MotorOperationTime) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto& states = groups_[toIndex(group)].operations;
    for (size_t i = 0; i < states.size(); ++i) {
        auto& op = states[i];
        if (op.source != MotorCommandSource::Operation) continue;
        const auto fb = i < feedback.size() ? feedback[i] : MotorCacheSnapshot{};
        const auto& config = groups_[toIndex(group)].motor_config[i];
        const auto [low, high] = operationLimits(config, groups_[toIndex(group)].is_gripper_motor[i]);
        std::string error;
        if (!fb.fresh || fb.errcode != 0 || !std::isfinite(fb.vel) || !std::isfinite(fb.tor))
            error = "FEEDBACK_UNAVAILABLE";
        else if (std::abs(fb.tor) > config.operation_effort_limit) error = "EFFORT_LIMIT";
        else if (!inRange(fb.pos, config.protocol_position_min, config.protocol_position_max))
            error = "PROTOCOL_POSITION_RANGE";
        else if (op.hold_valid && op.limit_enabled && !inRange(fb.pos, low, high))
            error = "POSITION_OUTSIDE_LIMIT";
        if (!error.empty()) {
            op.error_code = error;
            op.hold_valid = false;
        }
    }
}

ResolvedMotorCommand CommandCache::resolveMotorOperationNoLock(const MotorSlot& slot,
    float, float, MotorOperationTime) const
{
    const auto& group = groups_[toIndex(slot.group)];
    const int i = slot.motor_index;
    const auto& op = group.operations[i];
    const auto& config = group.motor_config[i];
    ResolvedMotorCommand out;
    out.motor_id = group.motor_id[i];
    out.physical_position = true;
    out.enabled = true;
    out.mode = op.mode;
    out.kp = group.default_kp[i];
    out.kd = group.default_kd[i];
    out.velocity_limit = config.vel_limit;
    out.acceleration_limit = config.velocity_servo_acceleration_limit;
    out.force_stop = true;
    if ((op.mode == ControlMode::POS || op.mode == ControlMode::MIT || op.mode == ControlMode::PVT) && op.hold_valid) {
        out.pos = op.hold_position;
        if (op.mode == ControlMode::POS) out.vel = config.vel_limit;
    } else if (op.mode != ControlMode::QUERY && op.mode != ControlMode::TOR) {
        out.mode = ControlMode::VEL;
    }
    return out;
}
