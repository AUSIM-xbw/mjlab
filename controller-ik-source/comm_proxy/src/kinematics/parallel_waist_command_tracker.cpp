#include "kinematics/parallel_waist_command_tracker.h"

#include <cmath>

namespace {

bool requestsHold(const ParallelWaistAxisCommand& command)
{
    return std::isnan(command.pos);
}

bool resolveAxis(
    const char* name,
    const ParallelWaistAxisCommand& input,
    const std::optional<ParallelWaistAxisCommand>& previous,
    ControlMode mode,
    ParallelWaistAxisCommand& resolved,
    std::string* error)
{
    if ((!std::isfinite(input.pos) && !std::isnan(input.pos)) ||
        (!std::isfinite(input.vel) && !std::isnan(input.vel)) ||
        (!std::isfinite(input.effort) && !std::isnan(input.effort))) {
        if (error) *error = std::string(name) + " command contains infinity";
        return false;
    }

    if (mode == ControlMode::TOR) {
        if (!std::isfinite(input.effort)) {
            if (error) *error = std::string(name) + " effort is not finite";
            return false;
        }
        // Torque mapping uses measured actuator position, not command.position.
        resolved = {0.0f, 0.0f, input.effort};
        return true;
    }

    if (!requestsHold(input)) {
        resolved = {input.pos, 0.0f, 0.0f};
    } else {
        if (!previous.has_value()) {
            if (error) {
                *error = std::string(name) +
                    " requested hold before any parallel target was accepted";
            }
            return false;
        }
        resolved = {previous->pos, 0.0f, 0.0f};
    }

    if (mode == ControlMode::VEL || mode == ControlMode::MIT) {
        // Match the existing velocity-position servo convention: an omitted
        // feed-forward velocity is a zero feed-forward request.
        resolved.vel = std::isfinite(input.vel) ? input.vel : 0.0f;
    }
    if (mode == ControlMode::MIT) {
        resolved.effort = std::isfinite(input.effort) ? input.effort : 0.0f;
    }
    return true;
}

}  // namespace

bool ParallelWaistCommandTracker::resolve(
    const ParallelWaistAxisCommand& roll_input,
    const ParallelWaistAxisCommand& pitch_input,
    ParallelWaistAxisCommand& roll_resolved,
    ParallelWaistAxisCommand& pitch_resolved,
    std::string* error) const
{
    return resolveForMode(
        roll_input, pitch_input, ControlMode::POS,
        roll_resolved, pitch_resolved, error);
}

bool ParallelWaistCommandTracker::resolveForMode(
    const ParallelWaistAxisCommand& first_input,
    const ParallelWaistAxisCommand& second_input,
    ControlMode mode,
    ParallelWaistAxisCommand& first_resolved,
    ParallelWaistAxisCommand& second_resolved,
    std::string* error) const
{
    if (mode != ControlMode::POS && mode != ControlMode::VEL &&
        mode != ControlMode::TOR && mode != ControlMode::MIT) {
        if (error) *error = "unsupported parallel control mode";
        return false;
    }
    if (!resolveAxis("first structural axis", first_input, last_roll_, mode,
                     first_resolved, error)) {
        return false;
    }
    return resolveAxis("second structural axis", second_input, last_pitch_, mode,
                       second_resolved, error);
}

void ParallelWaistCommandTracker::commit(
    const ParallelWaistAxisCommand& roll,
    const ParallelWaistAxisCommand& pitch)
{
    last_roll_ = roll;
    last_pitch_ = pitch;
}

void ParallelWaistCommandTracker::reset()
{
    last_roll_.reset();
    last_pitch_.reset();
}
