#pragma once

#include "data/motor_models.h"

#include <optional>
#include <string>

struct ParallelWaistAxisCommand
{
    float pos = 0.0f;
    float vel = 0.0f;
    float effort = 0.0f;
};

class ParallelWaistCommandTracker
{
public:
    bool resolve(
        const ParallelWaistAxisCommand& roll_input,
        const ParallelWaistAxisCommand& pitch_input,
        ParallelWaistAxisCommand& roll_resolved,
        ParallelWaistAxisCommand& pitch_resolved,
        std::string* error = nullptr) const;

    bool resolveForMode(
        const ParallelWaistAxisCommand& first_input,
        const ParallelWaistAxisCommand& second_input,
        ControlMode mode,
        ParallelWaistAxisCommand& first_resolved,
        ParallelWaistAxisCommand& second_resolved,
        std::string* error = nullptr) const;

    void commit(
        const ParallelWaistAxisCommand& roll,
        const ParallelWaistAxisCommand& pitch);
    void reset();

private:
    std::optional<ParallelWaistAxisCommand> last_roll_;
    std::optional<ParallelWaistAxisCommand> last_pitch_;
};
