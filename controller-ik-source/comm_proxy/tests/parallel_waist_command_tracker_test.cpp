#include "kinematics/parallel_waist_command_tracker.h"

#include <iostream>
#include <limits>
#include <string>

namespace {

bool sameCommand(const ParallelWaistAxisCommand& lhs, const ParallelWaistAxisCommand& rhs)
{
    return lhs.pos == rhs.pos && lhs.vel == rhs.vel && lhs.effort == rhs.effort;
}

int fail(const char* message)
{
    std::cerr << "parallel waist command tracker test failed: " << message << '\n';
    return 1;
}

}  // namespace

int main()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    ParallelWaistCommandTracker tracker;
    ParallelWaistAxisCommand roll_resolved;
    ParallelWaistAxisCommand pitch_resolved;
    std::string error;

    if (tracker.resolve({nan, 0.0f, 0.0f}, {0.2f, 0.0f, 0.0f},
                        roll_resolved, pitch_resolved, &error)) {
        return fail("hold without a previously accepted target must fail");
    }

    const ParallelWaistAxisCommand first_roll{0.1f, 0.2f, 0.3f};
    const ParallelWaistAxisCommand first_pitch{0.4f, 0.5f, 0.6f};
    if (!tracker.resolve(first_roll, first_pitch, roll_resolved, pitch_resolved, &error)) {
        return fail("first finite target must resolve");
    }
    tracker.commit(roll_resolved, pitch_resolved);

    const ParallelWaistAxisCommand next_pitch{0.7f, 0.8f, 0.9f};
    if (!tracker.resolve({nan, nan, nan}, next_pitch,
                         roll_resolved, pitch_resolved, &error)) {
        return fail("roll hold with a cached target must resolve");
    }
    if (!sameCommand(roll_resolved, {first_roll.pos, 0.0f, 0.0f}) ||
        !sameCommand(pitch_resolved, {next_pitch.pos, 0.0f, 0.0f})) {
        return fail("single-axis hold must retain roll and update pitch");
    }
    tracker.commit(roll_resolved, pitch_resolved);

    const ParallelWaistAxisCommand next_roll{-0.1f, -0.2f, -0.3f};
    if (!tracker.resolve(next_roll, {0.9f, nan, 1.1f},
                         roll_resolved, pitch_resolved, &error)) {
        return fail("pitch hold with a cached target must resolve");
    }
    if (!sameCommand(roll_resolved, {next_roll.pos, 0.0f, 0.0f}) ||
        !sameCommand(pitch_resolved, {0.9f, 0.0f, 0.0f})) {
        return fail("only position NaN may request hold; velocity/effort are ignored");
    }

    tracker.reset();
    if (tracker.resolve({nan, 0.0f, 0.0f}, {nan, 0.0f, 0.0f},
                        roll_resolved, pitch_resolved, &error)) {
        return fail("hold after a safety reset must require a new finite target");
    }

    const float inf = std::numeric_limits<float>::infinity();
    if (tracker.resolve({inf, 0.0f, 0.0f}, next_pitch,
                        roll_resolved, pitch_resolved, &error)) {
        return fail("infinite structural position must be rejected");
    }

    ParallelWaistCommandTracker velocity_tracker;
    if (!velocity_tracker.resolveForMode(
            {0.1f, 0.2f, nan}, {0.3f, -0.4f, nan}, ControlMode::VEL,
            roll_resolved, pitch_resolved, &error) ||
        !sameCommand(roll_resolved, {0.1f, 0.2f, 0.0f}) ||
        !sameCommand(pitch_resolved, {0.3f, -0.4f, 0.0f})) {
        return fail("velocity mode must retain structural position and velocity");
    }

    ParallelWaistCommandTracker torque_tracker;
    if (!torque_tracker.resolveForMode(
            {nan, nan, 2.0f}, {nan, nan, -3.0f}, ControlMode::TOR,
            roll_resolved, pitch_resolved, &error) ||
        !sameCommand(roll_resolved, {0.0f, 0.0f, 2.0f}) ||
        !sameCommand(pitch_resolved, {0.0f, 0.0f, -3.0f})) {
        return fail("torque mode must accept effort without command position");
    }
    if (torque_tracker.resolveForMode(
            {0.0f, 0.0f, nan}, {0.0f, 0.0f, 1.0f}, ControlMode::TOR,
            roll_resolved, pitch_resolved, &error)) {
        return fail("torque mode must reject missing effort");
    }

    ParallelWaistCommandTracker mit_tracker;
    if (!mit_tracker.resolveForMode(
            {0.1f, 0.2f, 1.2f}, {0.3f, -0.4f, -2.3f}, ControlMode::MIT,
            roll_resolved, pitch_resolved, &error) ||
        !sameCommand(roll_resolved, {0.1f, 0.2f, 1.2f}) ||
        !sameCommand(pitch_resolved, {0.3f, -0.4f, -2.3f})) {
        return fail("MIT mode must retain position, velocity and feedforward effort");
    }
    mit_tracker.commit(roll_resolved, pitch_resolved);
    if (!mit_tracker.resolveForMode(
            {nan, nan, nan}, {0.2f, 0.7f, 0.8f}, ControlMode::MIT,
            roll_resolved, pitch_resolved, &error) ||
        !sameCommand(roll_resolved, {0.1f, 0.0f, 0.0f}) ||
        !sameCommand(pitch_resolved, {0.2f, 0.7f, 0.8f})) {
        return fail("MIT hold must retain position and clear omitted feedforward");
    }
    for (int field = 0; field < 3; ++field) {
        ParallelWaistAxisCommand invalid{0.1f, 0.2f, 0.3f};
        if (field == 0) invalid.pos = inf;
        if (field == 1) invalid.vel = inf;
        if (field == 2) invalid.effort = inf;
        if (mit_tracker.resolveForMode(invalid, next_pitch, ControlMode::MIT,
                                     roll_resolved, pitch_resolved, &error)) {
            return fail("MIT must reject infinity in every target field");
        }
    }
    mit_tracker.reset();
    if (mit_tracker.resolveForMode({nan, nan, nan}, next_pitch, ControlMode::MIT,
                                  roll_resolved, pitch_resolved, &error)) {
        return fail("MIT hold after reset must require a new finite target");
    }

    std::cout << "parallel waist command tracker test passed\n";
    return 0;
}
