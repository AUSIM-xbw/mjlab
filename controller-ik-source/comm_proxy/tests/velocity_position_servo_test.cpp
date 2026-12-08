#include "data/velocity_position_servo.h"

#include <cmath>
#include <iostream>
#include <limits>

namespace {

bool nearlyEqual(float lhs, float rhs)
{
    return std::abs(lhs - rhs) < 1.0e-6f;
}

int fail(const char* message)
{
    std::cerr << "velocity position servo test failed: " << message << '\n';
    return 1;
}

}  // namespace

int main()
{
    const float command = computeVelocityPositionServoCommand(
        1.0f, 0.0f, 0.5f, 0.2f, 2.0f, 0.5f, 2.0f, 0.001f, false);
    if (!nearlyEqual(command, 0.9f)) {
        return fail("PD command does not match expected value");
    }

    const float clipped = computeVelocityPositionServoCommand(
        2.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.3f, 0.001f, false);
    if (!nearlyEqual(clipped, 0.3f)) {
        return fail("velocity limit was not applied");
    }

    const float deadband_hold = computeVelocityPositionServoCommand(
        1.0005f, 0.0f, 1.0f, -0.1f, 2.0f, 0.5f, 1.0f, 0.001f, true);
    if (!nearlyEqual(deadband_hold, 0.0f)) {
        return fail("stable target inside deadband must command zero velocity");
    }

    const float moving_target = computeVelocityPositionServoCommand(
        1.0005f, 0.0f, 1.0f, 0.0f, 2.0f, 0.0f, 1.0f, 0.001f, false);
    if (!(moving_target > 0.0f)) {
        return fail("changing target must not be suppressed by the static deadband");
    }

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float invalid_feedback = computeVelocityPositionServoCommand(
        1.0f, 0.0f, nan, nan, 2.0f, 0.5f, 1.0f, 0.001f, false);
    if (!nearlyEqual(invalid_feedback, 0.0f)) {
        return fail("invalid feedback must command zero velocity");
    }

    std::cout << "velocity position servo test passed\n";
    return 0;
}
