#pragma once

float computeVelocityPositionServoCommand(
    float target_position,
    float target_velocity,
    float current_position,
    float current_velocity,
    float kp,
    float kd,
    float velocity_limit,
    float position_deadband,
    bool target_stable);
