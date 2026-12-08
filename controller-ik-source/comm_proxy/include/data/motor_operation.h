#pragma once

#include "data/motor_models.h"
#include <chrono>
#include <optional>
#include <string>
#include <vector>

enum class MotorOperationType : uint8_t { SwitchMode = 1, SetPosLimit = 2, RestoreMode = 3, SetZero = 4 };
enum class MotorCommandSource { Body, Operation };
using MotorOperationTime = std::chrono::steady_clock::time_point;

struct MotorOperationRequest {
    MotorOperationType type{};  // Unset (0) is rejected as INVALID_TYPE.
    std::vector<std::string> joint_names;
    std::string mode;
    bool pos_limit_enabled = true;
};

struct MotorOperationStatus {
    std::string joint_name;
    bool override_active = false;
    MotorCommandSource source = MotorCommandSource::Body;
    ControlMode effective_mode = ControlMode::QUERY;
    bool pos_limit_enabled = false;
    std::string error_code;
};

struct MotorOperationResult {
    bool success = false;
    std::string error_code;
    std::string message;
    std::vector<MotorOperationStatus> joints;
    std::vector<std::string> blocked_joint_names;
};

// Private to CommandCache's lock. No independent copy of runtime policy in the ROS layer.
struct MotorOperationState {
    bool override_active = false;
    MotorCommandSource source = MotorCommandSource::Body;
    ControlMode mode = ControlMode::QUERY;
    ControlMode original_mode = ControlMode::QUERY;
    bool original_limit_enabled = false;
    bool limit_enabled = false;
    float hold_position = 0;
    bool hold_valid = false;
    std::string error_code;
};

std::optional<ControlMode> motorOperationMode(const std::string& name);
const char* motorOperationModeName(ControlMode mode);
const char* motorCommandSourceName(MotorCommandSource source);
