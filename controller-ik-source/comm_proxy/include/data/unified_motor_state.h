#pragma once

#include "data/motor_models.h"

#include <map>
#include <limits>
#include <string>
#include <vector>

namespace YAML {
class Node;
}

struct MotorState
{
    int motor_id = 0;
    float kt = 0.0f;
    float kp = 0.0f;
    float kd = 0.0f;
    // Per-joint MIT gains used only while MotorOperation switches into MIT.
    float calibration_kp = std::numeric_limits<float>::quiet_NaN();
    float calibration_kd = std::numeric_limits<float>::quiet_NaN();
    float limit_l = 0.0f;
    float limit_r = 0.0f;
    float vel_limit = 0.0f;
    float current_limit = std::numeric_limits<float>::quiet_NaN();  // A
    // DaMiao PVT I=1 reference in A; required only for PVT collection holds.
    float pvt_max_current = std::numeric_limits<float>::quiet_NaN();
    // Required to expose debug operations; missing protocol ranges fail closed.
    float operation_effort_limit = 0.0f;
    float zero_effort_limit = 0.0f;
    double position_resolution = 0;
    float protocol_position_min = std::numeric_limits<float>::quiet_NaN();
    float protocol_position_max = std::numeric_limits<float>::quiet_NaN();
    float calib_v = 0.0f;
    int reduction_ratio = 0;
    std::string location;
    std::string motor_type;
    std::string run_mode;
    ControlMode mode_id = ControlMode::QUERY;
    int current_turns = -1;
    bool invert_direction = false;  // Invert position/velocity sign in command and feedback paths
    float velocity_servo_kp = 0.0f;
    float velocity_servo_kd = 0.0f;
    float velocity_servo_position_deadband = 0.0f;
    float velocity_servo_target_delta_threshold = 0.0f;
    float velocity_servo_max_target_step = 0.0f;
    float velocity_servo_acceleration_limit = 0.0f;
    int online_timeout_ms = 200;
    float gripper_spi_closed = std::numeric_limits<float>::quiet_NaN();
    float gripper_spi_open = std::numeric_limits<float>::quiet_NaN();
};

class UnifiedMotorState
{
public:
    UnifiedMotorState() = default;
    ~UnifiedMotorState() = default;

    bool yaml_init(const YAML::Node& root_config, const std::vector<std::string>& attrs, const std::string& config_source);

    const MotorState* getMotorState(const std::string& joint_name) const;
    const std::vector<std::string>& getValidAttributes() const { return validAttrs_; }
    std::vector<std::string> getAllJointNames() const;
    bool hasMotor(const std::string& joint_name) const;
    bool hasChassisController() const { return chassis_configured_; }
    size_t getMotorCount() const { return motors_.size(); }
    const std::map<std::string, MotorState>& getAllMotors() const { return motors_; }

private:
    bool chassis_configured_ = false;
    std::map<std::string, MotorState> motors_;
    std::vector<std::string> validAttrs_;
};
