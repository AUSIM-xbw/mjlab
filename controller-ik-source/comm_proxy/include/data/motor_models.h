#pragma once

#include <cstdint>
#include <limits>

enum class ControlMode : uint8_t {
    PVT = 0,
    POS = 1,
    VEL = 2,
    TOR = 3,
    MIT = 4,
    QUERY = 0x09,
};

enum class MotorErrorCode : uint8_t {
    NoFault = 0x00,
    MotorDisabled = 0x01,
    MotorOverTemperature = 0x02,
    VoltageTooHigh = 0x03,
    VoltageTooLow = 0x04,
    CurrentTooHigh = 0x05,
    EncoderFault = 0x06,
    CommunicationLost = 0x07,
    OverloadFault = 0x08,
    PositionTrackingFault = 0x09,
    CalibrationOrStartupFault = 0x0A,
    BrakeOrDischargeFault = 0x0B,
    MotorDriverFault = 0x0C,
    SoftwareOrParameterFault = 0x0D,
    SpeedFeedbackOrStallFault = 0x0E,
    UnknownFault = 0xFE,
    InvalidOrTimeoutState = 0xFF,
};

inline bool isMotorErrorNoFault(uint8_t errcode)
{
    return errcode == static_cast<uint8_t>(MotorErrorCode::NoFault);
}

inline bool isMotorErrorInvalidOrTimeoutState(uint8_t errcode)
{
    return errcode == static_cast<uint8_t>(MotorErrorCode::InvalidOrTimeoutState);
}

inline bool isMotorErrorStateUnavailable(uint8_t errcode)
{
    return errcode == static_cast<uint8_t>(MotorErrorCode::CommunicationLost) ||
           errcode == static_cast<uint8_t>(MotorErrorCode::InvalidOrTimeoutState);
}

inline bool isMotorErrorFault(uint8_t errcode)
{
    return !isMotorErrorNoFault(errcode) && !isMotorErrorStateUnavailable(errcode);
}

inline const char* motorErrorCodeName(uint8_t errcode)
{
    switch (static_cast<MotorErrorCode>(errcode)) {
        case MotorErrorCode::NoFault: return "no_fault";
        case MotorErrorCode::MotorDisabled: return "motor_disabled";
        case MotorErrorCode::MotorOverTemperature: return "motor_over_temperature";
        case MotorErrorCode::VoltageTooHigh: return "voltage_too_high";
        case MotorErrorCode::VoltageTooLow: return "voltage_too_low";
        case MotorErrorCode::CurrentTooHigh: return "current_too_high";
        case MotorErrorCode::EncoderFault: return "encoder_fault";
        case MotorErrorCode::CommunicationLost: return "communication_lost";
        case MotorErrorCode::OverloadFault: return "overload_fault";
        case MotorErrorCode::PositionTrackingFault: return "position_tracking_fault";
        case MotorErrorCode::CalibrationOrStartupFault: return "calibration_or_startup_fault";
        case MotorErrorCode::BrakeOrDischargeFault: return "brake_or_discharge_fault";
        case MotorErrorCode::MotorDriverFault: return "motor_driver_fault";
        case MotorErrorCode::SoftwareOrParameterFault: return "software_or_parameter_fault";
        case MotorErrorCode::SpeedFeedbackOrStallFault: return "speed_feedback_or_stall_fault";
        case MotorErrorCode::UnknownFault: return "unknown_fault";
        case MotorErrorCode::InvalidOrTimeoutState: return "invalid_or_timeout_state";
        default: return "unmapped";
    }
}

struct MotorFeedbackSample
{
    uint8_t motor_id = 0;
    uint8_t errcode = 0;
    float pos = 0.0f;
    float vel = 0.0f;
    float tor = 0.0f;
    float temp = 0.0f;
};

struct MotorCommandModel
{
    uint8_t motor_id = 0;
    ControlMode mode = ControlMode::QUERY;
    float pos = 0.0f;
    float vel = 0.0f;
    float tor = 0.0f;
    float kp = 0.0f;
    float kd = 0.0f;
    float velocity_limit = 0.0f;
    float acceleration_limit = 0.0f;
    bool enabled = false;
    bool force_stop = false;
    bool physical_position = false; // Already converted from gripper ROS units.
    float gripper_ros_closed = std::numeric_limits<float>::quiet_NaN();
    float gripper_ros_open = std::numeric_limits<float>::quiet_NaN();
    float gripper_spi_closed = std::numeric_limits<float>::quiet_NaN();
    float gripper_spi_open = std::numeric_limits<float>::quiet_NaN();
};
