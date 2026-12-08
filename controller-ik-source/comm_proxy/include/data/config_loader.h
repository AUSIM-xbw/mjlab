/**
 * @file config_loader.h
 * @brief comm_proxy 运行时配置加载
 */

#ifndef CONFIG_LOADER_H
#define CONFIG_LOADER_H

#include <array>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace YAML {
class Node;
}

inline constexpr const char* kDefaultSpiDevValue = "4.0";
inline constexpr const char* kDefaultSpiDevicePath = "/dev/spidev4.0";
inline constexpr int kDefaultBodyErrBadSofTimeoutMs = 200;
inline constexpr double kDefaultStateRateHz = 200.0;
enum class HeadEffortSource { BodyCommand, Config };
struct DataCollectionJointConfig {
    bool enabled = false;
    float position = std::numeric_limits<float>::quiet_NaN();
    // Only Head1/Head2 use this setting, and only when collection is disabled.
    HeadEffortSource effort_source = HeadEffortSource::BodyCommand;
};

struct DataCollectionJointConfigSet {
    DataCollectionJointConfig waist1;
    DataCollectionJointConfig waist2;
    DataCollectionJointConfig waist3;
    DataCollectionJointConfig head1;
    DataCollectionJointConfig head2;
};

struct PositionLimitPredictionConfig {
    std::optional<float> body_command_period_seconds;
    std::optional<float> waist1_period_seconds;
};

enum class GripperCommandMode {
    Direct,
    Fixed,
};

struct GripperCommandConfig {
    GripperCommandMode mode = GripperCommandMode::Direct;
    float fixed_velocity = 90.0f;
    float fixed_effort = 0.5f;
};

struct WaistJointMappingConfig {
    // Backward-compatible defaults used by non-parallel waist configurations.
    std::vector<std::string> motor_order{
        "Waist1_Joint", "Waist2_Joint", "Waist3_Joint"};
    std::vector<std::string> body_order{
        "Waist1_Joint", "Waist2_Joint", "Waist3_Joint"};
    std::string yaw_joint = "Waist3_Joint";
    std::string pitch_joint = "Waist2_Joint";
    std::string roll_joint = "Waist1_Joint";
};

struct ParallelMechanismConfig {
    std::string name;
    std::array<std::string, 2> structural_joints;
    std::array<std::string, 2> actuator_joints;
    bool waist_role = false;
};

struct CommProxyRuntimeConfig {
    struct MotorOperationConfig {
        bool enabled = true;
        int transfer_timeout_ms = 1000;
        double set_zero_max_velocity = 0.02; // rad/s, measured physical motor speed
        double set_zero_max_linear_velocity = 0.0001; // m/s, DaYan cylinder
    } motor_operation;
    std::string spidev = kDefaultSpiDevValue;
    std::string spi_device_path = kDefaultSpiDevicePath;
    int body_err_bad_sof_timeout_ms = kDefaultBodyErrBadSofTimeoutMs;
    double state_rate_hz = kDefaultStateRateHz;
    std::string startup_motor_debug_group = "none";
    DataCollectionJointConfigSet data_collection_joints;
    PositionLimitPredictionConfig position_limit_prediction;
    GripperCommandConfig gripper_command;
    WaistJointMappingConfig waist_joint_mapping;
    std::vector<ParallelMechanismConfig> parallel_mechanisms;
};

std::string normalizeSpiDevicePath(const std::string &spidev);
class UnifiedMotorState;
bool validateDataCollectionMotorConfigs(
    const UnifiedMotorState& motors,
    const DataCollectionJointConfigSet& collection);
bool loadCommProxyRuntimeConfig(
    const YAML::Node& root_config,
    const std::string& config_source,
    CommProxyRuntimeConfig& runtime_config);

#endif  // CONFIG_LOADER_H
