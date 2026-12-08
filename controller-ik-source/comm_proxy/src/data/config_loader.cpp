#define MORPHILOG_MODULE "config_loader"

#include "data/config_loader.h"
#include "data/unified_motor_state.h"
#include <morphilog.h>

#include <array>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <yaml-cpp/yaml.h>

namespace {

struct DataCollectionJointTarget {
    const char* joint_name;
    const char* ros_joint_name;
    const char* collect_key;
    const char* position_key;
    DataCollectionJointConfig DataCollectionJointConfigSet::*config_member;
};

constexpr std::array<DataCollectionJointTarget, 5> kDataCollectionJointTargets{{
    {"waist1", "Waist1_Joint", "waist1_collect", "waist1", &DataCollectionJointConfigSet::waist1},
    {"waist2", "Waist2_Joint", "waist2_collect", "waist2", &DataCollectionJointConfigSet::waist2},
    {"waist3", "Waist3_Joint", "waist3_collect", "waist3", &DataCollectionJointConfigSet::waist3},
    {"head1", "Head1_Joint", "head1_collect", "head1", &DataCollectionJointConfigSet::head1},
    {"head2", "Head2_Joint", "head2_collect", "head2", &DataCollectionJointConfigSet::head2},
}};

constexpr std::array<const char*, 6> kStartupMotorDebugGroups{{
    "none",
    "leftarm",
    "rightarm",
    "chassis",
    "waist",
    "head",
}};

bool hasConfiguredValue(const YAML::Node& node, const char* key)
{
    return node[key] && !node[key].IsNull();
}

bool parseYesNo(const YAML::Node& node, const char* key, bool& value)
{
    if (!hasConfiguredValue(node, key)) {
        return true;
    }
    std::string text;
    try {
        text = node[key].as<std::string>();
    } catch (const YAML::Exception&) {
        LOG_ERROR("comm_proxy.%s must be y or n", key);
        return false;
    }
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (text == "y" || text == "yes" || text == "true" || text == "1") {
        value = true;
        return true;
    }
    if (text == "n" || text == "no" || text == "false" || text == "0") {
        value = false;
        return true;
    }
    LOG_ERROR("comm_proxy.%s must be y or n, got %s", key, text.c_str());
    return false;
}

bool loadWaistJointMappingConfig(
    const YAML::Node& comm_proxy,
    CommProxyRuntimeConfig& runtime_config)
{
    auto& mapping = runtime_config.waist_joint_mapping;
    if (hasConfiguredValue(comm_proxy, "waist_motor_order")) {
        const YAML::Node order = comm_proxy["waist_motor_order"];
        if (!order.IsSequence() || order.size() != 3U) {
            LOG_ERROR("comm_proxy.waist_motor_order must contain exactly three joint names");
            return false;
        }
        mapping.motor_order.clear();
        for (const auto& joint : order) {
            mapping.motor_order.push_back(joint.as<std::string>());
        }
    }
    if (hasConfiguredValue(comm_proxy, "waist_body_order")) {
        const YAML::Node order = comm_proxy["waist_body_order"];
        if (!order.IsSequence() || order.size() != 3U) {
            LOG_ERROR("comm_proxy.waist_body_order must contain exactly three joint names");
            return false;
        }
        mapping.body_order.clear();
        for (const auto& joint : order) {
            mapping.body_order.push_back(joint.as<std::string>());
        }
    }
    if (hasConfiguredValue(comm_proxy, "waist_yaw_joint")) {
        mapping.yaw_joint = comm_proxy["waist_yaw_joint"].as<std::string>();
    }
    if (hasConfiguredValue(comm_proxy, "waist_pitch_joint")) {
        mapping.pitch_joint = comm_proxy["waist_pitch_joint"].as<std::string>();
    }
    if (hasConfiguredValue(comm_proxy, "waist_roll_joint")) {
        mapping.roll_joint = comm_proxy["waist_roll_joint"].as<std::string>();
    }

    const std::unordered_set<std::string> body_joints(
        mapping.body_order.begin(), mapping.body_order.end());
    const std::unordered_set<std::string> motor_joints(
        mapping.motor_order.begin(), mapping.motor_order.end());
    if (motor_joints.size() != mapping.motor_order.size()) {
        LOG_ERROR("comm_proxy.waist_motor_order contains duplicate joint names");
        return false;
    }
    if (body_joints.size() != mapping.body_order.size()) {
        LOG_ERROR("comm_proxy.waist_body_order contains duplicate joint names");
        return false;
    }
    const std::unordered_set<std::string> role_joints{
        mapping.yaw_joint, mapping.pitch_joint, mapping.roll_joint};
    if (motor_joints != body_joints) {
        LOG_ERROR("waist_motor_order and waist_body_order must contain the same joints");
        return false;
    }
    if (role_joints.size() != 3U || body_joints != role_joints) {
        LOG_ERROR(
            "waist_body_order must contain waist_yaw_joint, waist_pitch_joint, and waist_roll_joint exactly once");
        return false;
    }
    return true;
}

bool loadParallelMechanismsConfig(
    const YAML::Node& comm_proxy,
    CommProxyRuntimeConfig& runtime_config)
{
    runtime_config.parallel_mechanisms.clear();

    const YAML::Node mechanisms = comm_proxy["parallel_mechanisms"];
    if (!mechanisms || mechanisms.IsNull()) return true;
    if (!mechanisms.IsMap()) {
        LOG_ERROR("comm_proxy.parallel_mechanisms must be a map keyed by mechanism name");
        return false;
    }
    for (const auto& entry : mechanisms) {
        const std::string name = entry.first.as<std::string>();
        const YAML::Node definition = entry.second;
        if (name.empty() || !definition.IsMap()) {
            LOG_ERROR("parallel_mechanisms entries need a nonempty name and map value");
            return false;
        }
        bool enabled = true;
        if (!parseYesNo(definition, "enabled", enabled)) {
            LOG_ERROR("parallel_mechanisms.%s.enabled must be y or n", name.c_str());
            return false;
        }
        const YAML::Node structural = definition["structural_joints"];
        const YAML::Node actuators = definition["actuator_joints"];
        const YAML::Node geometry = definition["geometry"];
        if (!structural.IsSequence() || structural.size() != 2U ||
            !actuators.IsSequence() || actuators.size() != 2U ||
            !geometry.IsMap()) {
            LOG_ERROR("parallel_mechanisms.%s requires two structural_joints, two actuator_joints, and geometry", name.c_str());
            return false;
        }
        ParallelMechanismConfig config;
        config.name = name;
        if (hasConfiguredValue(definition, "role")) {
            const std::string role = definition["role"].as<std::string>();
            if (role == "waist") {
                config.waist_role = true;
            } else if (role != "generic") {
                LOG_ERROR(
                    "parallel_mechanisms.%s.role must be 'generic' or 'waist'",
                    name.c_str());
                return false;
            }
        }
        for (std::size_t i = 0; i < 2; ++i) {
            config.structural_joints[i] = structural[i].as<std::string>();
            config.actuator_joints[i] = actuators[i].as<std::string>();
        }
        if (config.structural_joints[0].empty() || config.structural_joints[1].empty() ||
            config.actuator_joints[0].empty() || config.actuator_joints[1].empty() ||
            config.structural_joints[0] == config.structural_joints[1] ||
            config.actuator_joints[0] == config.actuator_joints[1]) {
            LOG_ERROR("parallel_mechanisms.%s joint names must be nonempty and distinct", name.c_str());
            return false;
        }
        if (!enabled) continue;
        if (config.waist_role) {
            const std::array<std::string, 2> expected{
                runtime_config.waist_joint_mapping.roll_joint,
                runtime_config.waist_joint_mapping.pitch_joint};
            if (config.structural_joints != expected || config.actuator_joints != expected) {
                LOG_ERROR(
                    "parallel_mechanisms.%s with role waist must use configured [roll, pitch] joints",
                    name.c_str());
                return false;
            }
            const bool already_has_waist = std::any_of(
                runtime_config.parallel_mechanisms.begin(),
                runtime_config.parallel_mechanisms.end(),
                [](const ParallelMechanismConfig& item) { return item.waist_role; });
            if (already_has_waist) {
                LOG_ERROR("only one parallel mechanism may use role waist");
                return false;
            }
        }
        runtime_config.parallel_mechanisms.push_back(std::move(config));
    }
    return true;
}

bool loadStartupMotorDebugGroup(
    const YAML::Node& comm_proxy,
    CommProxyRuntimeConfig& runtime_config,
    std::string& configured_group)
{
    if (!hasConfiguredValue(comm_proxy, "startup_motor_debug_group")) {
        return true;
    }

    configured_group = comm_proxy["startup_motor_debug_group"].as<std::string>();
    const auto it = std::find(
        kStartupMotorDebugGroups.begin(),
        kStartupMotorDebugGroups.end(),
        configured_group);
    if (it == kStartupMotorDebugGroups.end()) {
        LOG_ERROR(
            "comm_proxy.startup_motor_debug_group must be one of none, leftarm, rightarm, chassis, waist, head, got %s",
            configured_group.c_str());
        return false;
    }

    runtime_config.startup_motor_debug_group = configured_group;
    return true;
}

bool loadSpiDev(const YAML::Node& comm_proxy, CommProxyRuntimeConfig& runtime_config, std::string& configured_spidev)
{
    if (!hasConfiguredValue(comm_proxy, "spidev")) {
        return true;
    }

    configured_spidev = comm_proxy["spidev"].as<std::string>();
    if (configured_spidev.empty()) {
        LOG_ERROR("comm_proxy.spidev must not be empty");
        return false;
    }

    const std::string configured_spi_path = normalizeSpiDevicePath(configured_spidev);
    if (configured_spi_path != kDefaultSpiDevicePath) {
        runtime_config.spidev = configured_spidev;
        runtime_config.spi_device_path = configured_spi_path;
    }
    return true;
}

bool loadBodyErrBadSofTimeout(
    const YAML::Node& comm_proxy,
    CommProxyRuntimeConfig& runtime_config,
    std::string& configured_body_err_bad_sof_timeout_ms)
{
    if (!hasConfiguredValue(comm_proxy, "body_err_bad_sof_timeout_ms")) {
        return true;
    }

    const int configured_timeout_ms = comm_proxy["body_err_bad_sof_timeout_ms"].as<int>();
    configured_body_err_bad_sof_timeout_ms = std::to_string(configured_timeout_ms);
    if (configured_timeout_ms <= 0) {
        LOG_ERROR("comm_proxy.body_err_bad_sof_timeout_ms must be > 0, got %d", configured_timeout_ms);
        return false;
    }

    runtime_config.body_err_bad_sof_timeout_ms = configured_timeout_ms;
    return true;
}

bool loadPositiveFloat(
    const YAML::Node& comm_proxy,
    const char* key,
    std::optional<float>& destination,
    std::string& configured_value)
{
    if (!hasConfiguredValue(comm_proxy, key)) {
        return true;
    }

    const float value = comm_proxy[key].as<float>();
    configured_value = std::to_string(value);
    if (!std::isfinite(value) || value <= 0.0f) {
        LOG_ERROR("comm_proxy.%s must be a finite value > 0, got %.6f", key, value);
        return false;
    }

    destination = value;
    return true;
}

bool loadPositiveFloatValue(const YAML::Node& comm_proxy, const char* key, float& destination, std::string& configured_value)
{
    if (!hasConfiguredValue(comm_proxy, key)) {
        return true;
    }

    const float value = comm_proxy[key].as<float>();
    configured_value = std::to_string(value);
    if (!std::isfinite(value) || value <= 0.0f) {
        LOG_ERROR("comm_proxy.%s must be a finite value > 0, got %.6f", key, value);
        return false;
    }

    destination = value;
    return true;
}

bool loadNonNegativeFloatValue(const YAML::Node& comm_proxy, const char* key, float& destination, std::string& configured_value)
{
    if (!hasConfiguredValue(comm_proxy, key)) {
        return true;
    }

    const float value = comm_proxy[key].as<float>();
    configured_value = std::to_string(value);
    if (!std::isfinite(value) || value < 0.0f) {
        LOG_ERROR("comm_proxy.%s must be a finite value >= 0, got %.6f", key, value);
        return false;
    }

    destination = value;
    return true;
}

const char* gripperCommandModeName(GripperCommandMode mode)
{
    switch (mode) {
        case GripperCommandMode::Direct: return "direct";
        case GripperCommandMode::Fixed: return "fixed";
    }
    return "unknown";
}

bool parseGripperCommandMode(const YAML::Node& comm_proxy, GripperCommandConfig& config, std::string& configured_mode)
{
    if (!hasConfiguredValue(comm_proxy, "gripper_command_mode")) {
        return true;
    }

    configured_mode = comm_proxy["gripper_command_mode"].as<std::string>();
    std::string normalized_mode = configured_mode;
    std::transform(normalized_mode.begin(), normalized_mode.end(), normalized_mode.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });

    if (normalized_mode == "direct") {
        config.mode = GripperCommandMode::Direct;
        return true;
    }
    if (normalized_mode == "fixed") {
        config.mode = GripperCommandMode::Fixed;
        return true;
    }

    LOG_ERROR("comm_proxy.gripper_command_mode must be 'direct' or 'fixed', got %s", configured_mode.c_str());
    return false;
}

bool loadGripperCommandConfig(
    const YAML::Node& comm_proxy,
    CommProxyRuntimeConfig& runtime_config,
    std::string& configured_gripper_command_mode,
    std::string& configured_gripper_fixed_velocity,
    std::string& configured_gripper_fixed_effort)
{
    if (!parseGripperCommandMode(comm_proxy, runtime_config.gripper_command, configured_gripper_command_mode)) {
        return false;
    }
    if (!loadPositiveFloatValue(
            comm_proxy,
            "gripper_fixed_velocity",
            runtime_config.gripper_command.fixed_velocity,
            configured_gripper_fixed_velocity)) {
        return false;
    }
    if (!loadNonNegativeFloatValue(
            comm_proxy,
            "gripper_fixed_effort",
            runtime_config.gripper_command.fixed_effort,
            configured_gripper_fixed_effort)) {
        return false;
    }
    return true;
}

bool parseCollectSwitch(const YAML::Node& comm_proxy, const char* key, bool& enabled)
{
    const std::string configured_value = comm_proxy[key].as<std::string>();
    if ((configured_value != "y") && (configured_value != "n")) {
        LOG_ERROR("comm_proxy.%s must be 'y' or 'n', got %s", key, configured_value.c_str());
        return false;
    }

    enabled = configured_value == "y";
    return true;
}

bool loadSingleDataCollectionJoint(
    const YAML::Node& comm_proxy,
    const DataCollectionJointTarget& target,
    CommProxyRuntimeConfig& runtime_config)
{
    auto& joint_config = runtime_config.data_collection_joints.*(target.config_member);

    if (hasConfiguredValue(comm_proxy, target.collect_key)) {
        if (!parseCollectSwitch(comm_proxy, target.collect_key, joint_config.enabled)) {
            return false;
        }
    }

    const bool has_position = hasConfiguredValue(comm_proxy, target.position_key);
    if (joint_config.enabled && !has_position) {
        LOG_ERROR("comm_proxy.%s is required when comm_proxy.%s is 'y'", target.position_key, target.collect_key);
        return false;
    }

    if (has_position) {
        joint_config.position = comm_proxy[target.position_key].as<float>();
        if (!std::isfinite(joint_config.position)) {
            LOG_ERROR("comm_proxy.%s must be a finite float", target.position_key);
            return false;
        }
    }
    return true;
}

bool loadDataCollectionJointConfigs(const YAML::Node& comm_proxy, CommProxyRuntimeConfig& runtime_config)
{
    for (const auto& target : kDataCollectionJointTargets) {
        if (!loadSingleDataCollectionJoint(comm_proxy, target, runtime_config)) {
            return false;
        }
    }
    for (const auto& entry : {
             std::make_pair("head1_effort_source", &runtime_config.data_collection_joints.head1),
             std::make_pair("head2_effort_source", &runtime_config.data_collection_joints.head2)}) {
        entry.second->effort_source = HeadEffortSource::BodyCommand;
        if (!comm_proxy[entry.first].IsDefined()) continue;
        const auto value = comm_proxy[entry.first].as<std::string>();
        if (value == "config") entry.second->effort_source = HeadEffortSource::Config;
        else if (value != "body_cmd") {
            LOG_ERROR("comm_proxy.%s must be body_cmd or config", entry.first);
            return false;
        }
    }
    return true;
}

void logRuntimeConfigSummary(
    const CommProxyRuntimeConfig& runtime_config,
    const std::string& configured_spidev,
    const std::string& configured_body_err_bad_sof_timeout_ms,
    const std::string& configured_body_command_prediction_period_seconds,
    const std::string& configured_waist1_prediction_period_seconds,
    const std::string& configured_startup_motor_debug_group,
    const std::string& configured_gripper_command_mode,
    const std::string& configured_gripper_fixed_velocity,
    const std::string& configured_gripper_fixed_effort)
{
    LOG_INFO("SPI device default=%s config=%s resolved=%s",
             kDefaultSpiDevValue,
             configured_spidev.c_str(),
             runtime_config.spi_device_path.c_str());
    LOG_INFO("body_err_bad_sof_timeout_ms default=%d config=%s resolved=%d",
             kDefaultBodyErrBadSofTimeoutMs,
             configured_body_err_bad_sof_timeout_ms.c_str(),
             runtime_config.body_err_bad_sof_timeout_ms);
    LOG_INFO("body_command_prediction_period_seconds config=%s",
             configured_body_command_prediction_period_seconds.c_str());
    LOG_INFO("waist1_prediction_period_seconds config=%s",
             configured_waist1_prediction_period_seconds.c_str());
    LOG_INFO("startup_motor_debug_group default=none config=%s resolved=%s",
             configured_startup_motor_debug_group.c_str(),
             runtime_config.startup_motor_debug_group.c_str());
    LOG_INFO("gripper_command_mode default=direct config=%s resolved=%s",
             configured_gripper_command_mode.c_str(),
             gripperCommandModeName(runtime_config.gripper_command.mode));
    LOG_INFO("gripper_fixed_velocity default=90 config=%s resolved=%.6f",
             configured_gripper_fixed_velocity.c_str(),
             runtime_config.gripper_command.fixed_velocity);
    LOG_INFO("gripper_fixed_effort default=0.5 config=%s resolved=%.6f",
             configured_gripper_fixed_effort.c_str(),
             runtime_config.gripper_command.fixed_effort);
    const auto& waist = runtime_config.waist_joint_mapping;
    const bool has_parallel_waist = std::any_of(
        runtime_config.parallel_mechanisms.begin(),
        runtime_config.parallel_mechanisms.end(),
        [](const ParallelMechanismConfig& item) { return item.waist_role; });
    LOG_INFO(
        "waist mapping motor_order=[%s,%s,%s] body_order=[%s,%s,%s] yaw=%s pitch=%s roll=%s parallel=%s",
        waist.motor_order[0].c_str(), waist.motor_order[1].c_str(), waist.motor_order[2].c_str(),
        waist.body_order[0].c_str(), waist.body_order[1].c_str(), waist.body_order[2].c_str(),
        waist.yaw_joint.c_str(), waist.pitch_joint.c_str(), waist.roll_joint.c_str(),
        has_parallel_waist ? "enabled" : "disabled");

    for (const auto& target : kDataCollectionJointTargets) {
        const auto& joint_config = runtime_config.data_collection_joints.*(target.config_member);
        if (std::isfinite(joint_config.position)) {
            LOG_INFO("%s resolved collect=%s position=%.6f",
                     target.joint_name,
                     joint_config.enabled ? "y" : "n",
                     joint_config.position);
            continue;
        }

        LOG_INFO("%s resolved collect=%s position=<unset>",
                 target.joint_name,
                 joint_config.enabled ? "y" : "n");
    }
}

}  // namespace

bool validateDataCollectionMotorConfigs(
    const UnifiedMotorState& motors,
    const DataCollectionJointConfigSet& collection)
{
    for (const auto& target : kDataCollectionJointTargets) {
        const auto& joint = collection.*(target.config_member);
        const bool override_effort = !joint.enabled && joint.effort_source == HeadEffortSource::Config;
        if (!joint.enabled && !override_effort) continue;
        const auto* motor = motors.getMotorState(target.ros_joint_name);
        if (override_effort && (!motor || motor->motor_type != "DaMiao" || motor->mode_id != ControlMode::PVT)) {
            LOG_ERROR("%s effort_source=config requires a DaMiao PVT motor when collect=n", target.ros_joint_name);
            return false;
        }
        if (!motor || motor->motor_type != "DaMiao" || motor->mode_id != ControlMode::PVT) continue;
        // The DaMiao PVT wire format carries a speed magnitude and I/Imax.
        if (joint.enabled &&
            (!std::isfinite(motor->vel_limit) || motor->vel_limit <= 0.0f || motor->vel_limit > 100.0f)) {
            LOG_ERROR("%s PVT collection requires vel_limit in (0,100] rad/s", target.ros_joint_name);
            return false;
        }
        if (!std::isfinite(motor->current_limit) || motor->current_limit < 0.0f ||
            !std::isfinite(motor->pvt_max_current) || motor->pvt_max_current <= 0.0f ||
            motor->current_limit > motor->pvt_max_current) {
            LOG_ERROR(
                "%s configured PVT effort requires positive pvt_max_current (A), "
                "and current_limit in [0,pvt_max_current] (A)", target.ros_joint_name);
            return false;
        }
    }
    return true;
}

std::string normalizeSpiDevicePath(const std::string &spidev)
{
    if (spidev.empty()) {
        return kDefaultSpiDevicePath;
    }
    if (spidev.rfind("/dev/spidev", 0) == 0) {
        return spidev;
    }
    return std::string("/dev/spidev") + spidev;
}

bool loadCommProxyRuntimeConfig(
    const YAML::Node& root_config,
    const std::string& config_source,
    CommProxyRuntimeConfig& runtime_config)
{
    try {
        const YAML::Node comm_proxy_node = root_config["comm_proxy"];
        if (!comm_proxy_node || !comm_proxy_node.IsMap()) {
            LOG_ERROR("Missing comm_proxy node in %s", config_source.c_str());
            return false;
        }

        const YAML::Node ros_parameters = comm_proxy_node["ros__parameters"];
        if (!ros_parameters || !ros_parameters.IsMap()) {
            LOG_ERROR("Missing comm_proxy.ros__parameters in %s", config_source.c_str());
            return false;
        }

        const YAML::Node comm_proxy = ros_parameters["comm_proxy"];

        runtime_config.state_rate_hz = ros_parameters["state_rate_hz"]
            ? ros_parameters["state_rate_hz"].as<double>() : kDefaultStateRateHz;
        if (!std::isfinite(runtime_config.state_rate_hz) ||
            runtime_config.state_rate_hz < 1.0 || runtime_config.state_rate_hz > 1000.0) {
            LOG_ERROR("state_rate_hz must be finite and between 1 and 1000 Hz");
            return false;
        }

        runtime_config.waist_joint_mapping = WaistJointMappingConfig{};
        runtime_config.parallel_mechanisms.clear();

        std::string configured_spidev = "<unset>";
        std::string configured_body_err_bad_sof_timeout_ms = "<unset>";
        std::string configured_body_command_prediction_period_seconds = "<unset>";
        std::string configured_waist1_prediction_period_seconds = "<unset>";
        std::string configured_startup_motor_debug_group = "<unset>";
        std::string configured_gripper_command_mode = "<unset>";
        std::string configured_gripper_fixed_velocity = "<unset>";
        std::string configured_gripper_fixed_effort = "<unset>";

        if (comm_proxy) {
            const auto operations = comm_proxy["motor_operation"];
            if (operations) {
                auto& settings = runtime_config.motor_operation;
                if (operations["enabled"]) settings.enabled = operations["enabled"].as<bool>();
                if (operations["transfer_timeout_ms"]) settings.transfer_timeout_ms = operations["transfer_timeout_ms"].as<int>();
                if (operations["set_zero_max_velocity"]) settings.set_zero_max_velocity = operations["set_zero_max_velocity"].as<double>();
                if (operations["set_zero_max_linear_velocity"]) settings.set_zero_max_linear_velocity = operations["set_zero_max_linear_velocity"].as<double>();
                if (!std::isfinite(settings.set_zero_max_linear_velocity) || settings.set_zero_max_linear_velocity <= 0 ||
                    !std::isfinite(settings.set_zero_max_velocity) || settings.set_zero_max_velocity <= 0 ||
                    settings.transfer_timeout_ms <= 0) {
                    LOG_ERROR("motor_operation requires positive timeouts and finite positive zero velocity thresholds");
                    return false;
                }
            }
            if (!loadWaistJointMappingConfig(comm_proxy, runtime_config)) return false;
            if (!loadParallelMechanismsConfig(comm_proxy, runtime_config)) return false;
            if (!loadSpiDev(comm_proxy, runtime_config, configured_spidev)) return false;
            if (!loadBodyErrBadSofTimeout(comm_proxy, runtime_config, configured_body_err_bad_sof_timeout_ms)) return false;
            if (!loadStartupMotorDebugGroup(
                    comm_proxy,
                    runtime_config,
                    configured_startup_motor_debug_group)) {
                return false;
            }
            if (!loadGripperCommandConfig(
                    comm_proxy,
                    runtime_config,
                    configured_gripper_command_mode,
                    configured_gripper_fixed_velocity,
                    configured_gripper_fixed_effort)) {
                return false;
            }
            if (!loadPositiveFloat(
                    comm_proxy,
                    "body_command_prediction_period_seconds",
                    runtime_config.position_limit_prediction.body_command_period_seconds,
                    configured_body_command_prediction_period_seconds)) {
                return false;
            }
            if (!loadPositiveFloat(
                    comm_proxy,
                    "waist1_prediction_period_seconds",
                    runtime_config.position_limit_prediction.waist1_period_seconds,
                    configured_waist1_prediction_period_seconds)) {
                return false;
            }
            if (!loadDataCollectionJointConfigs(comm_proxy, runtime_config)) return false;
        }

        logRuntimeConfigSummary(
            runtime_config,
            configured_spidev,
            configured_body_err_bad_sof_timeout_ms,
            configured_body_command_prediction_period_seconds,
            configured_waist1_prediction_period_seconds,
            configured_startup_motor_debug_group,
            configured_gripper_command_mode,
            configured_gripper_fixed_velocity,
            configured_gripper_fixed_effort);
        return true;
    } catch (const YAML::Exception &e) {
        LOG_ERROR("Failed to load comm_proxy runtime config from %s: %s", config_source.c_str(), e.what());
        return false;
    } catch (const std::exception &e) {
        LOG_ERROR("Exception while reading comm_proxy runtime config from %s: %s", config_source.c_str(), e.what());
        return false;
    }
}
