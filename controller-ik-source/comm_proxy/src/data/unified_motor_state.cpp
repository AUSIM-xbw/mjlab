#define MORPHILOG_MODULE "unified_motor_state"

#include "data/unified_motor_state.h"

#include <morphilog.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

namespace {

std::string toUpperCopy(std::string value)
{
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    return value;
}

bool hasNodeValue(const YAML::Node& node, const char* key)
{
    return node[key] && !node[key].IsNull();
}

bool isEncosPositionMotor(const MotorState& state)
{
    return state.motor_type == "Encos" && state.mode_id == ControlMode::POS;
}

bool isEncosMotor(const MotorState& state)
{
    return state.motor_type == "Encos";
}

bool parseRunMode(const std::string& value, ControlMode& mode_id)
{
    const std::string upper = toUpperCopy(value);
    if (upper == "MIT") {
        mode_id = ControlMode::MIT;
        return true;
    }
    if (upper == "POSITION" || upper == "POS") {
        mode_id = ControlMode::POS;
        return true;
    }
    if (upper == "VELOCITY" || upper == "VEL") {
        mode_id = ControlMode::VEL;
        return true;
    }
    if (upper == "TORQUE" || upper == "TOR") {
        mode_id = ControlMode::TOR;
        return true;
    }
    if (upper == "DM_PVT" || upper == "PVT") {
        mode_id = ControlMode::PVT;
        return true;
    }
    if (upper == "QUERY") {
        mode_id = ControlMode::QUERY;
        return true;
    }
    return false;
}

bool hasRequiredAttribute(const YAML::Node& params, const std::string& attr)
{
    if (attr == "limit_l" || attr == "limit_r") {
        if (hasNodeValue(params, "limit_l") && hasNodeValue(params, "limit_r")) {
            return true;
        }
        if (params["pos_limit"] && params["pos_limit"].IsSequence() && params["pos_limit"].size() >= 2) {
            return !params["pos_limit"][0].IsNull() && !params["pos_limit"][1].IsNull();
        }
        return false;
    }
    if (attr == "kp") {
        return hasNodeValue(params, "kp") || hasNodeValue(params, "mit_kp");
    }
    if (attr == "kd") {
        return hasNodeValue(params, "kd") || hasNodeValue(params, "mit_kd");
    }
    return hasNodeValue(params, attr.c_str());
}

bool validateRequiredAttributes(
    const YAML::Node& params,
    const std::vector<std::string>& attrs,
    int motor_id,
    const std::string& source_path)
{
    for (const auto& attr : attrs) {
        if (!hasRequiredAttribute(params, attr)) {
            LOG_ERROR(
                "Motor %d missing required attribute '%s' in %s",
                motor_id,
                attr.c_str(),
                source_path.c_str());
            return false;
        }
    }
    return true;
}

void loadPositionLimits(const YAML::Node& params, MotorState& state)
{
    if (hasNodeValue(params, "limit_l")) {
        state.limit_l = params["limit_l"].as<float>();
    }
    if (hasNodeValue(params, "limit_r")) {
        state.limit_r = params["limit_r"].as<float>();
    }
    if (params["pos_limit"] && params["pos_limit"].IsSequence() && params["pos_limit"].size() >= 2) {
        state.limit_l = params["pos_limit"][0].as<float>();
        state.limit_r = params["pos_limit"][1].as<float>();
    }
}

bool validateEncosPositionLimits(const MotorState& state, int motor_id, const std::string& source_path)
{
    if (!std::isfinite(state.limit_l) || !std::isfinite(state.limit_r)) {
        LOG_ERROR(
            "Encos motor %d has non-finite pos_limit [%.6f, %.6f] in %s",
            motor_id,
            state.limit_l,
            state.limit_r,
            source_path.c_str());
        return false;
    }
    if (state.limit_l > state.limit_r) {
        LOG_ERROR(
            "Encos motor %d has invalid pos_limit [%.6f, %.6f] in %s",
            motor_id,
            state.limit_l,
            state.limit_r,
            source_path.c_str());
        return false;
    }
    return true;
}

bool isGripperJoint(const MotorState& state)
{
    return state.location == "Lgripper_Joint" || state.location == "Rgripper_Joint";
}

bool validateGripperConfig(const MotorState& state, int motor_id, const std::string& source_path)
{
    if (!std::isfinite(state.limit_l) || !std::isfinite(state.limit_r) ||
        !std::isfinite(state.gripper_spi_closed) || !std::isfinite(state.gripper_spi_open)) {
        LOG_ERROR("Gripper motor %d has non-finite gripper mapping in %s", motor_id, source_path.c_str());
        return false;
    }
    if (state.limit_l == state.limit_r) {
        LOG_ERROR("Gripper motor %d has invalid ROS gripper range in %s", motor_id, source_path.c_str());
        return false;
    }
    if (state.gripper_spi_closed == state.gripper_spi_open) {
        LOG_ERROR("Gripper motor %d has invalid SPI gripper range in %s", motor_id, source_path.c_str());
        return false;
    }
    if (state.vel_limit <= 0.0f) {
        LOG_ERROR("Gripper motor %d has invalid vel_limit %.6f in %s", motor_id, state.vel_limit, source_path.c_str());
        return false;
    }
    return true;
}

bool validateVelocityServoConfig(const MotorState& state, int motor_id, const std::string& source_path)
{
    if (!std::isfinite(state.velocity_servo_kp) || state.velocity_servo_kp < 0.0f) {
        LOG_ERROR(
            "Motor %d has invalid velocity_servo_kp %.6f in %s",
            motor_id,
            state.velocity_servo_kp,
            source_path.c_str());
        return false;
    }
    if (!std::isfinite(state.velocity_servo_kd) || state.velocity_servo_kd < 0.0f) {
        LOG_ERROR(
            "Motor %d has invalid velocity_servo_kd %.6f in %s",
            motor_id,
            state.velocity_servo_kd,
            source_path.c_str());
        return false;
    }
    if (!std::isfinite(state.velocity_servo_position_deadband) ||
        state.velocity_servo_position_deadband < 0.0f) {
        LOG_ERROR(
            "Motor %d has invalid velocity_servo_position_deadband %.6f in %s",
            motor_id,
            state.velocity_servo_position_deadband,
            source_path.c_str());
        return false;
    }
    if (!std::isfinite(state.velocity_servo_target_delta_threshold) ||
        state.velocity_servo_target_delta_threshold < 0.0f) {
        LOG_ERROR(
            "Motor %d has invalid velocity_servo_target_delta_threshold %.6f in %s",
            motor_id,
            state.velocity_servo_target_delta_threshold,
            source_path.c_str());
        return false;
    }
    if (!std::isfinite(state.velocity_servo_max_target_step) ||
        state.velocity_servo_max_target_step < 0.0f) {
        LOG_ERROR(
            "Motor %d has invalid velocity_servo_max_target_step %.6f in %s",
            motor_id,
            state.velocity_servo_max_target_step,
            source_path.c_str());
        return false;
    }
    if (!std::isfinite(state.velocity_servo_acceleration_limit) ||
        state.velocity_servo_acceleration_limit < 0.0f) {
        LOG_ERROR(
            "Motor %d has invalid velocity_servo_acceleration_limit %.6f in %s",
            motor_id,
            state.velocity_servo_acceleration_limit,
            source_path.c_str());
        return false;
    }
    return true;
}

int loadIntLike(const YAML::Node& params, const char* key, int fallback)
{
    if (!hasNodeValue(params, key)) {
        return fallback;
    }
    return static_cast<int>(std::lround(params[key].as<double>()));
}

bool populateMotorState(
    const YAML::Node& params,
    const YAML::Node& joint_node,
    const std::string& joint_key,
    const std::vector<std::string>& attrs,
    const std::string& source_path,
    int motor_id,
    MotorState& state)
{
    if (!validateRequiredAttributes(params, attrs, motor_id, source_path)) {
        return false;
    }

    if (hasNodeValue(params, "kt")) {
        state.kt = params["kt"].as<float>();
    }
    if (hasNodeValue(params, "kp")) {
        state.kp = params["kp"].as<float>();
    } else if (hasNodeValue(params, "mit_kp")) {
        state.kp = params["mit_kp"].as<float>();
    }
    if (hasNodeValue(params, "kd")) {
        state.kd = params["kd"].as<float>();
    } else if (hasNodeValue(params, "mit_kd")) {
        state.kd = params["mit_kd"].as<float>();
    }

    if (params["calibration_kp"].IsDefined() || params["calibration_kd"].IsDefined()) {
        if (!params["calibration_kp"].IsScalar() || !params["calibration_kd"].IsScalar()) {
            LOG_ERROR("Motor %d requires both calibration_kp and calibration_kd in %s", motor_id, source_path.c_str());
            return false;
        }
        state.calibration_kp = params["calibration_kp"].as<float>();
        state.calibration_kd = params["calibration_kd"].as<float>();
        if (!std::isfinite(state.calibration_kp) || state.calibration_kp < 0 || state.calibration_kp > 500 ||
            !std::isfinite(state.calibration_kd) || state.calibration_kd < 0 || state.calibration_kd > 5) {
            LOG_ERROR("Motor %d calibration MIT gains must be finite: kp [0,500], kd [0,5] in %s",
                      motor_id, source_path.c_str());
            return false;
        }
    }

    if (hasNodeValue(params, "vel_limit")) {
        state.vel_limit = params["vel_limit"].as<float>();
    }
    if (hasNodeValue(params, "current_limit")) {
        state.current_limit = params["current_limit"].as<float>();
    }
    if (params["pvt_max_current"].IsDefined()) {
        state.pvt_max_current = params["pvt_max_current"].as<float>();
        if (!std::isfinite(state.pvt_max_current) || state.pvt_max_current <= 0.0f) {
            LOG_ERROR("Motor %d pvt_max_current must be finite and positive (A) in %s",
                      motor_id, source_path.c_str());
            return false;
        }
    }
    if (hasNodeValue(params, "pos_range") && params["pos_range"].IsSequence() &&
        params["pos_range"].size() == 2) {
        state.protocol_position_min = params["pos_range"][0].as<float>();
        state.protocol_position_max = params["pos_range"][1].as<float>();
    }
    if (hasNodeValue(params, "torque_range") && params["torque_range"].IsSequence() &&
        params["torque_range"].size() == 2 && hasNodeValue(params, "current_limit")) {
        const float low = params["torque_range"][0].as<float>();
        const float high = params["torque_range"][1].as<float>();
        const float current = params["current_limit"].as<float>();
        if (std::isfinite(low) && std::isfinite(high) && low < 0 && high > 0 &&
            std::isfinite(current) && current > 0 && std::isfinite(state.kt) && state.kt > 0) {
            state.operation_effort_limit = std::min(std::min(-low, high), current * state.kt);
        }
    }

    if (hasNodeValue(params, "current_limit")) {
        const float current = params["current_limit"].as<float>();
        if (std::isfinite(current) && current > 0 && std::isfinite(state.kt) && state.kt > 0)
            state.zero_effort_limit = current * state.kt;
        if (state.operation_effort_limit > 0)
            state.zero_effort_limit = std::min(state.zero_effort_limit, state.operation_effort_limit);
    }
    if (hasNodeValue(params, "position_resolution"))
        state.position_resolution = params["position_resolution"].as<double>();

    if (hasNodeValue(params, "velocity_servo_kp")) {
        state.velocity_servo_kp = params["velocity_servo_kp"].as<float>();
    }
    if (hasNodeValue(params, "velocity_servo_kd")) {
        state.velocity_servo_kd = params["velocity_servo_kd"].as<float>();
    }
    if (hasNodeValue(params, "velocity_servo_position_deadband")) {
        state.velocity_servo_position_deadband =
            params["velocity_servo_position_deadband"].as<float>();
    }
    if (hasNodeValue(params, "velocity_servo_target_delta_threshold")) {
        state.velocity_servo_target_delta_threshold =
            params["velocity_servo_target_delta_threshold"].as<float>();
    }
    if (hasNodeValue(params, "velocity_servo_max_target_step")) {
        state.velocity_servo_max_target_step =
            params["velocity_servo_max_target_step"].as<float>();
    }
    if (hasNodeValue(params, "velocity_servo_acceleration_limit")) {
        state.velocity_servo_acceleration_limit =
            params["velocity_servo_acceleration_limit"].as<float>();
    }

    if (hasNodeValue(params, "gripper_spi_closed")) {
        state.gripper_spi_closed = params["gripper_spi_closed"].as<float>();
    }
    if (hasNodeValue(params, "gripper_spi_open")) {
        state.gripper_spi_open = params["gripper_spi_open"].as<float>();
    }

    loadPositionLimits(params, state);

    if (hasNodeValue(params, "calib_v")) {
        state.calib_v = params["calib_v"].as<float>();
    }

    state.reduction_ratio = loadIntLike(params, "reduction_ratio", state.reduction_ratio);
    state.reduction_ratio = loadIntLike(params, "gear_ratio", state.reduction_ratio);

    if (hasNodeValue(params, "location")) {
        state.location = params["location"].as<std::string>();
    } else if (joint_node && hasNodeValue(joint_node, "name")) {
        state.location = joint_node["name"].as<std::string>();
    } else {
        state.location = joint_key;
    }

    if (joint_node && hasNodeValue(joint_node, "motor_type")) {
        state.motor_type = joint_node["motor_type"].as<std::string>();
    } else if (hasNodeValue(params, "motor_type")) {
        state.motor_type = params["motor_type"].as<std::string>();
    }

    // Defaults match the current MCU encoders. Explicit YAML ranges still win;
    // malformed explicit ranges remain invalid rather than silently falling back.
    if (!hasNodeValue(params, "pos_range")) {
        double bound = 0;
        if (state.motor_type == "Encos" || state.motor_type == "DaMiao") bound = 12.5;
        else if (state.motor_type == "TaiHu" && state.position_resolution > 0)
            bound = double(INT32_MAX) * 6.283185307179586 / state.position_resolution;
        else if (state.motor_type == "DaYan") bound = double(INT32_MAX) / 4000000.0;
        if (std::isfinite(bound) && bound > 0) {
            if (state.motor_type == "TaiHu" || state.motor_type == "DaYan")
                bound = std::nextafter(static_cast<float>(bound), 0.0f);
            state.protocol_position_min = -bound;
            state.protocol_position_max = bound;
        }
    }
    if (!hasNodeValue(params, "torque_range")) state.operation_effort_limit = state.zero_effort_limit;

    if (!hasNodeValue(params, "run_mode")) {
        LOG_ERROR("Motor %d missing required run_mode in %s", motor_id, source_path.c_str());
        return false;
    }

    state.run_mode = params["run_mode"].as<std::string>();
    if (!parseRunMode(state.run_mode, state.mode_id)) {
        LOG_ERROR(
            "Motor %d has unsupported run_mode '%s' in %s",
            motor_id,
            state.run_mode.c_str(),
            source_path.c_str());
        return false;
    }

    if (isGripperJoint(state) && !validateGripperConfig(state, motor_id, source_path)) {
        return false;
    }

    if (!validateVelocityServoConfig(state, motor_id, source_path)) {
        return false;
    }

    if (isEncosMotor(state) && !validateEncosPositionLimits(state, motor_id, source_path)) {
        return false;
    }

    if (isEncosPositionMotor(state)) {
        if (!hasNodeValue(params, "vel_limit")) {
            LOG_ERROR("Encos position motor %d missing required vel_limit in %s", motor_id, source_path.c_str());
            return false;
        }
        if (state.vel_limit <= 0.0f) {
            LOG_ERROR(
                "Encos position motor %d has invalid vel_limit %.6f in %s",
                motor_id,
                state.vel_limit,
                source_path.c_str());
            return false;
        }
    }

    if (hasNodeValue(params, "current_turns")) {
        state.current_turns = params["current_turns"].as<int>();
    }

    if (hasNodeValue(params, "invert_direction")) {
        state.invert_direction = params["invert_direction"].as<bool>();
    }

    return true;
}

bool insertMotor(
    std::map<std::string, MotorState>& motors,
    const std::string& joint_name,
    const MotorState& state,
    const std::string& source_path)
{
    const auto [it, inserted] = motors.emplace(joint_name, state);
    if (!inserted) {
        LOG_ERROR("Duplicate joint name '%s' while loading %s", joint_name.c_str(), source_path.c_str());
        return false;
    }
    return true;
}

bool loadControllerConfig(
    const std::string& controller_name,
    const YAML::Node& controller_config,
    const std::vector<std::string>& attrs,
    std::map<std::string, MotorState>& motors)
{
    int online_timeout_ms = 200;
    const YAML::Node controller = controller_config["controller"];
    if (controller && hasNodeValue(controller, "online_timeout_ms")) {
        online_timeout_ms = controller["online_timeout_ms"].as<int>();
    }
    if (online_timeout_ms <= 0) {
        LOG_ERROR("Controller %s has invalid online_timeout_ms %d",
                  controller_name.c_str(), online_timeout_ms);
        return false;
    }

    const YAML::Node joint_config = controller_config["joint_config"];
    if (!joint_config || !joint_config.IsMap()) {
        LOG_ERROR("Missing joint_config in controller %s", controller_name.c_str());
        return false;
    }

    for (YAML::const_iterator it = joint_config.begin(); it != joint_config.end(); ++it) {
        const std::string joint_key = it->first.as<std::string>();
        const YAML::Node joint_node = it->second;
        const YAML::Node params = joint_node["motor_config"];
        if (!params || !params.IsMap()) {
            LOG_ERROR("Joint %s in controller %s missing motor_config", joint_key.c_str(), controller_name.c_str());
            return false;
        }
        if (!hasNodeValue(params, "id")) {
            LOG_ERROR("Joint %s in controller %s missing motor id", joint_key.c_str(), controller_name.c_str());
            return false;
        }

        const int motor_id = params["id"].as<int>();
        MotorState state;
        if (!populateMotorState(params, joint_node, joint_key, attrs, controller_name, motor_id, state)) {
            return false;
        }
        state.motor_id = motor_id;
        state.online_timeout_ms = online_timeout_ms;
        if (!insertMotor(motors, state.location, state, controller_name)) {
            return false;
        }
    }

    return true;
}

}  // namespace

bool UnifiedMotorState::yaml_init(
    const YAML::Node& root_config,
    const std::vector<std::string>& attrs,
    const std::string& config_source)
{
    motors_.clear();
    chassis_configured_ = false;
    validAttrs_ = attrs;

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

        const YAML::Node controllers = ros_parameters["controllers"];

        if (!controllers || !controllers.IsMap()) {
            LOG_ERROR("comm_proxy.ros__parameters.controllers must be a map in %s", config_source.c_str());
            return false;
        }

        for (YAML::const_iterator it = controllers.begin(); it != controllers.end(); ++it) {
            const std::string controller_name = it->first.as<std::string>();
            const YAML::Node controller_config = it->second;
            if (!controller_config || controller_config.IsNull()) {
                continue;
            }
            if (!controller_config.IsMap()) {
                LOG_ERROR("Controller %s must be a map in %s", controller_name.c_str(), config_source.c_str());
                return false;
            }
            if (!loadControllerConfig(controller_name, controller_config, attrs, motors_)) {
                return false;
            }
        }

        if (motors_.empty()) {
            LOG_ERROR("No motor config loaded from %s", config_source.c_str());
            return false;
        }

        chassis_configured_ = controllers["chassis_controller"].IsDefined();
        LOG_INFO("Loaded %zu motors from %s", motors_.size(), config_source.c_str());
        return true;
    } catch (const YAML::Exception& e) {
        LOG_ERROR("Failed to parse motor config %s: %s", config_source.c_str(), e.what());
        return false;
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to load motor config %s: %s", config_source.c_str(), e.what());
        return false;
    }
}

const MotorState* UnifiedMotorState::getMotorState(const std::string& joint_name) const
{
    auto it = motors_.find(joint_name);
    if (it == motors_.end()) {
        return nullptr;
    }
    return &it->second;
}

std::vector<std::string> UnifiedMotorState::getAllJointNames() const
{
    std::vector<std::string> joint_names;
    joint_names.reserve(motors_.size());
    for (const auto& pair : motors_) {
        joint_names.push_back(pair.first);
    }
    return joint_names;
}

bool UnifiedMotorState::hasMotor(const std::string& joint_name) const
{
    return motors_.find(joint_name) != motors_.end();
}
