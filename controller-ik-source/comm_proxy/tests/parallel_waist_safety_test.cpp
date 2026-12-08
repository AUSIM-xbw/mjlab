// Config-driven paired-safety test for every parallel mechanism.
//
// Mechanisms, geometry, coordinate_ranges, structural/actuator joints and the
// actuator pos_limits are read from the YAML, and the paired command-cache and
// SPI safety contract is checked for each configured mechanism:
//
//   - a nominal paired target is accepted, while a motor-limit violating IK
//     result, an oversized target jump and a non-finite target are rejected;
//   - a rejected target never moves the retained command and never poisons the
//     solver branch used by the next nominal command;
//   - a paired safe stop stops both actuators, a valid target resumes them, and
//     a body-command timeout keeps the pair's own stop semantics;
//   - the SPI frame starts the pair from zero, the paired velocity servo
//     opposes the position error, lost or stale feedback stops both actuators,
//     and the diagnostic snapshot equals the transmitted command.
//
// Test items are the ones the former waist-only test covered. No joint name,
// mechanism name, range, slot or limit is hardcoded.

#include "adapter/parallel_mechanism_control_adapter.h"
#include "data/command_cache.h"
#include "data/config_loader.h"
#include "data/motor_cache.h"
#include "data/motor_topology.h"
#include "data/unified_motor_state.h"
#include "kinematics/parallel_mechanism_adapter.h"
#include "physical/spi_frame_builder.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr double kStepLimit = 0.05;
constexpr double kAccelerationLimit = 1.0;
constexpr float kPositionTolerance = 1e-6f;

int fail(const std::string& message)
{
    std::cerr << "parallel safety test failed: " << message << '\n';
    return 1;
}

MotorFeedbackSample feedback(uint8_t motor_id, float pos, float vel = 0.0f)
{
    MotorFeedbackSample sample;
    sample.motor_id = motor_id;
    sample.pos = pos;
    sample.vel = vel;
    sample.tor = 0.0f;
    sample.temp = 25.0f;
    return sample;
}

// A stop must be expressed in the mode the mechanism actually runs in.
bool isStopped(const MotorCommandModel& command)
{
    if (!command.enabled || !command.force_stop) return false;
    switch (command.mode) {
    case ControlMode::VEL: return command.vel == 0.0f;
    case ControlMode::TOR: return command.tor == 0.0f;
    case ControlMode::QUERY: return true;
    default: return false;
    }
}

const MotorCmd* spiGroupMotors(const SPIMessage& message, PhysicalGroup group)
{
    switch (group) {
    case PhysicalGroup::LeftArm: return message.motor_left.motors;
    case PhysicalGroup::RightArm: return message.motor_right.motors;
    case PhysicalGroup::Chassis: return message.motor_chassis.motors;
    case PhysicalGroup::Head: return message.motor_head.motors;
    case PhysicalGroup::Waist: return message.motor_waist.motors;
    }
    return nullptr;
}

YAML::Node commProxyParameters(YAML::Node& root)
{
    return root["comm_proxy"]["ros__parameters"];
}

YAML::Node commProxyNode(const YAML::Node& root)
{
    return root["comm_proxy"]["ros__parameters"]["comm_proxy"];
}

// The motor catalogue lives next to comm_proxy under ros__parameters.
YAML::Node actuatorJointEntry(YAML::Node& root, const std::string& joint_name)
{
    YAML::Node controllers = root["comm_proxy"]["ros__parameters"]["controllers"];
    if (!controllers || !controllers.IsMap()) return YAML::Node{};
    for (const auto& controller : controllers) {
        YAML::Node joint_config = controller.second["joint_config"];
        if (!joint_config || !joint_config.IsMap()) continue;
        for (const auto& entry : joint_config) {
            YAML::Node joint = entry.second;
            const YAML::Node name = joint["name"];
            if (name && name.as<std::string>() == joint_name) return joint;
        }
    }
    return YAML::Node{};
}

bool actuatorPosLimit(
    YAML::Node& root,
    const std::string& joint_name,
    double& lower,
    double& upper)
{
    const YAML::Node limit =
        actuatorJointEntry(root, joint_name)["motor_config"]["pos_limit"];
    if (!limit || !limit.IsSequence() || limit.size() != 2U) return false;
    lower = limit[0].as<double>();
    upper = limit[1].as<double>();
    return lower < upper;
}

bool coordinateNames(const YAML::Node& geometry, std::array<std::string, 2>& names)
{
    const YAML::Node node = geometry["coordinate_names"];
    if (!node || !node.IsSequence() || node.size() != 2U) return false;
    names[0] = node[0].as<std::string>();
    names[1] = node[1].as<std::string>();
    return !names[0].empty() && !names[1].empty();
}

bool coordinateRange(
    const YAML::Node& geometry,
    const std::string& name,
    double& lower,
    double& upper)
{
    const YAML::Node axis = geometry["coordinate_ranges"][name];
    if (!axis || !axis["min"] || !axis["max"]) return false;
    lower = axis["min"].as<double>();
    upper = axis["max"].as<double>();
    return std::isfinite(lower) && std::isfinite(upper) && upper > lower;
}

// A target strictly inside the given bounds, with a margin that keeps it away
// from both ends so float rounding cannot push it onto a rejected boundary.
double insideTarget(double lower, double upper, double fraction)
{
    const double margin = 0.1 * (upper - lower);
    const double first = lower + margin;
    const double last = upper - margin;
    return first + (last - first) * fraction;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) return fail("expected comm_proxy_config.yaml path");

    try {
        YAML::Node root = YAML::LoadFile(argv[1]);
        CommProxyRuntimeConfig runtime;
        if (!loadCommProxyRuntimeConfig(root, argv[1], runtime)) {
            return fail("runtime configuration did not load");
        }
        if (runtime.parallel_mechanisms.empty()) {
            std::cout << "no parallel mechanism configured; nothing to check\n";
            return 0;
        }

        // Exercise the paired velocity servo regardless of the deployed mode.
        // Disable collection overrides and tighten the servo step limit so a
        // genuine target jump will exceed it.
        {
            YAML::Node parameters = commProxyParameters(root);
            for (const auto& entry : parameters) {
                const std::string key = entry.first.as<std::string>();
                if (key.size() > 8U && key.compare(key.size() - 8U, 8U, "_collect") == 0) {
                    parameters[key] = "n";
                }
            }
            for (const auto& mechanism : runtime.parallel_mechanisms) {
                for (std::size_t index = 0; index < 2; ++index) {
                    YAML::Node joint = actuatorJointEntry(root, mechanism.actuator_joints[index]);
                    if (!joint) continue;
                    YAML::Node motor_config = joint["motor_config"];
                    motor_config["run_mode"] = "velocity";
                    if (motor_config["velocity_servo_max_target_step"]) {
                        motor_config["velocity_servo_max_target_step"] = kStepLimit;
                    }
                    // The slew item below is only meaningful when the limiter is
                    // enabled; production may ship it disabled.
                    if (motor_config["velocity_servo_acceleration_limit"]) {
                        motor_config["velocity_servo_acceleration_limit"] = kAccelerationLimit;
                    }
                }
            }
        }

        UnifiedMotorState motor_info;
        if (!motor_info.yaml_init(root, {"kt", "limit_l", "limit_r"}, argv[1])) {
            return fail("motor configuration did not load");
        }
        auto& topology = MotorTopology::instance();
        std::string error;
        if (!topology.configureWaistJointOrder(
                runtime.waist_joint_mapping.motor_order, motor_info, &error) ||
            !topology.configureFromMotorState(motor_info, &error)) {
            return fail("topology configuration failed: " + error);
        }
        // The configured motor order must survive topology configuration.
        for (std::size_t index = 0; index < runtime.waist_joint_mapping.motor_order.size();
             ++index) {
            const std::string expected = runtime.waist_joint_mapping.motor_order[index];
            if (topology.jointName(PhysicalGroup::Waist, static_cast<int>(index)) != expected) {
                return fail("configured motor_order[" + std::to_string(index) +
                            "] is not the topology joint name");
            }
        }

        const YAML::Node comm_proxy = commProxyNode(root);
        int mechanisms_checked = 0;

        for (const auto& config : runtime.parallel_mechanisms) {
            const YAML::Node geometry =
                comm_proxy["parallel_mechanisms"][config.name]["geometry"];
            if (!geometry || !geometry.IsMap()) {
                return fail("missing geometry for parallel mechanism '" + config.name + "'");
            }
            std::array<std::string, 2> axes{};
            std::array<double, 2> lower{};
            std::array<double, 2> upper{};
            std::array<double, 2> actuator_lower{};
            std::array<double, 2> actuator_upper{};
            if (!coordinateNames(geometry, axes)) {
                return fail(config.name + " needs exactly two coordinate_names");
            }
            for (std::size_t index = 0; index < 2; ++index) {
                if (!coordinateRange(geometry, axes[index], lower[index], upper[index]) ||
                    !actuatorPosLimit(root, config.actuator_joints[index],
                                      actuator_lower[index], actuator_upper[index])) {
                    return fail(config.name + " has no usable coordinate_ranges." + axes[index] +
                                " or actuator pos_limit");
                }
            }
            const auto first_slot = topology.findByJointName(config.actuator_joints[0]);
            const auto second_slot = topology.findByJointName(config.actuator_joints[1]);
            if (!first_slot.has_value() || !second_slot.has_value() ||
                first_slot->group != second_slot->group) {
                return fail(config.name +
                            " actuator joints are unknown to the topology or span two groups");
            }
            const PhysicalGroup group = first_slot->group;
            const MotorSlot first{group, first_slot->motor_index};
            const MotorSlot second{group, second_slot->motor_index};

            ParallelMechanismAdapter adapter(geometry);
            adapter.setActuatorOrder(
                {config.actuator_joints[0], config.actuator_joints[1]});
            CommandCache cache(topology, {}, {}, {});
            cache.initializeDefaults(motor_info);
            cache.setQueryOnlyMode(false);

            // A nominal target inside the configured range must be accepted.
            const double nominal_first = insideTarget(lower[0], upper[0], 0.5);
            const double nominal_second = insideTarget(lower[1], upper[1], 0.5);
            double first_target = 0.0;
            double second_target = 0.0;
            if (!adapter.inverseRollPitch(
                    nominal_first, nominal_second, first_target, second_target, &error)) {
                return fail(config.name + " nominal IK failed: " + error);
            }
            if (!cache.applyBodyCommandPair(
                    first, static_cast<float>(first_target), 0.0f, 0.0f,
                    second, static_cast<float>(second_target), 0.0f, 0.0f, &error)) {
                return fail(config.name + " nominal paired target was rejected: " + error);
            }
            adapter.commitInverseTarget(
                nominal_first, nominal_second, first_target, second_target);

            // Search a widened fixture for a reachable pose whose IK result
            // violates the actuator pos_limit, and for one that stays inside the
            // limits but jumps further than the servo step limit.
            const std::array<double, 2> spans{{
                upper[0] - lower[0], upper[1] - lower[1]}};
            YAML::Node widened = YAML::Clone(geometry);
            YAML::Node ranges = widened["coordinate_ranges"];
            ranges[axes[0]]["min"] = lower[0] - 0.5 * spans[0];
            ranges[axes[0]]["max"] = upper[0] + 0.5 * spans[0];
            ranges[axes[1]]["min"] = lower[1] - 0.5 * spans[1];
            ranges[axes[1]]["max"] = upper[1] + 0.5 * spans[1];
            const double widened_lower[2] = {
                ranges[axes[0]]["min"].as<double>(), ranges[axes[1]]["min"].as<double>()};
            const double widened_upper[2] = {
                ranges[axes[0]]["max"].as<double>(), ranges[axes[1]]["max"].as<double>()};
            ParallelMechanismAdapter widened_adapter(widened);
            widened_adapter.setActuatorOrder(
                {config.actuator_joints[0], config.actuator_joints[1]});

            constexpr int kSearchSteps = 24;
            bool found_limit_violation = false;
            bool found_large_step = false;
            std::array<double, 2> limit_target{};
            std::array<double, 2> step_target{};
            for (int first_step = 0; first_step <= kSearchSteps; ++first_step) {
                const double candidate_first = insideTarget(
                    widened_lower[0], widened_upper[0],
                    static_cast<double>(first_step) / kSearchSteps);
                for (int second_step = 0; second_step <= kSearchSteps; ++second_step) {
                    const double candidate_second = insideTarget(
                        widened_lower[1], widened_upper[1],
                        static_cast<double>(second_step) / kSearchSteps);
                    double candidate_first_actuator = 0.0;
                    double candidate_second_actuator = 0.0;
                    if (!widened_adapter.inverseRollPitch(
                            candidate_first, candidate_second,
                            candidate_first_actuator, candidate_second_actuator, &error)) {
                        continue;
                    }
                    const std::array<double, 2> candidate{{
                        candidate_first_actuator, candidate_second_actuator}};
                    bool outside_limit = false;
                    bool inside_limits = true;
                    for (std::size_t index = 0; index < 2; ++index) {
                        if (candidate[index] < actuator_lower[index] ||
                            candidate[index] > actuator_upper[index]) {
                            outside_limit = true;
                            inside_limits = false;
                        }
                    }
                    if (outside_limit && !found_limit_violation) {
                        found_limit_violation = true;
                        limit_target = {{candidate_first, candidate_second}};
                    }
                    if (inside_limits && !found_large_step) {
                        const double delta = std::max(
                            std::abs(candidate[0] - first_target),
                            std::abs(candidate[1] - second_target));
                        if (delta > kStepLimit) {
                            found_large_step = true;
                            step_target = {{candidate_first, candidate_second}};
                        }
                    }
                }
            }
            if (!found_limit_violation) {
                return fail(config.name +
                            " found no reachable pose violating the actuator pos_limit");
            }
            if (!found_large_step) {
                return fail(config.name +
                            " found no in-limit target beyond the servo step limit");
            }

            const auto reject_and_keep = [&](const std::string& label,
                                             const std::array<double, 2>& target) {
                double actuator_first = 0.0;
                double actuator_second = 0.0;
                if (!widened_adapter.inverseRollPitch(
                        target[0], target[1], actuator_first, actuator_second, &error)) {
                    return fail(config.name + " " + label + " fixture IK failed: " + error);
                }
                if (cache.applyBodyCommandPair(
                        first, static_cast<float>(actuator_first), 0.0f, 0.0f,
                        second, static_cast<float>(actuator_second), 0.0f, 0.0f, &error)) {
                    return fail(config.name + " accepted a " + label + " target at " +
                                axes[0] + "=" + std::to_string(target[0]) + ", " +
                                axes[1] + "=" + std::to_string(target[1]));
                }
                const auto retained = cache.resolveGroup(
                    group, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                    std::chrono::steady_clock::now());
                if (std::abs(retained[static_cast<std::size_t>(first.motor_index)].pos -
                             static_cast<float>(first_target)) > 1.0e-6f ||
                    std::abs(retained[static_cast<std::size_t>(second.motor_index)].pos -
                             static_cast<float>(second_target)) > 1.0e-6f) {
                    return fail(config.name + " " + label +
                                " rejection changed the retained paired command");
                }
                return 0;
            };

            if (int rc = reject_and_keep("motor-limit violating", limit_target)) return rc;
            if (int rc = reject_and_keep("oversized target jump", step_target)) return rc;

            const float inf = std::numeric_limits<float>::infinity();
            if (cache.applyBodyCommandPair(
                    first, inf, 0.0f, 0.0f, second, 0.0f, 0.0f, 0.0f, &error)) {
                return fail(config.name + " accepted a non-finite paired target");
            }

            // A rejected preview must not poison the solver branch.
            double repeated_first = 0.0;
            double repeated_second = 0.0;
            if (!adapter.inverseRollPitch(
                    nominal_first, nominal_second, repeated_first, repeated_second, &error) ||
                std::abs(repeated_first - first_target) > 1.0e-9 ||
                std::abs(repeated_second - second_target) > 1.0e-9) {
                return fail(config.name + " rejected preview changed the IK branch");
            }

            // Paired safe stop, then resume.
            if (!cache.forceStopBodyCommandPair(first, second, &error)) {
                return fail(config.name + " paired safe stop failed: " + error);
            }
            const auto stopped = cache.resolveGroup(
                group, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                std::chrono::steady_clock::now());
            for (const int slot : {first.motor_index, second.motor_index}) {
                if (!isStopped(stopped[static_cast<std::size_t>(slot)])) {
                    return fail(config.name + " safe stop did not stop both actuators");
                }
            }
            if (!cache.applyBodyCommandPair(
                    first, static_cast<float>(first_target), 0.0f, 0.0f,
                    second, static_cast<float>(second_target), 0.0f, 0.0f, &error)) {
                return fail(config.name + " valid target did not clear the safe stop: " + error);
            }
            const auto resumed = cache.resolveGroup(
                group, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                std::chrono::steady_clock::now());
            for (const int slot : {first.motor_index, second.motor_index}) {
                if (resumed[static_cast<std::size_t>(slot)].force_stop) {
                    return fail(config.name + " valid target did not resume both actuators");
                }
            }

            // SPI frame behaviour for the same pair.
            MotorCache motor_cache(topology, motor_info);
            SpiFrameBuilder frame_builder(
                topology, cache, motor_cache,
                std::vector<ParallelMotorPair>{{
                    group, {{first.motor_index, second.motor_index}}}});
            const uint8_t first_id = topology.protocolMotorId(group, first.motor_index);
            const uint8_t second_id = topology.protocolMotorId(group, second.motor_index);
            const int can_id = topology.canId(group);
            const auto t0 = std::chrono::steady_clock::now();
            motor_cache.updateMotorState(can_id, first_id, feedback(first_id, 0.0f), t0);
            motor_cache.updateMotorState(can_id, second_id, feedback(second_id, 0.0f), t0);

            const SPIMessage first_frame = frame_builder.build(1, t0);
            const MotorCmd* first_motors = spiGroupMotors(first_frame, group);
            if (first_motors == nullptr ||
                first_motors[first.motor_index].vel != 0.0f ||
                first_motors[second.motor_index].vel != 0.0f) {
                return fail(config.name + " servo slew did not start the pair from zero");
            }
            const SPIMessage moving =
                frame_builder.build(2, t0 + std::chrono::milliseconds(100));
            const MotorCmd* moving_motors = spiGroupMotors(moving, group);
            const std::array<double, 2> committed_target{{first_target, second_target}};
            const int moving_slots[2] = {first.motor_index, second.motor_index};
            for (std::size_t index = 0; index < 2; ++index) {
                const MotorCmd& command = moving_motors[moving_slots[index]];
                // The frame must transmit the actuator target the solver prepared.
                if (std::abs(command.pos - static_cast<float>(committed_target[index])) >
                    static_cast<float>(kPositionTolerance)) {
                    return fail(config.name +
                                " transmitted actuator position differs from the prepared target");
                }
                // The paired velocity servo must drive that position error, which
                // is the target while the actuator feedback is zero, towards zero.
                if (command.vel == 0.0f || command.vel * command.pos <= 0.0f) {
                    return fail(config.name +
                                " paired velocity servo does not drive towards the target: vel=" +
                                std::to_string(command.vel) + " pos=" +
                                std::to_string(command.pos));
                }
            }

            motor_cache.invalidateMotorState(can_id, second_id);
            const SPIMessage one_invalid =
                frame_builder.build(3, t0 + std::chrono::milliseconds(110));
            const MotorCmd* invalid_motors = spiGroupMotors(one_invalid, group);
            if (invalid_motors[first.motor_index].vel != 0.0f ||
                invalid_motors[second.motor_index].vel != 0.0f) {
                return fail(config.name +
                            " one invalid actuator feedback did not stop both actuators");
            }

            motor_cache.updateMotorState(can_id, first_id, feedback(first_id, 0.0f), t0);
            motor_cache.updateMotorState(can_id, second_id, feedback(second_id, 0.0f), t0);
            const SPIMessage stale =
                frame_builder.build(4, t0 + std::chrono::milliseconds(201));
            const MotorCmd* stale_motors = spiGroupMotors(stale, group);
            if (stale_motors[first.motor_index].vel != 0.0f ||
                stale_motors[second.motor_index].vel != 0.0f) {
                return fail(config.name + " stale feedback did not stop both actuators");
            }

            const auto sent_first =
                frame_builder.lastTransmittedCommand(group, first.motor_index);
            const auto sent_second =
                frame_builder.lastTransmittedCommand(group, second.motor_index);
            if (!sent_first.has_value() || !sent_second.has_value() ||
                sent_first->vel != stale_motors[first.motor_index].vel ||
                sent_second->vel != stale_motors[second.motor_index].vel) {
                return fail(config.name +
                            " diagnostic snapshot differs from the transmitted SPI command");
            }

            // Losing feedback must respect the mode the pair runs in.
            const ParallelMotorPair pair{
                group, {{first.motor_index, second.motor_index}}};
            for (ControlMode mode : {ControlMode::POS, ControlMode::TOR}) {
                ParallelMechanismControlAdapter mode_pair(pair, topology);
                MotorCommandModel first_command;
                MotorCommandModel second_command;
                first_command.enabled = true;
                second_command.enabled = true;
                first_command.mode = mode;
                second_command.mode = mode;
                first_command.tor = 1.0f;
                second_command.tor = -2.0f;
                float last_first = 0.0f;
                float last_second = 0.0f;
                auto time_first = t0;
                auto time_second = t0;
                bool valid_first = false;
                bool valid_second = false;
                if (!mode_pair.applyFrameSafetyAndSlew(
                        first_command, second_command, false,
                        {last_first, time_first, valid_first},
                        {last_second, time_second, valid_second}, t0)) {
                    return fail(config.name + " feedback loss was not handled");
                }
                if (mode == ControlMode::TOR) {
                    if (first_command.tor != 0.0f || second_command.tor != 0.0f ||
                        first_command.mode != ControlMode::TOR) {
                        return fail(config.name +
                                    " torque feedback loss did not zero both actuators");
                    }
                } else if (first_command.mode != ControlMode::QUERY ||
                           second_command.mode != ControlMode::QUERY) {
                    return fail(config.name +
                                " position feedback loss did not query both actuators");
                }
            }

            // A body-command timeout must keep the pair's mode and zero it out.
            for (ControlMode mode : {ControlMode::TOR, ControlMode::VEL, ControlMode::POS}) {
                YAML::Node mode_root = YAML::Clone(root);
                for (std::size_t index = 0; index < 2; ++index) {
                    YAML::Node joint =
                        actuatorJointEntry(mode_root, config.actuator_joints[index]);
                    if (!joint) return fail(config.name + " actuator joint is missing");
                    const char* run_mode = "velocity";
                    if (mode == ControlMode::TOR) run_mode = "torque";
                    if (mode == ControlMode::POS) run_mode = "position";
                    joint["motor_config"]["run_mode"] = run_mode;
                }
                UnifiedMotorState mode_motors;
                if (!mode_motors.yaml_init(mode_root, {"kt", "limit_l", "limit_r"}, argv[1]) ||
                    !topology.configureWaistJointOrder(
                        runtime.waist_joint_mapping.motor_order, mode_motors, &error) ||
                    !topology.configureFromMotorState(mode_motors, &error)) {
                    return fail(config.name + " timeout fixture did not load: " + error);
                }
                CommandCache mode_cache(topology, {}, {}, {});
                mode_cache.initializeDefaults(mode_motors);
                mode_cache.setParallelMotorSlots({first, second});
                mode_cache.setQueryOnlyMode(false);
                if (!mode_cache.applyBodyCommandPair(
                        first, 0.0f, 0.0f, 1.0f, second, 0.0f, 0.0f, -2.0f, &error) ||
                    !mode_cache.forceStopBodyCommandPair(first, second, &error)) {
                    return fail(config.name +
                                " paired safe stop failed in another mode: " + error);
                }
                const auto mode_stopped = mode_cache.resolveGroup(
                    group, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                    std::chrono::steady_clock::now());
                for (const int slot : {first.motor_index, second.motor_index}) {
                    const auto& command = mode_stopped[static_cast<std::size_t>(slot)];
                    if (!isStopped(command)) {
                        return fail(config.name + " safe stop did not stop both actuators");
                    }
                    if (mode == ControlMode::TOR && command.mode != ControlMode::TOR) {
                        return fail(config.name + " torque safe stop lost TOR semantics");
                    }
                    if (mode == ControlMode::POS && command.mode != ControlMode::QUERY) {
                        return fail(config.name + " position safe stop lost QUERY semantics");
                    }
                }
                if (!mode_cache.applyBodyCommandPair(
                        first, 0.0f, 0.0f, 1.0f, second, 0.0f, 0.0f, -2.0f, &error)) {
                    return fail(config.name +
                                " valid target did not clear another-mode stop: " + error);
                }
                mode_cache.setTimeoutStopMode(true);
                const auto timed_out = mode_cache.resolveGroup(
                    group, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                    std::chrono::steady_clock::now());
                for (const int slot : {first.motor_index, second.motor_index}) {
                    const auto& command = timed_out[static_cast<std::size_t>(slot)];
                    if (!command.enabled) {
                        return fail(config.name + " body command timeout disabled an actuator");
                    }
                    if (mode == ControlMode::TOR) {
                        // The watchdog must keep the pair's torque semantics and
                        // send a zero torque, not fall back to QUERY.
                        if (command.mode != ControlMode::TOR || command.tor != 0.0f ||
                            !command.force_stop) {
                            return fail(config.name +
                                        " torque-mode body command timeout did not zero the "
                                        "paired actuator");
                        }
                    } else if (mode == ControlMode::VEL) {
                        if (command.mode != ControlMode::VEL || command.vel != 0.0f ||
                            !command.force_stop) {
                            return fail(config.name +
                                        " velocity-mode body command timeout did not stop the "
                                        "paired actuator");
                        }
                    } else {
                        // A position-mode pair is stopped by the QUERY fallback.
                        // Note: unlike forceStopBodyCommandPair() this path does
                        // not latch force_stop, so the stop is not reported to
                        // the diagnostic snapshot.
                        if (command.mode != ControlMode::QUERY) {
                            return fail(config.name +
                                        " position-mode body command timeout did not query the "
                                        "paired actuator");
                        }
                    }
                }
            }

            ++mechanisms_checked;
        }

        std::cout << "parallel safety test passed: mechanisms=" << mechanisms_checked << '\n';
    } catch (const std::exception& error) {
        return fail(error.what());
    }
    return 0;
}
