#include "data/command_cache.h"
#include "physical/spi_frame_builder.h"

#include <yaml-cpp/yaml.h>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
constexpr std::array<const char*, 5> names{
    "Waist1_Joint", "Waist2_Joint", "Waist3_Joint", "Head1_Joint", "Head2_Joint"};
constexpr std::array<const char*, 5> keys{"waist1", "waist2", "waist3", "head1", "head2"};
constexpr std::array<float, 5> targets{0.1f, 0.2f, -0.2f, -0.2f, 0.1f};

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void check(YAML::Node root, const std::string& mode, bool inverted, bool collect)
{
    auto params = root["comm_proxy"]["ros__parameters"];
    for (size_t i = 0; i < keys.size(); ++i) {
        params["comm_proxy"][std::string(keys[i]) + "_collect"] = collect ? "y" : "n";
        params["comm_proxy"][keys[i]] = targets[i];
    }
    for (auto controller : params["controllers"]) {
        for (auto joint : controller.second["joint_config"]) {
            const auto name = joint.second["name"].as<std::string>();
            for (const auto* collected : names) {
                if (name != collected) continue;
                auto config = joint.second["motor_config"];
                config["run_mode"] = mode;
                config["invert_direction"] = inverted;
                config.remove("kp");
                config.remove("kd");
                config["mit_kp"] = 23.0f;
                config["mit_kd"] = 1.5f;
                config["velocity_servo_kp"] = 0.5f;
                config["velocity_servo_kd"] = 0.0f;
                config["velocity_servo_acceleration_limit"] = 0.0f;
                config["vel_limit"] = 1.0f;
            }
        }
    }
    CommProxyRuntimeConfig runtime;
    UnifiedMotorState motors;
    require(loadCommProxyRuntimeConfig(root, "collection_test", runtime), "runtime config failed");
    require(motors.yaml_init(root, {"kt", "limit_l", "limit_r"}, "collection_test"), "motor config failed");
    auto& topology = MotorTopology::instance();
    std::string error;
    require(topology.configureWaistJointOrder(runtime.waist_joint_mapping.motor_order, motors, &error) &&
            topology.configureFromMotorState(motors, &error), "topology failed");
    CommandCache cache(topology, runtime.data_collection_joints,
                       runtime.position_limit_prediction, runtime.gripper_command);
    cache.initializeDefaults(motors);
    MotorCache feedback(topology, motors);
    SpiFrameBuilder builder(topology, cache, feedback, std::vector<ParallelMechanismControlAdapter*>{});
    const auto now = std::chrono::steady_clock::now();
    const auto frameCommand = [&](const SPIMessage& frame, const MotorSlot& slot) {
        return slot.group == PhysicalGroup::Waist
            ? frame.motor_waist.motors[slot.motor_index] : frame.motor_head.motors[slot.motor_index];
    };
    for (const auto* name : names) {
        const auto slot = topology.findByJointName(name).value();
        MotorFeedbackSample sample;
        sample.motor_id = topology.protocolMotorId(slot.group, slot.motor_index);
        feedback.updateMotorState(topology.canId(slot.group), sample.motor_id, sample, now);
    }
    // Fixed targets must work both before and after conflicting upstream commands.
    for (bool upstream : {false, true}) {
        if (upstream) {
            for (const auto* name : names)
                require(cache.applyBodyCommand(topology.findByJointName(name).value(), 0.03f, 0.4f, 0.7f),
                        "upstream command failed");
        }
        const auto frame = builder.build(0, now);
        for (size_t i = 0; i < names.size(); ++i) {
            const auto slot = topology.findByJointName(names[i]).value();
            const auto command = frameCommand(frame, slot);
            if (!collect && !upstream) {
                require(command.mode_id == static_cast<uint8_t>(ControlMode::QUERY), "uncontrolled joint must query");
                continue;
            }
            const auto expected_mode = mode == "mit" ? ControlMode::MIT :
                (mode == "velocity" ? ControlMode::VEL : ControlMode::POS);
            require(command.mode_id == static_cast<uint8_t>(expected_mode), "collection changed configured MIT/VEL mode");
            const float sign = inverted ? -1.0f : 1.0f;
            const float target = collect ? targets[i] : 0.03f;
            require(std::abs(command.pos - target * (mode == "position" ? 1.0f : sign)) < 1e-6f,
                    "wrong fixed target or direction");
            if (mode == "mit") {
                require(command.kp == 23.0f && command.kd == 1.5f, "MIT gains were not preserved");
                require(command.vel == (collect ? 0.0f : sign * 0.4f), "wrong MIT velocity feedforward");
                require(command.tor == (collect ? 0.0f : sign * 0.7f), "wrong MIT torque feedforward");
            } else if (mode == "velocity") {
                require(std::abs(command.vel - sign * target * 0.5f) < 1e-6f, "velocity servo regressed");
            } else {
                require(command.vel == 1.0f, "position collection speed limit regressed");
            }
        }
    }
    cache.setQueryOnlyMode(true);
    for (const auto* name : names)
        require(frameCommand(builder.build(0, now), topology.findByJointName(name).value()).mode_id ==
                static_cast<uint8_t>(ControlMode::QUERY), "query must override collection");
    cache.setTimeoutStopMode(true);
    if (mode == "mit") {
        for (const auto* name : names)
            require(frameCommand(builder.build(0, now), topology.findByJointName(name).value()).mode_id ==
                    static_cast<uint8_t>(ControlMode::QUERY), "timeout must override MIT collection");
    }
}
// Exercise the real MZ2603 parallel-waist adapter alongside independent yaw.
void checkMz2603Yaw(YAML::Node root, bool inverted)
{
    auto params = root["comm_proxy"]["ros__parameters"];
    params["comm_proxy"]["waist1_collect"] = "y";
    params["comm_proxy"]["waist1"] = 0.16f;
    auto yaw = params["controllers"]["trunk_controller"]["joint_config"]["joint3"]["motor_config"];
    yaw["run_mode"] = "mit";
    yaw["invert_direction"] = inverted;
    yaw["mit_kp"] = 23.0f;
    yaw["mit_kd"] = 1.5f;
    CommProxyRuntimeConfig runtime;
    UnifiedMotorState motors;
    require(loadCommProxyRuntimeConfig(root, "mz2603_collection_test", runtime), "MZ2603 config failed");
    require(motors.yaml_init(root, {"kt", "limit_l", "limit_r"}, "mz2603_collection_test"),
            "MZ2603 motors failed");
    auto& topology = MotorTopology::instance();
    std::string error;
    require(topology.configureWaistJointOrder(runtime.waist_joint_mapping.motor_order, motors, &error) &&
            topology.configureFromMotorState(motors, &error), "MZ2603 topology failed");
    require(runtime.parallel_mechanisms.size() == 1, "expected MZ2603 parallel waist");
    ParallelMechanismControlAdapter waist(runtime.parallel_mechanisms.front(),
        params["comm_proxy"]["parallel_mechanisms"]["waist"]["geometry"], topology, motors);
    CommandCache cache(topology, runtime.data_collection_joints,
                       runtime.position_limit_prediction, runtime.gripper_command);
    cache.initializeDefaults(motors);
    MotorCache feedback(topology, motors);
    SpiFrameBuilder builder(topology, cache, feedback, {&waist});
    const auto now = std::chrono::steady_clock::now();
    for (const auto* name : {"Waist1_Joint", "Waist2_Joint", "Waist3_Joint"}) {
        const auto slot = topology.findByJointName(name).value();
        MotorFeedbackSample sample;
        sample.motor_id = topology.protocolMotorId(slot.group, slot.motor_index);
        feedback.updateMotorState(topology.canId(slot.group), sample.motor_id, sample, now);
        require(cache.applyBodyCommand(slot, 0.03f, 0.4f, 0.7f), "MZ2603 upstream command failed");
    }
    const auto frame = builder.build(0, now);
    const auto slot = topology.findByJointName("Waist1_Joint").value();
    const auto& command = frame.motor_waist.motors[slot.motor_index];
    require(command.mode_id == static_cast<uint8_t>(ControlMode::MIT), "MZ2603 yaw must retain MIT");
    require(std::abs(command.pos - (inverted ? -0.16f : 0.16f)) < 1e-6f &&
            command.vel == 0.0f && command.tor == 0.0f &&
            command.kp == 23.0f && command.kd == 1.5f, "MZ2603 yaw fixed command mismatch");
    const auto configured_waist_mode = static_cast<uint8_t>(waist.controlMode());
    for (int index : waist.slots())
        require(frame.motor_waist.motors[index].mode_id == configured_waist_mode,
                "MZ2603 parallel waist mode changed");
}
} // namespace

int main(int argc, char** argv)
{
    try {
        require(argc == 2, "expected config path");
        for (const auto* mode : {"mit", "velocity", "position"})
            for (bool inverted : {false, true}) check(YAML::LoadFile(argv[1]), mode, inverted, true);
        for (bool inverted : {false, true}) check(YAML::LoadFile(argv[1]), "mit", inverted, false);
        for (bool inverted : {false, true}) checkMz2603Yaw(YAML::LoadFile(argv[1]), inverted);
        std::cout << "collection command checks passed (standalone MIT/VEL/POS and MZ2603 MIT yaw with parallel waist)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "collection command test failed: " << error.what() << '\n';
        return 1;
    }
}
