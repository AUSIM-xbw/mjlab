#include "adapter/parallel_mechanism_control_adapter.h"
#include "data/motor_cache.h"
#include "physical/spi_frame_builder.h"

#include <Eigen/Core>
#include <Eigen/LU>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool value, const std::string& message)
{
    if (!value) throw std::runtime_error(message);
}

void near(double actual, double expected, const std::string& message)
{
    require(std::isfinite(actual) && std::abs(actual - expected) < 2e-5,
            message + ": actual=" + std::to_string(actual) +
            " expected=" + std::to_string(expected));
}

YAML::Node motorConfig(YAML::Node root, const std::string& name)
{
    for (auto controller : root["comm_proxy"]["ros__parameters"]["controllers"]) {
        for (auto entry : controller.second["joint_config"]) {
            if (entry.second["name"].as<std::string>() == name) return entry.second["motor_config"];
        }
    }
    throw std::runtime_error("missing motor " + name);
}

void checkMechanism(const YAML::Node& original, ParallelMechanismConfig config, bool calibrated)
{
    auto root = YAML::Clone(original);
    auto geometry = root["comm_proxy"]["ros__parameters"]["comm_proxy"]
                        ["parallel_mechanisms"][config.name]["geometry"];
    if (calibrated) {
        geometry["motor_zero_positions"] = std::vector<double>{0.12, -0.08};
        geometry["motor_direction"] = std::vector<double>{-1.0, 1.0};
        geometry["motor_reduction_ratio"] = std::vector<double>{1.3, 0.8};
        std::swap(config.actuator_joints[0], config.actuator_joints[1]);
    }
    for (std::size_t i = 0; i < 2; ++i) {
        auto motor = motorConfig(root, config.actuator_joints[i]);
        motor["run_mode"] = "mit";
        motor["mit_kp"] = i == 0 ? 45.0 : 75.0;
        motor["mit_kd"] = i == 0 ? 1.3 : 2.4;
        motor["calibration_kp"] = i == 0 ? 15.0 : 25.0;
        motor["calibration_kd"] = i == 0 ? 0.5 : 0.8;
        motor["pos_limit"] = std::vector<double>{-10.0, 10.0};
        motor["velocity_servo_max_target_step"] = 0.0;
    }
    auto& topology = MotorTopology::instance();
    std::string error;
    UnifiedMotorState info;
    require(info.yaml_init(root, {}, "parallel MIT fixture"), "motor config load");
    require(topology.configureWaistJointOrder(
        root["comm_proxy"]["ros__parameters"]["comm_proxy"]["waist_motor_order"]
            .as<std::vector<std::string>>(), info, &error), error);
    require(topology.configureFromMotorState(info, &error), error);
    ParallelMechanismControlAdapter adapter(config, geometry, topology, info);
    require(adapter.controlMode() == ControlMode::MIT, "MIT mode rejected");
    ParallelMechanismAdapter reference(geometry);
    reference.setActuatorOrder({config.actuator_joints[0], config.actuator_joints[1]});
    auto inverse = [&](const Eigen::Vector2d& q) {
        Eigen::Vector2d theta;
        require(reference.inverseRollPitch(q[0], q[1], theta[0], theta[1], &error), error);
        return theta;
    };
    auto jacobian = [&](const Eigen::Vector2d& q) {
        // Independent numerical derivative checks calibration, order and units.
        Eigen::Matrix2d j;
        constexpr double eps = 1e-5;
        for (int i = 0; i < 2; ++i) {
            auto plus = q, minus = q;
            plus[i] += eps;
            minus[i] -= eps;
            j.col(i) = (inverse(plus) - inverse(minus)) / (2.0 * eps);
        }
        return j;
    };
    const Eigen::Vector2d q_target(0.08, 0.12), dq_target(0.11, -0.07), tau_target(1.3, -0.6);
    const Eigen::Vector2d q_measured(-0.03, 0.06);
    const auto theta = inverse(q_measured);
    const std::array<double, 2> measured{{theta[0], theta[1]}};
    const std::array<ParallelWaistAxisCommand, 2> target{{
        {static_cast<float>(q_target[0]), static_cast<float>(dq_target[0]), static_cast<float>(tau_target[0])},
        {static_cast<float>(q_target[1]), static_cast<float>(dq_target[1]), static_cast<float>(tau_target[1])}}};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    PreparedParallelCommand prepared;
    require(!adapter.prepareCommand(target, prepared, &error), "MIT accepted missing feedback");
    require(!adapter.prepareCommand(target, prepared, &error, std::array<double, 2>{nan, 0.0}),
            "MIT accepted nonfinite feedback");
    require(!adapter.prepareCommand({{{nan, nan, nan}, {nan, nan, nan}}}, prepared, &error, measured),
            "MIT accepted hold before first target");
    require(adapter.prepareCommand(target, prepared, &error, measured), error);
    const auto target_theta = inverse(q_target);
    const Eigen::Vector2d target_velocity = jacobian(q_target) * dq_target;
    const auto measured_j = jacobian(q_measured);
    const Eigen::Vector2d expected_effort = measured_j.transpose().fullPivLu().solve(tau_target);
    for (std::size_t i = 0; i < 2; ++i) {
        near(prepared.actuator_positions[i], target_theta[i], "MIT IK position");
        near(prepared.actuator_velocities[i], target_velocity[i], "MIT target velocity");
        near(prepared.actuator_efforts[i], expected_effort[i], "MIT measured-pose feedforward effort");
    }
    const Eigen::Vector2d actual_effort(prepared.actuator_efforts[0], prepared.actuator_efforts[1]);
    require((measured_j.transpose() * actual_effort - tau_target).norm() < 2e-5,
            "MIT virtual work mismatch");
    const auto moved_theta = inverse(Eigen::Vector2d(0.02, 0.09));
    PreparedParallelCommand moved;
    require(adapter.prepareCommand(target, moved, &error,
                                   std::array<double, 2>{moved_theta[0], moved_theta[1]}), error);
    require(moved.actuator_efforts != prepared.actuator_efforts,
            "MIT feedforward ignored changed measured pose");
    require(moved.actuator_positions == prepared.actuator_positions &&
            moved.actuator_velocities == prepared.actuator_velocities,
            "MIT position/velocity incorrectly depend on measured pose");

    MotorCache feedback(topology, info);
    CommandCache cache(topology, {}, {}, {});
    cache.initializeDefaults(info);
    cache.setParallelMotorSlots({{adapter.group(), adapter.slots()[0]},
                                {adapter.group(), adapter.slots()[1]}});
    SpiFrameBuilder builder(topology, cache, feedback,
                            std::vector<ParallelMechanismControlAdapter*>{&adapter});
    const auto now = std::chrono::steady_clock::now();
    auto update = [&](bool synchronized = true, bool finite = true) {
        for (std::size_t i = 0; i < 2; ++i) {
            MotorFeedbackSample sample{};
            sample.motor_id = topology.protocolMotorId(adapter.group(), adapter.slots()[i]);
            sample.pos = static_cast<float>(theta[i]);
            sample.vel = finite ? 0.03f : nan;
            feedback.updateMotorState(topology.canId(adapter.group()), sample.motor_id, sample,
                                      now - ((!synchronized && i == 1)
                                             ? std::chrono::milliseconds(1) : std::chrono::milliseconds(0)));
        }
    };
    auto submit = [&]() {
        require(adapter.prepareCommand(target, prepared, &error, measured), error);
        require(cache.applyBodyCommandPairs({adapter.motorCommandPair(prepared)}, &error), error);
        adapter.commitCommand(prepared);
    };
    auto wire = [&](const SPIMessage& frame, std::size_t axis) -> const MotorCmd& {
        // This test uses the configured waist pair in the MZ2603 fixed layout.
        require(adapter.group() == PhysicalGroup::Waist, "expected MZ2603 waist pair");
        return frame.motor_waist.motors[adapter.slots()[axis]];
    };
    auto check_stopped = [&](const SPIMessage& frame) {
        for (std::size_t i = 0; i < 2; ++i) {
            require(wire(frame, i).mode_id == static_cast<uint8_t>(ControlMode::QUERY),
                    "unsafe MIT pair did not enter QUERY together");
        }
    };
    update();
    submit();
    {
        MotorCommandModel first, second;
        first.enabled = second.enabled = true;
        first.mode = second.mode = ControlMode::MIT;
        first.force_stop = true;
        first.pos = second.pos = 0.3f;
        first.kp = second.kp = 50.0f;
        float previous[2]{};
        std::chrono::steady_clock::time_point times[2]{};
        bool valid[2]{};
        adapter.applyFrameSafetyAndSlew(first, second, true,
            {previous[0], times[0], valid[0]}, {previous[1], times[1], valid[1]}, now);
        require(first.mode == ControlMode::QUERY && second.mode == ControlMode::QUERY &&
                first.kp == 0.0f && second.kp == 0.0f,
                "one MIT force-stop left the paired position loop active");
    }
    auto frame = builder.build(1, now);
    for (std::size_t i = 0; i < 2; ++i) {
        const auto& cmd = wire(frame, i);
        const auto* motor = info.getMotorState(config.actuator_joints[i]);
        require(cmd.mode_id == static_cast<uint8_t>(ControlMode::MIT), "MIT wire mode changed");
        near(cmd.pos, target_theta[i], "SPI MIT position");
        near(cmd.vel, target_velocity[i], "SPI MIT velocity");
        near(cmd.tor, expected_effort[i], "SPI MIT feedforward effort");
        require(cmd.kp == motor->kp && cmd.kd == motor->kd, "motor MIT gains changed");
        const auto diagnostic = builder.lastTransmittedCommand(adapter.group(), adapter.slots()[i]);
        require(diagnostic && diagnostic->pos == cmd.pos && diagnostic->vel == cmd.vel &&
                diagnostic->tor == cmd.tor, "MIT diagnostics differ from SPI");
    }
    // Feedback path remains the inverse of the calibrated command mappings.
    const auto state = adapter.forwardState(measured, {0.0, 0.0},
        {prepared.actuator_efforts[0], prepared.actuator_efforts[1]}, {true, true});
    require(state.error.empty(), state.error);
    for (std::size_t i = 0; i < 2; ++i) {
        near(state.position[i], q_measured[i], "MIT structural feedback position");
        near(state.effort[i], tau_target[i], "MIT structural feedback effort");
    }
    adapter.commitCommand(prepared);
    require(adapter.prepareCommand({{{nan, nan, nan}, target[1]}}, prepared, &error, measured), error);
    require(prepared.structural_targets[0].pos == target[0].pos &&
            prepared.structural_targets[0].vel == 0.0f &&
            prepared.structural_targets[0].effort == 0.0f, "MIT hold semantics changed");
    auto invalid = target;
    invalid[0].pos = 20.0f;
    require(!adapter.prepareCommand(invalid, prepared, &error, measured), "unreachable MIT target accepted");
    invalid = target;
    invalid[0].effort = std::numeric_limits<float>::infinity();
    require(!adapter.prepareCommand(invalid, prepared, &error, measured), "infinite MIT effort accepted");
    // Bad mapped commands are rejected atomically by the existing motor guard.
    auto bad_pair = adapter.motorCommandPair(prepared);
    bad_pair.second_pos = 20.0f;
    require(!cache.applyBodyCommandPairs({bad_pair}, &error), "MIT motor limit bypassed");
    near(wire(builder.build(2, now), 0).pos, target_theta[0], "rejected pair changed first motor");

    update(false);
    check_stopped(builder.build(3, now));
    update(true, false);
    check_stopped(builder.build(4, now));
    update();
    check_stopped(builder.build(5, now + std::chrono::seconds(10)));
    cache.setTimeoutStopMode(true);
    check_stopped(builder.build(6, now));
    cache.setTimeoutStopMode(false);
    cache.setQueryOnlyMode(true);
    check_stopped(builder.build(7, now));
    cache.setQueryOnlyMode(false);
    require(cache.forceStopBodyCommandPair({adapter.group(), adapter.slots()[0]},
                                          {adapter.group(), adapter.slots()[1]}, &error), error);
    check_stopped(builder.build(8, now));
    submit();
    // Raw motor-debug commands must keep their existing actuator semantics.
    for (int slot : adapter.slots()) cache.updateMotorCommand(adapter.group(), slot, 0.02f, 0.3f, 0.4f);
    frame = builder.build(10, now);
    for (std::size_t i = 0; i < 2; ++i) {
        require(wire(frame, i).pos == 0.02f && wire(frame, i).vel == 0.3f && wire(frame, i).tor == 0.4f,
                "raw MIT motor command reinterpreted");
    }
    adapter.resetCommandTracking();
    require(!adapter.prepareCommand({{{nan, nan, nan}, target[1]}}, prepared, &error, measured),
            "MIT hold resurrected target after reset");

    // Runtime mode changes and rollback must synchronize the adapter and clear
    // structural holds. Otherwise RESTORE_MODE to a YAML MIT pair throws.
    adapter.setRuntimeControlMode(ControlMode::VEL);
    adapter.setRuntimeControlMode(ControlMode::MIT);
    require(!adapter.prepareCommand({{{nan, nan, nan}, target[1]}}, prepared, &error, measured),
            "mode switch revived a structural hold");
    MotorOperationRequest operation{MotorOperationType::SwitchMode,
        {config.actuator_joints[0], config.actuator_joints[1]}, "MIT", true};
    require(cache.validateMotorOperation(operation).empty(), "paired runtime MIT rejected");
    operation.joint_names.pop_back();
    require(cache.validateMotorOperation(operation) == "PARALLEL_PAIR_REQUIRED",
            "runtime MIT accepted a single actuator");
    operation.joint_names.push_back(config.actuator_joints[1]);
    const auto snapshots = feedback.getMotorSnapshots(topology.canId(adapter.group()),
        {topology.protocolMotorId(adapter.group(), adapter.slots()[0]),
         topology.protocolMotorId(adapter.group(), adapter.slots()[1])}, now);
    require(cache.applyMotorOperation(operation, snapshots, true).success,
            "paired runtime MIT operation failed");
    adapter.setRuntimeControlMode(cache.configuredMotorMode({adapter.group(), adapter.slots()[0]}));
    submit();
    frame = builder.build(11, now);
    for (std::size_t i = 0; i < 2; ++i) {
        const auto* motor = info.getMotorState(config.actuator_joints[i]);
        require(wire(frame, i).mode_id == static_cast<uint8_t>(ControlMode::MIT),
                "runtime MIT wire mode changed");
        near(wire(frame, i).kp, motor->calibration_kp, "runtime MIT calibration kp");
        near(wire(frame, i).kd, motor->calibration_kd, "runtime MIT calibration kd");
    }
    require(cache.rollbackMotorOperation(), "runtime MIT rollback failed");
    adapter.setRuntimeControlMode(cache.configuredMotorMode({adapter.group(), adapter.slots()[0]}));
    require(adapter.controlMode() == ControlMode::MIT, "rollback lost configured MIT mode");
    std::cout << config.name << (calibrated ? " calibrated" : " production") << " MIT mapping passed\n";
}
} // namespace

int main(int argc, char** argv)
{
    try {
        require(argc == 2, "expected MZ2603 config path");
        const auto root = YAML::LoadFile(argv[1]);
        CommProxyRuntimeConfig runtime;
        require(loadCommProxyRuntimeConfig(root, argv[1], runtime), "runtime config load");
        require(!runtime.parallel_mechanisms.empty(), "no configured parallel mechanisms");
        for (const auto& config : runtime.parallel_mechanisms) {
            checkMechanism(root, config, false);
            checkMechanism(root, config, true);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
