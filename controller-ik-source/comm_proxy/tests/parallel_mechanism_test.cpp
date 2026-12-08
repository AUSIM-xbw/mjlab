// Config-driven structural test for every parallel mechanism.
//
// The YAML configuration is the single source of truth: the test enumerates
// comm_proxy.parallel_mechanisms, and reads each mechanism's geometry,
// coordinate_names, coordinate_ranges, structural joints, actuator joints and
// run_mode from it. For every configured mechanism both paths are covered in
// every supported control mode:
//
//   cmd   - prepareCommand() turns structural targets into actuator commands
//           and motorCommandPair() routes them to this mechanism's own slots;
//   state - forwardState() turns actuator feedback back into a structural
//           state, and must reproduce the commanded structural target.
//
// No joint name, mechanism name, range value or motor slot is hardcoded here.

#include "adapter/parallel_mechanism_control_adapter.h"
#include "data/config_loader.h"
#include "data/motor_topology.h"
#include "data/unified_motor_state.h"

#include <yaml-cpp/yaml.h>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr double kPositionTolerance = 1e-6;
constexpr int kCheckedModes = 3;

int fail(const std::string& message)
{
    std::cerr << "parallel mechanism test failed: " << message << '\n';
    return 1;
}

bool isFinite(double value)
{
    return std::isfinite(value);
}

double nan()
{
    return std::numeric_limits<double>::quiet_NaN();
}

const char* modeLabel(ControlMode mode)
{
    switch (mode) {
    case ControlMode::POS: return "position";
    case ControlMode::VEL: return "velocity";
    case ControlMode::TOR: return "torque";
    default: return "unsupported";
    }
}

YAML::Node commProxyNode(const YAML::Node& root)
{
    return root["comm_proxy"]["ros__parameters"]["comm_proxy"];
}

// Rewrites run_mode for one joint entry, matched by its configured joint name.
// The motor catalogue lives next to comm_proxy under ros__parameters.
void setRunMode(YAML::Node& root, const std::string& joint_name, const char* mode)
{
    YAML::Node controllers = root["comm_proxy"]["ros__parameters"]["controllers"];
    if (!controllers || !controllers.IsMap()) return;
    for (const auto& controller : controllers) {
        YAML::Node joint_config = controller.second["joint_config"];
        if (!joint_config || !joint_config.IsMap()) continue;
        for (const auto& entry : joint_config) {
            YAML::Node joint = entry.second;
            const YAML::Node name = joint["name"];
            if (!name) continue;
            if (name.as<std::string>() == joint_name) {
                joint["motor_config"]["run_mode"] = mode;
            }
        }
    }
}

// Rewrites run_mode for the actuator joints owned by one mechanism so the same
// configuration can drive the adapter in every supported control mode.
YAML::Node modeFixture(
    const YAML::Node& root,
    const ParallelMechanismConfig& config,
    const char* mode)
{
    YAML::Node clone = YAML::Clone(root);
    for (std::size_t index = 0; index < 2; ++index) {
        setRunMode(clone, config.actuator_joints[index], mode);
    }
    return clone;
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
    return isFinite(lower) && isFinite(upper) && upper > lower;
}

// A target strictly inside the configured range. The margin keeps the command
// away from both ends, so a float rounding error can never push a valid
// request onto a rejected boundary.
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
        const YAML::Node root = YAML::LoadFile(argv[1]);
        CommProxyRuntimeConfig runtime;
        if (!loadCommProxyRuntimeConfig(root, argv[1], runtime)) {
            return fail("runtime configuration did not load");
        }
        if (runtime.parallel_mechanisms.empty()) {
            std::cout << "no parallel mechanism configured; nothing to check\n";
            return 0;
        }

        const YAML::Node comm_proxy = commProxyNode(root);
        auto& topology = MotorTopology::instance();
        int mechanisms_checked = 0;
        int commands_checked = 0;
        int states_checked = 0;
        std::vector<std::string> checked_names;

        for (const auto& config : runtime.parallel_mechanisms) {
            const YAML::Node geometry =
                comm_proxy["parallel_mechanisms"][config.name]["geometry"];
            if (!geometry || !geometry.IsMap()) {
                return fail("missing geometry for parallel mechanism '" + config.name + "'");
            }
            std::array<std::string, 2> axes{};
            if (!coordinateNames(geometry, axes)) {
                return fail("parallel mechanism '" + config.name +
                            "' needs exactly two coordinate_names");
            }
            std::array<double, 2> lower{};
            std::array<double, 2> upper{};
            for (std::size_t index = 0; index < 2; ++index) {
                if (!coordinateRange(geometry, axes[index], lower[index], upper[index])) {
                    return fail("parallel mechanism '" + config.name +
                                "' has no usable coordinate_ranges." + axes[index]);
                }
            }

            std::string error;
            std::array<bool, 3> modes_covered{{false, false, false}};
            for (const char* mode : {"position", "velocity", "torque"}) {
                const YAML::Node fixture = modeFixture(root, config, mode);
                UnifiedMotorState motors;
                if (!motors.yaml_init(fixture, {"kt", "limit_l", "limit_r"}, argv[1])) {
                    return fail(config.name + " fixture failed to load in " +
                                mode + " mode");
                }
                if (!topology.configureWaistJointOrder(
                        runtime.waist_joint_mapping.motor_order, motors, &error) ||
                    !topology.configureFromMotorState(motors, &error)) {
                    return fail(config.name + " topology failed in " + mode +
                                " mode: " + error);
                }

                ParallelMechanismControlAdapter adapter(config, geometry, topology, motors);
                const ControlMode control_mode = adapter.controlMode();
                if (control_mode == ControlMode::QUERY || control_mode == ControlMode::MIT) {
                    return fail(config.name + " does not report a parallel control mode in " +
                                mode + " mode");
                }
                if (control_mode == ControlMode::POS) modes_covered[0] = true;
                if (control_mode == ControlMode::VEL) modes_covered[1] = true;
                if (control_mode == ControlMode::TOR) modes_covered[2] = true;
                const std::string label =
                    config.name + "/" + modeLabel(control_mode);

                const bool torque = control_mode == ControlMode::TOR;
                std::array<ParallelWaistAxisCommand, 2> input{};
                for (std::size_t index = 0; index < 2; ++index) {
                    if (torque) {
                        input[index] = {
                            static_cast<float>(nan()), static_cast<float>(nan()),
                            index == 0 ? 3.0f : -1.5f};
                    } else {
                        const double position = insideTarget(
                            lower[index], upper[index], index == 0 ? 0.35 : 0.65);
                        input[index] = {
                            static_cast<float>(position),
                            index == 0 ? 0.05f : -0.04f, 0.0f};
                    }
                }

                // Infinity is a malformed command in every mode.
                {
                    std::array<ParallelWaistAxisCommand, 2> malformed = input;
                    malformed[0].pos = static_cast<float>(std::numeric_limits<double>::infinity());
                    PreparedParallelCommand rejected;
                    if (adapter.prepareCommand(malformed, rejected, &error)) {
                        return fail(label + " accepted an infinite structural position");
                    }
                }

                PreparedParallelCommand prepared;
                if (torque) {
                    // Torque mapping needs the measured actuator position.
                    if (adapter.prepareCommand(input, prepared, &error)) {
                        return fail(label +
                                    " accepted a torque command without measured actuator feedback");
                    }
                    if (!adapter.prepareCommand(input, prepared, &error,
                                                std::array<double, 2>{{0.0, 0.0}})) {
                        return fail(label + " command failed: " + error);
                    }
                    for (std::size_t index = 0; index < 2; ++index) {
                        if (!isFinite(prepared.actuator_efforts[index])) {
                            return fail(label + " produced a non-finite actuator effort");
                        }
                    }
                } else {
                    if (!adapter.prepareCommand(input, prepared, &error)) {
                        return fail(label + " command failed: " + error);
                    }
                    for (std::size_t index = 0; index < 2; ++index) {
                        if (!isFinite(prepared.actuator_positions[index]) ||
                            !isFinite(prepared.raw_actuator_positions[index])) {
                            return fail(label + " produced a non-finite actuator position");
                        }
                        if (control_mode == ControlMode::VEL &&
                            !isFinite(prepared.actuator_velocities[index])) {
                            return fail(label + " produced a non-finite actuator velocity");
                        }
                    }
                }
                ++commands_checked;

                // The command must be routed to this mechanism's own actuators.
                const BodyCommandPair pair = adapter.motorCommandPair(prepared);
                if (pair.first_slot.group != adapter.group() ||
                    pair.first_slot.motor_index != adapter.slots()[0] ||
                    pair.second_slot.group != adapter.group() ||
                    pair.second_slot.motor_index != adapter.slots()[1]) {
                    return fail(label + " routed its command to foreign actuator slots");
                }
                adapter.commitCommand(prepared);

                // A positional axis holds its last accepted target on NaN.
                if (!torque) {
                    const std::array<ParallelWaistAxisCommand, 2> hold{{
                        {static_cast<float>(nan()), static_cast<float>(nan()),
                         static_cast<float>(nan())},
                        {static_cast<float>(nan()), static_cast<float>(nan()),
                         static_cast<float>(nan())}}};
                    PreparedParallelCommand held;
                    if (!adapter.prepareCommand(hold, held, &error)) {
                        return fail(label + " rejected a hold after a valid target: " + error);
                    }
                    for (std::size_t index = 0; index < 2; ++index) {
                        if (std::abs(held.structural_targets[index].pos -
                                     prepared.structural_targets[index].pos) >
                            kPositionTolerance) {
                            return fail(label + " hold moved the structural target of " +
                                        axes[index]);
                        }
                    }
                }

                // The state path must reproduce the commanded structural pose.
                const std::array<double, 2> motor_position = prepared.raw_actuator_positions;
                const std::array<double, 2> motor_velocity =
                    control_mode == ControlMode::VEL
                        ? std::array<double, 2>{{
                              prepared.actuator_velocities[0], prepared.actuator_velocities[1]}}
                        : std::array<double, 2>{{0.0, 0.0}};
                const std::array<double, 2> motor_effort =
                    torque
                        ? std::array<double, 2>{{
                              prepared.actuator_efforts[0], prepared.actuator_efforts[1]}}
                        : std::array<double, 2>{{0.0, 0.0}};

                const ParallelStructuralState state = adapter.forwardState(
                    motor_position, motor_velocity, motor_effort,
                    std::array<bool, 2>{{true, true}});
                if (!state.error.empty()) {
                    return fail(label + " state failed: " + state.error);
                }
                for (std::size_t index = 0; index < 2; ++index) {
                    if (!isFinite(state.position[index])) {
                        return fail(label + " produced a non-finite structural position of " +
                                    axes[index]);
                    }
                    if (std::abs(state.position[index] -
                                 prepared.structural_targets[index].pos) > kPositionTolerance) {
                        return fail(label + " structural state " + axes[index] +
                                    " does not match the commanded target");
                    }
                }
                if (control_mode == ControlMode::VEL) {
                    for (std::size_t index = 0; index < 2; ++index) {
                        if (!isFinite(state.velocity[index]) ||
                            std::abs(state.velocity[index] - input[index].vel) > 1e-6) {
                            return fail(label + " structural velocity of " + axes[index] +
                                        " does not match the command");
                        }
                    }
                }
                if (torque) {
                    for (std::size_t index = 0; index < 2; ++index) {
                        if (!isFinite(state.effort[index]) ||
                            std::abs(state.effort[index] - input[index].effort) > 1e-6) {
                            return fail(label + " structural effort of " + axes[index] +
                                        " does not match the command");
                        }
                    }
                }
                ++states_checked;

                // Incomplete feedback must never be presented as a state.
                const ParallelStructuralState partial = adapter.forwardState(
                    motor_position, motor_velocity, motor_effort,
                    std::array<bool, 2>{{true, false}});
                if (partial.error.empty() || finite(partial.position[0])) {
                    return fail(label + " reported a structural state with incomplete feedback");
                }
            }

            for (const bool covered : modes_covered) {
                if (!covered) {
                    return fail(config.name +
                                " did not exercise every supported control mode");
                }
            }

            // Both actuators of one mechanism must share one control mode.
            {
                YAML::Node mismatched = YAML::Clone(root);
                setRunMode(mismatched, config.actuator_joints[0], "position");
                setRunMode(mismatched, config.actuator_joints[1], "velocity");
                UnifiedMotorState mismatched_motors;
                std::string mismatch_error;
                if (!mismatched_motors.yaml_init(
                        mismatched, {"kt", "limit_l", "limit_r"}, argv[1]) ||
                    !topology.configureWaistJointOrder(
                        runtime.waist_joint_mapping.motor_order,
                        mismatched_motors, &mismatch_error) ||
                    !topology.configureFromMotorState(mismatched_motors, &mismatch_error)) {
                    return fail(config.name + " mismatch fixture failed to load: " +
                                mismatch_error);
                }
                bool rejected = false;
                try {
                    ParallelMechanismControlAdapter mismatched_adapter(
                        config, geometry, topology, mismatched_motors);
                    (void)mismatched_adapter;
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                if (!rejected) {
                    return fail(config.name +
                                " accepted actuators with mismatched run_mode");
                }
            }

            // ------------------------------------------------------------------
            // Geometry items, ported from the former solver smoke test but read
            // from this mechanism's own configuration instead of fixed numbers.
            // ------------------------------------------------------------------
            ParallelMechanismAdapter solver(geometry);
            solver.setActuatorOrder({config.actuator_joints[0], config.actuator_joints[1]});

            // IK -> FK must round trip over the whole configured range, and the
            // first frame after startup must not depend on a cached pose.
            constexpr int kGridSteps = 12;
            int reachable_grid_poses = 0;
            for (int first_step = 0; first_step <= kGridSteps; ++first_step) {
                const double first_target =
                    lower[0] + (upper[0] - lower[0]) * first_step / kGridSteps;
                for (int second_step = 0; second_step <= kGridSteps; ++second_step) {
                    const double second_target =
                        lower[1] + (upper[1] - lower[1]) * second_step / kGridSteps;
                    ParallelMechanismAdapter cold_solver(geometry);
                    cold_solver.setActuatorOrder(
                        {config.actuator_joints[0], config.actuator_joints[1]});
                    double actuator_first = 0.0;
                    double actuator_second = 0.0;
                    double recovered_first = 0.0;
                    double recovered_second = 0.0;
                    if (!cold_solver.inverseRollPitch(
                            first_target, second_target,
                            actuator_first, actuator_second, &error)) {
                        continue;
                    }
                    if (!cold_solver.forwardWaist(
                            actuator_first, actuator_second,
                            recovered_first, recovered_second, &error)) {
                        return fail(config.name + " cold-start FK failed after valid IK at [" +
                                    axes[0] + "=" + std::to_string(first_target) + ", " +
                                    axes[1] + "=" + std::to_string(second_target) + "]: " + error);
                    }
                    if (std::abs(recovered_first - first_target) > kPositionTolerance ||
                        std::abs(recovered_second - second_target) > kPositionTolerance) {
                        return fail(config.name + " cold-start FK mismatch at [" +
                                    axes[0] + "=" + std::to_string(first_target) + ", " +
                                    axes[1] + "=" + std::to_string(second_target) + "]");
                    }
                    ++reachable_grid_poses;
                }
            }
            if (reachable_grid_poses == 0) {
                return fail(config.name +
                            " has no reachable pose inside its configured coordinate_ranges");
            }

            // Velocity and effort mapping must satisfy virtual work.
            {
                const double midpoint_first = insideTarget(lower[0], upper[0], 0.5);
                const double midpoint_second = insideTarget(lower[1], upper[1], 0.5);
                const std::array<double, 2> structural_position{
                    {midpoint_first, midpoint_second}};
                const std::array<double, 2> structural_velocity{{0.17, -0.09}};
                const std::array<double, 2> structural_effort{{5.0, -2.0}};
                std::array<double, 2> actuator_position{};
                std::array<double, 2> actuator_velocity{};
                if (!solver.structuralVelocityToActuator(
                        structural_position, structural_velocity,
                        actuator_position, actuator_velocity, &error)) {
                    return fail(config.name + " structuralVelocityToActuator failed: " + error);
                }
                std::array<double, 2> recovered_position{};
                std::array<double, 2> recovered_velocity{};
                if (!solver.actuatorVelocityToStructural(
                        actuator_position, actuator_velocity,
                        recovered_position, recovered_velocity, &error)) {
                    return fail(config.name + " actuatorVelocityToStructural failed: " + error);
                }
                for (std::size_t index = 0; index < 2; ++index) {
                    if (std::abs(recovered_position[index] - structural_position[index]) >
                            kPositionTolerance ||
                        std::abs(recovered_velocity[index] - structural_velocity[index]) >
                            kPositionTolerance) {
                        return fail(config.name + " velocity mapping does not round trip");
                    }
                }
                std::array<double, 2> effort_position{};
                std::array<double, 2> actuator_effort{};
                if (!solver.structuralEffortToActuator(
                        actuator_position, structural_effort,
                        effort_position, actuator_effort, &error)) {
                    return fail(config.name + " structuralEffortToActuator failed: " + error);
                }
                std::array<double, 2> recovered_effort_position{{123.0, -456.0}};
                std::array<double, 2> recovered_effort{};
                if (!solver.actuatorEffortToStructural(
                        actuator_position, actuator_effort,
                        recovered_effort_position, recovered_effort, &error)) {
                    return fail(config.name + " actuatorEffortToStructural failed: " + error);
                }
                for (std::size_t index = 0; index < 2; ++index) {
                    if (std::abs(recovered_effort_position[index] - structural_position[index]) >
                            kPositionTolerance ||
                        std::abs(recovered_effort[index] - structural_effort[index]) >
                            kPositionTolerance) {
                        return fail(config.name + " effort mapping does not round trip");
                    }
                }
                const double structural_power =
                    structural_effort[0] * structural_velocity[0] +
                    structural_effort[1] * structural_velocity[1];
                const double actuator_power =
                    actuator_effort[0] * actuator_velocity[0] +
                    actuator_effort[1] * actuator_velocity[1];
                if (std::abs(structural_power - actuator_power) > 1e-7) {
                    return fail(config.name + " violates virtual work");
                }
            }

            // Feedback is state estimation, not command validation: a mechanism
            // can coast just beyond its command range, and FK must still report
            // that physically reachable pose instead of clipping it.
            {
                const std::array<double, 2> spans{{
                    upper[0] - lower[0], upper[1] - lower[1]}};
                YAML::Node widened = YAML::Clone(geometry);
                YAML::Node ranges = widened["coordinate_ranges"];
                ranges[axes[0]]["min"] = lower[0] - 0.5 * spans[0];
                ranges[axes[0]]["max"] = upper[0] + 0.5 * spans[0];
                ranges[axes[1]]["min"] = lower[1] - 0.5 * spans[1];
                ranges[axes[1]]["max"] = upper[1] + 0.5 * spans[1];
                ParallelMechanismAdapter physical(widened);
                physical.setActuatorOrder(
                    {config.actuator_joints[0], config.actuator_joints[1]});

                const std::array<std::array<double, 2>, 4> coast_samples{{
                    {{lower[0] - 0.05 * spans[0], insideTarget(lower[1], upper[1], 0.5)}},
                    {{upper[0] + 0.05 * spans[0], insideTarget(lower[1], upper[1], 0.5)}},
                    {{insideTarget(lower[0], upper[0], 0.5), lower[1] - 0.05 * spans[1]}},
                    {{insideTarget(lower[0], upper[0], 0.5), upper[1] + 0.05 * spans[1]}},
                }};
                int reachable_coast_samples = 0;
                for (const auto& sample : coast_samples) {
                    double actuator_first = 0.0;
                    double actuator_second = 0.0;
                    if (!physical.inverseRollPitch(
                            sample[0], sample[1], actuator_first, actuator_second, &error)) {
                        continue;
                    }
                    ++reachable_coast_samples;
                    double rejected_first = 0.0;
                    double rejected_second = 0.0;
                    ParallelMechanismAdapter commanded(geometry);
                    commanded.setActuatorOrder(
                        {config.actuator_joints[0], config.actuator_joints[1]});
                    if (commanded.inverseRollPitch(
                            sample[0], sample[1], rejected_first, rejected_second, &error)) {
                        return fail(config.name +
                                    " accepted a command outside its coordinate_ranges at [" +
                                    axes[0] + "=" + std::to_string(sample[0]) + ", " +
                                    axes[1] + "=" + std::to_string(sample[1]) + "]");
                    }
                    double recovered_first = 0.0;
                    double recovered_second = 0.0;
                    if (!commanded.forwardWaist(
                            actuator_first, actuator_second,
                            recovered_first, recovered_second, &error)) {
                        return fail(config.name +
                                    " rejected reachable feedback outside its coordinate_ranges: " +
                                    error);
                    }
                    if (std::abs(recovered_first - sample[0]) > kPositionTolerance ||
                        std::abs(recovered_second - sample[1]) > kPositionTolerance) {
                        return fail(config.name +
                                    " clipped a reachable out-of-range feedback pose");
                    }
                }
                if (reachable_coast_samples == 0) {
                    return fail(config.name +
                                " had no reachable coast sample beyond its command range");
                }
            }

            ++mechanisms_checked;
            checked_names.push_back(
                config.name + "(" + config.structural_joints[0] + "," +
                config.structural_joints[1] + ")");
        }

        std::cout << "parallel mechanism cmd/state test passed: mechanisms="
                  << mechanisms_checked << " commands=" << commands_checked
                  << " states=" << states_checked
                  << " modes_per_mechanism=" << kCheckedModes << " [";
        for (std::size_t index = 0; index < checked_names.size(); ++index) {
            std::cout << (index == 0 ? "" : ", ") << checked_names[index];
        }
        std::cout << "]\n";
    } catch (const std::exception& error) {
        return fail(error.what());
    }
    return 0;
}
