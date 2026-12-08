#pragma once

#include "data/config_loader.h"
#include "data/command_cache.h"
#include "data/motor_models.h"
#include "data/motor_topology.h"
#include "data/unified_motor_state.h"
#include "kinematics/parallel_mechanism_adapter.h"
#include "kinematics/parallel_waist_command_tracker.h"

#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

struct PreparedParallelCommand {
    std::array<ParallelWaistAxisCommand, 2> structural_targets{};
    std::array<double, 2> raw_actuator_positions{};
    std::array<float, 2> actuator_positions{};
    std::array<float, 2> actuator_velocities{};
    std::array<float, 2> actuator_efforts{};
};

struct ParallelStructuralState {
    std::array<double, 2> position{};
    std::array<double, 2> velocity{};
    std::array<double, 2> effort{};
    std::string error;
};

struct ParallelActuatorFeedback {
    std::array<double, 2> position{};
    std::array<double, 2> velocity{};
    std::array<double, 2> effort{};
};

struct ParallelMotorPair {
    PhysicalGroup group{};
    std::array<int, 2> slots{};
};

struct ParallelMotorSlewState {
    float& last_velocity;
    std::chrono::steady_clock::time_point& last_time;
    bool& valid;
};

class MotorCache;

// One independently configured two-actuator mechanism. ROS and SPI code call
// this adapter for structural commands, feedback, and linked motor safety.
class ParallelMechanismControlAdapter {
public:
    ParallelMechanismControlAdapter(
        const ParallelMechanismConfig& config,
        const YAML::Node& geometry,
        const MotorTopology& topology,
        const UnifiedMotorState& motor_info);
    // Keeps the pre-existing SPI pair test interface without geometry setup.
    ParallelMechanismControlAdapter(
        const ParallelMotorPair& pair,
        const MotorTopology& topology);

    const std::string& name() const { return config_.name; }
    const std::string& structuralJoint(std::size_t index) const { return config_.structural_joints.at(index); }
    const std::string& actuatorJoint(std::size_t index) const { return config_.actuator_joints.at(index); }
    PhysicalGroup group() const { return group_; }
    const std::array<int, 2>& slots() const { return slots_; }
    bool isWaist() const { return config_.waist_role; }
    ControlMode controlMode() const { return control_mode_; }
    void setRuntimeControlMode(ControlMode mode);
    ParallelMotorPair motorPair() const { return {group_, slots_}; }
    std::optional<std::size_t> structuralIndex(const std::string& joint_name) const;
    std::optional<std::size_t> actuatorIndex(PhysicalGroup group, int slot) const;

    // TOR and MIT require synchronized measured actuator positions for effort
    // mapping. MIT retains all three target fields in actuator coordinates.
    bool prepareCommand(
        const std::array<ParallelWaistAxisCommand, 2>& input,
        PreparedParallelCommand& prepared,
        std::string* error = nullptr,
        const std::optional<std::array<double, 2>>& measured_actuator_position = std::nullopt);
    BodyCommandPair motorCommandPair(const PreparedParallelCommand& prepared) const;
    void commitCommand(const PreparedParallelCommand& prepared);
    void resetCommandTracking();
    ParallelStructuralState forwardState(
        const std::array<double, 2>& motor_position,
        const std::array<double, 2>& motor_velocity,
        const std::array<double, 2>& motor_effort,
        const std::array<bool, 2>& feedback_available);

    bool readSynchronizedFeedback(
        const MotorTopology& topology,
        const MotorCache& motor_cache,
        std::chrono::steady_clock::time_point now,
        ParallelActuatorFeedback& feedback) const;

    bool readFrameFeedback(
        const MotorTopology& topology,
        const MotorCache& motor_cache,
        std::chrono::steady_clock::time_point now,
        std::vector<float>& current_pos,
        std::vector<float>& current_vel) const;
    bool applyFrameSafetyAndSlew(
        MotorCommandModel& first,
        MotorCommandModel& second,
        bool feedback_ok,
        ParallelMotorSlewState first_slew,
        ParallelMotorSlewState second_slew,
        std::chrono::steady_clock::time_point now) const;

private:
    ParallelMechanismConfig config_;
    PhysicalGroup group_;
    std::array<int, 2> slots_{};
    ControlMode control_mode_{ControlMode::QUERY};
    std::unique_ptr<ParallelMechanismAdapter> solver_;
    ParallelWaistCommandTracker tracker_;
};
