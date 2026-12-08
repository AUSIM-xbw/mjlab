#pragma once

#include "data/config_loader.h"
#include "data/motor_models.h"
#include "data/motor_topology.h"
#include "data/unified_motor_state.h"
#include "data/motor_operation.h"
#include "data/motor_cache.h"

#include <chrono>
#include <mutex>
#include <optional>
#include <vector>

using ResolvedMotorCommand = MotorCommandModel;

struct BodyCommandPair {
    MotorSlot first_slot;
    float first_pos = 0.0f;
    float first_vel = 0.0f;
    float first_tor = 0.0f;
    MotorSlot second_slot;
    float second_pos = 0.0f;
    float second_vel = 0.0f;
    float second_tor = 0.0f;
};

class CommandCache
{
public:
    CommandCache(
        const MotorTopology& topology,
        const DataCollectionJointConfigSet& data_collection_config,
        const PositionLimitPredictionConfig& position_limit_prediction_config,
        const GripperCommandConfig& gripper_command_config);

    void initializeDefaults(const UnifiedMotorState& motor_info);
    float resolveBodyCommandEffort(const MotorSlot& slot, float upstream_effort) const;
    bool isDamiaoMotor(const MotorSlot& slot) const;
    ControlMode configuredMotorMode(const MotorSlot& slot) const;
    void setParallelMotorSlots(const std::vector<MotorSlot>& slots);

    bool applyBodyCommand(const MotorSlot& slot, float pos, float vel, float tor);
    bool applyBodyCommandPair(
        const MotorSlot& first_slot,
        float first_pos,
        float first_vel,
        float first_tor,
        const MotorSlot& second_slot,
        float second_pos,
        float second_vel,
        float second_tor,
        std::string* error = nullptr);
    bool applyBodyCommandPairs(
        const std::vector<BodyCommandPair>& pairs,
        std::string* error = nullptr);
    bool forceStopBodyCommandPair(
        const MotorSlot& first_slot,
        const MotorSlot& second_slot,
        std::string* error = nullptr);
    bool holdBodyCommand(const MotorSlot& slot);
    void clearGroupCommands(PhysicalGroup group);
    void setArmCommandsBlocked(bool blocked);
    bool updateMotorCommand(PhysicalGroup group, int motor_index, float pos, float vel, float tor);
    void setQueryOnlyMode(bool enabled);
    bool isQueryOnlyMode() const;
    // Checks syntax/capabilities without modifying state; execute revalidates under the same lock.
    std::string validateMotorOperation(const MotorOperationRequest& request) const;
    MotorOperationResult applyMotorOperation(
        const MotorOperationRequest& request, const std::vector<MotorCacheSnapshot>& feedback,
        bool transactional = false);
    void commitMotorOperation();
    bool rollbackMotorOperation();
    std::vector<MotorOperationStatus> motorOperationStatus() const;
    bool hasMotorOperations() const;
    bool hasMotorOperationOutput(const MotorSlot& slot) const;
    void stopMotorOperations(const std::string& reason, const std::vector<std::string>& names = {}) const;
    // Refreshes only Action-sourced outputs. Faults invalidate temporary holds.
    void refreshMotorOperationFeedback(PhysicalGroup group,
        const std::vector<MotorCacheSnapshot>& feedback, MotorOperationTime now) const;
    void setTimeoutStopMode(bool enabled);

    void markGroupCommandReceived(PhysicalGroup group);
    bool hasGroupCommand(PhysicalGroup group) const;
    bool hasAnyCommand() const;

    ResolvedMotorCommand resolve(
        PhysicalGroup group,
        int motor_index,
        float current_pos,
        float current_vel,
        std::chrono::steady_clock::time_point now) const;
    std::vector<ResolvedMotorCommand> resolveGroup(
        PhysicalGroup group,
        const std::vector<float>& current_pos,
        const std::vector<float>& current_vel,
        std::chrono::steady_clock::time_point now) const;

private:
    struct GroupState {
        std::vector<uint8_t> motor_id;
        std::vector<float> pos;
        std::vector<float> vel;
        std::vector<float> tor;
        std::vector<float> default_kp;
        std::vector<float> default_kd;
        std::vector<float> default_vel_limit;
        std::vector<float> pos_limit_min;
        std::vector<float> pos_limit_max;
        std::vector<float> velocity_servo_kp;
        std::vector<float> velocity_servo_kd;
        std::vector<float> velocity_servo_position_deadband;
        std::vector<float> velocity_servo_target_delta_threshold;
        std::vector<float> velocity_servo_max_target_step;
        std::vector<float> velocity_servo_acceleration_limit;
        std::vector<bool> velocity_servo_target_stable;
        std::vector<ControlMode> default_mode_id;
        std::vector<bool> position_limit_enabled;
        std::vector<bool> is_gripper_motor;
        std::vector<float> gripper_ros_closed;
        std::vector<float> gripper_ros_open;
        std::vector<float> gripper_spi_closed;
        std::vector<float> gripper_spi_open;
        std::vector<bool> data_collection_enabled;
        std::vector<float> data_collection_pos;
        std::vector<bool> has_control;
        std::vector<uint64_t> command_revision;
        std::vector<bool> velocity_hold;
        std::vector<bool> safety_stop;
        std::vector<bool> invert_direction;
        std::vector<MotorState> motor_config;
        mutable std::vector<MotorOperationState> operations;
        bool has_group_command = false;
        bool body_commands_blocked = false;
    };

    struct SavedMotorOperation {
        MotorSlot slot{};
        MotorOperationState operation;
        ControlMode mode = ControlMode::QUERY;
        float kp = 0.0f;
        float kd = 0.0f;
        bool limit_enabled = false;
        bool has_control = false;
        uint64_t command_revision = 0;
    };
    std::vector<SavedMotorOperation> pending_motor_operation_;

    bool isValidIndex(PhysicalGroup group, int motor_index) const;
    std::optional<float> configuredHeadEffortNoLock(const MotorSlot& slot) const;
    bool updateMotorCommandNoLock(PhysicalGroup group, int motor_index, float pos, float vel, float tor);
    bool holdMotorCommandNoLock(PhysicalGroup group, int motor_index);
    void clearGroupCommandsNoLock(PhysicalGroup group);
    void markGroupCommandReceivedNoLock(PhysicalGroup group);
    bool hasAnyCommandNoLock() const;
    std::string validateMotorOperationNoLock(const MotorOperationRequest& request) const;
    MotorOperationStatus motorOperationStatusNoLock(const MotorSlot& slot) const;
    ResolvedMotorCommand resolveMotorOperationNoLock(const MotorSlot& slot,
        float current_pos, float current_vel, MotorOperationTime now) const;
    ResolvedMotorCommand resolveNoLock(
        PhysicalGroup group,
        int motor_index,
        float current_pos,
        float current_vel,
        std::chrono::steady_clock::time_point now) const;

    const MotorTopology& topology_;
    std::vector<GroupState> groups_;
    std::vector<std::vector<bool>> parallel_motor_slots_;
    std::vector<std::pair<MotorSlot, MotorSlot>> operation_pairs_;
    bool query_only_mode_ = false;
    bool timeout_stop_mode_ = false;
    DataCollectionJointConfigSet data_collection_config_;
    PositionLimitPredictionConfig position_limit_prediction_config_;
    GripperCommandConfig gripper_command_config_;
    mutable std::mutex mutex_;
};
