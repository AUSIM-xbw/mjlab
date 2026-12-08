#pragma once

#include "data/command_cache.h"
#include "data/motor_cache.h"
#include "data/motor_topology.h"
#include "data/unified_motor_state.h"
#include "physical/spi_bus.h"
#include "physical/spi_exchange_loop.h"
#include "physical/spi_feedback_processor.h"
#include "physical/spi_frame_builder.h"
#include "physical/thread_spi_queue.h"
#include "adapter/parallel_mechanism_control_adapter.h"

#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "morphi_msgs/msg/motor_can_frame.hpp"
#include "morphi_msgs/msg/motor_info_array.hpp"
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include "morphi_msgs/action/motor_operation.hpp"
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>

class CommProxyNode : public rclcpp::Node
{
public:
    CommProxyNode(
        ThreadSPIQueue& spi_queue,
        UnifiedMotorState& motor_info,
        MotorCache& motor_cache,
        std::chrono::milliseconds body_err_bad_sof_timeout,
        const DataCollectionJointConfigSet& data_collection_config,
        const PositionLimitPredictionConfig& position_limit_prediction_config,
        const GripperCommandConfig& gripper_command_config,
        const std::string& startup_motor_debug_group,
        const WaistJointMappingConfig& waist_joint_mapping,
        std::vector<ParallelMechanismControlAdapter*> parallel_mechanisms,
        const CommProxyRuntimeConfig::MotorOperationConfig& motor_operation_config = {},
        double state_rate_hz = kDefaultStateRateHz);

    void runSpiLoop(SPIBus& spi_bus, std::atomic<bool>& running);

private:
    using MotorOperationAction = morphi_msgs::action::MotorOperation;
    using MotorOperationGoal = rclcpp_action::ServerGoalHandle<MotorOperationAction>;
    void initializeMotorOperations(const CommProxyRuntimeConfig::MotorOperationConfig& config);
    void handleMotorOperationTimer();
    void handleMotorZeroTimer();
    std::string checkMotorZeroFeedback(const std::vector<std::string>& names);
    std::vector<MotorCacheSnapshot> motorOperationFeedback(const std::vector<std::string>& names);
    void finishMotorOperation(const MotorOperationResult& result, bool canceled = false);
    void rollbackMotorOperation(const MotorOperationResult& result);
    void synchronizeParallelOperationModes(const std::vector<std::string>& names);
    CommProxyRuntimeConfig::MotorOperationConfig motor_operation_config_;
    rclcpp_action::Server<MotorOperationAction>::SharedPtr motor_operation_server_;
    rclcpp::TimerBase::SharedPtr motor_operation_timer_;
    std::shared_ptr<MotorOperationGoal> motor_operation_goal_;
    std::optional<MotorOperationResult> motor_operation_pending_result_;
    std::optional<rclcpp_action::GoalUUID> motor_operation_reserved_goal_;
    bool motor_operation_rolling_back_ = false;
    uint64_t motor_operation_transfer_baseline_ = 0;
    MotorOperationTime motor_operation_transfer_deadline_{};
    std::shared_ptr<MotorZeroTransaction> motor_zero_transaction_;
    std::vector<morphi_msgs::msg::MotorOperationJointResult> motor_zero_results_;
    size_t motor_zero_index_ = 0;
    void validateMotorConfig(const UnifiedMotorState& motor_info) const;
    void publishBodyErr();
    void publishStateFromFeedback();
    void publishParallelMotorTopics();
    void publishMotorInfo();
    void publishMotorCanReply(const SpiRawCanFrame& frame);
    bool isMotorDebugRawOnly() const;
    bool isMotorDebugActive() const;
    bool applyMotorDebugCommand(const std::string& command_text, const char* source);
    void handleBodyCmd(const sensor_msgs::msg::JointState::SharedPtr msg);
    std::chrono::steady_clock::time_point last_disabled_joint_warning_{};
    void handleMotorCanFrame(const morphi_msgs::msg::MotorCanFrame::SharedPtr msg);
    void handleMotorDebug(const std_msgs::msg::String::SharedPtr msg);
    void handleBodySpiTimer();
    void handleBodyCmdTimeout();
    void handleParallelMotorTimer();
    bool isParallelWaistEnabled() const;
    ParallelMechanismControlAdapter* findParallelStructuralJoint(
        const std::string& name, std::size_t* index = nullptr) const;
    ParallelMechanismControlAdapter* findParallelActuator(
        PhysicalGroup group, int slot, std::size_t* index = nullptr) const;

    const MotorTopology& topology_;
    const UnifiedMotorState& motor_state_;
    MotorCache& motor_cache_;
    DataCollectionJointConfigSet data_collection_config_;
    WaistJointMappingConfig waist_joint_mapping_;
    std::vector<int> waist_body_slots_;
    std::vector<ParallelMechanismControlAdapter*> parallel_adapters_;
    CommandCache command_cache_;
    SpiFrameBuilder frame_builder_;
    SpiFeedbackProcessor feedback_processor_;
    SpiExchangeLoop exchange_loop_;

    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr body_cmd_sub_;
    rclcpp::Subscription<morphi_msgs::msg::MotorCanFrame>::SharedPtr motor_can_frame_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr motor_debug_sub_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr body_state_pub_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr parallel_motor_cmd_pub_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr parallel_motor_state_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr body_err_pub_;
    rclcpp::Publisher<morphi_msgs::msg::MotorInfoArray>::SharedPtr motor_info_pub_;
    rclcpp::Publisher<morphi_msgs::msg::MotorCanFrame>::SharedPtr motor_can_reply_pub_;
    rclcpp::TimerBase::SharedPtr body_spi_timer_;
    rclcpp::TimerBase::SharedPtr body_cmd_timeout_timer_;
    rclcpp::TimerBase::SharedPtr body_err_timer_;
    rclcpp::TimerBase::SharedPtr motor_info_timer_;
    rclcpp::TimerBase::SharedPtr parallel_motor_timer_;
    std::optional<std::chrono::steady_clock::time_point> last_body_cmd_time_;
    bool body_cmd_active_ = false;
    MotorDebugState motor_debug_state_;
    std::atomic<uint8_t> state_zero_groups_{0U};
};
