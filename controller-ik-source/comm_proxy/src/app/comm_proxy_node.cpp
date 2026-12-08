#define MORPHILOG_MODULE "comm_proxy_node"

#include "app/comm_proxy_node.h"

#include <morphilog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr auto kMaintenancePeriod = std::chrono::milliseconds(20);
constexpr auto kBodyCmdTimeout = std::chrono::milliseconds(120);
constexpr uint8_t kMotorInfoNormalState = 0U;
constexpr uint8_t kMotorInfoDamagedState = 2U;
constexpr uint8_t kInvalidStateErrorCode = 0xFFU;
constexpr uint8_t kMaxCanIndex = 4U;
constexpr uint8_t kMaxCanDlc = 8U;
constexpr uint8_t kAllMotorDebugGroups = 0x1FU;
constexpr const char* kRestorePrefix = "restore:";

std::vector<int> resolveWaistBodySlots(
    const MotorTopology& topology,
    const WaistJointMappingConfig& mapping)
{
    std::vector<int> slots;
    slots.reserve(mapping.body_order.size());
    for (const auto& joint_name : mapping.body_order) {
        const auto slot = topology.findByJointName(joint_name);
        if (!slot.has_value() || slot->group != PhysicalGroup::Waist) {
            throw std::runtime_error(
                "waist_body_order contains an unknown waist joint: " + joint_name);
        }
        slots.push_back(slot->motor_index);
    }
    return slots;
}

struct MotorDebugCommand {
    MotorDebugState state;
    const char* action = nullptr;
    const char* group = nullptr;
};

struct MotorDebugGroupEntry {
    const char* name = nullptr;
    MotorDebugGroup group{};
};

struct DataCollectionJointTarget {
    const char* joint_name;
    const DataCollectionJointConfig DataCollectionJointConfigSet::*config_member;
};

constexpr std::array<DataCollectionJointTarget, 5> kDataCollectionJointTargets{{
    {"Waist1_Joint", &DataCollectionJointConfigSet::waist1},
    {"Waist2_Joint", &DataCollectionJointConfigSet::waist2},
    {"Waist3_Joint", &DataCollectionJointConfigSet::waist3},
    {"Head1_Joint", &DataCollectionJointConfigSet::head1},
    {"Head2_Joint", &DataCollectionJointConfigSet::head2},
}};

const DataCollectionJointConfig* findDataCollectionConfig(
    const std::string& joint_name,
    const DataCollectionJointConfigSet& data_collection_config)
{
    for (const auto& target : kDataCollectionJointTargets) {
        if (joint_name == target.joint_name) {
            return &(data_collection_config.*(target.config_member));
        }
    }
    return nullptr;
}

constexpr MotorDebugGroupEntry kMotorDebugGroups[] = {
    {"leftarm", MotorDebugGroup::LeftArm},
    {"rightarm", MotorDebugGroup::RightArm},
    {"head", MotorDebugGroup::Head},
    {"waist", MotorDebugGroup::Waist},
    {"chassis", MotorDebugGroup::Chassis},
};

bool findMotorDebugGroup(const std::string& text, MotorDebugGroupEntry& entry)
{
    for (const auto& candidate : kMotorDebugGroups) {
        if (text == candidate.name) {
            entry = candidate;
            return true;
        }
    }
    return false;
}

bool parseMotorDebugCommand(
    const std::string& text,
    const MotorDebugState& current_state,
    MotorDebugCommand& command)
{
    if (text == "disable") {
        command = {MotorDebugState{}, "disable", "all"};
        return true;
    }
    if (text == "enable") {
        command = {{MotorDebugMode::RawOnly, current_state.suppressed_groups}, "enable", "all"};
        return true;
    }
    if (text == "mixed") {
        command = {{MotorDebugMode::Mixed, current_state.suppressed_groups}, "mixed", "all"};
        return true;
    }

    bool restore = false;
    std::string group_text = text;
    if (text.rfind(kRestorePrefix, 0) == 0U) {
        restore = true;
        group_text = text.substr(std::char_traits<char>::length(kRestorePrefix));
    }

    MotorDebugGroupEntry group_entry = {};
    if (!findMotorDebugGroup(group_text, group_entry)) {
        return false;
    }

    const uint8_t group_bit = static_cast<uint8_t>(group_entry.group);
    uint8_t group_mask = current_state.mode == MotorDebugMode::RawOnly
                             ? kAllMotorDebugGroups
                             : current_state.suppressed_groups;
    group_mask = restore ? static_cast<uint8_t>(group_mask & static_cast<uint8_t>(~group_bit))
                         : static_cast<uint8_t>(group_mask | group_bit);
    command = {{MotorDebugMode::Mixed, group_mask}, restore ? "restore" : "suppress", group_entry.name};
    return true;
}

long long nodeSteadyNowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

bool hasCompleteJointArrays(const sensor_msgs::msg::JointState& msg)
{
    return msg.position.size() == msg.name.size() &&
           msg.velocity.size() == msg.name.size() &&
           msg.effort.size() == msg.name.size();
}

bool findMissingCommandableJoint(
    const MotorTopology& topology,
    const std::unordered_set<std::string>& received_joints,
    std::string& missing_joint)
{
    for (PhysicalGroup group : topology.commandOrder()) {
        for (int i = 0; i < topology.motorCount(group); ++i) {
            const std::string& joint_name = topology.jointName(group, i);
            if (received_joints.find(joint_name) == received_joints.end()) {
                missing_joint = joint_name;
                return true;
            }
        }
    }
    return false;
}

bool appendMotorErrorMessage(std::vector<std::string>& error_msg, uint8_t errcode)
{
    error_msg.emplace_back(motorErrorCodeName(errcode));
    return errcode != static_cast<uint8_t>(MotorErrorCode::NoFault);
}

uint8_t motorDebugGroupBit(PhysicalGroup group)
{
    switch (group) {
        case PhysicalGroup::LeftArm:
            return static_cast<uint8_t>(MotorDebugGroup::LeftArm);
        case PhysicalGroup::RightArm:
            return static_cast<uint8_t>(MotorDebugGroup::RightArm);
        case PhysicalGroup::Head:
            return static_cast<uint8_t>(MotorDebugGroup::Head);
        case PhysicalGroup::Waist:
            return static_cast<uint8_t>(MotorDebugGroup::Waist);
        case PhysicalGroup::Chassis:
            return static_cast<uint8_t>(MotorDebugGroup::Chassis);
    }
    return 0U;
}

}  // namespace

CommProxyNode::CommProxyNode(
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
    const CommProxyRuntimeConfig::MotorOperationConfig& motor_operation_config,
    double state_rate_hz)
    : rclcpp::Node("comm_proxy"),
      topology_(MotorTopology::instance()),
      motor_state_(motor_info),
      motor_cache_(motor_cache),
      data_collection_config_(data_collection_config),
      waist_joint_mapping_(waist_joint_mapping),
      waist_body_slots_(resolveWaistBodySlots(topology_, waist_joint_mapping)),
      parallel_adapters_(std::move(parallel_mechanisms)),
      command_cache_(topology_, data_collection_config, position_limit_prediction_config, gripper_command_config),
      frame_builder_(topology_, command_cache_, motor_cache, parallel_adapters_),
      feedback_processor_(topology_, motor_cache, command_cache_),
      exchange_loop_(spi_queue, frame_builder_, feedback_processor_, body_err_bad_sof_timeout)
{
    if (!std::isfinite(state_rate_hz) || state_rate_hz < 1.0 || state_rate_hz > 1000.0) {
        throw std::invalid_argument("state_rate_hz must be finite and between 1 and 1000 Hz");
    }
    const auto body_spi_period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / state_rate_hz));
    validateMotorConfig(motor_info);
    command_cache_.initializeDefaults(motor_info);
    std::vector<MotorSlot> parallel_slots;
    for (const auto* mechanism : parallel_adapters_) {
        for (const int slot : mechanism->slots()) {
            parallel_slots.push_back({mechanism->group(), slot});
        }
    }
    command_cache_.setParallelMotorSlots(parallel_slots);
    command_cache_.setQueryOnlyMode(true);

    auto cmd_qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);
    body_cmd_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "/body_cmd", rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile(),
        [this](const sensor_msgs::msg::JointState::SharedPtr msg) { handleBodyCmd(msg); });
    motor_can_frame_sub_ = this->create_subscription<morphi_msgs::msg::MotorCanFrame>(
        "/motor_can_frame",
        cmd_qos,
        [this](const morphi_msgs::msg::MotorCanFrame::SharedPtr msg) { handleMotorCanFrame(msg); });
    motor_debug_sub_ = this->create_subscription<std_msgs::msg::String>(
        "/motor_debug",
        cmd_qos,
        [this](const std_msgs::msg::String::SharedPtr msg) { handleMotorDebug(msg); });

    auto state_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliability(RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);
    body_state_pub_ = this->create_publisher<sensor_msgs::msg::JointState>("/body_state", state_qos);
    parallel_motor_cmd_pub_ =
        this->create_publisher<sensor_msgs::msg::JointState>("/parallel/motor_cmd", state_qos);
    parallel_motor_state_pub_ =
        this->create_publisher<sensor_msgs::msg::JointState>("/parallel/motor_state", state_qos);
    body_err_pub_ = this->create_publisher<std_msgs::msg::Bool>("/body_err", state_qos);
    motor_info_pub_ =
        this->create_publisher<morphi_msgs::msg::MotorInfoArray>("/motor_info", state_qos);
    auto raw_can_reply_qos =
        rclcpp::QoS(rclcpp::KeepLast(10)).reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);
    motor_can_reply_pub_ =
        this->create_publisher<morphi_msgs::msg::MotorCanFrame>("/motor_can_reply", raw_can_reply_qos);

    body_spi_timer_ = this->create_wall_timer(
        body_spi_period,
        [this]() { handleBodySpiTimer(); });
    body_cmd_timeout_timer_ = this->create_wall_timer(
        kMaintenancePeriod,
        [this]() { handleBodyCmdTimeout(); });
    body_err_timer_ = this->create_wall_timer(
        kMaintenancePeriod,
        [this]() { publishBodyErr(); });
    motor_info_timer_ = this->create_wall_timer(
        motor_operation_config.enabled ? kMaintenancePeriod : std::chrono::milliseconds(1000),
        [this]() { publishMotorInfo(); });
    parallel_motor_timer_ = this->create_wall_timer(
        kMaintenancePeriod,
        [this]() { handleParallelMotorTimer(); });

    initializeMotorOperations(motor_operation_config);
    LOG_INFO("Body SPI rate=%.3f Hz period_ns=%lld; latest body_cmd sent on each tick",
             state_rate_hz, static_cast<long long>(body_spi_period.count()));

    if (startup_motor_debug_group != "none" &&
        !applyMotorDebugCommand(startup_motor_debug_group, "startup config")) {
        throw std::runtime_error(
            "Failed to apply startup_motor_debug_group: " + startup_motor_debug_group);
    }
}

void CommProxyNode::runSpiLoop(SPIBus& spi_bus, std::atomic<bool>& running)
{
    exchange_loop_.run(
        spi_bus,
        running,
        [this]() { publishStateFromFeedback(); },
        [this](const SpiRawCanFrame& frame) { publishMotorCanReply(frame); });
}

bool CommProxyNode::isMotorDebugRawOnly() const
{
    return motor_debug_state_.mode == MotorDebugMode::RawOnly;
}

bool CommProxyNode::isParallelWaistEnabled() const
{
    return std::any_of(parallel_adapters_.begin(), parallel_adapters_.end(),
        [](const ParallelMechanismControlAdapter* mechanism) { return mechanism->isWaist(); });
}

ParallelMechanismControlAdapter* CommProxyNode::findParallelStructuralJoint(
    const std::string& name, std::size_t* index) const
{
    for (auto* mechanism : parallel_adapters_) {
        const auto matched = mechanism->structuralIndex(name);
        if (matched.has_value()) {
            if (index) *index = *matched;
            return mechanism;
        }
    }
    return nullptr;
}

ParallelMechanismControlAdapter* CommProxyNode::findParallelActuator(
    PhysicalGroup group, int slot, std::size_t* index) const
{
    for (auto* mechanism : parallel_adapters_) {
        const auto matched = mechanism->actuatorIndex(group, slot);
        if (matched.has_value()) {
            if (index) *index = *matched;
            return mechanism;
        }
    }
    return nullptr;
}

bool CommProxyNode::isMotorDebugActive() const
{
    return motor_debug_state_.mode != MotorDebugMode::Normal;
}

bool CommProxyNode::applyMotorDebugCommand(const std::string& command_text, const char* source)
{
    if (command_cache_.hasMotorOperations() || motor_operation_reserved_goal_) {
        LOG_WARN("Drop motor debug command while motor-operation joints are owned");
        return false;
    }
    MotorDebugCommand command = {};
    if (!parseMotorDebugCommand(command_text, motor_debug_state_, command)) {
        LOG_ERROR(
            "Drop %s motor debug value='%s', expected disable, enable, mixed, group, or restore:<group>",
            source,
            command_text.c_str());
        return false;
    }

    if (!exchange_loop_.requestMotorDebugState(command.state)) {
        LOG_ERROR(
            "Drop %s motor debug value='%s' because the SPI debug queue is full",
            source,
            command_text.c_str());
        return false;
    }

    motor_debug_state_ = command.state;
    const uint8_t state_zero_groups =
        command.state.mode == MotorDebugMode::RawOnly
            ? kAllMotorDebugGroups
            : command.state.suppressed_groups;
    state_zero_groups_.store(state_zero_groups, std::memory_order_release);
    LOG_WARN(
        "Motor debug source=%s action=%s group=%s mode=%u suppressed_groups=0x%02X",
        source,
        command.action,
        command.group,
        static_cast<unsigned int>(motor_debug_state_.mode),
        static_cast<unsigned int>(motor_debug_state_.suppressed_groups));

    if (motor_debug_state_.mode == MotorDebugMode::RawOnly) {
        body_cmd_active_ = false;
        last_body_cmd_time_.reset();
        command_cache_.setQueryOnlyMode(true);
        body_spi_timer_->cancel();
        LOG_WARN("%s motor debug enable: normal motor CAN commands are suspended", source);
    } else if (motor_debug_state_.mode == MotorDebugMode::Mixed) {
        if (!body_cmd_active_) {
            body_spi_timer_->reset();
            command_cache_.setQueryOnlyMode(true);
        }
        LOG_WARN("%s motor debug mixed: RAW CAN and normal motor CAN are both allowed", source);
    } else {
        if (!body_cmd_active_) {
            body_spi_timer_->reset();
            command_cache_.setQueryOnlyMode(true);
        }
        LOG_WARN("%s motor debug disable: normal motor CAN commands are resumed", source);
    }
    return true;
}

void CommProxyNode::validateMotorConfig(const UnifiedMotorState& motor_info) const
{
    for (PhysicalGroup group : topology_.statePublishOrder()) {
        for (int i = 0; i < topology_.motorCount(group); ++i) {
            const std::string& joint_name = topology_.jointName(group, i);
            const auto* motor_state = motor_info.getMotorState(joint_name);
            if (motor_state == nullptr) {
                LOG_ERROR("Missing motor config for joint: %s", joint_name.c_str());
                throw std::runtime_error("Missing motor config for joint: " + joint_name);
            }

            LOG_INFO("Protocol motor mapping: can_id=%d slot=%d joint=%s motor_id=%d",
                     topology_.canId(group),
                     i + 1,
                     joint_name.c_str(),
                     static_cast<int>(topology_.protocolMotorId(group, i)));
        }
    }

    if (isParallelWaistEnabled()) {
        const auto yaw_slot = topology_.findByJointName(waist_joint_mapping_.yaw_joint);
        if (!yaw_slot.has_value() || yaw_slot->group != PhysicalGroup::Waist) {
            throw std::runtime_error("Configured waist yaw joint does not resolve to a waist motor");
        }
        const auto waist = std::find_if(parallel_adapters_.begin(), parallel_adapters_.end(),
            [](const ParallelMechanismControlAdapter* mechanism) { return mechanism->isWaist(); });
        const auto pair_slots = (*waist)->slots();
        const auto roll_motor_id = topology_.protocolMotorId(PhysicalGroup::Waist, pair_slots[0]);
        const auto pitch_motor_id = topology_.protocolMotorId(PhysicalGroup::Waist, pair_slots[1]);
        const auto yaw_motor_id = topology_.protocolMotorId(PhysicalGroup::Waist, yaw_slot->motor_index);
        LOG_INFO(
            "Configured waist mapping: yaw=%s(motor_id=%u), "
            "pitch=%s(parallel motor_id=%u), roll=%s(parallel motor_id=%u)",
            waist_joint_mapping_.yaw_joint.c_str(),
            static_cast<unsigned int>(yaw_motor_id),
            waist_joint_mapping_.pitch_joint.c_str(),
            static_cast<unsigned int>(pitch_motor_id),
            waist_joint_mapping_.roll_joint.c_str(),
            static_cast<unsigned int>(roll_motor_id));
    }
}

void CommProxyNode::publishBodyErr()
{
    std_msgs::msg::Bool msg;
    msg.data = exchange_loop_.bodyErrActive();
    body_err_pub_->publish(msg);
}

void CommProxyNode::publishStateFromFeedback()
{
    sensor_msgs::msg::JointState body_msg;
    body_msg.header.stamp = this->now();
    const uint8_t state_zero_groups = state_zero_groups_.load(std::memory_order_acquire);
    const double nan_value = std::numeric_limits<double>::quiet_NaN();

    auto append_zero_state = [&]() {
        body_msg.position.push_back(0.0);
        body_msg.velocity.push_back(0.0);
        body_msg.effort.push_back(0.0);
    };

    auto append_direct_state = [&](PhysicalGroup group, int slot, const std::string& joint_name) {
        body_msg.name.push_back(joint_name);
        if ((state_zero_groups & motorDebugGroupBit(group)) != 0U) {
            append_zero_state();
            return;
        }

        // Collection mode publishes the configured pose even when this motor
        // is unavailable. Motor diagnostics and control still use real feedback.
        const auto* collection = findDataCollectionConfig(joint_name, data_collection_config_);
        if (collection != nullptr && collection->enabled && std::isfinite(collection->position)) {
            body_msg.position.push_back(static_cast<double>(collection->position));
            body_msg.velocity.push_back(0.0);
            body_msg.effort.push_back(0.0);
            return;
        }

        if (!feedback_processor_.hasValidState(group, slot) ||
            feedback_processor_.isNaNState(group, slot)) {
            body_msg.position.push_back(nan_value);
            body_msg.velocity.push_back(nan_value);
            body_msg.effort.push_back(nan_value);
            return;
        }

        const auto state = feedback_processor_.getMotorState(group, slot);
        double pos = state.pos;
        double vel = state.vel;
        double tor = state.tor;
        const auto* motor_state = motor_state_.getMotorState(joint_name);
        if (motor_state != nullptr && motor_state->invert_direction) {
            pos = -pos;
            vel = -vel;
            tor = -tor;
        }
        body_msg.position.push_back(pos);
        body_msg.velocity.push_back(vel);
        body_msg.effort.push_back(tor);
    };

    for (PhysicalGroup group : topology_.statePublishOrder()) {
        const int motor_count = topology_.motorCount(group);
        std::vector<std::pair<ParallelMechanismControlAdapter*, ParallelStructuralState>> parallel_states;
        const auto feedback_time = std::chrono::steady_clock::now();
        for (auto* mechanism : parallel_adapters_) {
            if (mechanism->group() != group) continue;
            ParallelActuatorFeedback feedback;
            const bool feedback_ok = mechanism->readSynchronizedFeedback(
                topology_, motor_cache_, feedback_time, feedback);
            auto structural_state = mechanism->forwardState(
                feedback.position,
                feedback.velocity,
                feedback.effort,
                {feedback_ok, feedback_ok});
            // Missing waist feedback still publishes the invalid state; suppress only its cyclic warning.
            const bool suppress_waist_feedback_warning =
                group == PhysicalGroup::Waist && structural_state.error == "feedback incomplete";
            if (!structural_state.error.empty() && !suppress_waist_feedback_warning) {
                LOG_WARN("Parallel mechanism %s state unavailable: %s",
                         mechanism->name().c_str(), structural_state.error.c_str());
            }
            parallel_states.emplace_back(mechanism, std::move(structural_state));
        }

        for (int published_index = 0; published_index < motor_count; ++published_index) {
            const int slot = group == PhysicalGroup::Waist
                ? waist_body_slots_[static_cast<std::size_t>(published_index)]
                : published_index;
            std::size_t structural_index = 0;
            auto* mechanism = findParallelActuator(group, slot, &structural_index);
            if (mechanism == nullptr) {
                append_direct_state(group, slot, topology_.jointName(group, slot));
                continue;
            }
            body_msg.name.push_back(mechanism->structuralJoint(structural_index));
            if ((state_zero_groups & motorDebugGroupBit(group)) != 0U) {
                append_zero_state();
                continue;
            }
            const auto state_it = std::find_if(parallel_states.begin(), parallel_states.end(),
                [mechanism](const auto& item) { return item.first == mechanism; });
            const auto& structural_state = state_it->second;
            body_msg.position.push_back(structural_state.position[structural_index]);
            body_msg.velocity.push_back(structural_state.velocity[structural_index]);
            body_msg.effort.push_back(structural_state.effort[structural_index]);
        }
    }

    body_state_pub_->publish(body_msg);
}

void CommProxyNode::publishParallelMotorTopics()
{
    if (parallel_adapters_.empty()) {
        return;
    }

    const double nan_value = std::numeric_limits<double>::quiet_NaN();
    sensor_msgs::msg::JointState command_msg;
    sensor_msgs::msg::JointState state_msg;
    command_msg.header.stamp = this->now();
    state_msg.header.stamp = command_msg.header.stamp;

    for (const auto* mechanism : parallel_adapters_) {
        for (int pair_index = 0; pair_index < 2; ++pair_index) {
            const PhysicalGroup group = mechanism->group();
            const int slot = mechanism->slots()[static_cast<std::size_t>(pair_index)];
            const std::string& joint_name = mechanism->actuatorJoint(static_cast<std::size_t>(pair_index));
            command_msg.name.push_back(joint_name);
            state_msg.name.push_back(joint_name);

            const auto state = feedback_processor_.getMotorState(group, slot);
            const bool state_available = feedback_processor_.hasValidState(group, slot) &&
                                         !feedback_processor_.isNaNState(group, slot) &&
                                         std::isfinite(state.pos) &&
                                         std::isfinite(state.vel) &&
                                         std::isfinite(state.tor);
            if (state_available) {
                state_msg.position.push_back(static_cast<double>(state.pos));
                state_msg.velocity.push_back(static_cast<double>(state.vel));
                state_msg.effort.push_back(static_cast<double>(state.tor));
            } else {
                state_msg.position.push_back(nan_value);
                state_msg.velocity.push_back(nan_value);
                state_msg.effort.push_back(nan_value);
            }

            // Publish the command captured from the last built SPI frame instead
            // of recomputing PD at publication time.
            const auto command = frame_builder_.lastTransmittedCommand(group, slot);
            if (command.has_value() && command->enabled && command->mode != ControlMode::QUERY) {
                command_msg.position.push_back(static_cast<double>(command->pos));
                command_msg.velocity.push_back(static_cast<double>(command->vel));
                command_msg.effort.push_back(static_cast<double>(command->tor));
            } else {
                command_msg.position.push_back(nan_value);
                command_msg.velocity.push_back(nan_value);
                command_msg.effort.push_back(nan_value);
            }
        }
    }

    parallel_motor_cmd_pub_->publish(command_msg);
    parallel_motor_state_pub_->publish(state_msg);
}

void CommProxyNode::handleParallelMotorTimer()
{
    publishParallelMotorTopics();
}

void CommProxyNode::publishMotorInfo()
{
    morphi_msgs::msg::MotorInfoArray msg;
    msg.header.stamp = this->now();
    const double no_temperature = std::numeric_limits<double>::quiet_NaN();
    bool has_motor_error = false;
    const auto operation_states = command_cache_.motorOperationStatus();
    std::unordered_map<std::string, const MotorOperationStatus*> operation_by_joint;
    for (const auto& state : operation_states) operation_by_joint.emplace(state.joint_name, &state);

    for (PhysicalGroup group : topology_.statePublishOrder()) {
        const int motor_count = topology_.motorCount(group);
        for (int published_index = 0; published_index < motor_count; ++published_index) {
            const int i = group == PhysicalGroup::Waist
                ? waist_body_slots_[static_cast<std::size_t>(published_index)]
                : published_index;
            std::size_t structural_index = 0;
            const auto* mechanism = findParallelActuator(group, i, &structural_index);
            const std::string& joint_name = mechanism == nullptr
                ? topology_.jointName(group, i)
                : mechanism->structuralJoint(structural_index);
            msg.name.push_back(joint_name);
            // Resolve by physical slot before applying the publication order/name mapping.
            // Policy is available even when motor feedback is invalid or offline.
            const auto& operation = *operation_by_joint.at(topology_.jointName(group, i));
            msg.override_active.push_back(operation.override_active);
            msg.command_source.emplace_back(motorCommandSourceName(operation.source));
            msg.effective_mode.emplace_back(motorOperationModeName(operation.effective_mode));
            msg.pos_limit_enabled.push_back(operation.pos_limit_enabled);
            msg.operation_error_code.push_back(operation.error_code);

            if (!feedback_processor_.hasValidState(group, i)) {
                msg.motor.push_back(no_temperature);
                msg.mos.push_back(no_temperature);
                msg.pcb.push_back(no_temperature);
                has_motor_error =
                    appendMotorErrorMessage(msg.error_msg, kInvalidStateErrorCode) || has_motor_error;
                continue;
            }

            const auto state = feedback_processor_.getMotorState(group, i);
            if (feedback_processor_.isNaNState(group, i)) {
                msg.motor.push_back(no_temperature);
                msg.mos.push_back(no_temperature);
                msg.pcb.push_back(no_temperature);
                has_motor_error = appendMotorErrorMessage(msg.error_msg, state.errcode) || has_motor_error;
                continue;
            }

            msg.motor.push_back(static_cast<double>(state.temp));
            msg.mos.push_back(no_temperature);
            msg.pcb.push_back(no_temperature);
            has_motor_error = appendMotorErrorMessage(msg.error_msg, state.errcode) || has_motor_error;
        }
    }

    msg.error_state = has_motor_error ? kMotorInfoDamagedState : kMotorInfoNormalState;

    motor_info_pub_->publish(msg);
}

void CommProxyNode::publishMotorCanReply(const SpiRawCanFrame& frame)
{
    LOG_INFO("RAW CAN reply: can_index=%u can_id=0x%03X dlc=%u can_data=[%02X %02X %02X %02X %02X %02X %02X %02X]",
             static_cast<unsigned int>(frame.can_index),
             static_cast<unsigned int>(frame.can_id),
             static_cast<unsigned int>(frame.dlc),
             static_cast<unsigned int>(frame.can_data[0]),
             static_cast<unsigned int>(frame.can_data[1]),
             static_cast<unsigned int>(frame.can_data[2]),
             static_cast<unsigned int>(frame.can_data[3]),
             static_cast<unsigned int>(frame.can_data[4]),
             static_cast<unsigned int>(frame.can_data[5]),
             static_cast<unsigned int>(frame.can_data[6]),
             static_cast<unsigned int>(frame.can_data[7]));

    morphi_msgs::msg::MotorCanFrame msg;
    msg.header.stamp = this->get_clock()->now();
    msg.can_index = frame.can_index;
    msg.can_id = frame.can_id;
    msg.dlc = frame.dlc;
    msg.can_data = frame.can_data;
    motor_can_reply_pub_->publish(msg);
}

void CommProxyNode::handleMotorCanFrame(const morphi_msgs::msg::MotorCanFrame::SharedPtr msg)
{
    if (!msg) return;
    if (command_cache_.hasMotorOperations() || motor_operation_reserved_goal_) return;
    if (!isMotorDebugActive()) {
        LOG_WARN("Drop RAW CAN frame because /motor_debug is disable");
        return;
    }
    if (msg->can_index > kMaxCanIndex) {
        LOG_WARN("Drop RAW CAN frame with invalid can_index=%u max=%u",
                 static_cast<unsigned int>(msg->can_index),
                 static_cast<unsigned int>(kMaxCanIndex));
        return;
    }
    if (msg->dlc > kMaxCanDlc) {
        LOG_WARN("Drop RAW CAN frame with invalid dlc=%u max=%u",
                 static_cast<unsigned int>(msg->dlc),
                 static_cast<unsigned int>(kMaxCanDlc));
        return;
    }
    if (msg->can_id > SPI_STD_CAN_ID_MAX) {
        LOG_WARN("Drop RAW CAN frame with invalid can_id=0x%X max=0x%X",
                 static_cast<unsigned int>(msg->can_id),
                 static_cast<unsigned int>(SPI_STD_CAN_ID_MAX));
        return;
    }

    SpiRawCanFrame frame = {};
    frame.can_index = msg->can_index;
    frame.can_id = msg->can_id;
    frame.dlc = msg->dlc;
    frame.can_data = msg->can_data;

    if (!exchange_loop_.requestRawCanSend(frame)) {
        LOG_WARN("Drop RAW CAN frame because SPI frame is in flight: can_index=%u can_id=0x%03X dlc=%u can_data=[%02X %02X %02X %02X %02X %02X %02X %02X]",
                 static_cast<unsigned int>(frame.can_index),
                 static_cast<unsigned int>(frame.can_id),
                 static_cast<unsigned int>(frame.dlc),
                 static_cast<unsigned int>(frame.can_data[0]),
                 static_cast<unsigned int>(frame.can_data[1]),
                 static_cast<unsigned int>(frame.can_data[2]),
                 static_cast<unsigned int>(frame.can_data[3]),
                 static_cast<unsigned int>(frame.can_data[4]),
                 static_cast<unsigned int>(frame.can_data[5]),
                 static_cast<unsigned int>(frame.can_data[6]),
                 static_cast<unsigned int>(frame.can_data[7]));
        return;
    }

    LOG_INFO("Accepted RAW CAN frame: can_index=%u can_id=0x%03X dlc=%u can_data=[%02X %02X %02X %02X %02X %02X %02X %02X]",
             static_cast<unsigned int>(frame.can_index),
             static_cast<unsigned int>(frame.can_id),
             static_cast<unsigned int>(frame.dlc),
             static_cast<unsigned int>(frame.can_data[0]),
             static_cast<unsigned int>(frame.can_data[1]),
             static_cast<unsigned int>(frame.can_data[2]),
             static_cast<unsigned int>(frame.can_data[3]),
             static_cast<unsigned int>(frame.can_data[4]),
             static_cast<unsigned int>(frame.can_data[5]),
             static_cast<unsigned int>(frame.can_data[6]),
             static_cast<unsigned int>(frame.can_data[7]));
}

void CommProxyNode::handleMotorDebug(const std_msgs::msg::String::SharedPtr msg)
{
    if (!msg) return;
    (void)applyMotorDebugCommand(msg->data, "/motor_debug topic");
}

void CommProxyNode::handleBodySpiTimer()
{
    if (isMotorDebugRawOnly()) {
        return;
    }
    exchange_loop_.requestPeriodicSend();
}

void CommProxyNode::handleBodyCmdTimeout()
{
    if (!body_cmd_active_ || !last_body_cmd_time_.has_value()) {
        return;
    }

    const auto elapsed = std::chrono::steady_clock::now() - *last_body_cmd_time_;
    if (elapsed < kBodyCmdTimeout) {
        return;
    }

    body_cmd_active_ = false;
    command_cache_.setTimeoutStopMode(true);
    LOG_INFO("[TIMING] body_cmd_timeout steady_ns=%lld timeout_ms=%lld switch=timeout_stop",
             nodeSteadyNowNs(),
             static_cast<long long>(kBodyCmdTimeout.count()));
}

void CommProxyNode::handleBodyCmd(const sensor_msgs::msg::JointState::SharedPtr msg)
{
    if (!msg) return;
    if (isMotorDebugRawOnly()) {
        LOG_WARN("Drop /body_cmd while motor debug is enable");
        return;
    }
    if (msg->name.empty()) {
        LOG_WARN("Received /body_cmd without joint names. Ignore the command.");
        return;
    }
    if (!hasCompleteJointArrays(*msg)) {
        LOG_WARN("Drop incomplete /body_cmd frame: name=%zu position=%zu velocity=%zu effort=%zu",
                 msg->name.size(),
                 msg->position.size(),
                 msg->velocity.size(),
                 msg->effort.size());
        return;
    }

    // Validate the whole frame before changing any ordinary or parallel target.
    for (const auto& name : msg->name) {
        if (topology_.isDisabledJoint(name)) {
            const auto now = std::chrono::steady_clock::now();
            if (last_disabled_joint_warning_ == std::chrono::steady_clock::time_point{} ||
                now - last_disabled_joint_warning_ >= std::chrono::seconds(1)) {
                LOG_WARN("Drop /body_cmd frame: joint '%s' belongs to a disabled controller.",
                         name.c_str());
                last_disabled_joint_warning_ = now;
            }
            return;
        }
    }

    bool has_valid_joint = false;
    struct PendingCommand {
        MotorSlot slot{};
        std::string joint_name;
        float pos = 0.0f;
        float vel = 0.0f;
        float effort = 0.0f;
        bool hold = false;
        ParallelMechanismControlAdapter* mechanism = nullptr;
        std::size_t structural_index = 0;
    };
    std::vector<PendingCommand> pending_commands;
    pending_commands.reserve(msg->name.size());
    std::unordered_set<std::string> received_commandable_joints;
    received_commandable_joints.reserve(msg->name.size());

    for (size_t i = 0; i < msg->name.size(); ++i) {
        const float pos = static_cast<float>(msg->position[i]);
        const float vel = static_cast<float>(msg->velocity[i]);
        const float effort = static_cast<float>(msg->effort[i]);

        std::string command_joint_name = msg->name[i];
        if (command_joint_name == "yaw") command_joint_name = waist_joint_mapping_.yaw_joint;
        if (command_joint_name == "pitch") command_joint_name = waist_joint_mapping_.pitch_joint;
        if (command_joint_name == "roll") command_joint_name = waist_joint_mapping_.roll_joint;
        std::size_t structural_index = 0;
        auto* mechanism = findParallelStructuralJoint(command_joint_name, &structural_index);
        const auto slot = mechanism != nullptr
            ? std::optional<MotorSlot>(MotorSlot{
                mechanism->group(), mechanism->slots()[structural_index]})
            : topology_.findByJointName(command_joint_name);
        if (!slot.has_value()) {
            LOG_WARN("Ignoring unknown /body_cmd joint '%s'.", msg->name[i].c_str());
            continue;
        }
        if (mechanism == nullptr &&
            findParallelActuator(slot->group, slot->motor_index) != nullptr) {
            LOG_WARN("Ignoring parallel actuator '%s' in /body_cmd; use its structural joint.",
                     command_joint_name.c_str());
            continue;
        }
        if (!topology_.isCommandable(slot->group)) {
            LOG_WARN("Ignoring non-commandable /body_cmd joint '%s'.", msg->name[i].c_str());
            continue;
        }

        if (!received_commandable_joints.insert(command_joint_name).second) {
            LOG_WARN("Drop /body_cmd frame: duplicate joint '%s'.", command_joint_name.c_str());
            return;
        }
        const bool parallel_axis = mechanism != nullptr;
        // Validate the effective effort, but retain the original value for the
        // cache to resolve again under its lock (the active mode may change).
        const float effective_effort = parallel_axis ? effort :
            command_cache_.resolveBodyCommandEffort(*slot, effort);
        if ((!std::isfinite(pos) && !std::isnan(pos)) ||
            (!std::isfinite(vel) && !std::isnan(vel)) ||
            (!std::isfinite(effective_effort) && !std::isnan(effective_effort))) {
            LOG_WARN("Drop /body_cmd frame: joint '%s' contains Inf.", command_joint_name.c_str());
            return;
        }
        const bool hold_command = parallel_axis
            ? (mechanism->controlMode() != ControlMode::TOR && std::isnan(pos))
            : (std::isnan(pos) || std::isnan(vel) || std::isnan(effective_effort));
        pending_commands.push_back(PendingCommand{
            *slot, command_joint_name, pos, vel, effort, hold_command,
            mechanism, structural_index});
        if (parallel_axis) {
            received_commandable_joints.insert(mechanism->actuatorJoint(structural_index));
        }
    }

    std::string missing_joint;
    if (isParallelWaistEnabled()) {
        // Yaw is not part of the two-actuator parallel stage. Keep its
        // protocol slot query-only while allowing the external frame to omit it.
        received_commandable_joints.insert(waist_joint_mapping_.yaw_joint);
    }
    if (findMissingCommandableJoint(topology_, received_commandable_joints, missing_joint)) {
        LOG_WARN("Drop incomplete /body_cmd frame: missing commandable joint '%s'.",
                 missing_joint.c_str());
        return;
    }

    // Each mechanism is independent: reject and stop only the failed pair,
    // while other pairs in the same body frame may still accept new targets.
    // A rejected target requests an immediate safe-stop frame but does not by
    // itself refresh the motion watchdog.
    bool safe_stop_requested = false;
    for (auto* mechanism : parallel_adapters_) {
        std::array<ParallelWaistAxisCommand, 2> input{};
        bool input_complete = true;
        for (std::size_t axis = 0; axis < 2; ++axis) {
            const auto pending = std::find_if(pending_commands.begin(), pending_commands.end(),
                [mechanism, axis](const PendingCommand& command) {
                    return command.mechanism == mechanism && command.structural_index == axis;
                });
            if (pending == pending_commands.end()) {
                LOG_WARN(
                    "Reject parallel mechanism %s command and request paired safe stop: incomplete pair",
                    mechanism->name().c_str());
                input_complete = false;
                break;
            }
            input[axis] = {pending->pos, pending->vel, pending->effort};
        }

        auto request_safe_stop = [&]() {
            const auto& slots = mechanism->slots();
            std::string stop_error;
            if (!command_cache_.forceStopBodyCommandPair(
                    {mechanism->group(), slots[0]},
                    {mechanism->group(), slots[1]},
                    &stop_error)) {
                LOG_ERROR("Failed to safe-stop parallel mechanism %s: %s",
                          mechanism->name().c_str(), stop_error.c_str());
                return false;
            }
            // A later NaN "hold" must not resurrect the target that caused or
            // preceded this stop. Resumption requires a new finite pair.
            mechanism->resetCommandTracking();
            safe_stop_requested = true;
            return true;
        };
        if (!input_complete) {
            (void)request_safe_stop();
            continue;
        }

        PreparedParallelCommand target;
        std::string error;
        std::optional<std::array<double, 2>> measured_position;
        if (mechanism->controlMode() == ControlMode::TOR ||
            mechanism->controlMode() == ControlMode::MIT) {
            ParallelActuatorFeedback feedback;
            const bool feedback_ok = mechanism->readSynchronizedFeedback(
                topology_, motor_cache_, std::chrono::steady_clock::now(), feedback);
            if (!feedback_ok) {
                LOG_WARN("Reject parallel mechanism %s effort mapping and request paired safe stop: feedback unavailable",
                         mechanism->name().c_str());
                (void)request_safe_stop();
                continue;
            }
            measured_position = feedback.position;
        }
        if (!mechanism->prepareCommand(input, target, &error, measured_position)) {
            LOG_WARN("Reject parallel mechanism %s command and request paired safe stop: %s",
                     mechanism->name().c_str(), error.c_str());
            (void)request_safe_stop();
            continue;
        }

        const BodyCommandPair pair = mechanism->motorCommandPair(target);
        if (!command_cache_.applyBodyCommandPair(
                pair.first_slot, pair.first_pos, pair.first_vel, pair.first_tor,
                pair.second_slot, pair.second_pos, pair.second_vel, pair.second_tor,
                &error)) {
            LOG_WARN("Reject parallel mechanism %s command and request paired safe stop: %s",
                     mechanism->name().c_str(), error.c_str());
            (void)request_safe_stop();
            continue;
        }
        mechanism->commitCommand(target);
        has_valid_joint = true;
    }

    for (const auto& pending_command : pending_commands) {
        if (pending_command.mechanism != nullptr) {
            continue;
        }
        if (pending_command.hold) {
            if (command_cache_.holdBodyCommand(pending_command.slot)) {
                LOG_WARN("Received NaN /body_cmd joint '%s'. Hold command by configured control mode.",
                         pending_command.joint_name.c_str());
                has_valid_joint = true;
            } else {
                LOG_WARN("Received NaN /body_cmd joint '%s'. No previous position command to hold.",
                         pending_command.joint_name.c_str());
            }
            continue;
        } else if (command_cache_.applyBodyCommand(
                       pending_command.slot,
                       pending_command.pos,
                       pending_command.vel,
                       pending_command.effort)) {
            has_valid_joint = true;
        }
    }

    if (!has_valid_joint && !safe_stop_requested) {
        LOG_WARN("Received /body_cmd without any valid command joint. Skip cache update.");
        return;
    }

    if (has_valid_joint) {
        last_body_cmd_time_ = std::chrono::steady_clock::now();
        if (!body_cmd_active_) {
            body_cmd_active_ = true;
            command_cache_.setTimeoutStopMode(false);
            command_cache_.setQueryOnlyMode(false);
            LOG_INFO("[TIMING] body_cmd_activate steady_ns=%lld switch=periodic_spi",
                     nodeSteadyNowNs());
        }
    }

    // The periodic SPI exchange takes the latest complete command. Incoming
    // commands never add transfers or build up a queue of obsolete targets.
}
