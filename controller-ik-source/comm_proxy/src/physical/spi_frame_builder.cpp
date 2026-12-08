#include "physical/spi_frame_builder.h"
#include "data/common_utils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace {

bool isArmGripperSlot(PhysicalGroup group, int motor_index)
{
    return (group == PhysicalGroup::LeftArm || group == PhysicalGroup::RightArm) &&
           CommonUtils::isGripperMotor(motor_index);
}

#ifdef _ROBOT_V0_
constexpr int kWaistSlot41 = 0;
constexpr int kWaistSlot42 = 1;

int remapWaistSlot41And42(int slot)
{
    if (slot == kWaistSlot41) return kWaistSlot42;
    if (slot == kWaistSlot42) return kWaistSlot41;
    return slot;
}
#endif

}  // namespace

SpiFrameBuilder::SpiFrameBuilder(
    const MotorTopology& topology,
    const CommandCache& command_cache,
    const MotorCache& motor_cache,
    std::vector<ParallelMechanismControlAdapter*> parallel_adapters)
    : topology_(topology),
      command_cache_(command_cache),
      motor_cache_(motor_cache),
      parallel_adapters_(std::move(parallel_adapters))
{}

SpiFrameBuilder::SpiFrameBuilder(
    const MotorTopology& topology,
    const CommandCache& command_cache,
    const MotorCache& motor_cache,
    std::vector<ParallelMotorPair> parallel_pairs)
    : topology_(topology),
      command_cache_(command_cache),
      motor_cache_(motor_cache)
{
    for (const auto& pair : parallel_pairs) {
        auto adapter = std::make_unique<ParallelMechanismControlAdapter>(pair, topology_);
        parallel_adapters_.push_back(adapter.get());
        owned_adapters_.push_back(std::move(adapter));
    }
}

DamiaoModeConfigPayload SpiFrameBuilder::damiaoModesForFrame(const SPIMessage& frame) const
{
    DamiaoModeConfigPayload config{};
    config.command = SPI_DAMIAO_MODE_CONFIG_CMD;
    config.format_version = SPI_DAMIAO_MODE_CONFIG_VERSION;
    const auto collect = [&](PhysicalGroup group, const auto& commands) {
        for (int i = 0; i < topology_.motorCount(group); ++i) {
            if (!command_cache_.isDamiaoMotor({group, i}) ||
                commands.motors[i].mode_id == static_cast<uint8_t>(ControlMode::QUERY)) continue;
            auto& entry = config.entries[config.count++];
            entry.can_id = commands.can_id;
            entry.motor_id = commands.motors[i].motor_id;
            entry.mode_id = commands.motors[i].mode_id;
        }
    };
    collect(PhysicalGroup::LeftArm, frame.motor_left);
    collect(PhysicalGroup::RightArm, frame.motor_right);
    collect(PhysicalGroup::Chassis, frame.motor_chassis);
    collect(PhysicalGroup::Head, frame.motor_head);
    collect(PhysicalGroup::Waist, frame.motor_waist);
    return config;
}

SPIMessage SpiFrameBuilder::build(uint8_t msg_index, std::chrono::steady_clock::time_point now) const
{
    SPIMessage spi_msg = {};
    spi_msg.msg_index = msg_index;

    spi_msg.motor_left.can_id = static_cast<uint8_t>(CanChannel::CAN0);
    fillMotorGroup(spi_msg.motor_left.motors, PhysicalGroup::LeftArm, now);

    spi_msg.motor_right.can_id = static_cast<uint8_t>(CanChannel::CAN1);
    fillMotorGroup(spi_msg.motor_right.motors, PhysicalGroup::RightArm, now);

    spi_msg.motor_waist.can_id = static_cast<uint8_t>(CanChannel::CAN4);
    fillMotorGroup(spi_msg.motor_waist.motors, PhysicalGroup::Waist, now);

    spi_msg.motor_head.can_id = static_cast<uint8_t>(CanChannel::CAN3);
    fillMotorGroup(spi_msg.motor_head.motors, PhysicalGroup::Head, now);

    spi_msg.motor_chassis.can_id = static_cast<uint8_t>(CanChannel::CAN2);
    fillMotorGroup(spi_msg.motor_chassis.motors, PhysicalGroup::Chassis, now);

    return spi_msg;
}

void SpiFrameBuilder::fillMotorGroup(
    MotorCmd* motors,
    PhysicalGroup group,
    std::chrono::steady_clock::time_point now) const
{
    const int motor_count = topology_.motorCount(group);
    std::vector<int> data_indices(static_cast<size_t>(motor_count));
    std::vector<float> current_pos(static_cast<size_t>(motor_count));
    std::vector<float> current_vel(static_cast<size_t>(motor_count));
    std::vector<uint8_t> ids;
    for (int i = 0; i < motor_count; ++i) ids.push_back(topology_.protocolMotorId(group, i));
    const auto operation_feedback = motor_cache_.getMotorSnapshots(topology_.canId(group), ids, now);
    command_cache_.refreshMotorOperationFeedback(group, operation_feedback, now);

    for (int i = 0; i < motor_count; ++i) {
        int data_index = i;
#ifdef _ROBOT_V0_
        if (group == PhysicalGroup::Waist) {
            data_index = remapWaistSlot41And42(i);
        }
#endif
        data_indices[static_cast<size_t>(i)] = data_index;
        current_pos[static_cast<size_t>(data_index)] = motor_cache_.getMotorPos(
            topology_.canId(group),
            topology_.protocolMotorId(group, data_index));
        current_vel[static_cast<size_t>(data_index)] = motor_cache_.getMotorSpd(
            topology_.canId(group),
            topology_.protocolMotorId(group, data_index));
        if (command_cache_.hasMotorOperationOutput({group, data_index})) {
            current_pos[static_cast<size_t>(data_index)] = operation_feedback[data_index].pos;
            current_vel[static_cast<size_t>(data_index)] = operation_feedback[data_index].vel;
        }
    }

    // The adapter reads each pair under one MotorCache lock.
    struct PairFrameState {
        ParallelMechanismControlAdapter* adapter;
        bool feedback_ok;
    };
    std::vector<PairFrameState> group_pairs;
    for (auto* adapter : parallel_adapters_) {
        if (adapter->group() != group) continue;
        const bool feedback_ok = adapter->readFrameFeedback(
            topology_, motor_cache_, now, current_pos, current_vel);
        group_pairs.push_back({adapter, feedback_ok});
    }

    std::vector<ResolvedMotorCommand> resolved_commands =
        command_cache_.resolveGroup(group, current_pos, current_vel, now);

    {
        std::lock_guard<std::mutex> lock(output_mutex_);
        auto apply_slew = [this, group, now](int index, ResolvedMotorCommand& command) {
            auto& velocity_valid = last_velocity_valid_[toIndex(group)][index];
            auto& last_velocity = last_velocity_[toIndex(group)][index];
            auto& last_time = last_velocity_time_[toIndex(group)][index];
            if (!command.enabled || command.mode != ControlMode::VEL || command.force_stop) {
                last_velocity = 0.0f;
                last_time = now;
                velocity_valid = command.enabled && command.mode == ControlMode::VEL;
                if (command.force_stop) command.vel = 0.0f;
                return;
            }
            if (!velocity_valid) {
                last_velocity = 0.0f;
                last_time = now;
                velocity_valid = true;
                if (command.acceleration_limit > 0.0f) {
                    command.vel = 0.0f;
                }
            }
            if (command.acceleration_limit > 0.0f && now > last_time) {
                const float dt = std::chrono::duration<float>(now - last_time).count();
                const float max_delta = command.acceleration_limit * dt;
                command.vel = std::clamp(command.vel, last_velocity - max_delta, last_velocity + max_delta);
            }
            if (!std::isfinite(command.vel)) command.vel = 0.0f;
            last_velocity = command.vel;
            last_time = now;
        };

        std::vector<bool> paired(static_cast<std::size_t>(motor_count), false);
        for (const auto& pair : group_pairs) {
            const int first_slot = pair.adapter->slots()[0];
            const int second_slot = pair.adapter->slots()[1];
            const bool active = pair.adapter->applyFrameSafetyAndSlew(
                resolved_commands[static_cast<std::size_t>(first_slot)],
                resolved_commands[static_cast<std::size_t>(second_slot)],
                pair.feedback_ok,
                {last_velocity_[toIndex(group)][first_slot],
                 last_velocity_time_[toIndex(group)][first_slot],
                 last_velocity_valid_[toIndex(group)][first_slot]},
                {last_velocity_[toIndex(group)][second_slot],
                 last_velocity_time_[toIndex(group)][second_slot],
                 last_velocity_valid_[toIndex(group)][second_slot]},
                now);
            if (active) {
                paired[static_cast<std::size_t>(first_slot)] = true;
                paired[static_cast<std::size_t>(second_slot)] = true;
            }
        }
        for (int i = 0; i < motor_count; ++i) {
            if (!paired[static_cast<std::size_t>(i)]) {
                apply_slew(i, resolved_commands[static_cast<size_t>(i)]);
            }
        }

        for (int i = 0; i < motor_count; ++i) {
            last_output_[toIndex(group)][i] = resolved_commands[static_cast<size_t>(i)];
            last_output_valid_[toIndex(group)][i] = true;
        }
    }

    for (int i = 0; i < motor_count; ++i) {
        const int data_index = data_indices[static_cast<size_t>(i)];
        const ResolvedMotorCommand& resolved = resolved_commands[static_cast<size_t>(data_index)];
        motors[i].motor_id = resolved.motor_id;
        if (!resolved.enabled) {
            motors[i].mode_id = static_cast<uint8_t>(ControlMode::QUERY);
            motors[i].pos = 0.0f;
            motors[i].vel = 0.0f;
            motors[i].tor = 0.0f;
            motors[i].kp = 0.0f;
            motors[i].kd = 0.0f;
            continue;
        }

        motors[i].mode_id = static_cast<uint8_t>(resolved.mode);
        motors[i].pos = resolved.pos;
        motors[i].vel = resolved.vel;
        motors[i].tor = resolved.tor;
        motors[i].kp = resolved.kp;
        motors[i].kd = resolved.kd;

        // Apply gripper-specific transformations
        if (isArmGripperSlot(group, data_index) && !resolved.physical_position) {
            motors[i].pos = CommonUtils::rosToSpiGripperPos(
                resolved.pos,
                resolved.gripper_ros_closed,
                resolved.gripper_ros_open,
                resolved.gripper_spi_closed,
                resolved.gripper_spi_open);
            if (resolved.mode == ControlMode::MIT) {
                motors[i].vel = CommonUtils::rosToSpiGripperVel(
                    resolved.vel,
                    resolved.gripper_ros_closed,
                    resolved.gripper_ros_open,
                    resolved.gripper_spi_closed,
                    resolved.gripper_spi_open);
                motors[i].vel = std::clamp(
                    motors[i].vel,
                    -resolved.velocity_limit,
                    resolved.velocity_limit);
            }
        }
    }
}

std::optional<ResolvedMotorCommand> SpiFrameBuilder::lastTransmittedCommand(
    PhysicalGroup group,
    int motor_index) const
{
    if (motor_index < 0 || motor_index >= topology_.motorCount(group)) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(output_mutex_);
    if (!last_output_valid_[toIndex(group)][motor_index]) {
        return std::nullopt;
    }
    return last_output_[toIndex(group)][motor_index];
}
