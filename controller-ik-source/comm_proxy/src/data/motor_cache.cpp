#define MORPHILOG_MODULE "motor_cache"

#include "data/motor_cache.h"
#include "data/common_utils.h"

#include <morphilog.h>

#include "data/unified_motor_state.h"

#include <cmath>

MotorCache::MotorCache(const MotorTopology& topology, const UnifiedMotorState &motor_state)
{
    for (PhysicalGroup group : topology.statePublishOrder()) {
        const int can_id = topology.canId(group);
        const int motor_count = topology.motorCount(group);
        for (int i = 0; i < motor_count; ++i) {
            const auto* state = motor_state.getMotorState(topology.jointName(group, i));
            if (state == nullptr) {
                LOG_WARN("Missing motor config while building cache: group=%d slot=%d", toIndex(group), i);
                continue;
            }

            const int motor_id = topology.protocolMotorId(group, i);
            motor_info[can_id].emplace(
                motor_id,
                MotorCacheEntry(
                    motor_id,
                    state->kt,
                    state->limit_l,
                    state->limit_r,
                    state->current_turns,
                    state->invert_direction,
                    state->online_timeout_ms,
                    state->limit_l,
                    state->limit_r,
                    state->gripper_spi_closed,
                    state->gripper_spi_open));

            LOG_INFO("Loaded motor config: can_id=%d motor_id=%d joint=%s kt=%.6f invert_direction=%d",
                     can_id,
                     motor_id,
                     topology.jointName(group, i).c_str(),
                     state->kt,
                     state->invert_direction);
        }
    }
}

MotorCache::~MotorCache() {}

void MotorCache::updateMotorState(
    uint16_t can_id,
    uint16_t motor_id,
    const MotorFeedbackSample& fb,
    std::chrono::steady_clock::time_point now)
{
    std::lock_guard<std::mutex> lock(motor_mutex);
    auto can_it = motor_info.find(can_id);
    if (can_it == motor_info.end()) {
        LOG_WARN("Unknown CAN ID: %u", static_cast<unsigned int>(can_id));
        return;
    }

    auto motor_it = can_it->second.find(motor_id);
    if (motor_it == can_it->second.end()) {
        LOG_WARN("Unknown motor on CAN: can_id=%u motor_id=%u",
                 static_cast<unsigned int>(can_id),
                 static_cast<unsigned int>(motor_id));
        return;
    }

    motor_it->second.cur_pos  = fb.pos;
    motor_it->second.cur_v    = fb.vel;
    motor_it->second.cur_iq   = fb.tor;
    motor_it->second.cur_temp = fb.temp;
    motor_it->second.last_update = now;
    motor_it->second.valid = true;
    motor_it->second.errcode = fb.errcode;
}

std::vector<MotorCacheSnapshot> MotorCache::getMotorSnapshots(
    uint16_t can_id,
    const std::vector<uint8_t>& motor_ids,
    std::chrono::steady_clock::time_point now) const
{
    std::lock_guard<std::mutex> lock(motor_mutex);
    std::vector<MotorCacheSnapshot> snapshots;
    snapshots.reserve(motor_ids.size());
    const auto can_it = motor_info.find(can_id);
    for (const uint8_t motor_id : motor_ids) {
        MotorCacheSnapshot snapshot;
        if (can_it != motor_info.end()) {
            const auto motor_it = can_it->second.find(motor_id);
            if (motor_it != can_it->second.end()) {
                const auto& entry = motor_it->second;
                const auto timeout = std::chrono::milliseconds(entry.online_timeout_ms);
                if (entry.valid && now >= entry.last_update && now - entry.last_update <= timeout) {
                    snapshot.pos = entry.cur_pos;
                    snapshot.errcode = entry.errcode;
                    snapshot.vel = entry.cur_v;
                    snapshot.tor = entry.cur_iq;
                    snapshot.temp = entry.cur_temp;
                    snapshot.update_time = entry.last_update;
                    snapshot.fresh = std::isfinite(snapshot.pos) &&
                                     std::isfinite(snapshot.vel) &&
                                     std::isfinite(snapshot.tor) &&
                                     std::isfinite(snapshot.temp);
                }
            }
        }
        snapshots.push_back(snapshot);
    }
    return snapshots;
}

float MotorCache::getMotorPos(uint16_t can_id, uint16_t motor_id) const
{
    std::lock_guard<std::mutex> lock(motor_mutex);
    auto can_it = motor_info.find(can_id);
    if (can_it == motor_info.end()) {
        return 0.0f;
    }

    auto motor_it = can_it->second.find(motor_id);
    if (motor_it == can_it->second.end()) {
        return 0.0f;
    }

    float spi_pos = motor_it->second.cur_pos;

    // Apply gripper-specific transformation: SPI to ROS.
    // Gripper motor_ids: 8 (left, CAN0), 18 (right, CAN1)
    if (motor_id == 8 || motor_id == 18) {
        return CommonUtils::spiToRosGripperPos(
            spi_pos,
            motor_it->second.gripper_ros_closed,
            motor_it->second.gripper_ros_open,
            motor_it->second.gripper_spi_closed,
            motor_it->second.gripper_spi_open);
    }

    return spi_pos;
}

float MotorCache::getMotorSpd(uint16_t can_id, uint16_t motor_id) const
{
    std::lock_guard<std::mutex> lock(motor_mutex);
    auto can_it = motor_info.find(can_id);
    if (can_it == motor_info.end()) {
        return 0.0f;
    }

    auto motor_it = can_it->second.find(motor_id);
    if (motor_it == can_it->second.end()) {
        return 0.0f;
    }

    const float spi_vel = motor_it->second.cur_v;
    if (motor_id == 8 || motor_id == 18) {
        return CommonUtils::spiToRosGripperVel(
            spi_vel,
            motor_it->second.gripper_ros_closed,
            motor_it->second.gripper_ros_open,
            motor_it->second.gripper_spi_closed,
            motor_it->second.gripper_spi_open);
    }

    return spi_vel;
}

float MotorCache::getMotorTor(uint16_t can_id, uint16_t motor_id) const
{
    std::lock_guard<std::mutex> lock(motor_mutex);
    auto can_it = motor_info.find(can_id);
    if (can_it == motor_info.end()) {
        return 0.0f;
    }

    auto motor_it = can_it->second.find(motor_id);
    if (motor_it == can_it->second.end()) {
        return 0.0f;
    }

    return motor_it->second.cur_iq;
}

float MotorCache::getMotorTemp(uint16_t can_id, uint16_t motor_id) const
{
    std::lock_guard<std::mutex> lock(motor_mutex);
    auto can_it = motor_info.find(can_id);
    if (can_it == motor_info.end()) {
        return 0.0f;
    }

    auto motor_it = can_it->second.find(motor_id);
    if (motor_it == can_it->second.end()) {
        return 0.0f;
    }

    return motor_it->second.cur_temp;
}
