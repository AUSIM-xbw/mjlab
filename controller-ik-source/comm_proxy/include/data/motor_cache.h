#pragma once

#include <chrono>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "data/motor_models.h"
#include "data/motor_topology.h"

class UnifiedMotorState;

struct MotorCacheEntry
{
    float kt;
    float limit_l;
    float limit_r;
    float cur_pos;
    float cur_v;
    float cur_iq;
    float cur_temp;
    int current_turn;
    bool invert_direction;
    int online_timeout_ms;
    std::chrono::steady_clock::time_point last_update{};
    bool valid = false;
    uint8_t errcode = 0xFF;
    float gripper_ros_closed;
    float gripper_ros_open;
    float gripper_spi_closed;
    float gripper_spi_open;

    MotorCacheEntry(
        int /*motor_id_*/,
        float kt_,
        float limit_l_,
        float limit_r_,
        int current_turn_ = -1,
        bool invert_direction_ = false,
        int online_timeout_ms_ = 200,
        float gripper_ros_closed_ = std::numeric_limits<float>::quiet_NaN(),
        float gripper_ros_open_ = std::numeric_limits<float>::quiet_NaN(),
        float gripper_spi_closed_ = std::numeric_limits<float>::quiet_NaN(),
        float gripper_spi_open_ = std::numeric_limits<float>::quiet_NaN())
        : kt(kt_),
          limit_l(limit_l_),
          limit_r(limit_r_),
          // Keep the legacy cache values for ordinary motors.  Parallel waist
          // safety uses valid/last_update through getMotorSnapshots(), so it
          // can reject missing feedback without changing legacy consumers.
          cur_pos(0.0f),
          cur_v(0.0f),
          cur_iq(0.0f),
          cur_temp(0.0f),
          current_turn(current_turn_),
          invert_direction(invert_direction_),
          online_timeout_ms(online_timeout_ms_),
          gripper_ros_closed(gripper_ros_closed_),
          gripper_ros_open(gripper_ros_open_),
          gripper_spi_closed(gripper_spi_closed_),
          gripper_spi_open(gripper_spi_open_)
    {}
};

struct MotorCacheSnapshot
{
    uint8_t errcode = 0xFF;
    float pos = std::numeric_limits<float>::quiet_NaN();
    float vel = std::numeric_limits<float>::quiet_NaN();
    float tor = std::numeric_limits<float>::quiet_NaN();
    float temp = std::numeric_limits<float>::quiet_NaN();
    bool fresh = false;
    std::chrono::steady_clock::time_point update_time{};
};

class MotorCache
{
public:
    MotorCache(const MotorTopology& topology, const UnifiedMotorState &motor_state);
    ~MotorCache();

    void updateMotorState(
        uint16_t can_id,
        uint16_t motor_id,
        const MotorFeedbackSample& fb,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());
    void invalidateMotorState(uint16_t can_id, uint16_t motor_id)
    {
        std::lock_guard<std::mutex> lock(motor_mutex);
        auto can_it = motor_info.find(can_id);
        if (can_it == motor_info.end()) return;

        auto motor_it = can_it->second.find(motor_id);
        if (motor_it == can_it->second.end()) return;

        // Preserve the last valid values for the legacy direct-motor path.
        // The parallel path checks valid plus last_update atomically via
        // getMotorSnapshots(), and will therefore still stop both actuators.
        motor_it->second.valid = false;
    }
    float getMotorPos(uint16_t can_id, uint16_t motor_id) const;
    float getMotorSpd(uint16_t can_id, uint16_t motor_id) const;
    float getMotorTor(uint16_t can_id, uint16_t motor_id) const;
    float getMotorTemp(uint16_t can_id, uint16_t motor_id) const;
    std::vector<MotorCacheSnapshot> getMotorSnapshots(
        uint16_t can_id,
        const std::vector<uint8_t>& motor_ids,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) const;

private:
    std::map<int, std::map<int, MotorCacheEntry>> motor_info;
    mutable std::mutex motor_mutex;
};
