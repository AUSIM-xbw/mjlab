#pragma once

#include "data/motor_models.h"
#include "data/motor_cache.h"
#include "data/motor_topology.h"
#include "data/command_cache.h"
#include "physical/spi_message.h"

#include <array>
#include <chrono>
#include <mutex>

struct MotorView {
    float pos;
    float vel;
    float tor;
    float temp;
    uint8_t errcode;
};

class SpiFeedbackProcessor
{
public:
    SpiFeedbackProcessor(const MotorTopology& topology, MotorCache& motor_cache, CommandCache& command_cache);

    void processReply(const SPIReplyMessage& reply);
    MotorView getMotorState(PhysicalGroup group, int motor_index) const;
    bool hasValidState(PhysicalGroup group, int motor_index) const;
    bool isNaNState(PhysicalGroup group, int motor_index) const;

private:
    void processGroup(
        PhysicalGroup group,
        int can_id,
        const MotorFeedbackSample* motors,
        int motor_count,
        std::chrono::steady_clock::time_point now);
    void resetFeedbackWarmup(int group_index, int motor_index);
    static bool isFeedbackPayloadValid(const MotorFeedbackSample& fb);
    static void printInvalidFeedbackWarning(
        PhysicalGroup group,
        int slot,
        uint8_t expected_motor_id,
        const MotorFeedbackSample& fb,
        const char* reason);

    const MotorTopology& topology_;
    MotorCache& motor_cache_;
    CommandCache& command_cache_;
    uint8_t dual_arm_unavailable_cycles_ = 0;
    bool dual_arm_commands_cleared_ = false;
    mutable std::mutex feedback_mutex_;
    std::array<std::array<MotorFeedbackSample, 8>, 5> last_feedback_{};
    std::array<std::array<bool, 8>, 5> last_feedback_valid_{};
    std::array<std::array<bool, 8>, 5> last_feedback_nan_{};
    std::array<std::array<bool, 8>, 5> first_valid_feedback_seen_{};
    std::array<std::array<bool, 8>, 5> feedback_publish_ready_{};
    std::array<std::array<std::chrono::steady_clock::time_point, 8>, 5> first_valid_feedback_time_{};
};
