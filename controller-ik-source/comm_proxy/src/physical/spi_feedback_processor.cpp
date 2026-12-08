#define MORPHILOG_MODULE "spi_feedback_processor"

#include "physical/spi_feedback_processor.h"

#include "data/common_utils.h"
#include "physical/spi_message.h"

#include <cmath>
#include <limits>
#include <morphilog.h>

namespace {

inline constexpr float kMaxAbsFeedbackPosition = 1.0e6f;
inline constexpr float kMaxAbsFeedbackVelocity = 1.0e5f;
inline constexpr float kMaxAbsFeedbackTorque = 1.0e5f;
inline constexpr float kMinFeedbackTemp = -1000.0f;
inline constexpr float kMaxFeedbackTemp = 1000.0f;
inline constexpr auto kFeedbackWarmupPeriod = std::chrono::milliseconds(300);

bool isFiniteAndReasonableFloat(float value, float min_value, float max_value)
{
    return std::isfinite(value) && value >= min_value && value <= max_value;
}

MotorFeedbackSample toFeedbackSample(const MotorFeedback& fb)
{
    return MotorFeedbackSample{
        fb.motor_id,
        fb.errcode,
        fb.pos,
        fb.vel,
        fb.tor,
        fb.temp,
    };
}

template <size_t N>
std::array<MotorFeedbackSample, 8> makeFeedbackSamples(const MotorFeedback (&motors)[N])
{
    std::array<MotorFeedbackSample, 8> samples{};
    for (size_t i = 0; i < N; ++i) {
        samples[i] = toFeedbackSample(motors[i]);
    }
    return samples;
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

SpiFeedbackProcessor::SpiFeedbackProcessor(const MotorTopology& topology, MotorCache& motor_cache, CommandCache& command_cache)
    : topology_(topology),
      motor_cache_(motor_cache),
      command_cache_(command_cache)
{}

void SpiFeedbackProcessor::processReply(const SPIReplyMessage& reply)
{
    std::lock_guard<std::mutex> lock(feedback_mutex_);
    const auto now = std::chrono::steady_clock::now();
    const auto left_samples = makeFeedbackSamples(reply.motor_left.motors);
    const auto right_samples = makeFeedbackSamples(reply.motor_right.motors);
    const auto chassis_samples = makeFeedbackSamples(reply.motor_chassis.motors);
    const auto head_samples = makeFeedbackSamples(reply.motor_head.motors);
    const auto waist_samples = makeFeedbackSamples(reply.motor_waist.motors);

    processGroup(
        PhysicalGroup::LeftArm,
        topology_.canId(PhysicalGroup::LeftArm),
        left_samples.data(),
        topology_.motorCount(PhysicalGroup::LeftArm),
        now);

    bool all_dual_arm_unavailable = true;
    for (int i = 0; i < topology_.motorCount(PhysicalGroup::LeftArm); ++i) {
        all_dual_arm_unavailable = all_dual_arm_unavailable &&
            (left_samples[static_cast<size_t>(i)].errcode == static_cast<uint8_t>(MotorErrorCode::InvalidOrTimeoutState));
    }
    for (int i = 0; i < topology_.motorCount(PhysicalGroup::RightArm); ++i) {
        all_dual_arm_unavailable = all_dual_arm_unavailable &&
            (right_samples[static_cast<size_t>(i)].errcode == static_cast<uint8_t>(MotorErrorCode::InvalidOrTimeoutState));
    }
    if (all_dual_arm_unavailable) {
        if (dual_arm_unavailable_cycles_ < 4U) ++dual_arm_unavailable_cycles_;
        if (dual_arm_unavailable_cycles_ == 4U && !dual_arm_commands_cleared_) {
            command_cache_.setArmCommandsBlocked(true);
            dual_arm_commands_cleared_ = true;
            LOG_WARN("Dual-arm feedback unavailable for 4 frames; cleared cached arm commands and blocked writes");
        }
    } else {
        dual_arm_unavailable_cycles_ = 0U;
    }
    processGroup(
        PhysicalGroup::RightArm,
        topology_.canId(PhysicalGroup::RightArm),
        right_samples.data(),
        topology_.motorCount(PhysicalGroup::RightArm),
        now);
    if (dual_arm_commands_cleared_) {
        const auto arm_ready = [this](PhysicalGroup group) {
            const auto& ready = feedback_publish_ready_[toIndex(group)];
            for (int i = 0; i < topology_.motorCount(group); ++i) {
                if (!CommonUtils::isGripperMotor(i) && !ready[i]) return false;
            }
            return true;
        };
        if (arm_ready(PhysicalGroup::LeftArm) && arm_ready(PhysicalGroup::RightArm)) {
            command_cache_.setArmCommandsBlocked(false);
            dual_arm_commands_cleared_ = false;
            LOG_INFO("Dual-arm feedback recovered; accepting new arm commands");
        }
    }
    processGroup(
        PhysicalGroup::Chassis,
        topology_.canId(PhysicalGroup::Chassis),
        chassis_samples.data(),
        topology_.motorCount(PhysicalGroup::Chassis),
        now);
    processGroup(
        PhysicalGroup::Head,
        topology_.canId(PhysicalGroup::Head),
        head_samples.data(),
        topology_.motorCount(PhysicalGroup::Head),
        now);
    processGroup(
        PhysicalGroup::Waist,
        topology_.canId(PhysicalGroup::Waist),
        waist_samples.data(),
        topology_.motorCount(PhysicalGroup::Waist),
        now);
}

MotorView SpiFeedbackProcessor::getMotorState(PhysicalGroup group, int motor_index) const
{
    const std::lock_guard<std::mutex> lock(feedback_mutex_);
    const int can_id = topology_.canId(group);
    const uint8_t motor_id = topology_.protocolMotorId(group, motor_index);
    const MotorFeedbackSample& last_feedback = last_feedback_[toIndex(group)][motor_index];

    return {
        motor_cache_.getMotorPos(can_id, motor_id),
        motor_cache_.getMotorSpd(can_id, motor_id),
        motor_cache_.getMotorTor(can_id, motor_id),
        motor_cache_.getMotorTemp(can_id, motor_id),
        last_feedback.errcode,
    };
}

bool SpiFeedbackProcessor::hasValidState(PhysicalGroup group, int motor_index) const
{
    const std::lock_guard<std::mutex> lock(feedback_mutex_);
    return last_feedback_valid_[toIndex(group)][motor_index];
}

bool SpiFeedbackProcessor::isNaNState(PhysicalGroup group, int motor_index) const
{
    const std::lock_guard<std::mutex> lock(feedback_mutex_);
    return last_feedback_nan_[toIndex(group)][motor_index];
}

void SpiFeedbackProcessor::processGroup(
    PhysicalGroup group,
    int can_id,
    const MotorFeedbackSample* motors,
    int motor_count,
    std::chrono::steady_clock::time_point now)
{
    const int group_index = toIndex(group);
    for (int i = 0; i < motor_count; ++i) {
        const uint8_t expected_motor_id = topology_.protocolMotorId(group, i);
        const int motor_id = expected_motor_id;
#ifdef _ROBOT_V0_
        int feedback_idx = i;
        if (group == PhysicalGroup::Waist) {
            feedback_idx = remapWaistSlot41And42(i);
        }
#else
        int feedback_idx = i;
#endif
        const MotorFeedbackSample& fb = motors[feedback_idx];
        const bool motor_id_match = (fb.motor_id == expected_motor_id);
        const bool payload_valid = isFeedbackPayloadValid(fb);

        if (!motor_id_match) {
            printInvalidFeedbackWarning(group, i, expected_motor_id, fb, "motor_id_mismatch");
            motor_cache_.invalidateMotorState(can_id, motor_id);
            resetFeedbackWarmup(group_index, i);
            continue;
        }

        if (isMotorErrorStateUnavailable(fb.errcode)) {
            MotorFeedbackSample unavailable_fb = {};
            unavailable_fb.motor_id = fb.motor_id;
            unavailable_fb.errcode = fb.errcode;
            unavailable_fb.pos = std::numeric_limits<float>::quiet_NaN();
            unavailable_fb.vel = std::numeric_limits<float>::quiet_NaN();
            unavailable_fb.tor = std::numeric_limits<float>::quiet_NaN();
            unavailable_fb.temp = std::numeric_limits<float>::quiet_NaN();
            last_feedback_[group_index][i] = unavailable_fb;
            last_feedback_valid_[group_index][i] = true;
            last_feedback_nan_[group_index][i] = true;
            motor_cache_.invalidateMotorState(can_id, motor_id);
            resetFeedbackWarmup(group_index, i);
            continue;
        }

        if (isMotorErrorFault(fb.errcode)) {
            printInvalidFeedbackWarning(group, i, expected_motor_id, fb, "motor_fault");
            MotorFeedbackSample fault_fb = fb;
            fault_fb.pos = std::numeric_limits<float>::quiet_NaN();
            fault_fb.vel = std::numeric_limits<float>::quiet_NaN();
            fault_fb.tor = std::numeric_limits<float>::quiet_NaN();
            fault_fb.temp = std::numeric_limits<float>::quiet_NaN();
            last_feedback_[group_index][i] = fault_fb;
            last_feedback_valid_[group_index][i] = true;
            last_feedback_nan_[group_index][i] = true;
            motor_cache_.invalidateMotorState(can_id, motor_id);
            resetFeedbackWarmup(group_index, i);
            continue;
        }

        if (!payload_valid) {
            printInvalidFeedbackWarning(group, i, expected_motor_id, fb, "payload_out_of_range");
            motor_cache_.invalidateMotorState(can_id, motor_id);
            resetFeedbackWarmup(group_index, i);
            continue;
        }

        if (!first_valid_feedback_seen_[group_index][i]) {
            first_valid_feedback_seen_[group_index][i] = true;
            first_valid_feedback_time_[group_index][i] = now;
        }

        if (!feedback_publish_ready_[group_index][i]) {
            last_feedback_[group_index][i] = fb;
            last_feedback_valid_[group_index][i] = true;
            last_feedback_nan_[group_index][i] = true;
            if (now - first_valid_feedback_time_[group_index][i] < kFeedbackWarmupPeriod) {
                continue;
            }
            feedback_publish_ready_[group_index][i] = true;
        }

        last_feedback_[group_index][i] = fb;
        last_feedback_valid_[group_index][i] = true;
        last_feedback_nan_[group_index][i] = false;
        motor_cache_.updateMotorState(can_id, motor_id, fb, now);
    }
}

void SpiFeedbackProcessor::resetFeedbackWarmup(int group_index, int motor_index)
{
    first_valid_feedback_seen_[group_index][motor_index] = false;
    feedback_publish_ready_[group_index][motor_index] = false;
    last_feedback_nan_[group_index][motor_index] = true;
}

bool SpiFeedbackProcessor::isFeedbackPayloadValid(const MotorFeedbackSample& fb)
{
    return isFiniteAndReasonableFloat(fb.pos, -kMaxAbsFeedbackPosition, kMaxAbsFeedbackPosition) &&
           isFiniteAndReasonableFloat(fb.vel, -kMaxAbsFeedbackVelocity, kMaxAbsFeedbackVelocity) &&
           isFiniteAndReasonableFloat(fb.tor, -kMaxAbsFeedbackTorque, kMaxAbsFeedbackTorque) &&
           isFiniteAndReasonableFloat(fb.temp, kMinFeedbackTemp, kMaxFeedbackTemp);
}

void SpiFeedbackProcessor::printInvalidFeedbackWarning(
    PhysicalGroup group,
    int slot,
    uint8_t expected_motor_id,
    const MotorFeedbackSample& fb,
    const char* reason)
{
    LOG_WARN("Invalid SPI feedback: group=%d slot=%d expected_motor_id=%u got_motor_id=%u errcode=0x%02X errname=%s pos=%.6f vel=%.6f tor=%.6f temp=%.6f reason=%s",
             toIndex(group),
             slot,
             static_cast<unsigned int>(expected_motor_id),
             static_cast<unsigned int>(fb.motor_id),
             static_cast<unsigned int>(fb.errcode),
             motorErrorCodeName(fb.errcode),
             fb.pos,
             fb.vel,
             fb.tor,
             fb.temp,
             reason);
}
