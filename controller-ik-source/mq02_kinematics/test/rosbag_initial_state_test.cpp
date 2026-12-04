#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

#include "runtime/startup/rosbag_initial_state.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>

namespace {

bool expect(bool condition, const char* message)
{
    if (!condition) {
        LOG_ERROR("%s", message);
        return false;
    }
    return true;
}

sensor_msgs::msg::JointState makePublishedJointState()
{
    sensor_msgs::msg::JointState msg;
    msg.name = whole_body::canonicalBodyJointNames();
    msg.position.resize(msg.name.size());
    for (std::size_t i = 0; i < msg.position.size(); ++i) {
        msg.position[i] = static_cast<double>(i) * 0.1;
    }
    return msg;
}

bool validPublishedJointStateIsSplitForPublishJointCmd()
{
    const sensor_msgs::msg::JointState msg = makePublishedJointState();

    RosbagInitialJointCommand command;
    std::string error;
    const bool ok = unpackRosbagInitialJointCommand(msg, command, error);

    bool passed = true;
    passed = expect(ok, "Expected canonical publish_joint_cmd JointState to be accepted") && passed;
    passed = expect(error.empty(), "Expected no error for canonical JointState") && passed;
    passed = expect(command.waist_joint_cmd.size() == SIZE_WAIST, "Expected waist command size") && passed;
    passed = expect(command.left_joint_cmd.size() == SIZE_LEFT_ARM, "Expected left arm command size") && passed;
    passed = expect(command.right_joint_cmd.size() == SIZE_RIGHT_ARM, "Expected right arm command size") && passed;
    passed = expect(std::fabs(command.waist_joint_cmd[2] - 0.2f) < 1e-6f, "Expected waist yaw from position[2]") && passed;
    passed = expect(std::fabs(command.left_joint_cmd[0] - 0.3f) < 1e-6f, "Expected left arm start from position[3]") && passed;
    passed = expect(std::fabs(command.right_joint_cmd[6] - 1.6f) < 1e-6f, "Expected right arm end from position[16]") && passed;
    passed = expect(std::fabs(command.left_gripper_cmd - 1.7f) < 1e-6f, "Expected left gripper from position[17]") && passed;
    passed = expect(std::fabs(command.right_gripper_cmd - 1.8f) < 1e-6f, "Expected right gripper from position[18]") && passed;
    return passed;
}

bool reorderedJointNamesWithExtraNamesAreAccepted()
{
    sensor_msgs::msg::JointState msg = makePublishedJointState();
    std::swap(msg.name[3], msg.name[4]);
    std::swap(msg.position[3], msg.position[4]);
    msg.name.insert(msg.name.begin(), "extra_debug_joint");
    msg.position.insert(msg.position.begin(), 99.0);

    RosbagInitialJointCommand command;
    std::string error;
    const bool ok = unpackRosbagInitialJointCommand(msg, command, error);

    bool passed = true;
    passed = expect(ok, "Expected reordered JointState names with extras to be accepted") && passed;
    passed = expect(error.empty(), "Expected no error for reordered JointState with extras") && passed;
    passed = expect(std::fabs(command.left_joint_cmd[0] - 0.3f) < 1e-6f, "Expected Larm1 value to be found by name") && passed;
    passed = expect(std::fabs(command.left_joint_cmd[1] - 0.4f) < 1e-6f, "Expected Larm2 value to be found by name") && passed;
    return passed;
}

bool missingRequiredJointNameIsRejected()
{
    sensor_msgs::msg::JointState msg = makePublishedJointState();
    msg.name.erase(msg.name.begin() + 16);
    msg.position.erase(msg.position.begin() + 16);

    RosbagInitialJointCommand command;
    std::string error;
    const bool ok = unpackRosbagInitialJointCommand(msg, command, error);

    bool passed = true;
    passed = expect(!ok, "Expected missing required JointState name to be rejected") && passed;
    passed = expect(error.find("missing required joint name") != std::string::npos, "Expected missing joint name error") && passed;
    return passed;
}

bool positionSizeMismatchIsRejected()
{
    sensor_msgs::msg::JointState msg = makePublishedJointState();
    msg.position.pop_back();

    RosbagInitialJointCommand command;
    std::string error;
    const bool ok = unpackRosbagInitialJointCommand(msg, command, error);

    bool passed = true;
    passed = expect(!ok, "Expected position size mismatch to be rejected") && passed;
    passed = expect(error.find("position size") != std::string::npos, "Expected position size mismatch error") && passed;
    return passed;
}

bool playbackDelayUsesOriginalTimestampDelta()
{
    bool passed = true;
    passed = expect(computeRosbagPlaybackDelay(1000, 1800) == std::chrono::nanoseconds(800),
                    "Expected playback delay to follow rosbag timestamp delta") && passed;
    passed = expect(computeRosbagPlaybackDelay(0, 1800) == std::chrono::nanoseconds(0),
                    "Expected first playback message to publish immediately") && passed;
    passed = expect(computeRosbagPlaybackDelay(1800, 1000) == std::chrono::nanoseconds(0),
                    "Expected non-monotonic rosbag timestamps to avoid negative sleep") && passed;
    return passed;
}

bool playbackStateKeepsLastJointCommandAsSeed()
{
    sensor_msgs::msg::JointState first_msg = makePublishedJointState();
    sensor_msgs::msg::JointState second_msg = makePublishedJointState();
    second_msg.position[START_IDX_LEFT_ARM] = 42.0;
    second_msg.position[START_IDX_RIGHT_ARM + 6] = -24.0;

    RosbagInitialPlaybackState state;
    std::string error;
    const bool first_ok = recordRosbagInitialJointCommand(first_msg, state, error);
    const bool second_ok = recordRosbagInitialJointCommand(second_msg, state, error);

    bool passed = true;
    passed = expect(first_ok && second_ok, "Expected both playback messages to be accepted") && passed;
    passed = expect(state.has_last_command, "Expected playback state to contain a final command") && passed;
    passed = expect(state.message_count == 2, "Expected playback state to count processed messages") && passed;
    passed = expect(std::fabs(state.last_command.left_joint_cmd[0] - 42.0f) < 1e-6f,
                    "Expected final seed to use last playback message left arm value") && passed;
    passed = expect(std::fabs(state.last_command.right_joint_cmd[6] + 24.0f) < 1e-6f,
                    "Expected final seed to use last playback message right arm value") && passed;
    return passed;
}

}  // namespace

int main()
{
    bool ok = true;
    ok = validPublishedJointStateIsSplitForPublishJointCmd() && ok;
    ok = reorderedJointNamesWithExtraNamesAreAccepted() && ok;
    ok = missingRequiredJointNameIsRejected() && ok;
    ok = positionSizeMismatchIsRejected() && ok;
    ok = playbackDelayUsesOriginalTimestampDelta() && ok;
    ok = playbackStateKeepsLastJointCommandAsSeed() && ok;
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
