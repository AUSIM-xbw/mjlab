#ifndef ROSBAG_INITIAL_STATE_H
#define ROSBAG_INITIAL_STATE_H

#include "common/robot_model/global_params.h"

#include <Eigen/Dense>
#include <sensor_msgs/msg/joint_state.hpp>

#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

struct RosbagInitialJointCommand
{
    RosbagInitialJointCommand()
        : waist_joint_cmd(Eigen::VectorXf::Zero(SIZE_WAIST)),
          left_joint_cmd(Eigen::VectorXf::Zero(SIZE_LEFT_ARM)),
          right_joint_cmd(Eigen::VectorXf::Zero(SIZE_RIGHT_ARM)),
          left_gripper_cmd(1.0f),
          right_gripper_cmd(1.0f)
    {
    }

    Eigen::VectorXf waist_joint_cmd;
    Eigen::VectorXf left_joint_cmd;
    Eigen::VectorXf right_joint_cmd;
    float left_gripper_cmd;
    float right_gripper_cmd;
};

struct RosbagInitialPlaybackState
{
    RosbagInitialJointCommand last_command;
    std::size_t message_count = 0;
    bool has_last_command = false;
};

namespace rosbag_initial_state_detail {

inline std::string jointNamesToString(const std::vector<std::string>& names)
{
    std::ostringstream stream;
    stream << "[";
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i > 0) {
            stream << ", ";
        }
        stream << names[i];
    }
    stream << "]";
    return stream.str();
}

}  // namespace rosbag_initial_state_detail

inline std::chrono::nanoseconds computeRosbagPlaybackDelay(int64_t previous_timestamp,
                                                           int64_t current_timestamp)
{
    if (previous_timestamp == 0 || current_timestamp <= previous_timestamp) {
        return std::chrono::nanoseconds(0);
    }

    return std::chrono::nanoseconds(current_timestamp - previous_timestamp);
}

inline bool unpackRosbagInitialJointCommand(const sensor_msgs::msg::JointState& msg,
                                            RosbagInitialJointCommand& command,
                                            std::string& error)
{
    const std::vector<std::string>& expected_names = whole_body::canonicalBodyJointNames();
    if (msg.position.size() != msg.name.size()) {
        std::ostringstream stream;
        stream << "rosbag initial JointState name/position size mismatch: "
               << msg.name.size() << " names, " << msg.position.size() << " positions";
        error = stream.str();
        return false;
    }

    std::vector<double> ordered_positions(expected_names.size(), 0.0);
    for (std::size_t expected_index = 0; expected_index < expected_names.size(); ++expected_index) {
        bool found = false;
        for (std::size_t msg_index = 0; msg_index < msg.name.size(); ++msg_index) {
            if (msg.name[msg_index] == expected_names[expected_index]) {
                ordered_positions[expected_index] = msg.position[msg_index];
                found = true;
                break;
            }
        }

        if (!found) {
            error = "rosbag initial JointState missing required joint name '"
                    + expected_names[expected_index]
                    + "'. required names are "
                    + rosbag_initial_state_detail::jointNamesToString(expected_names);
            return false;
        }
    }

    for (int i = 0; i < SIZE_WAIST; ++i) {
        command.waist_joint_cmd[i] = static_cast<float>(ordered_positions[START_IDX_WAIST + i]);
    }
    for (int i = 0; i < SIZE_LEFT_ARM; ++i) {
        command.left_joint_cmd[i] = static_cast<float>(ordered_positions[START_IDX_LEFT_ARM + i]);
    }
    for (int i = 0; i < SIZE_RIGHT_ARM; ++i) {
        command.right_joint_cmd[i] = static_cast<float>(ordered_positions[START_IDX_RIGHT_ARM + i]);
    }

    command.left_gripper_cmd = static_cast<float>(ordered_positions[START_IDX_LEFT_GRIPPER]);
    command.right_gripper_cmd = static_cast<float>(ordered_positions[START_IDX_RIGHT_GRIPPER]);
    error.clear();
    return true;
}

inline bool recordRosbagInitialJointCommand(const sensor_msgs::msg::JointState& msg,
                                            RosbagInitialPlaybackState& state,
                                            std::string& error)
{
    RosbagInitialJointCommand command;
    if (!unpackRosbagInitialJointCommand(msg, command, error)) {
        return false;
    }

    state.last_command = command;
    ++state.message_count;
    state.has_last_command = true;
    error.clear();
    return true;
}

#endif  // ROSBAG_INITIAL_STATE_H
