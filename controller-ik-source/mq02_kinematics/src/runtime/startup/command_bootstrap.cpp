#include "runtime/startup/startup.h"
#include "runtime/reset/reset_types.h"
#include "solver/analytic_ik/hotel/core/kinematic_utils.h"
#include <iostream>

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

namespace ik::runtime {
bool initializeCommands(const MQ02GeneralConfig& generalConfig, MQ02_Ros& node,
    rclcpp::executors::SingleThreadedExecutor& main_executor, JointCommands& commands)
{
    auto& waistJointCmd = commands.waist;
    auto& leftJointCmd = commands.left;
    auto& rightJointCmd = commands.right;
    auto& leftGripperCmd = commands.left_gripper;
    auto& rightGripperCmd = commands.right_gripper;
    // wait for comm_proxy & planner to initialize
    rclcpp::sleep_for(std::chrono::seconds(20));

    if (generalConfig.initial_at_qpos) {
        waistJointCmd << generalConfig.waist_joint_cmd[0],
                         generalConfig.waist_joint_cmd[1],
                         generalConfig.waist_joint_cmd[2];
        leftJointCmd << generalConfig.left_joint_cmd[0],
                        generalConfig.left_joint_cmd[1],
                        generalConfig.left_joint_cmd[2],
                        generalConfig.left_joint_cmd[3],
                        generalConfig.left_joint_cmd[4],
                        generalConfig.left_joint_cmd[5],
                        generalConfig.left_joint_cmd[6];
        rightJointCmd << generalConfig.right_joint_cmd[0],
                         generalConfig.right_joint_cmd[1],
                         generalConfig.right_joint_cmd[2],
                         generalConfig.right_joint_cmd[3],
                         generalConfig.right_joint_cmd[4],
                         generalConfig.right_joint_cmd[5],
                         generalConfig.right_joint_cmd[6];
        node.publish_joint_cmd(
            waistJointCmd[0],
            waistJointCmd[1],
            waistJointCmd[2],
            leftJointCmd,
            rightJointCmd,
            leftGripperCmd,
            rightGripperCmd,
            true,
            true
        );
        rclcpp::sleep_for(std::chrono::seconds(1));
        LOG_INFO("Initialized joint state from yaml qpos");
    } else if (generalConfig.initial_from_rosbag) {
        RosbagInitialPlaybackState playback_state;
        if (!playInitialJointStatesFromRosbag(generalConfig, node, playback_state)) {
            return false;
    }

        const RosbagInitialJointCommand& rosbag_joint_cmd = playback_state.last_command;
        waistJointCmd = rosbag_joint_cmd.waist_joint_cmd;
        leftJointCmd = rosbag_joint_cmd.left_joint_cmd;
        rightJointCmd = rosbag_joint_cmd.right_joint_cmd;
        leftGripperCmd = rosbag_joint_cmd.left_gripper_cmd;
        rightGripperCmd = rosbag_joint_cmd.right_gripper_cmd;
        LOG_INFO("Initialized joint seed from final rosbag message in '%s' topic '%s'",
                    generalConfig.rosbag_path.c_str(),
                    generalConfig.rosbag_topic.c_str());
    } else if (generalConfig.initial_from_body_state) {
        while (rclcpp::ok() &&
               !node.getInitialBodyState(waistJointCmd, leftJointCmd, rightJointCmd)) {
            main_executor.spin_some();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        if (!rclcpp::ok()) {
            LOG_INFO("Shutdown before body_state initialization completed");
            return false;
    }

        LOG_INFO("Initialized joint state from %s",
                    generalConfig.body_state_topic.c_str());
    } else {
        LOG_INFO("general_config disabled initial qpos and body-state bootstrap; using zero joint seed");
    }

    while (rclcpp::ok() &&
            !node.getInitialBodyState(waistJointCmd, leftJointCmd, rightJointCmd)) {
        main_executor.spin_some();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    if (!rclcpp::ok()) {
        LOG_INFO("Shutdown before body_state initialization completed");
        return false;
    }

    return true;
}
}
