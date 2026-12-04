#pragma once
#include "transport/ros/analytic_ros.h"
#include "common/config/general_config.h"
#include "runtime/startup/rosbag_initial_state.h"
namespace ik::runtime {
struct JointCommands {
    Eigen::VectorXf waist = Eigen::VectorXf::Zero(SIZE_WAIST);
    Eigen::VectorXf left = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
    Eigen::VectorXf right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
    float left_gripper = 1.0f;
    float right_gripper = 1.0f;
};
bool matrixHasNaN(const Eigen::Matrix4f&);
bool fileExists(const std::string&);
std::string trimTrailingSlash(std::string);
std::string resolveCfgDirFromArgs(int, char**);
std::string resolveRobotModelFromEnv();
std::string joinTopics(const std::vector<std::string>&);
template <typename BagMessageT>
auto rosbagRecvTimestamp(const BagMessageT& bag_message, int)
    -> decltype(bag_message.recv_timestamp)
{
    return bag_message.recv_timestamp;
}

template <typename BagMessageT>
auto rosbagRecvTimestamp(const BagMessageT& bag_message, long)
    -> decltype(bag_message.time_stamp)
{
    return bag_message.time_stamp;
}

template <typename BagMessageT>
int64_t rosbagRecvTimestamp(const BagMessageT& bag_message)
{
    return static_cast<int64_t>(rosbagRecvTimestamp(bag_message, 0));
}


bool playInitialJointStatesFromRosbag(const MQ02GeneralConfig&, MQ02_Ros&, RosbagInitialPlaybackState&);
bool initializeCommands(const MQ02GeneralConfig&, MQ02_Ros&, rclcpp::executors::SingleThreadedExecutor&, JointCommands&);
}
