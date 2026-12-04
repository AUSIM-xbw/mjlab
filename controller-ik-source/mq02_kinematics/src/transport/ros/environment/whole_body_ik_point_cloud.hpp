#pragma once

#include <Eigen/Dense>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <string>

namespace tf2_ros {
class Buffer;
}  // namespace tf2_ros

namespace embodied_robot_ros {

Eigen::MatrixXd PointCloudToWorldMatrix(
    const sensor_msgs::msg::PointCloud2& cloud,
    const std::string& world_frame_id,
    const tf2_ros::Buffer& tf_buffer);

}  // namespace embodied_robot_ros
