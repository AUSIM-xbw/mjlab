#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

#include "transport/ros/tf_search_utils.h"

#include <geometry_msgs/msg/transform.hpp>
#include <rclcpp/logging.hpp>
#include <stdexcept>
#include <tf2/exceptions.h>
#include <tf2/time.h>

namespace
{

rclcpp::Node::SharedPtr requireNode(const rclcpp::Node::SharedPtr& node)
{
    if (!node) {
        throw std::invalid_argument("TFSearcher requires a valid rclcpp::Node::SharedPtr");
    }
    return node;
}

Eigen::Matrix4f transformMsgToMatrix(const geometry_msgs::msg::Transform& transform_msg)
{
    Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
    Eigen::Quaternionf quat(
        static_cast<float>(transform_msg.rotation.w),
        static_cast<float>(transform_msg.rotation.x),
        static_cast<float>(transform_msg.rotation.y),
        static_cast<float>(transform_msg.rotation.z));

    if (quat.norm() < 1e-6f) {
        quat = Eigen::Quaternionf::Identity();
    } else {
        quat.normalize();
    }

    transform.block<3, 3>(0, 0) = quat.toRotationMatrix();
    transform(0, 3) = static_cast<float>(transform_msg.translation.x);
    transform(1, 3) = static_cast<float>(transform_msg.translation.y);
    transform(2, 3) = static_cast<float>(transform_msg.translation.z);
    return transform;
}

}  // namespace

TFSearcher::TFSearcher(
    const rclcpp::Node::SharedPtr& node,
    double timeout_sec)
    : node_(requireNode(node)),
      tf_buffer_(node_->get_clock()),
      tf_listener_(tf_buffer_, node_, false),
      timeout_sec_(timeout_sec)
{
}

bool TFSearcher::TF_Search(
    const std::string& parent_link,
    const std::string& child_link,
    Eigen::Matrix4f& transform,
    std::optional<rclcpp::Time> query_time)
{
    transform = Eigen::Matrix4f::Identity();

    try {
        const rclcpp::Time lookup_time = query_time.value_or(
            rclcpp::Time(0, 0, node_->get_clock()->get_clock_type()));
        const auto transform_stamped = tf_buffer_.lookupTransform(
            parent_link,
            child_link,
            lookup_time,
            tf2::durationFromSec(timeout_sec_));

        transform = transformMsgToMatrix(transform_stamped.transform);
        return true;
    } catch (const tf2::TransformException& ex) {
        LOG_WARN("Failed to query transform %s <- %s: %s",
            parent_link.c_str(),
            child_link.c_str(),
            ex.what());
        return false;
    }
}
