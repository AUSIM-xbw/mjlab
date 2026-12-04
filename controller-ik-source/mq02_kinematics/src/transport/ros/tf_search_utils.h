//
// Created by robot on 2025/12/17.
//

#ifndef TF_SEARCH_UTILS_H
#define TF_SEARCH_UTILS_H

#include <optional>
#include <string>

#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

class TFSearcher
{
public:
    explicit TFSearcher(
        const rclcpp::Node::SharedPtr& node,
        double timeout_sec = 0.1);

    TFSearcher(const TFSearcher&) = delete;
    TFSearcher& operator=(const TFSearcher&) = delete;

    /**
     * @brief 查询 child_link 在 parent_link 下的位姿。
     *
     * 该函数等价于 `lookupTransform(parent_link, child_link, ...)`，
     * 返回结果对应 `parent_link_T_child_link`，也就是 child_link in parent_link。
     * 当 `query_time == std::nullopt` 时，查询最新可用 TF。
     * 当 `query_time` 有值时，查询指定时间戳对应的 TF。
     *
     * 说明：传入的 node 需要被 executor 正常 spin，TF listener 才能持续收到 `/tf` 和 `/tf_static`。
     */
    bool TF_Search(
        const std::string& parent_link,
        const std::string& child_link,
        Eigen::Matrix4f& transform,
        std::optional<rclcpp::Time> query_time = std::nullopt);

private:
    rclcpp::Node::SharedPtr node_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    double timeout_sec_;
};

#endif //TF_SEARCH_UTILS_H
