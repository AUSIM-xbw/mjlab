#include "transport/ros/tf_search_utils.h"

#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr float kTolerance = 1e-5f;
constexpr double kQuaternionComponent = 0.7071067811865475244;
constexpr auto kDeliveryTimeout = std::chrono::seconds(3);
constexpr auto kExecutorWait = std::chrono::milliseconds(10);

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void checkNullNode()
{
    bool rejected = false;
    try {
        TFSearcher invalid(nullptr, 0.0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Null TF node must be rejected");
}

Eigen::Matrix4f waitForTransform(TFSearcher& searcher,
                               rclcpp::executors::SingleThreadedExecutor& executor,
                               const std::string& parent, const std::string& child,
                               std::optional<rclcpp::Time> stamp = std::nullopt)
{
    const auto deadline = std::chrono::steady_clock::now() + kDeliveryTimeout;
    Eigen::Matrix4f result;
    do {
        executor.spin_once(kExecutorWait);
        if (searcher.TF_Search(parent, child, result, stamp)) return result;
    } while (std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error("TF subscription delivery timed out: " + parent + " <- " + child);
}

void checkStaticFrameContracts()
{
    auto node = std::make_shared<rclcpp::Node>("tf_searcher_static_contract");
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    TFSearcher searcher(node, 0.0);
    tf2_ros::StaticTransformBroadcaster broadcaster(node);
    Eigen::Matrix4f missing = Eigen::Matrix4f::Constant(9.0f);
    require(!searcher.TF_Search("unknown_parent", "unknown_child", missing),
            "Missing TF must report failure");
    require(missing.isApprox(Eigen::Matrix4f::Identity(), kTolerance),
            "Failed lookup must reset the output to identity");
    geometry_msgs::msg::TransformStamped message;
    message.header.frame_id = "chassis_test_map";
    message.child_frame_id = "chassis_test_sensor";
    message.header.stamp = node->now();
    message.transform.translation.x = 1.0;
    message.transform.translation.y = -2.0;
    message.transform.translation.z = 3.0;
    message.transform.rotation.w = kQuaternionComponent;
    message.transform.rotation.z = kQuaternionComponent;
    broadcaster.sendTransform(message);
    Eigen::Matrix4f expected;
    expected << 0.0f, -1.0f, 0.0f, 1.0f,
                1.0f, 0.0f, 0.0f, -2.0f,
                0.0f, 0.0f, 1.0f, 3.0f,
                0.0f, 0.0f, 0.0f, 1.0f;
    const auto latest = waitForTransform(searcher, executor, message.header.frame_id,
                                         message.child_frame_id);
    require(latest.isApprox(expected, kTolerance), "Parent-to-child rotation/translation wrong");
    const auto at_stamp = waitForTransform(searcher, executor, message.header.frame_id,
                                          message.child_frame_id, node->now());
    require(at_stamp.isApprox(expected, kTolerance), "Static TF must support explicit timestamp");
    const auto reverse = waitForTransform(searcher, executor, message.child_frame_id,
                                         message.header.frame_id);
    require((latest * reverse).isApprox(Eigen::Matrix4f::Identity(), kTolerance),
            "Reverse TF must invert the complete rigid transform");
    Eigen::Matrix4f identity;
    require(searcher.TF_Search(message.header.frame_id, message.header.frame_id, identity),
            "Same-frame lookup failed");
    require(identity.isApprox(Eigen::Matrix4f::Identity(), kTolerance), "Same-frame TF must be identity");
}

void checkDynamicTimestampSelection()
{
    auto node = std::make_shared<rclcpp::Node>("tf_searcher_dynamic_contract");
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    TFSearcher searcher(node, 0.0);
    tf2_ros::TransformBroadcaster broadcaster(node);
    geometry_msgs::msg::TransformStamped first;
    first.header.frame_id = "timestamp_test_map";
    first.child_frame_id = "timestamp_test_body";
    first.header.stamp = rclcpp::Time(1, 0, RCL_ROS_TIME);
    first.transform.translation.x = 1.0;
    first.transform.rotation.w = 1.0;
    auto last = first;
    last.header.stamp = rclcpp::Time(3, 0, RCL_ROS_TIME);
    last.transform.translation.x = 3.0;
    const auto deadline = std::chrono::steady_clock::now() + kDeliveryTimeout;
    Eigen::Matrix4f middle;
    bool received = false;
    // Volatile TF can precede DDS discovery; identical samples are republished until acknowledged.
    do {
        broadcaster.sendTransform(std::vector<geometry_msgs::msg::TransformStamped>{first, last});
        executor.spin_once(kExecutorWait);
        received = searcher.TF_Search(first.header.frame_id, first.child_frame_id,
                                      middle, rclcpp::Time(2, 0, RCL_ROS_TIME));
    } while (!received && std::chrono::steady_clock::now() < deadline);
    require(received, "Dynamic TF subscription delivery timed out");
    Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
    expected(0, 3) = 2.0f;
    require(middle.isApprox(expected, kTolerance), "Explicit timestamp did not interpolate TF");
    const auto latest = waitForTransform(searcher, executor, first.header.frame_id, first.child_frame_id);
    expected(0, 3) = 3.0f;
    require(latest.isApprox(expected, kTolerance), "Latest lookup did not use newest TF");
    Eigen::Matrix4f unavailable = Eigen::Matrix4f::Constant(9.0f);
    require(!searcher.TF_Search(first.header.frame_id, first.child_frame_id, unavailable,
                               rclcpp::Time(4, 0, RCL_ROS_TIME)),
            "Unavailable future TF must fail without extrapolating");
    require(unavailable.isApprox(Eigen::Matrix4f::Identity(), kTolerance),
            "Failed timestamp lookup retained stale transform");
}
}  // namespace

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    int result = 0;
    try {
        checkNullNode();
        checkStaticFrameContracts();
        checkDynamicTimestampSelection();
        std::cout << "TFSearcher frame, timestamp and failure contracts passed\n";
    } catch (const std::exception& error) {
        std::cerr << "tf_searcher_contract_test: " << error.what() << '\n';
        result = 1;
    }
    rclcpp::shutdown();
    return result;
}
