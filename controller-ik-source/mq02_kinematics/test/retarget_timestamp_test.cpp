#include "transport/ros/skeleton_ros.h"

#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace analytic_ik_service;
using namespace std::chrono_literals;

void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}

void check(bool enabled)
{
    const std::string directory = std::string(PROJECT_SOURCE_DIR) + "/config/MZ2501_V1.0";
    auto yaml = YAML::LoadFile(directory + "/analytic_ik_service_node.yaml");
    yaml["retarget"].remove("check_timestamp");
    require(loadRetargetRuntimeConfig(yaml, directory).check_timestamp,
            "missing check_timestamp must retain timestamp checks");
    yaml["retarget"]["check_timestamp"] = enabled;
    auto config = loadRetargetRuntimeConfig(yaml, directory);
    require(config.check_timestamp == enabled, "timestamp switch was not loaded");
    config.input_topic = "/timestamp_test/raw";
    config.output_topic = "/timestamp_test/out";
    config.diagnostics_topic = "/timestamp_test/diagnostics";
    config.chassis_cmd.enable = false;
    auto node = std::make_shared<rclcpp::Node>(
        "retarget_timestamp_test", rclcpp::NodeOptions().use_intra_process_comms(true));
    RetargetRosInterface io(*node, config);
    auto publisher = node->create_publisher<geometry_msgs::msg::PoseArray>(
        config.input_topic, rclcpp::SensorDataQoS().keep_last(1));
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    const auto send = [&](const geometry_msgs::msg::PoseArray& message) {
        publisher->publish(message);
        // Execute the subscription callback without consuming its pending frame.
        executor.spin_some();
    };
    geometry_msgs::msg::PoseArray message;
    message.header.frame_id = config.input_frame;
    message.poses.resize(30);
    for (auto& pose : message.poses) pose.orientation.w = 1.0;
    message.header.stamp = node->now();
    send(message);
    message.header.stamp = rclcpp::Time(message.header.stamp) + rclcpp::Duration::from_nanoseconds(1);
    send(message);
    auto latest = io.takeFrame();
    require(latest && latest->header.stamp == message.header.stamp,
            "latest callback did not overwrite the previous pending frame");
    require(!io.takeFrame(), "consumption retained a backlog or reused the previous frame");

    RetargetSolution solution;
    solution.valid = true;
    human2robot::RobotConstraints targets;
    targets.leftEE = targets.rightEE = Eigen::Matrix4d::Identity();
    // 本测试只考察时间戳开关，夹爪取任意有限值即可；publish 不设默认实参，
    // 是为了让每个调用点都必须显式声明要发出哪一对夹爪值。
    const Eigen::Vector2f gripper = Eigen::Vector2f::Ones();
    require(io.publish(*latest, solution, targets, gripper), "fresh valid solution was rejected");
    auto expired = *latest;
    expired.received -= 1s;
    require(io.publish(expired, solution, targets, gripper),
            "delivered result was rejected by receive age after IK");
    expired = *latest;
    expired.header.stamp.sec -= 2;
    require(io.publish(expired, solution, targets, gripper),
            "delivered result was rejected by source age after IK");
    solution.valid = false;
    solution.error = "intentional invalid test solution";
    require(!io.publish(*latest, solution, targets, gripper),
            "timestamp switch bypassed solution validity");

    // Same stamp, earlier stamp, old/future/zero/negative/malformed stamps.
    const auto original = message.header.stamp;
    for (int variant = 0; variant < 7; ++variant) {
        message.header.stamp = original;
        if (variant == 1) {
            message.header.stamp = rclcpp::Time(original) - rclcpp::Duration::from_nanoseconds(1);
        }
        if (variant == 2) message.header.stamp.sec -= 2;
        if (variant == 3) message.header.stamp.sec += 2;
        if (variant == 4) message.header.stamp = builtin_interfaces::msg::Time{};
        if (variant == 5) message.header.stamp.sec = -1;
        if (variant == 6) message.header.stamp.nanosec = 1000000000u;
        send(message);
        require(io.takeFrame().has_value() == !enabled,
                "pre-IK timestamp checks did not follow the switch");
        require(!io.takeFrame(), "a consumed timestamp variant was processed twice");
    }
    message.header.stamp = node->now();
    send(message);
    std::this_thread::sleep_for(300ms);
    require(io.takeFrame().has_value() == !enabled,
            "pre-IK expiration check did not follow the switch");
    message.header.stamp = node->now();
    message.poses.pop_back();
    send(message);
    require(!io.takeFrame(), "timestamp switch bypassed input shape validation");
}
}  // namespace

int main(int argc, char** argv)
{
    rclcpp::InitOptions options;
    options.set_domain_id(211);
    rclcpp::init(argc, argv, options);
    try {
        check(true);
        check(false);
        rclcpp::shutdown();
        std::cout << "timestamp switch and latest-frame-only checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        rclcpp::shutdown();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
