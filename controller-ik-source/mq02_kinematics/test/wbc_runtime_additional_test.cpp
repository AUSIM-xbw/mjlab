// Verify the deployed ROS input gates with actual robot model and configuration.
#include "runtime/wbc_runtime.h"

#include <embodied_robot_model/robot_model.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;

// Check that a malformed target and an unseen, non-finite joint each prevent
// output; the missing joint can subsequently arrive in a partial state message.
void CheckInputGates(const fs::path& dir)
{
    const std::string source = PROJECT_SOURCE_DIR;
    const std::string suffix = std::to_string(getpid());
    const std::string prefix = "/wbc_gate_test_" + suffix;
    auto cfg = YAML::LoadFile(source + "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    auto deploy = cfg["whole_body"]["deploy_config"];
    const std::string urdf = source + "/test/fixtures/wbc_mz2501_v1_2.urdf";
    cfg["whole_body"]["node_name"] = "wbc_gate_test_" + suffix;
    deploy["urdf_path"] = urdf;
    deploy["frames"]["map"] = "wbc_gate_map_" + suffix;
    deploy["frames"]["base"] = "wbc_gate_base_" + suffix;
    for (const auto* key : {"mpc_trajectory", "full_wbc_mpc_trajectory", "body_state", "reference_state"}) {
        deploy["topic_names"][key] = prefix + "/" + key;
    }
    auto opts = deploy["ik_options"];
    opts["static_pcd_path"] = "";
    opts["cloud_topic"] = "";
    opts["baselink_target_pose"]["enable"] = false;
    opts["publish_iteration_inputs"] = false;
    opts["enable_trajectory_smoothing"] = false;
    opts["target_stale_timeout_s"] = 0.2;
    auto input = deploy["input_source"];
    input["target_pose_topic"] = prefix + "/target";
    input["target_gripper_topic"] = prefix + "/gripper";
    input["enable_self_collision"] = false;
    input["enable_environment_collision"] = false;
    input["refinement_iterations"] = 4;
    input["publish_last_m_points"] = 2;
    input["chassis_vel_start_iter"] = 1;
    input["publish_iteration_trajectory"] = false;
    const auto path = dir / "config.yaml";
    std::ofstream(path) << cfg;

    embodied_robot_model::RobotModel model({urdf, path.string()});
    const auto state = model.MakeReferenceState();
    auto driver = std::make_shared<rclcpp::Node>("wbc_gate_driver_" + suffix);
    auto node = analytic_ik_service::CreateWholeBodyNode(cfg["whole_body"], path.string());
    auto body_pub = driver->create_publisher<sensor_msgs::msg::JointState>(prefix + "/body_state", 10);
    auto pose_pub = driver->create_publisher<geometry_msgs::msg::PoseArray>(prefix + "/target", 10);
    std::size_t outputs = 0;
    trajectory_msgs::msg::JointTrajectory latest;
    auto sub = driver->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        prefix + "/mpc_trajectory", 10,
        [&](trajectory_msgs::msg::JointTrajectory::ConstSharedPtr msg) {
            if (!msg->points.empty()) {
                ++outputs;
                latest = *msg;
            }
        });
    tf2_ros::StaticTransformBroadcaster broadcaster(driver);
    geometry_msgs::msg::TransformStamped tf;
    tf.header.stamp = driver->now();
    tf.header.frame_id = "wbc_gate_map_" + suffix;
    tf.child_frame_id = "wbc_gate_base_" + suffix;
    tf.transform.rotation.w = 1.0;
    broadcaster.sendTransform(tf);

    sensor_msgs::msg::JointState complete;
    complete.name = model.GetActiveJointBodyStateNames();
    complete.position.assign(state.qpos.data(), state.qpos.data() + state.qpos.size());
    if (complete.name.size() != 17 || complete.position.size() != complete.name.size()) {
        throw std::runtime_error("unexpected model joint layout");
    }
    sensor_msgs::msg::JointState invalid = complete;
    invalid.position.back() = std::numeric_limits<double>::quiet_NaN();
    sensor_msgs::msg::JointState missing;
    missing.name = {complete.name.back()};
    missing.position = {complete.position.back()};
    geometry_msgs::msg::PoseArray target;
    target.header.frame_id = tf.header.frame_id;
    for (const auto* link : {"Larm08_link", "Rarm08_link"}) {
        const auto p = model.GetLinkPoseInWorld(link, state);
        geometry_msgs::msg::Pose value;
        value.position.x = p.translation().x() + 0.01;
        value.position.y = p.translation().y();
        value.position.z = p.translation().z();
        const Eigen::Quaterniond q(p.linear());
        value.orientation.x = q.x();
        value.orientation.y = q.y();
        value.orientation.z = q.z();
        value.orientation.w = q.w();
        target.poses.push_back(value);
    }
    geometry_msgs::msg::PoseArray malformed;
    malformed.header.frame_id = tf.header.frame_id;
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(driver);
    executor.add_node(node);
    auto run = [&](const sensor_msgs::msg::JointState& feedback,
                   const geometry_msgs::msg::PoseArray& pose,
                   std::chrono::steady_clock::duration duration, bool stop_on_output) {
        const auto deadline = std::chrono::steady_clock::now() + duration;
        while (std::chrono::steady_clock::now() < deadline && (!stop_on_output || outputs == 0)) {
            body_pub->publish(feedback);
            pose_pub->publish(pose);
            executor.spin_some();
            std::this_thread::sleep_for(20ms);
        }
    };
    // Publish a complete finite state with empty targets; no target may be accepted.
    run(complete, malformed, 700ms, false);
    if (outputs != 0) throw std::runtime_error("empty pose array produced an output");
    // Use a fresh node for the joint gate: observations are deliberately cumulative.
    executor.remove_node(node);
    node.reset();
    node = analytic_ik_service::CreateWholeBodyNode(cfg["whole_body"], path.string());
    executor.add_node(node);
    run(invalid, target, 700ms, false);
    if (outputs != 0) throw std::runtime_error("unseen non-finite joint passed state gate");
    run(missing, target, 8s, true);
    if (outputs == 0) throw std::runtime_error("finite partial update failed to complete state");

    // Keep feedback alive while withholding the target. The stale transition
    // emits one stop frame, then remains silent until a new target arrives.
    const auto stale_deadline = std::chrono::steady_clock::now() + 700ms;
    while (std::chrono::steady_clock::now() < stale_deadline) {
        body_pub->publish(complete);
        executor.spin_some();
        std::this_thread::sleep_for(20ms);
    }
    if (latest.points.size() != 1 || latest.points[0].velocities.empty() ||
        !std::all_of(latest.points[0].velocities.begin(), latest.points[0].velocities.end(),
                     [](double velocity) { return velocity == 0.0; })) {
        throw std::runtime_error("stale target did not publish a zero-velocity hold");
    }
    const auto held_outputs = outputs;
    const auto quiet_deadline = std::chrono::steady_clock::now() + 300ms;
    while (std::chrono::steady_clock::now() < quiet_deadline) {
        body_pub->publish(complete);
        executor.spin_some();
        std::this_thread::sleep_for(20ms);
    }
    if (outputs != held_outputs) throw std::runtime_error("stale target repeated hold output");
    const auto resume_deadline = std::chrono::steady_clock::now() + 3s;
    while (std::chrono::steady_clock::now() < resume_deadline && outputs == held_outputs) {
        body_pub->publish(complete);
        pose_pub->publish(target);
        executor.spin_some();
        std::this_thread::sleep_for(20ms);
    }
    if (outputs == held_outputs) throw std::runtime_error("fresh target did not resume solving");
    executor.remove_node(node);
    executor.remove_node(driver);
}
}  // namespace

int main(int argc, char** argv)
{
    const auto domain = std::to_string(40 + getpid() % 160);
    setenv("ROS_DOMAIN_ID", domain.c_str(), 1);
    setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST", 1);
    rclcpp::init(argc, argv);
    const auto dir = fs::temp_directory_path() / ("wbc-input-gates-" + std::to_string(getpid()));
    fs::create_directories(dir);
    int status = 0;
    try {
        CheckInputGates(dir);
        std::cout << "PASS deployed WBC input gates and partial state recovery\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        status = 1;
    }
    fs::remove_all(dir);
    rclcpp::shutdown();
    return status;
}
