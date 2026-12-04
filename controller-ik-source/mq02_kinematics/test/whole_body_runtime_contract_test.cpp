#include "runtime/wbc_runtime.h"
#include "embodied_robot_model/robot_model.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tf2_ros/static_transform_broadcaster.h>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

namespace {
using embodied_robot_model::RobotModel;
using embodied_robot_model::RobotModelOptions;
constexpr auto kDeliveryDeadline = std::chrono::seconds(15);
constexpr double kTolerance = 1e-8;
constexpr double kLeftGripper = 0.25;
constexpr double kRightGripper = 0.75;
constexpr double kUpdatedRightGripper = 0.6;
constexpr double kWaistVelocity = 0.1;
constexpr double kWaistEncoderScale = 101.0;
constexpr auto kExecutorPoll = std::chrono::milliseconds(20);

void require(bool condition, const char* reason)
{
    if (!condition) throw std::runtime_error(reason);
}

template <typename Predicate>
void spinUntil(rclcpp::executors::SingleThreadedExecutor& executor, Predicate ready)
{
    const auto deadline = std::chrono::steady_clock::now() + kDeliveryDeadline;
    while (!ready() && std::chrono::steady_clock::now() < deadline) {
        executor.spin_once(kExecutorPoll);
    }
    require(ready(), "Actual WBC ROS message did not arrive before bounded deadline");
}

YAML::Node runtimeConfiguration(const std::string& config_path, const std::string& urdf_path)
{
    require(std::filesystem::is_regular_file(config_path), "Missing production configuration fixture");
    require(std::filesystem::is_regular_file(urdf_path), "Missing original production URDF fixture");
    auto configuration = YAML::Clone(YAML::LoadFile(config_path)["whole_body"]);
    configuration["node_name"] = "whole_body_runtime_contract";
    auto deploy = configuration["deploy_config"];
    deploy["urdf_path"] = urdf_path;
    auto options = deploy["ik_options"];
    // Deployment-only file/topic replacements keep all model, limit and collision settings intact.
    options["static_pcd_path"] = "";
    options["publish_iteration_inputs"] = true;
    options["realtime_reference_enable"] = true;
    auto topics = deploy["topic_names"];
    topics["mpc_trajectory"] = "/wbc_contract/trajectory";
    topics["full_wbc_mpc_trajectory"] = "/wbc_contract/full_trajectory";
    topics["body_state"] = "/wbc_contract/body_state";
    topics["reference_state"] = "/wbc_contract/reference_state";
    deploy["input_source"]["target_pose_topic"] = "/wbc_contract/target_pose";
    deploy["input_source"]["target_gripper_topic"] = "/wbc_contract/gripper";
    return configuration;
}

geometry_msgs::msg::Pose poseFromTransform(const Eigen::Isometry3d& transform)
{
    geometry_msgs::msg::Pose pose;
    pose.position.x = transform.translation().x();
    pose.position.y = transform.translation().y();
    pose.position.z = transform.translation().z();
    const Eigen::Quaterniond rotation(transform.linear());
    pose.orientation.w = rotation.w();
    pose.orientation.x = rotation.x();
    pose.orientation.y = rotation.y();
    pose.orientation.z = rotation.z();
    return pose;
}

sensor_msgs::msg::JointState referenceFeedback(const RobotModel& model)
{
    const auto reference = model.MakeReferenceState();
    sensor_msgs::msg::JointState feedback;
    feedback.name = model.GetActiveJointBodyStateNames();
    for (std::size_t index = 0; index < feedback.name.size(); ++index) {
        feedback.position.push_back(reference.qpos(static_cast<Eigen::Index>(index)));
        const auto& name = feedback.name[index];
        feedback.velocity.push_back(name == "Waist2_Joint" || name == "Waist3_Joint"
            ? kWaistEncoderScale * kWaistVelocity : 0.0);
        if (name.find("Hub_Joint") != std::string::npos) {
            feedback.position.back() = std::numeric_limits<double>::quiet_NaN();
        }
    }
    return feedback;
}

void checkFeedbackSnapshot(const sensor_msgs::msg::JointState& snapshot, const RobotModel& model)
{
    require(snapshot.name == model.GetActiveJointNames(), "WBC snapshot uses wrong joint names/order");
    require(snapshot.position.size() == snapshot.name.size(), "WBC feedback position shape changed");
    require(snapshot.velocity.size() == snapshot.name.size(), "WBC feedback velocity shape changed");
    const auto reference = model.MakeReferenceState();
    for (std::size_t index = 0; index < snapshot.name.size(); ++index) {
        const auto& body_name = model.GetActiveJointBodyStateNames()[index];
        const bool hub = body_name.find("Hub_Joint") != std::string::npos;
        const double expected = hub ? 0.0 : reference.qpos(static_cast<Eigen::Index>(index));
        require(std::abs(snapshot.position[index] - expected) < kTolerance,
                "WBC feedback changed joint position or failed NaN hub acceptance");
        const double expected_velocity = body_name == "Waist2_Joint" || body_name == "Waist3_Joint"
            ? kWaistVelocity : 0.0;
        require(std::abs(snapshot.velocity[index] - expected_velocity) < kTolerance,
                "WBC feedback did not apply actual waist encoder velocity units");
    }
}

void checkTrajectory(const trajectory_msgs::msg::JointTrajectory& trajectory,
                     const std::string& map_frame, double right_gripper)
{
    constexpr std::size_t kCommandSize = 22;
    constexpr std::size_t kLeftGripperIndex = 20;
    constexpr std::size_t kRightGripperIndex = 21;
    require(trajectory.header.frame_id == map_frame, "WBC trajectory lost map frame");
    require(trajectory.joint_names.size() == kCommandSize && !trajectory.points.empty(),
            "WBC did not execute and publish its actual trajectory");
    for (const auto& point : trajectory.points) {
        require(point.positions.size() == kCommandSize, "WBC command layout changed");
        require(std::abs(point.positions[kLeftGripperIndex] - kLeftGripper) < kTolerance,
                "Invalid/partial gripper update overwrote left command");
        require(std::abs(point.positions[kRightGripperIndex] - right_gripper) < kTolerance,
                "WBC right gripper command did not follow valid partial update");
        for (double position : point.positions) require(std::isfinite(position), "Nonfinite WBC command");
    }
}

void checkPartialGripper(rclcpp::executors::SingleThreadedExecutor& executor,
                        const rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr& publisher,
                        trajectory_msgs::msg::JointTrajectory& trajectory, const std::string& frame)
{
    std_msgs::msg::Float64MultiArray malformed;
    malformed.data = {0.0};
    publisher->publish(malformed);
    std_msgs::msg::Float64MultiArray partial;
    partial.data = {std::numeric_limits<double>::quiet_NaN(), kUpdatedRightGripper};
    publisher->publish(partial);
    spinUntil(executor, [&] { return !trajectory.points.empty()
        && std::abs(trajectory.points.back().positions.back() - kUpdatedRightGripper) < kTolerance; });
    checkTrajectory(trajectory, frame, kUpdatedRightGripper);
}

struct RuntimeTransport {
    rclcpp::Node::SharedPtr node;
    rclcpp::executors::SingleThreadedExecutor executor;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr body;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr target;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr gripper;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr feedback_subscription;
    rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr trajectory_subscription;
    rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr full_subscription;
    sensor_msgs::msg::JointState snapshot;
    trajectory_msgs::msg::JointTrajectory trajectory;
    trajectory_msgs::msg::JointTrajectory full_trajectory;
};

void initializeTransport(RuntimeTransport& transport, const rclcpp::Node::SharedPtr& production_node)
{
    transport.node = std::make_shared<rclcpp::Node>("whole_body_contract_transport");
    transport.executor.add_node(production_node);
    transport.executor.add_node(transport.node);
    transport.body = transport.node->create_publisher<sensor_msgs::msg::JointState>(
        "/wbc_contract/body_state", rclcpp::SensorDataQoS());
    transport.target = transport.node->create_publisher<geometry_msgs::msg::PoseArray>(
        "/wbc_contract/target_pose", rclcpp::QoS(1).best_effort());
    transport.gripper = transport.node->create_publisher<std_msgs::msg::Float64MultiArray>(
        "/wbc_contract/gripper", rclcpp::QoS(1).best_effort());
    constexpr std::size_t kQueueDepth = 10;
    transport.feedback_subscription = transport.node->create_subscription<sensor_msgs::msg::JointState>(
        "/body_state_input", kQueueDepth, [&](sensor_msgs::msg::JointState::ConstSharedPtr message) {
            transport.snapshot = *message;
        });
    transport.trajectory_subscription = transport.node->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        "/wbc_contract/trajectory", kQueueDepth, [&](trajectory_msgs::msg::JointTrajectory::ConstSharedPtr message) {
            transport.trajectory = *message;
        });
    transport.full_subscription = transport.node->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        "/wbc_contract/full_trajectory", kQueueDepth, [&](trajectory_msgs::msg::JointTrajectory::ConstSharedPtr message) {
            transport.full_trajectory = *message;
        });
}

void checkFullTrajectory(RuntimeTransport& transport, const YAML::Node& configuration)
{
    const auto source = configuration["deploy_config"]["input_source"];
    const auto expected = source["refinement_iterations"].as<std::size_t>();
    spinUntil(transport.executor, [&] { return transport.full_trajectory.points.size() == expected; });
    require(transport.full_trajectory.joint_names == transport.trajectory.joint_names,
            "Untrimmed WBC trajectory changed command layout");
    const double step = configuration["deploy_config"]["ik_options"]["time_step"].as<double>();
    for (std::size_t index = 0; index < expected; ++index) {
        const auto& point = transport.full_trajectory.points[index];
        require(std::abs(rclcpp::Duration(point.time_from_start).seconds() - step * (index + 1)) < kTolerance,
                "Full WBC trajectory no longer maps one point to each real refinement iteration");
    }
}

void checkDisabledHand(RuntimeTransport& transport, geometry_msgs::msg::PoseArray targets,
                       const RobotModel& model)
{
    const double disabled = std::numeric_limits<double>::quiet_NaN();
    targets.poses[1].position.x = targets.poses[1].position.y = targets.poses[1].position.z = disabled;
    targets.poses[1].orientation.x = targets.poses[1].orientation.y = disabled;
    targets.poses[1].orientation.z = targets.poses[1].orientation.w = disabled;
    geometry_msgs::msg::PoseArray observed;
    constexpr std::size_t kQueueDepth = 10;
    auto subscription = transport.node->create_subscription<geometry_msgs::msg::PoseArray>(
        "/target_pose_input", kQueueDepth, [&](geometry_msgs::msg::PoseArray::ConstSharedPtr message) {
            observed = *message;
        });
    spinUntil(transport.executor, [&] { return subscription->get_publisher_count() > 0; });
    transport.target->publish(targets);
    spinUntil(transport.executor, [&] { return observed.poses.size() == 2 && std::isnan(observed.poses[1].position.x); });
    checkFeedbackSnapshot(transport.snapshot, model);
    require(std::isfinite(observed.poses[0].position.x) && std::isnan(observed.poses[1].orientation.w),
            "Unrequested WBC hand was replaced by an invented target");
}

void runRuntimeContract(const std::string& config_path, const std::string& urdf_path)
{
    const auto configuration = runtimeConfiguration(config_path, urdf_path);
    RobotModel model(RobotModelOptions{urdf_path, config_path});
    auto node = analytic_ik_service::CreateWholeBodyNode(configuration, config_path);
    RuntimeTransport transport;
    initializeTransport(transport, node);
    tf2_ros::StaticTransformBroadcaster broadcaster(transport.node);
    geometry_msgs::msg::TransformStamped transform;
    transform.header.frame_id = configuration["deploy_config"]["frames"]["map"].as<std::string>();
    transform.child_frame_id = configuration["deploy_config"]["frames"]["base"].as<std::string>();
    transform.transform.rotation.w = 1.0;
    broadcaster.sendTransform(transform);
    spinUntil(transport.executor, [&] { return transport.body->get_subscription_count()
        && transport.target->get_subscription_count() && transport.gripper->get_subscription_count()
        && transport.trajectory_subscription->get_publisher_count(); });
    auto feedback = referenceFeedback(model);
    transport.body->publish(feedback);
    std_msgs::msg::Float64MultiArray grip;
    grip.data = {kLeftGripper, kRightGripper};
    transport.gripper->publish(grip);
    geometry_msgs::msg::PoseArray poses;
    poses.header.frame_id = transform.header.frame_id;
    const auto reference = model.MakeReferenceState();
    const auto links = configuration["deploy_config"]["end_effector_links"];
    for (const char* side : {"left", "right"}) {
        poses.poses.push_back(poseFromTransform(model.GetLinkPoseInWorld(links[side].as<std::string>(), reference)));
    }
    transport.target->publish(poses);
    spinUntil(transport.executor, [&] { return !transport.snapshot.name.empty()
        && !transport.trajectory.points.empty()
        && std::abs(transport.trajectory.points.back().positions.back() - kRightGripper) < kTolerance; });
    checkFeedbackSnapshot(transport.snapshot, model);
    checkTrajectory(transport.trajectory, transform.header.frame_id, kRightGripper);
    checkFullTrajectory(transport, configuration);
    checkPartialGripper(transport.executor, transport.gripper, transport.trajectory, transform.header.frame_id);
    checkDisabledHand(transport, poses, model);
    transport.executor.remove_node(node);
    transport.executor.remove_node(transport.node);
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "Expected production YAML and original URDF paths\n";
        return 1;
    }
    rclcpp::init(argc, argv);
    int result = 0;
    try {
        runRuntimeContract(argv[1], argv[2]);
        std::cout << "Actual WBC model, feedback, trajectory and partial gripper contracts passed\n";
    } catch (const std::exception& error) {
        std::cerr << "whole_body_runtime_contract_test: " << error.what() << '\n';
        result = 1;
    }
    rclcpp::shutdown();
    return result;
}
