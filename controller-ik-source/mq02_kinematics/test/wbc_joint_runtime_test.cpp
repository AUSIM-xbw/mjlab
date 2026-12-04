// Exercise the actual ROS input gate and MPC publisher, without head/wheel feedback.
#include "runtime/wbc_runtime.h"
#include <embodied_robot_model/robot_model.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <limits>
#include <tuple>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tinyxml2.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace embodied_robot_model;
using namespace std::chrono_literals;

trajectory_msgs::msg::JointTrajectory Run(
    const fs::path& dir, bool renamed, bool lazy, bool rollout, bool single_hand)
{
    const std::string source = PROJECT_SOURCE_DIR;
    auto cfg = YAML::LoadFile(source + "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    const std::string suffix = std::string(renamed ? "new" : "old") +
        (lazy ? "_lazy" : "_fixed") + (rollout ? "_rollout" : "_point") +
        (single_hand ? "_single" : "_both");
    const std::string prefix = "/wbc_joint_test_" + std::to_string(getpid()) + "/" + suffix;
    auto deploy = cfg["whole_body"]["deploy_config"];
    std::string urdf = source + "/test/fixtures/wbc_mz2501_v1_2.urdf";
    if (renamed) {
        tinyxml2::XMLDocument doc;
        if (doc.LoadFile(urdf.c_str()) != 0) throw std::runtime_error("fixture XML");
        for (auto* joint = doc.RootElement()->FirstChildElement("joint"); joint;
             joint = joint->NextSiblingElement("joint")) {
            joint->SetAttribute("name", ("upstream_" + std::string(joint->Attribute("name"))).c_str());
        }
        urdf = (dir / "renamed.urdf").string();
        if (doc.SaveFile(urdf.c_str()) != 0) throw std::runtime_error("save URDF");
    }
    cfg["whole_body"]["node_name"] = "wbc_joint_test_" + suffix;
    deploy["urdf_path"] = urdf;
    deploy["frames"]["map"] = "test_map_" + suffix;
    deploy["frames"]["base"] = "test_base_" + suffix;
    for (const auto* key : {"mpc_trajectory", "full_wbc_mpc_trajectory", "body_state", "reference_state"}) {
        deploy["topic_names"][key] = prefix + "/" + key;
    }
    auto opts = deploy["ik_options"];
    opts["static_pcd_path"] = "";
    opts["cloud_topic"] = "";
    opts["lazy_base"]["enable"] = lazy;
    opts["baselink_target_pose"]["enable"] = false;
    opts["publish_iteration_inputs"] = false;
    auto input = deploy["input_source"];
    input["target_pose_topic"] = prefix + "/target";
    input["target_gripper_topic"] = prefix + "/gripper";
    input["enable_self_collision"] = false;
    input["enable_environment_collision"] = false;
    input["refinement_iterations"] = 4;
    input["publish_last_m_points"] = 2;
    input["chassis_vel_start_iter"] = 1;
    opts["enable_trajectory_smoothing"] = false;
    input["publish_iteration_trajectory"] = rollout;
    const auto path = dir / (suffix + ".yaml");
    std::ofstream(path) << cfg;

    RobotModel model({urdf, path.string()});
    auto state = model.MakeReferenceState();
    auto driver = std::make_shared<rclcpp::Node>("wbc_joint_driver_" + suffix);
    auto node = analytic_ik_service::CreateWholeBodyNode(cfg["whole_body"], path.string());
    auto body = driver->create_publisher<sensor_msgs::msg::JointState>(prefix + "/body_state", 10);
    auto pose = driver->create_publisher<geometry_msgs::msg::PoseArray>(prefix + "/target", 10);
    auto gripper = driver->create_publisher<std_msgs::msg::Float64MultiArray>(prefix + "/gripper", 10);
    std_msgs::msg::Float64MultiArray gripper_target;
    gripper_target.data = {0.27, 0.81};
    trajectory_msgs::msg::JointTrajectory result;
    trajectory_msgs::msg::JointTrajectory full;
    auto full_subscription = driver->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        prefix + "/full_wbc_mpc_trajectory", 10,
        [&](trajectory_msgs::msg::JointTrajectory::ConstSharedPtr msg) { full = *msg; });
    auto subscription = driver->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        prefix + "/mpc_trajectory", 10,
        [&](trajectory_msgs::msg::JointTrajectory::ConstSharedPtr msg) {
            if (!msg->points.empty() && msg->points[0].positions.size() == 22 &&
                std::abs(msg->points[0].positions[20] - 0.27) < 1e-12 &&
                std::abs(msg->points[0].positions[21] - 0.81) < 1e-12) result = *msg;
        });
    tf2_ros::StaticTransformBroadcaster broadcaster(driver);
    geometry_msgs::msg::TransformStamped tf;
    tf.header.stamp = driver->now();
    tf.header.frame_id = "test_map_" + suffix;
    tf.child_frame_id = "test_base_" + suffix;
    tf.transform.rotation.w = 1.0;
    broadcaster.sendTransform(tf);
    sensor_msgs::msg::JointState feedback;
    feedback.name = model.GetActiveJointBodyStateNames();
    feedback.position.assign(state.qpos.data(), state.qpos.data() + state.qpos.size());
    feedback.velocity.assign(feedback.name.size(), 0.0);
    if (feedback.name.size() != 17) throw std::runtime_error("runtime still requires optional joints");
    geometry_msgs::msg::PoseArray target;
    target.header.frame_id = tf.header.frame_id;
    for (const auto* link : {"Larm08_link", "Rarm08_link"}) {
        const auto p = model.GetLinkPoseInWorld(link, state);
        geometry_msgs::msg::Pose value;
        value.position.x = p.translation().x() + 0.01;
        value.position.y = p.translation().y();
        value.position.z = p.translation().z();
        const Eigen::Quaterniond q(p.linear());
        value.orientation.x = q.x(); value.orientation.y = q.y();
        value.orientation.z = q.z(); value.orientation.w = q.w();
        target.poses.push_back(value);
    }
    if (single_hand) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        auto& disabled = target.poses[0];
        disabled.position.x = disabled.position.y = disabled.position.z = nan;
        disabled.orientation.x = disabled.orientation.y = disabled.orientation.z = disabled.orientation.w = nan;
    }
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(driver);
    executor.add_node(node);
    const auto deadline = std::chrono::steady_clock::now() + 8s;
    while ((result.points.empty() || (rollout && full.points.empty())) && std::chrono::steady_clock::now() < deadline) {
        feedback.header.stamp = driver->now();
        target.header.stamp = driver->now();
        gripper->publish(gripper_target);
        body->publish(feedback);
        pose->publish(target);
        executor.spin_some();
        std::this_thread::sleep_for(20ms);
    }
    executor.remove_node(node);
    executor.remove_node(driver);
    if (result.points.empty()) throw std::runtime_error("no MPC output with only 17-joint feedback");
    if (result.joint_names.size() != 22) throw std::runtime_error("MPC layout changed");
    for (const auto& point : result.points) {
        if (point.positions.size() != 22 || point.velocities.size() != 22) {
            throw std::runtime_error("MPC position/velocity layout changed");
        }
        for (const double p : point.positions) if (!std::isfinite(p)) throw std::runtime_error("nonfinite position");
        for (const double v : point.velocities) if (!std::isfinite(v)) throw std::runtime_error("nonfinite velocity");
    }
    const auto ns = [](const auto& stamp) {
        return static_cast<int64_t>(stamp.sec) * 1000000000LL + stamp.nanosec;
    };
    for (std::size_t i = 0; i < result.points.size(); ++i) {
        if (ns(result.points[i].time_from_start) != ns(result.header.stamp) + 33000000LL * static_cast<int64_t>(i)) {
            throw std::runtime_error("MPC point must use absolute header clock and 33ms grid");
        }
    }
    if (rollout) {
        if (full.points.size() != 4 || ns(full.points[0].time_from_start) != 33000000LL) {
            throw std::runtime_error("diagnostic rollout lost relative time/iteration mapping");
        }
        for (std::size_t i = 0; i < result.points.size(); ++i) {
            for (std::size_t j = 0; j < 22; ++j) {
                const auto& expected = full.points[j < 3 ? 1 + i : 2 + i];
                if (std::abs(result.points[i].velocities[j] - expected.velocities[j]) > 1e-12 ||
                    std::abs(result.points[i].positions[j] - full.points[2 + i].positions[j]) > 1e-12) {
                    throw std::runtime_error("early chassis velocity changed arm/position window");
                }
            }
        }
    }
    if (rollout && result.points.size() < 2) throw std::runtime_error("missing iteration rollout");
    if (single_hand) {
        for (std::size_t i = 0; i < 7; ++i) {
            for (const auto& point : result.points) {
                if (std::abs(point.positions[6 + i] - feedback.position[3 + i]) > 1e-12 ||
                    std::abs(point.velocities[6 + i]) > 1e-12) {
                    throw std::runtime_error("disabled arm no longer holds measured position");
                }
            }
        }
    }
    return result;
}

void CheckStartupValidation(const fs::path& dir)
{
    const std::string source = PROJECT_SOURCE_DIR;
    for (const int mode : {0, 1, 2, 3}) {
        auto cfg = YAML::LoadFile(source + "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
        auto deploy = cfg["whole_body"]["deploy_config"];
        deploy["urdf_path"] = source + "/test/fixtures/wbc_mz2501_v1_2.urdf";
        deploy["ik_options"]["static_pcd_path"] = "";
        auto input = deploy["input_source"];
        input["refinement_iterations"] = 4;
        input["publish_iteration_trajectory"] = mode != 0;
        input["publish_last_m_points"] = 12;
        input["chassis_vel_start_iter"] = mode == 2 ? -2 : 3;
        if (mode == 3) input["enable_iterative_refinement"] = false;
        const auto path = dir / ("validation_" + std::to_string(mode) + ".yaml");
        std::ofstream(path) << cfg;
        bool rejected = false;
        try {
            auto node = analytic_ik_service::CreateWholeBodyNode(cfg["whole_body"], path.string());
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("chassis_vel_start_iter") == std::string::npos) throw;
            rejected = true;
        }
        if (rejected != (mode != 0)) {
            throw std::runtime_error("chassis sample startup validation used the wrong publish window");
        }
    }
}

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    const auto dir = fs::temp_directory_path() / ("wbc-ros-joints-" + std::to_string(getpid()));
    fs::create_directory(dir);
    int status = 0;
    try {
        CheckStartupValidation(dir);
        for (const auto& [lazy, rollout, single_hand] : {
                 std::tuple{false, false, false}, std::tuple{true, false, false},
                 std::tuple{true, true, false}, std::tuple{true, true, true}}) {
            const auto old = Run(dir, false, lazy, rollout, single_hand);
            const auto renamed = Run(dir, true, lazy, rollout, single_hand);
            if (old.joint_names != renamed.joint_names || old.points.size() != renamed.points.size()) {
                throw std::runtime_error("published identities or rollout count changed");
            }
            for (std::size_t step = 0; step < old.points.size(); ++step) {
                const auto& old_time = old.points[step].time_from_start;
                const auto& new_time = renamed.points[step].time_from_start;
                const auto offset = [](const auto& t, const auto& h) {
                    return (static_cast<int64_t>(t.sec) - h.sec) * 1000000000LL +
                           static_cast<int64_t>(t.nanosec) - h.nanosec;
                };
                if (offset(old_time, old.header.stamp) != offset(new_time, renamed.header.stamp)) {
                    throw std::runtime_error("hotel baseline point timing changed after rename");
                }
                for (std::size_t i = 0; i < 22; ++i) {
                    if (std::abs(old.points[step].positions[i] - renamed.points[step].positions[i]) > 1e-10 ||
                        std::abs(old.points[step].velocities[i] - renamed.points[step].velocities[i]) > 1e-10) {
                        throw std::runtime_error("published trajectory changed after URDF rename");
                    }
                }
            }
            std::cout << "PASS lazy=" << lazy << " rollout=" << rollout << " single_hand=" << single_hand
                      << " compatible URDF, 17 feedback joints, stable MPC/gripper/disabled arm\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        status = 1;
    }
    fs::remove_all(dir);
    rclcpp::shutdown();
    return status;
}
