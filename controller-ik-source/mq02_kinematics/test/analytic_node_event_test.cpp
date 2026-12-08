#include "hotel_fixture.h"
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <yaml-cpp/yaml.h>
#include <Eigen/Geometry>
#include <map>

#include <signal.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using JointState = sensor_msgs::msg::JointState;

// The child is always reaped, including when an assertion or startup fails.
class ChildProcess {
public:
    explicit ChildProcess(pid_t pid) : pid_(pid) {}
    ~ChildProcess() {
        if (pid_ <= 0) return;
        kill(pid_, SIGINT);
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        int status = 0;
        while (Clock::now() < deadline) {
            const pid_t result = waitpid(pid_, &status, WNOHANG);
            if (result == pid_ || result == -1) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        kill(pid_, SIGKILL);
        while (waitpid(pid_, &status, 0) == -1 && errno == EINTR) {}
    }
private:
    pid_t pid_;
};

class TemporaryDirectory {
public:
    TemporaryDirectory() {
        char path[] = "/tmp/ik_node_event_XXXXXX";
        char* result = mkdtemp(path);
        if (result) path_ = result;
    }
    ~TemporaryDirectory() {
        if (!path_.empty()) {
            std::error_code ignored;
            std::filesystem::remove_all(path_, ignored);
        }
    }
    const std::string& path() const { return path_; }
private:
    std::string path_;
};

bool expect(bool condition, const std::string& message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

// Pump callbacks until a deadline; waiting for discovery alone does not prove
// that the node has finished its 20-second bootstrap.
template <typename Predicate>
bool waitUntil(const rclcpp::Node::SharedPtr& node, Predicate predicate,
               std::chrono::milliseconds timeout) {
    const auto deadline = Clock::now() + timeout;
    do {
        rclcpp::spin_some(node);
        if (predicate()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (Clock::now() < deadline);
    rclcpp::spin_some(node);
    return predicate();
}

bool nearJoint(const JointState& msg, const std::string& name, double expected) {
    for (size_t i = 0; i < msg.name.size() && i < msg.position.size(); ++i) {
        if (msg.name[i] == name) return std::abs(msg.position[i] - expected) < 1e-5;
    }
    return false;
}

bool bodyMasked(const JointState& msg) {
    for (const std::string prefix : {"Waist", "Larm", "Rarm"}) {
        const int count = prefix == "Waist" ? 3 : 7;
        for (int i = 1; i <= count; ++i) {
            const std::string name = prefix + std::to_string(i) + "_Joint";
            bool found = false;
            for (size_t j = 0; j < msg.name.size() && j < msg.position.size(); ++j) {
                if (msg.name[j] == name) {
                    found = std::isnan(msg.position[j]);
                    break;
                }
            }
            if (!found) return false;
        }
    }
    return true;
}

// Each startup failure runs in a fresh process so ROS and logger state cannot
// leak between cases; a timeout also prevents a mistakenly accepted config from
// leaving a running node behind.
bool startupRejected(const char* executable, const std::string& cfg_dir) {
    const pid_t pid = fork();
    if (pid == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() == 1) _exit(126);
        unsetenv("MQ02_ROBOT_MODEL");
        if (cfg_dir.empty()) {
            execl(executable, executable, static_cast<char*>(nullptr));
        } else {
            execl(executable, executable, "--cfg-dir", cfg_dir.c_str(),
                  static_cast<char*>(nullptr));
        }
        _exit(127);
    }
    if (pid < 0) return false;
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    int status = 0;
    while (Clock::now() < deadline) {
        const auto result = waitpid(pid, &status, WNOHANG);
        if (result == pid) return WIFEXITED(status) && WEXITSTATUS(status) == 1;
        if (result < 0 && errno != EINTR) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    kill(pid, SIGKILL);
    while (waitpid(pid, &status, 0) == -1 && errno == EINTR) {}
    return false;
}

// Independent recorded URDF chain: the input guard requires a physically
// consistent first target, rather than an arbitrary Cartesian test pose.
geometry_msgs::msg::Pose measuredLeftTarget(const std::string& source, const JointState& feedback) {
    std::map<std::string, double> positions;
    for (std::size_t i = 0; i < feedback.name.size(); ++i) positions[feedback.name[i]] = feedback.position[i];
    std::map<std::string, Eigen::Isometry3d> transforms;
    transforms["base_link"] = Eigen::Isometry3d::Identity();
    const auto chain = YAML::LoadFile(source + "/test/fixtures/mz2603_v1_0_urdf_chain.yaml");
    for (const auto& joint : chain["joints"]) {
        Eigen::Isometry3d origin = Eigen::Isometry3d::Identity();
        Eigen::Vector3d xyz, rpy, axis;
        for (int i = 0; i < 3; ++i) {
            xyz[i] = joint["xyz"][i].as<double>();
            rpy[i] = joint["rpy"][i].as<double>();
            axis[i] = joint["axis"][i].as<double>();
        }
        origin.translation() = xyz;
        origin.linear() = (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix();
        Eigen::Isometry3d motion = Eigen::Isometry3d::Identity();
        motion.linear() = Eigen::AngleAxisd(positions[joint["name"].as<std::string>()], axis).toRotationMatrix();
        transforms[joint["child"].as<std::string>()] = transforms.at(joint["parent"].as<std::string>()) * origin * motion;
    }
    const auto& t = transforms.at("Larm09_link");
    const Eigen::Quaterniond q(t.linear());
    geometry_msgs::msg::Pose p;
    p.position.x = t.translation().x(); p.position.y = t.translation().y(); p.position.z = t.translation().z();
    p.orientation.x = q.x(); p.orientation.y = q.y(); p.orientation.z = q.z(); p.orientation.w = q.w();
    return p;
}

// Execute the real node against a temporary production-derived configuration.
// The initialization command serves as a barrier after its 20-second startup;
// each following event is sent once and observed with a bounded deadline.
int run(const char* executable, const char* source, bool express) {
    TemporaryDirectory dir;
    if (!expect(!dir.path().empty(), "cannot create temporary directory")) return 1;
    const std::string domain = std::to_string(40 + getpid() % 160);
    setenv("ROS_DOMAIN_ID", domain.c_str(), 1);
    setenv("ROS_LOCALHOST_ONLY", "1", 1);
    setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST", 1);
    if (!expect(startupRejected(executable, ""), "missing model must fail startup") ||
        !expect(startupRejected(executable, dir.path()), "missing config must fail startup")) return 1;
    {
        std::ofstream malformed(dir.path() + "/analytic_ik_service_node.yaml");
        malformed << "general_config: [\n";
    }
    if (!expect(startupRejected(executable, dir.path()), "malformed config must fail startup")) return 1;
    YAML::Node config = (express ? YAML::LoadFile : loadHotelYaml)(std::string(source) +
        "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
    auto general = config["general_config"];
    if (express) general["waist_control_mode"] = "hold";
    const std::string topic = "/ik_event_test_" + std::to_string(getpid());
    general["initial_at_qpos"] = true;
    general["initial_from_body_state"] = false;
    general["initial_from_rosbag"] = false;
    config["pipelines"]["general"]["solvers"] = std::vector<std::string>{"analytic_ik"};
    general["enable_model_input"] = false;
    general["body_state_topic"] = topic + "/body";
    general["target_pose_topic"] = topic + "/pose";
    general["target_pose_topics"] = std::vector<std::string>{topic + "/pose"};
    general["target_gripper_topic"] = topic + "/gripper";
    general["target_gripper_topics"] = std::vector<std::string>{topic + "/gripper"};
    general["ik_joint_cmd_topic"] = topic + "/cmd";
    general["ik_joint_trajectory_cmd_topic"] = topic + "/trajectory";
    general["ik_result_topic"] = topic + "/result";
    general["reset_action_name"] = "";
    std::ofstream output(dir.path() + "/analytic_ik_service_node.yaml");
    output << config;
    output.close();
    if (!expect(static_cast<bool>(output), "cannot write temporary configuration")) return 1;

    // Both processes inherit the same isolated domain before ROS initializes.
    const pid_t pid = fork();
    if (pid == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() == 1) _exit(126);
        execl(executable, executable, "--cfg-dir", dir.path().c_str(),
              static_cast<char*>(nullptr));
        _exit(127);
    }
    if (!expect(pid > 0, "fork failed")) return 1;
    ChildProcess child(pid);
    int argc = 0;
    rclcpp::init(argc, nullptr);
    auto node = std::make_shared<rclcpp::Node>("analytic_node_event_probe");
    std::vector<JointState> commands;
    std::vector<trajectory_msgs::msg::JointTrajectory> trajectories;
    auto trajectory_subscription = node->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        topic + "/trajectory", 10, [&](const trajectory_msgs::msg::JointTrajectory& msg) { trajectories.push_back(msg); });
    auto subscription = node->create_subscription<JointState>(
        topic + "/cmd", 10, [&](const JointState& msg) { commands.push_back(msg); });
    auto gripper = node->create_publisher<JointState>(topic + "/gripper", 10);
    auto pose = node->create_publisher<geometry_msgs::msg::PoseArray>(topic + "/pose", 10);
    auto body = node->create_publisher<JointState>(topic + "/body", 10);

    bool ok = expect(waitUntil(node, [&] { return !commands.empty() &&
        gripper->get_subscription_count() > 0 && pose->get_subscription_count() > 0; },
        std::chrono::seconds(35)), "node did not initialize or discover isolated topics");
    if (ok) {
        // Even qpos initialization waits for a complete feedback frame before
        // entering the event loop; keep the synthetic feedback fresh throughout.
        JointState feedback;
        for (const std::string prefix : {"Waist", "Larm", "Rarm"}) {
            const int count = prefix == "Waist" ? 3 : 7;
            for (int i = 1; i <= count; ++i) {
                feedback.name.push_back(prefix + std::to_string(i) + "_Joint");
            }
        }
        for (const char* key : {"waist_joint_cmd", "left_joint_cmd", "right_joint_cmd"}) {
            for (const auto& value : general[key]) feedback.position.push_back(value.as<double>());
        }
        const auto feedback_deadline = Clock::now() + std::chrono::milliseconds(1500);
        while (Clock::now() < feedback_deadline) {
            body->publish(feedback);
            rclcpp::spin_some(node);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        commands.clear();
        JointState input;
        input.name = {"Lgripper_Joint", "Rgripper_Joint"};
        input.position = {0.27, 0.73};
        gripper->publish(input);
        ok = expect(waitUntil(node, [&] { return !commands.empty(); },
                              std::chrono::seconds(3)), "gripper event produced no command") && ok;
        if (!commands.empty()) {
            ok = expect(bodyMasked(commands.back()), "gripper event exposed body joints") && ok;
            ok = expect(nearJoint(commands.back(), "Lgripper_Joint", 0.27) &&
                        nearJoint(commands.back(), "Rgripper_Joint", 0.73),
                        "gripper values changed") && ok;
        }
        const size_t after_gripper = commands.size();
        waitUntil(node, [] { return false; }, std::chrono::milliseconds(350));
        ok = expect(commands.size() == after_gripper, "gripper command was replayed") && ok;

        geometry_msgs::msg::PoseArray invalid;
        invalid.poses.resize(3);
        for (auto& entry : invalid.poses) {
            entry.position.x = std::numeric_limits<double>::quiet_NaN();
            entry.orientation.x = std::numeric_limits<double>::quiet_NaN();
        }
        pose->publish(invalid);
        ok = expect(waitUntil(node, [&] { return commands.size() > after_gripper; },
                              std::chrono::seconds(3)), "invalid pose produced no event") && ok;
        if (commands.size() > after_gripper) {
            // A failed or uncovered pose must not replay either arm. Hold-mode
            // waist is allowed to be finite, so only inspect the arm joints.
            const auto& command = commands.back();
            for (const std::string side : {"Larm", "Rarm"}) {
                for (int i = 1; i <= 7; ++i) {
                    const std::string name = side + std::to_string(i) + "_Joint";
                    bool masked = false;
                    for (size_t j = 0; j < command.name.size() && j < command.position.size(); ++j)
                        if (command.name[j] == name) masked = std::isnan(command.position[j]);
                    ok = expect(masked, name + " was not masked") && ok;
                }
            }
        }
        const size_t after_pose = commands.size();
        waitUntil(node, [] { return false; }, std::chrono::milliseconds(350));
        ok = expect(commands.size() == after_pose, "pose command was replayed") && ok;

        // A new single-hand event must still leave the uncovered right arm masked.
        // Refresh feedback first because the preceding intentional gap triggers
        // target-stream resynchronization on the next pose.
        for (int i = 0; i < 5; ++i) {
            body->publish(feedback);
            rclcpp::spin_some(node);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        geometry_msgs::msg::PoseArray single = invalid;
        single.poses[0] = measuredLeftTarget(source, feedback);
        single.header.stamp.sec = 42;
        single.header.stamp.nanosec = 990000000;
        pose->publish(single);
        ok = expect(waitUntil(node, [&] { return commands.size() > after_pose; },
                              std::chrono::seconds(3)), "single-hand event produced no command") && ok;
        if (commands.size() > after_pose) {
            const auto& command = commands.back();
            for (int i = 1; i <= 7; ++i) {
                const std::string name = "Rarm" + std::to_string(i) + "_Joint";
                bool masked = false;
                for (size_t j = 0; j < command.name.size() && j < command.position.size(); ++j)
                    if (command.name[j] == name) masked = std::isnan(command.position[j]);
                ok = expect(masked, name + " was not masked for single-hand input") && ok;
            }
            ok = expect(nearJoint(command, "Lgripper_Joint", 0.27) &&
                        nearJoint(command, "Rgripper_Joint", 0.73),
                        "single-hand event lost the latest gripper values") && ok;
        }
    }
    if (express && ok) {
        ok = expect(waitUntil(node, [&] {
            return !trajectories.empty() && trajectories.back().header.stamp.sec == 42 &&
                trajectories.back().header.stamp.nanosec == 990000000 &&
                trajectories.back().points.size() == 1 &&
                trajectories.back().points[0].time_from_start.sec == 42 &&
                trajectories.back().points[0].time_from_start.nanosec == 990000000;
        }, std::chrono::seconds(2)), "express pose trajectory and absolute point time must preserve consumed stamp") && ok;
        ok = expect(!commands.empty() && commands.back().header.stamp.sec == 42 &&
            commands.back().header.stamp.nanosec == 990000000, "express JointState source stamp") && ok;
    }
    rclcpp::shutdown();
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "usage: analytic_node_event_test <node executable> <source directory>\n";
        return 2;
    }
    try {
        return run(argv[1], argv[2], argc == 4 && std::string(argv[3]) == "express");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
