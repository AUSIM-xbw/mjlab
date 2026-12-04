#include "hotel_fixture.h"
#include <geometry_msgs/msg/pose_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <yaml-cpp/yaml.h>
#include <Eigen/Geometry>

#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using JointState = sensor_msgs::msg::JointState;

// Always reap the real node, including on a failed assertion or exception.
class Child {
public:
    explicit Child(pid_t pid) : pid_(pid) {}
    ~Child() {
        if (pid_ <= 0) return;
        kill(pid_, SIGINT);
        auto deadline = Clock::now() + std::chrono::seconds(5);
        int status = 0;
        while (Clock::now() < deadline) {
            if (waitpid(pid_, &status, WNOHANG) == pid_) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        kill(pid_, SIGKILL);
        waitpid(pid_, &status, 0);
    }
private:
    pid_t pid_;
};

class TemporaryDirectory {
public:
    TemporaryDirectory() {
        char pattern[] = "/tmp/ik_passive_node_XXXXXX";
        char* path = mkdtemp(pattern);
        if (path) path_ = path;
    }
    ~TemporaryDirectory() {
        if (!path_.empty()) {
            std::error_code error;
            std::filesystem::remove_all(path_, error);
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

Eigen::Vector3d vector3(const YAML::Node& value) {
    return {value[0].as<double>(), value[1].as<double>(), value[2].as<double>()};
}

// Compose URDF origin and joint axes directly: this fixture is independent of
// the analytic solver and expresses target frames in the body coordinate frame.
Eigen::Isometry3d forward(const YAML::Node& joints, const JointState& state,
                          const std::string& side) {
    std::map<std::string, double> values;
    for (size_t i = 0; i < state.name.size() && i < state.position.size(); ++i)
        values[state.name[i]] = state.position[i];
    std::map<std::string, Eigen::Isometry3d> frames;
    frames["base_link"] = Eigen::Isometry3d::Identity();
    for (const auto& joint : joints) {
        const auto rpy = vector3(joint["rpy"]);
        Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
        transform.translation() = vector3(joint["xyz"]);
        transform.linear() = (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
                              Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
                              Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix();
        const auto name = joint["name"].as<std::string>();
        const auto axis = vector3(joint["axis"]);
        const auto it = values.find(name);
        if (it != values.end() && axis.norm() > 0.0)
            transform.rotate(Eigen::AngleAxisd(it->second, axis.normalized()));
        frames[joint["child"].as<std::string>()] =
            frames.at(joint["parent"].as<std::string>()) * transform;
    }
    return frames.at(side + "arm09_link");
}

geometry_msgs::msg::Pose pose(const Eigen::Isometry3d& transform) {
    geometry_msgs::msg::Pose result;
    result.position.x = transform.translation().x();
    result.position.y = transform.translation().y();
    result.position.z = transform.translation().z();
    Eigen::Quaterniond q(transform.linear());
    result.orientation.x = q.x(); result.orientation.y = q.y();
    result.orientation.z = q.z(); result.orientation.w = q.w();
    return result;
}

geometry_msgs::msg::Pose invalidPose() {
    geometry_msgs::msg::Pose result;
    result.position.x = std::numeric_limits<double>::quiet_NaN();
    return result;
}

bool finiteArm(const JointState& msg, const std::string& side) {
    for (int i = 1; i <= 7; ++i) {
        const auto name = side + "arm" + std::to_string(i) + "_Joint";
        bool found = false;
        for (size_t j = 0; j < msg.name.size() && j < msg.position.size(); ++j)
            if (msg.name[j] == name) found = std::isfinite(msg.position[j]);
        if (!found) return false;
    }
    return true;
}

bool closePose(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b) {
    const double position_error = (a.translation() - b.translation()).norm();
    const double angle_error = Eigen::AngleAxisd(a.linear().transpose() * b.linear()).angle();
    return position_error < 0.001 && std::abs(angle_error) < 0.003;
}

// Feedback is sent continuously on a steady clock, including while awaiting a
// command; otherwise the node correctly rejects the held-arm anchor as stale.
int run(const char* executable, const char* source) {
    TemporaryDirectory dir;
    if (!expect(!dir.path().empty(), "cannot create temporary directory")) return 1;
    const auto prefix = "/ik_passive_node_" + std::to_string(getpid());
    const auto domain = std::to_string(40 + getpid() % 160);
    setenv("ROS_DOMAIN_ID", domain.c_str(), 1);
    setenv("ROS_LOCALHOST_ONLY", "1", 1);
    setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST", 1);
    auto config = loadHotelYaml(std::string(source) + "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
    auto general = config["general_config"];
    general["initial_from_body_state"] = true;
    general["initial_at_qpos"] = false;
    general["initial_from_rosbag"] = false;
    config["pipelines"]["general"]["solvers"] = std::vector<std::string>{"analytic_ik"};
    general["enable_model_input"] = false;
    general["waist_control_mode"] = "operator_passive";
    general["waist1_enabled"] = true;
    general["waist2_enabled"] = true;
    general["waist3_enabled"] = true;
    general["body_state_topic"] = prefix + "/body";
    general["target_pose_topic"] = prefix + "/pose";
    general["target_pose_topics"] = std::vector<std::string>{prefix + "/pose"};
    general["target_gripper_topic"] = prefix + "/gripper";
    general["target_gripper_topics"] = std::vector<std::string>{prefix + "/gripper"};
    general["ik_joint_cmd_topic"] = prefix + "/cmd";
    general["ik_joint_trajectory_cmd_topic"] = prefix + "/trajectory";
    general["ik_result_topic"] = prefix + "/result";
    general["reset_action_name"] = "";
    std::ofstream file(dir.path() + "/analytic_ik_service_node.yaml");
    file << config;
    file.close();
    if (!expect(static_cast<bool>(file), "cannot write configuration")) return 1;
    const auto joints = loadHotelYaml(std::string(source) + "/test/fixtures/mz2603_v1_0_urdf_chain.yaml")["joints"];
    JointState feedback;
    for (const std::string prefix_name : {"Waist", "Larm", "Rarm"}) {
        int count = prefix_name == "Waist" ? 3 : 7;
        for (int i = 1; i <= count; ++i)
            feedback.name.push_back(prefix_name + std::to_string(i) + "_Joint");
    }
    feedback.position = {0.2, 0.2, 0.2};
    for (const char* key : {"reset_home_left_qpos", "reset_home_right_qpos"})
        for (const auto& value : general[key]) feedback.position.push_back(value.as<double>());
    pid_t pid = fork();
    if (pid == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() == 1) _exit(126);
        execl(executable, executable, "--cfg-dir", dir.path().c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    if (!expect(pid > 0, "fork failed")) return 1;
    Child child(pid);
    int argc = 0;
    rclcpp::init(argc, nullptr);
    auto node = std::make_shared<rclcpp::Node>("analytic_passive_node_probe");
    auto body = node->create_publisher<JointState>(prefix + "/body", 10);
    auto target = node->create_publisher<geometry_msgs::msg::PoseArray>(prefix + "/pose", 10);
    std::vector<JointState> commands;
    auto sub = node->create_subscription<JointState>(prefix + "/cmd", 100,
        [&](const JointState& msg) { commands.push_back(msg); });
    auto pump = [&](std::chrono::milliseconds duration) {
        const auto deadline = Clock::now() + duration;
        while (Clock::now() < deadline) {
            body->publish(feedback);
            rclcpp::spin_some(node);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    };
    auto deadline = Clock::now() + std::chrono::seconds(35);
    while (Clock::now() < deadline && (body->get_subscription_count() == 0 || target->get_subscription_count() == 0))
        pump(std::chrono::milliseconds(40));
    bool ok = expect(body->get_subscription_count() > 0 && target->get_subscription_count() > 0,
                     "node did not initialize");
    if (ok) {
        // Topic discovery precedes the node's intentional 20-second bootstrap.
        pump(std::chrono::seconds(21));
        const auto left = forward(joints, feedback, "L");
        const auto right = forward(joints, feedback, "R");
        // First establish both targets, then release the right hand while its
        // latest feedback is fresh. Its independent FK is the held anchor.
        auto send = [&](bool release_right) {
            geometry_msgs::msg::PoseArray input;
            input.poses = {pose(left), release_right ? invalidPose() : pose(right), invalidPose()};
            const size_t previous = commands.size();
            target->publish(input);
            const auto until = Clock::now() + std::chrono::seconds(3);
            while (commands.size() == previous && Clock::now() < until)
                pump(std::chrono::milliseconds(20));
            return commands.size() > previous;
        };
        // The synthetic plant instantaneously tracks the published command.
        // Preserve the body-state name order instead of assuming command order.
        auto track = [&] {
            const auto& command = commands.back();
            for (size_t i = 0; i < feedback.name.size(); ++i) {
                for (size_t j = 0; j < command.name.size() && j < command.position.size(); ++j) {
                    if (feedback.name[i] == command.name[j] && std::isfinite(command.position[j]))
                        feedback.position[i] = command.position[j];
                }
            }
        };
        ok = expect(send(false), "dual-arm target produced no command") && ok;
        if (ok) {
            ok = expect(finiteArm(commands.back(), "L") && finiteArm(commands.back(), "R"),
                        "dual-arm target masked an arm") && ok;
            if (ok) track();
            pump(std::chrono::milliseconds(50));
            const auto held = forward(joints, feedback, "R");
            const auto original = feedback.position;
            // More than the configured confirmation period must elapse before
            // requiring return motion; each iteration is a distinct pose event.
            for (int i = 0; i < 12 && ok; ++i) {
                ok = expect(send(true), "single-arm target produced no command") && ok;
                if (!ok) break;
                ok = expect(finiteArm(commands.back(), "L") && finiteArm(commands.back(), "R"),
                            "fresh held arm was masked") && ok;
                if (ok) ok = expect(closePose(forward(joints, commands.back(), "R"), held),
                                    "held arm departed from its feedback FK anchor") && ok;
                if (ok) track();
                pump(std::chrono::milliseconds(80));
            }
            double waist_motion = 0.0;
            double arm_motion = 0.0;
            for (size_t i = 0; i < 3; ++i) waist_motion += std::pow(feedback.position[i] - original[i], 2);
            for (size_t i = 10; i < 17; ++i) arm_motion += std::pow(feedback.position[i] - original[i], 2);
            if (ok) ok = expect(std::sqrt(waist_motion) > 0.005, "held scenario did not move the waist") && ok;
            if (ok) ok = expect(std::sqrt(arm_motion) > 0.001, "held arm did not compensate waist motion") && ok;
        }
    }
    rclcpp::shutdown();
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: analytic_passive_node_test <node executable> <source directory>\n";
        return 2;
    }
    try { return run(argv[1], argv[2]); }
    catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
