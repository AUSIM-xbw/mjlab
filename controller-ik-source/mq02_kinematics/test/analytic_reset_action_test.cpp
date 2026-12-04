#include <morphi_msgs/action/reset_to_home.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <yaml-cpp/yaml.h>

#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Reset = morphi_msgs::action::ResetToHome;
using JointState = sensor_msgs::msg::JointState;

// Always reap the real node, even when discovery or an assertion fails.
class Child {
public:
    explicit Child(pid_t pid) : pid_(pid) {}
    ~Child() {
        if (pid_ <= 0) return;
        kill(pid_, SIGINT);
        int status = 0;
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        while (Clock::now() < deadline) {
            const auto result = waitpid(pid_, &status, WNOHANG);
            if (result == pid_ || (result < 0 && errno == ECHILD)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        kill(pid_, SIGKILL);
        while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
    }
private:
    pid_t pid_;
};

class TempDir {
public:
    TempDir() {
        char pattern[] = "/tmp/ik_reset_cpp_XXXXXX";
        if (auto* result = mkdtemp(pattern)) path_ = result;
    }
    ~TempDir() {
        std::error_code ec;
        if (!path_.empty()) std::filesystem::remove_all(path_, ec);
    }
    const std::string& path() const { return path_; }
private:
    std::string path_;
};

bool check(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

// Independent feedback remains offset during the entire reset. Reaching the
// interpolated command alone must not be mistaken for physical arrival.
int run(const char* executable, const char* source) {
    TempDir dir;
    if (!check(!dir.path().empty(), "temporary directory")) return 1;
    setenv("ROS_DOMAIN_ID", std::to_string(40 + getpid() % 160).c_str(), 1);
    setenv("ROS_LOCALHOST_ONLY", "1", 1);
    setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST", 1);
    auto config = YAML::LoadFile(std::string(source) +
        "/config/MZ2501_V1.0/analytic_ik_service_node.yaml");
    auto general = config["general_config"];
    const std::string topic = "/ik_reset_cpp_" + std::to_string(getpid());
    general["initial_from_body_state"] = true;
    general["initial_at_qpos"] = false;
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
    general["reset_action_name"] = topic + "/action";
    general["reset_home_waist_qpos"] = std::vector<double>{0.16, -0.03, -0.04};
    JointState feedback;
    for (const std::string prefix : {"Waist", "Larm", "Rarm"}) {
        const int count = prefix == "Waist" ? 3 : 7;
        for (int i = 1; i <= count; ++i)
            feedback.name.push_back(prefix + std::to_string(i) + "_Joint");
    }
    for (const char* key : {"reset_home_waist_qpos", "reset_home_left_qpos",
                            "reset_home_right_qpos"}) {
        for (const auto& value : general[key]) feedback.position.push_back(value.as<double>());
    }
    const auto home = feedback.position;
    feedback.position[6] -= 0.2;
    feedback.position[2] += 0.06;
    std::ofstream file(dir.path() + "/analytic_ik_service_node.yaml");
    file << config;
    file.close();
    if (!check(static_cast<bool>(file), "write config")) return 1;
    const pid_t pid = fork();
    if (pid == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() == 1) _exit(126);
        execl(executable, executable, "--cfg-dir", dir.path().c_str(),
              static_cast<char*>(nullptr));
        _exit(127);
    }
    if (!check(pid > 0, "fork")) return 1;
    Child child(pid);
    int argc = 0;
    rclcpp::init(argc, nullptr);
    auto node = std::make_shared<rclcpp::Node>("analytic_reset_cpp_probe");
    auto body = node->create_publisher<JointState>(topic + "/body", 10);
    std::vector<JointState> commands;
    auto sub = node->create_subscription<JointState>(topic + "/cmd", 100,
        [&](const JointState& msg) { commands.push_back(msg); });
    auto client = rclcpp_action::create_client<Reset>(node, topic + "/action");
    auto pump = [&](auto predicate, std::chrono::milliseconds duration) {
        const auto end = Clock::now() + duration;
        while (Clock::now() < end) {
            rclcpp::spin_some(node);
            body->publish(feedback);
            if (predicate()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return false;
    };
    bool ok = check(pump([&] { return client->action_server_is_ready() &&
                                  body->get_subscription_count() > 0; }, std::chrono::seconds(35)),
                    "node startup");
    if (ok) {
        // The action server is created before the 20-second bootstrap; keep
        // feedback fresh until the node has entered the normal loop.
        pump([] { return false; }, std::chrono::seconds(21));
        commands.clear();
        Reset::Goal goal;
        goal.phase1_duration_sec = 0.2;
        goal.phase2_duration_sec = 0.0;
        goal.timeout_sec = 0.9;
        auto accepted = client->async_send_goal(goal);
        ok = check(pump([&] { return accepted.wait_for(std::chrono::seconds(0)) ==
                                      std::future_status::ready; }, std::chrono::seconds(3)),
                   "goal acceptance timed out");
        if (ok) {
            auto handle = accepted.get();
            ok = check(static_cast<bool>(handle), "goal rejected");
            if (ok) {
                auto result = client->async_get_result(handle);
                ok = check(pump([&] { return result.wait_for(std::chrono::seconds(0)) ==
                                              std::future_status::ready; }, std::chrono::seconds(3)),
                           "result timed out");
                if (ok) {
                    const auto wrapped = result.get();
                    ok = check(wrapped.code == rclcpp_action::ResultCode::ABORTED &&
                               !wrapped.result->success, "blocked feedback must abort") && ok;
                    ok = check(std::abs(wrapped.result->max_joint_error - 0.2) < 1e-4,
                               "reported feedback error") && ok;
                    bool reached = false;
                    for (const auto& msg : commands) {
                        if (msg.position.size() < home.size()) continue;
                        bool equal = true;
                        for (size_t i = 0; i < home.size(); ++i)
                            equal = equal && std::abs(msg.position[i] - home[i]) < 1e-5;
                        reached = reached || equal;
                    }
                    ok = check(reached, "reset did not publish home command") && ok;
                }
            }
        }
    }
    rclcpp::shutdown();
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: analytic_reset_action_test EXECUTABLE SOURCE\n";
        return 2;
    }
    try { return run(argv[1], argv[2]); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
