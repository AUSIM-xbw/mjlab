#include "hotel_fixture.h"
#include "common/config/analytic_ik_config.h"
#include "common/robot_model/global_params.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <morphi_msgs/action/reset_to_home.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <std_msgs/msg/int32_multi_array.hpp>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

extern char** environ;

namespace {
using Reset = morphi_msgs::action::ResetToHome;
using GoalHandle = rclcpp_action::ClientGoalHandle<Reset>;
constexpr auto kStartupDeadline = std::chrono::seconds(35);
constexpr auto kActionDeadline = std::chrono::seconds(12);
constexpr auto kPoll = std::chrono::milliseconds(10);
constexpr auto kFeedbackPeriod = std::chrono::milliseconds(20);
constexpr double kTolerance = 1e-5;
constexpr double kLeftGripper = 0.35;
constexpr double kRightGripper = 0.65;
constexpr float kResetPhase = 0.15F;
constexpr float kTimeout = 0.5F;
constexpr float kLongTimeout = 5.0F;
constexpr std::size_t kBodyCount = 17;
constexpr std::size_t kCommandCount = 19;

void require(bool condition, const char* reason)
{
    if (!condition) throw std::runtime_error(reason);
}

class ConfigFixture {
public:
    void initialize(const std::string& source)
    {
        const char* temporary = std::getenv("TMPDIR");
        require(temporary && std::filesystem::is_directory(temporary), "Task TMPDIR required");
        directory_ = std::filesystem::path(temporary) / ("main-contract-" + std::to_string(getpid()));
        require(std::filesystem::create_directory(directory_), "Fixture directory already exists");
        configuration = loadHotelYaml(source);
        auto general = configuration["general_config"];
        general["node_name"] = "mq02_actual_main_contract";
        general["initial_from_body_state"] = true;
        general["initial_at_qpos"] = false;
        general["initial_from_rosbag"] = false;
        for (const auto& [key, topic] : topics()) general[key] = topic;
        general["target_pose_topics"] = YAML::Load("[/main_contract/pose]");
        general["target_gripper_topics"] = YAML::Load("[/main_contract/gripper]");
        std::ofstream output(directory_ / "analytic_ik_service_node.yaml");
        require(static_cast<bool>(output << configuration), "Fixture write failed");
    }
    ~ConfigFixture()
    {
        std::error_code error;
        std::filesystem::remove(directory_ / "analytic_ik_service_node.yaml", error);
        std::filesystem::remove(directory_, error);
        if (error) std::cerr << "Fixture cleanup failed: " << error.message() << '\n';
    }
    const std::filesystem::path& directory() const { return directory_; }
    YAML::Node configuration;
private:
    static std::vector<std::pair<std::string, std::string>> topics()
    {
        return {{"body_state_topic", "/main_contract/body"}, {"target_pose_topic", "/main_contract/pose"},
                {"target_gripper_topic", "/main_contract/gripper"}, {"ik_joint_cmd_topic", "/main_contract/cmd"},
                {"ik_joint_trajectory_cmd_topic", "/main_contract/trajectory"},
                {"ik_result_topic", "/main_contract/result"}, {"reset_action_name", "/main_contract/reset"}};
    }
    std::filesystem::path directory_;
};

class ActualProcess {
public:
    void start(const std::string& executable, const std::filesystem::path& directory)
    {
        require(std::filesystem::is_regular_file(executable), "Actual production executable missing");
        std::string config_directory = directory.string();
        std::string program = executable;
        std::string option = "--cfg-dir";
        std::array<char*, 4> arguments{program.data(), option.data(), config_directory.data(), nullptr};
        const int result = posix_spawn(&pid_, executable.c_str(), nullptr, nullptr, arguments.data(), environ);
        require(result == 0, "Could not spawn actual production executable");
    }
    ~ActualProcess()
    {
        if (pid_ <= 0) return;
        ::kill(pid_, SIGINT);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (std::chrono::steady_clock::now() < deadline) {
            if (waitpid(pid_, nullptr, WNOHANG) == pid_) return;
            std::this_thread::sleep_for(kPoll);
        }
        ::kill(pid_, SIGKILL);
        if (waitpid(pid_, nullptr, 0) != pid_) std::cerr << "Child process reap failed\n";
    }
    void requireRunning()
    {
        int status = 0;
        const auto result = waitpid(pid_, &status, WNOHANG);
        if (result == 0) return;
        pid_ = -1;
        throw std::runtime_error("Production process exited during contract: " + std::to_string(status));
    }
private:
    pid_t pid_ = -1;
};

struct Runtime {
    rclcpp::Node::SharedPtr node;
    rclcpp::executors::SingleThreadedExecutor executor;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr body;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr gripper;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr pose;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr command_subscription;
    rclcpp::Subscription<std_msgs::msg::Int32MultiArray>::SharedPtr result_subscription;
    rclcpp_action::Client<Reset>::SharedPtr action;
    sensor_msgs::msg::JointState feedback;
    sensor_msgs::msg::JointState command;
    std_msgs::msg::Int32MultiArray ik_result;
    std::size_t command_count = 0;
    std::chrono::steady_clock::time_point last_feedback{};
};

void initializeRuntime(Runtime& runtime, const YAML::Node& configuration)
{
    runtime.node = std::make_shared<rclcpp::Node>("main_contract_probe");
    runtime.executor.add_node(runtime.node);
    constexpr std::size_t kQueueDepth = 10;
    runtime.body = runtime.node->create_publisher<sensor_msgs::msg::JointState>("/main_contract/body", kQueueDepth);
    runtime.gripper = runtime.node->create_publisher<sensor_msgs::msg::JointState>("/main_contract/gripper", kQueueDepth);
    runtime.pose = runtime.node->create_publisher<geometry_msgs::msg::PoseArray>("/main_contract/pose", kQueueDepth);
    runtime.command_subscription = runtime.node->create_subscription<sensor_msgs::msg::JointState>(
        "/main_contract/cmd", kQueueDepth, [&](sensor_msgs::msg::JointState::ConstSharedPtr message) {
            runtime.command = *message;
            ++runtime.command_count;
        });
    runtime.result_subscription = runtime.node->create_subscription<std_msgs::msg::Int32MultiArray>(
        "/main_contract/result", kQueueDepth, [&](std_msgs::msg::Int32MultiArray::ConstSharedPtr message) {
            runtime.ik_result = *message;
        });
    runtime.action = rclcpp_action::create_client<Reset>(runtime.node, "/main_contract/reset");
    runtime.feedback.name = whole_body::actuatedBodyJointNames();
    const auto general = configuration["general_config"];
    for (const char* section : {"reset_home_waist_qpos", "reset_home_left_qpos", "reset_home_right_qpos"}) {
        for (const auto& value : general[section]) runtime.feedback.position.push_back(value.as<double>());
    }
    require(runtime.feedback.name.size() == kBodyCount, "Wrong original body layout");
}

// Keep synthetic feedback fresh while waiting for a bounded ROS response.
// On failure, report the phase and endpoint matches before the child is reaped.
template <typename Predicate>
void pumpUntil(Runtime& runtime, ActualProcess& process, Predicate ready,
               std::chrono::steady_clock::duration budget = kActionDeadline,
               const char* phase = "runtime response")
{
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (!ready() && std::chrono::steady_clock::now() < deadline) {
        process.requireRunning();
        const auto now = std::chrono::steady_clock::now();
        if (now - runtime.last_feedback >= kFeedbackPeriod) {
            runtime.body->publish(runtime.feedback);
            runtime.last_feedback = now;
        }
        runtime.executor.spin_once(kPoll);
    }
    if (!ready()) {
        std::cerr << "Deadline phase=" << phase
                  << " action_ready=" << runtime.action->action_server_is_ready()
                  << " body_subscribers=" << runtime.body->get_subscription_count()
                  << " gripper_subscribers=" << runtime.gripper->get_subscription_count()
                  << " command_publishers=" << runtime.command_subscription->get_publisher_count()
                  << " result_publishers=" << runtime.result_subscription->get_publisher_count()
                  << " commands=" << runtime.command_count << '\n';
        throw std::runtime_error(std::string("Actual main deadline: ") + phase);
    }
}

// DDS discovery and action completion do not acknowledge pose-gate readiness.
// Retry value/mask probes at 20 Hz within the existing deadline; the separate
// event contract test covers single-message publication without retries.
template <typename Publisher, typename Message, typename Predicate>
void publishUntil(Runtime& runtime, ActualProcess& process,
                  const Publisher& publisher, const Message& message,
                  Predicate ready, std::chrono::steady_clock::duration budget,
                  const char* phase)
{
    constexpr auto retry_period = std::chrono::milliseconds(50);
    auto last_publication = std::chrono::steady_clock::time_point{};
    pumpUntil(runtime, process, [&] {
        if (ready()) return true;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_publication >= retry_period) {
            publisher->publish(message);
            last_publication = now;
        }
        return false;
    }, budget, phase);
}

GoalHandle::SharedPtr sendGoal(Runtime& runtime, ActualProcess& process, const Reset::Goal& goal)
{
    auto response = runtime.action->async_send_goal(goal);
    pumpUntil(runtime, process, [&] { return response.wait_for(std::chrono::seconds(0)) == std::future_status::ready; });
    return response.get();
}

GoalHandle::WrappedResult waitResult(Runtime& runtime, ActualProcess& process, const GoalHandle::SharedPtr& goal)
{
    auto result = runtime.action->async_get_result(goal);
    pumpUntil(runtime, process, [&] { return result.wait_for(std::chrono::seconds(0)) == std::future_status::ready; });
    return result.get();
}

void checkRejectedAndBlockedReset(Runtime& runtime, ActualProcess& process)
{
    Reset::Goal invalid;
    invalid.phase1_duration_sec = std::numeric_limits<float>::quiet_NaN();
    require(!sendGoal(runtime, process, invalid), "Nonfinite reset goal accepted");
    invalid.phase1_duration_sec = -1.0F;
    require(!sendGoal(runtime, process, invalid), "Negative reset duration accepted");
    constexpr std::size_t kFirstArmIndex = 3;
    constexpr double kBlockedError = 0.2;
    runtime.feedback.position[kFirstArmIndex] -= kBlockedError;
    Reset::Goal request;
    request.phase1_duration_sec = kResetPhase;
    request.timeout_sec = kTimeout;
    const auto goal = sendGoal(runtime, process, request);
    require(static_cast<bool>(goal), "Valid blocked reset goal rejected");
    require(!sendGoal(runtime, process, request), "Concurrent reset accepted");
    const auto result = waitResult(runtime, process, goal);
    require(result.code == rclcpp_action::ResultCode::ABORTED && !result.result->success
            && result.result->final_stage == "timeout", "Blocked robot reported reset success");
    require(result.result->max_joint_error > kBlockedError / 2.0, "Blocked feedback error concealed");
    runtime.feedback.position[kFirstArmIndex] += kBlockedError;
}

void checkCanceledAndCompletedReset(Runtime& runtime, ActualProcess& process)
{
    Reset::Goal request;
    request.phase1_duration_sec = kLongTimeout;
    request.timeout_sec = kLongTimeout;
    const auto canceled_goal = sendGoal(runtime, process, request);
    require(static_cast<bool>(canceled_goal), "Cancel contract goal rejected");
    auto canceled = runtime.action->async_cancel_goal(canceled_goal);
    pumpUntil(runtime, process, [&] { return canceled.wait_for(std::chrono::seconds(0)) == std::future_status::ready; });
    const auto canceled_result = waitResult(runtime, process, canceled_goal);
    require(canceled_result.code == rclcpp_action::ResultCode::CANCELED
        && canceled_result.result->final_stage == "canceled" && !canceled_result.result->success,
        "Canceled reset reported completed");
    request.phase1_duration_sec = kResetPhase;
    const auto complete_goal = sendGoal(runtime, process, request);
    require(static_cast<bool>(complete_goal), "Complete reset goal rejected");
    const auto result = waitResult(runtime, process, complete_goal);
    require(result.code == rclcpp_action::ResultCode::SUCCEEDED && result.result->success
        && result.result->final_stage == "completed", "Fresh actual home feedback did not complete reset");
    require(std::isnan(result.result->left_pose_error) && std::isnan(result.result->right_pose_error),
            "Unmeasured reset pose errors reported measured");
    for (std::size_t index = 0; index < kBodyCount; ++index) {
        require(std::abs(runtime.command.position.at(index) - runtime.feedback.position[index]) < kTolerance,
                "Actual reset endpoint differs from production home");
    }
}

// Verify gripper-only masks, then require both outputs of a disabled pose.
// Bounded retries apply only to delivery; command values remain strict.
void checkGripperAndUnspecifiedPose(Runtime& runtime, ActualProcess& process)
{
    sensor_msgs::msg::JointState gripper;
    gripper.name = {whole_body::kLeftGripperJointName, whole_body::kRightGripperJointName};
    gripper.position = {kLeftGripper, kRightGripper};
    publishUntil(runtime, process, runtime.gripper, gripper, [&] {
        return runtime.command.position.size() == kCommandCount
            && std::abs(runtime.command.position.back() - kRightGripper) < kTolerance;
    }, kStartupDeadline, "first gripper command");
    constexpr std::size_t kLeftGripIndex = 17;
    require(std::abs(runtime.command.position[kLeftGripIndex] - kLeftGripper) < kTolerance,
            "Independent gripper event lost");
    for (std::size_t index = 0; index < kBodyCount; ++index) {
        require(std::isnan(runtime.command.position[index]), "Gripper-only event filled unrequested body joints");
    }
    geometry_msgs::msg::PoseArray poses;
    constexpr std::size_t kPoseCount = 3;
    poses.poses.resize(kPoseCount);
    const double disabled = std::numeric_limits<double>::quiet_NaN();
    for (auto& pose : poses.poses) {
        pose.position.x = pose.position.y = pose.position.z = disabled;
        pose.orientation.x = pose.orientation.y = pose.orientation.z = pose.orientation.w = disabled;
    }
    const auto previous = runtime.command_count;
    runtime.ik_result.data.clear();
    // Command and result arrive on separate DDS topics; neither callback
    // establishes that the other has run, including a late gripper response.
    publishUntil(runtime, process, runtime.pose, poses, [&] {
        return runtime.command_count > previous && !runtime.ik_result.data.empty();
    }, kActionDeadline, "unspecified pose outputs");
    require(!runtime.ik_result.data.empty(), "Actual main did not evaluate target pose");
}

geometry_msgs::msg::Pose poseFromMatrix(const Eigen::Matrix4f& matrix)
{
    geometry_msgs::msg::Pose pose;
    pose.position.x = matrix(0, 3);
    pose.position.y = matrix(1, 3);
    pose.position.z = matrix(2, 3);
    const Eigen::Quaternionf quaternion(matrix.block<3, 3>(0, 0));
    pose.orientation.x = quaternion.x();
    pose.orientation.y = quaternion.y();
    pose.orientation.z = quaternion.z();
    pose.orientation.w = quaternion.w();
    return pose;
}

WholeBodySolveResult referenceSolve(WholeBodyKinematic& solver, Runtime& runtime,
                                   const std::array<Eigen::Matrix4f, 2>& targets,
                                   const YAML::Node& configuration)
{
    constexpr std::size_t kArmJointCount = 7;
    constexpr std::size_t kFirstArmIndex = 3;
    Eigen::VectorXf left(kArmJointCount), right(kArmJointCount);
    for (std::size_t index = 0; index < kArmJointCount; ++index) {
        left(index) = runtime.feedback.position[kFirstArmIndex + index];
        right(index) = runtime.feedback.position[kFirstArmIndex + kArmJointCount + index];
    }
    ArmCommandContinuity history;
    history.maxJointStep = solver.armContinuityMaxJointStep();
    history.beginTarget({true, true}, left, right);
    const auto left_recovery = solver.pLeftArmKine->recoverThetaSeedFromJoint(left);
    const auto right_recovery = solver.pRightArmKine->recoverThetaSeedFromJoint(right);
    const auto parameters = configuration["solver_params"]["solver_params"];
    float left_seed = projectEquivalentAngleToRange(left_recovery.theta,
        parameters["recommended_left_theta_min"].as<float>(), parameters["recommended_left_theta_max"].as<float>());
    float right_seed = projectEquivalentAngleToRange(right_recovery.theta,
        parameters["recommended_right_theta_min"].as<float>(), parameters["recommended_right_theta_max"].as<float>());
    WholeBodySolveResult detail;
    constexpr float kThetaStep = 0.05F;
    const auto result = solver.solveWithThetaSampling(history, left, right, targets[0], targets[1],
        true, true, 0.0F, 0.0F, 0.0F, left_seed, right_seed, kThetaStep, &detail);
    std::cerr << "Reference solve: success=" << result.first << '/' << result.second
        << " held=" << detail.leftHeld << '/' << detail.rightHeld
        << " limited=" << detail.leftTargetLimited << '/' << detail.rightTargetLimited
        << " reach_clamped=" << detail.leftReachClamped << '/' << detail.rightReachClamped << '\n';
    return detail;
}

void checkLimitedArmCommand(WholeBodyKinematic& solver, const Runtime& runtime,
                           const std::array<Eigen::Matrix4f, 2>& targets)
{
    constexpr std::size_t kArmJointCount = 7;
    constexpr std::size_t kFirstArmIndex = 3;
    for (std::size_t arm = 0; arm < targets.size(); ++arm) {
        Eigen::VectorXf reference(kArmJointCount), command(kArmJointCount);
        for (std::size_t index = 0; index < kArmJointCount; ++index) {
            const auto slot = kFirstArmIndex + arm * kArmJointCount + index;
            reference(index) = runtime.feedback.position[slot];
            command(index) = runtime.command.position.at(slot);
        }
        require(command.allFinite(), "Actual limited arm command is nonfinite");
        require((command - reference).cwiseAbs().maxCoeff() <= solver.armContinuityMaxJointStep() + kTolerance,
                "Actual limited command bypassed original production continuity limit");
        Eigen::Matrix4f before, after;
        require(solver.forwardBodyTargetPose(reference, arm == 0, 0.0F, 0.0F, 0.0F, before)
            && solver.forwardBodyTargetPose(command, arm == 0, 0.0F, 0.0F, 0.0F, after),
            "Actual limited command FK failed");
        const auto error = [&](const Eigen::Matrix4f& pose) {
            const auto rotation = pose.block<3, 3>(0, 0).transpose() * targets[arm].block<3, 3>(0, 0);
            return (pose.block<3, 1>(0, 3) - targets[arm].block<3, 1>(0, 3)).squaredNorm()
                + static_cast<float>(std::pow(Eigen::AngleAxisf(rotation).angle(), 2));
        };
        require(error(after) < error(before), "Actual limited command failed to improve original target error");
    }
}

void checkActualArmTarget(Runtime& runtime, ActualProcess& process, const YAML::Node& configuration)
{
    WholeBodyKinematic solver(configuration);
    constexpr std::size_t kArmJointCount = 7;
    constexpr std::size_t kFirstArmIndex = 3;
    geometry_msgs::msg::PoseArray poses;
    std::array<Eigen::Matrix4f, 2> analytic_targets;
    for (std::size_t arm = 0; arm < 2; ++arm) {
        Eigen::VectorXf joints(kArmJointCount);
        for (std::size_t index = 0; index < kArmJointCount; ++index) {
            joints(index) = runtime.feedback.position[kFirstArmIndex + arm * kArmJointCount + index];
        }
        // The target must exceed one frame's joint budget to exercise limited
        // progress. The reference solve below rejects a redundant exact path.
        joints(0) += 2.0F * solver.armContinuityMaxJointStep();
        Eigen::Matrix4f analytic_target;
        require(solver.forwardBodyTargetPose(joints, arm == 0, 0.0F, 0.0F, 0.0F, analytic_target),
                "Actual FK could not form reference arm target");
        analytic_targets[arm] = analytic_target;
        const auto matrix = configuration[arm == 0 ? "left_arm" : "right_arm"]["target_pose_link8_T_ee"];
        Eigen::Matrix4f control_to_analytic;
        constexpr std::size_t kMatrixSize = 4;
        for (std::size_t row = 0; row < kMatrixSize; ++row) {
            for (std::size_t column = 0; column < kMatrixSize; ++column) {
                control_to_analytic(row, column) = matrix[row][column].as<float>();
            }
        }
        poses.poses.push_back(poseFromMatrix(analytic_target * control_to_analytic.inverse()));
    }
    const auto detail = referenceSolve(solver, runtime, analytic_targets, configuration);
    require(detail.leftTargetLimited && detail.rightTargetLimited && !detail.leftHeld && !detail.rightHeld,
            "Limited-target fixture no longer exercises real production restricted progress");
    geometry_msgs::msg::Pose disabled_waist;
    const double disabled = std::numeric_limits<double>::quiet_NaN();
    disabled_waist.orientation.x = disabled_waist.orientation.y = disabled_waist.orientation.z = disabled_waist.orientation.w = disabled;
    poses.poses.push_back(disabled_waist);
    runtime.ik_result.data.clear();
    const auto previous = runtime.command_count;
    publishUntil(runtime, process, runtime.pose, poses, [&] {
        return runtime.command_count > previous && runtime.ik_result.data.size() == 2;
    }, kActionDeadline, "post-reset arm target");
    std::cerr << "Actual main arm result=" << runtime.ik_result.data[0] << '/' << runtime.ik_result.data[1] << '\n';
    require(runtime.ik_result.data[0] == 0 && runtime.ik_result.data[1] == 0,
            "Actual limited progress was reported as original target success");
    for (std::size_t index = kFirstArmIndex; index < kBodyCount; ++index) {
        require(std::isfinite(runtime.command.position.at(index)), "Actual successful arm command is nonfinite");
    }
    checkLimitedArmCommand(solver, runtime, analytic_targets);
}

// Exercise discovery, event masks, reset outcomes and bounded arm progress
// against the actual node, keeping configuration changes in a temporary file.
void runContract(const std::string& executable, const std::string& configuration)
{
    ConfigFixture fixture;
    fixture.initialize(configuration);
    Runtime runtime;
    initializeRuntime(runtime, fixture.configuration);
    ActualProcess process;
    process.start(executable, fixture.directory());
    pumpUntil(runtime, process, [&] { return runtime.action->action_server_is_ready()
        && runtime.body->get_subscription_count() && runtime.gripper->get_subscription_count()
        && runtime.pose->get_subscription_count()
        && runtime.command_subscription->get_publisher_count()
        && runtime.result_subscription->get_publisher_count(); },
        kStartupDeadline, "startup endpoint discovery");
    checkGripperAndUnspecifiedPose(runtime, process);
    checkRejectedAndBlockedReset(runtime, process);
    checkCanceledAndCompletedReset(runtime, process);
    checkActualArmTarget(runtime, process, fixture.configuration);
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 3) return 1;
    rclcpp::init(argc, argv);
    int result = 0;
    try {
        runContract(argv[1], argv[2]);
        std::cout << "Actual main ROS/reset/gripper contracts passed\n";
    } catch (const std::exception& error) {
        std::cerr << "main_runtime_contract_test: " << error.what() << '\n';
        result = 1;
    }
    rclcpp::shutdown();
    return result;
}
