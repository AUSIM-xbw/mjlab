#include "runtime/reset/reset_types.h"
#include "runtime/startup/startup.h"
#include <cstdio>
#include <stdexcept>
using namespace ik::runtime;

namespace {
constexpr float kTolerance = 1e-6F;
constexpr float kLiftError = 0.25F;
constexpr float kArmError = 0.1F;
void Require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}
void TestResetFeedbackKeepsMeterAndRadianErrorsSeparate() {
    MQ02GeneralConfig config;
    MQ02_Ros::BodyStateSnapshot snapshot;
    const auto missing = measureResetErrors(snapshot, config, true);
    Require(!missing.fresh && std::isnan(missing.angular), "Missing feedback must stay unknown");
    snapshot.qpos = Eigen::VectorXf::Zero(SIZE_WAIST + SIZE_LEFT_ARM + SIZE_RIGHT_ARM);
    snapshot.sequence = 1;
    snapshot.received_at = std::chrono::steady_clock::now();
    for (int index = 0; index < SIZE_WAIST; ++index) snapshot.qpos[index] = config.reset_home_waist_qpos[index];
    for (int index = 0; index < SIZE_LEFT_ARM; ++index) {
        snapshot.qpos[START_IDX_LEFT_ARM + index] = config.reset_home_left_qpos[index];
        snapshot.qpos[START_IDX_RIGHT_ARM + index] = config.reset_home_right_qpos[index];
    }
    snapshot.qpos[0] += kLiftError;
    snapshot.qpos[START_IDX_LEFT_ARM] += kArmError;
    const auto lift = measureResetErrors(snapshot, config, true);
    Require(lift.fresh && std::abs(lift.lift - kLiftError) < kTolerance, "Lift meter error");
    Require(std::abs(lift.angular - kArmError) < kTolerance, "Lift error contaminated angular maximum");
    const auto rotary = measureResetErrors(snapshot, config, false);
    Require(std::abs(rotary.angular - kLiftError) < kTolerance && std::isnan(rotary.lift), "Rotary waist error");
    snapshot.received_at -= std::chrono::seconds(1);
    Require(!measureResetErrors(snapshot, config, true).fresh, "Stale feedback marked fresh");
    const auto completed = makeResetResult("completed", lift, true);
    Require(completed->success && completed->message.find("lift_error_m=") != std::string::npos,
            "Completed lift result diagnostic");
    Require(std::isnan(completed->left_pose_error) && std::isnan(completed->right_pose_error),
            "Unmeasured end-effector errors reported as measured");
    Require(!makeResetResult("timeout", missing, false)->success, "Timeout result reported success");
}
void TestWaistOutputSignsRoundTripAndInvalidShape() {
    const std::array<float, SIZE_WAIST> command = {0.2F, -0.3F, 0.4F};
    const std::vector<int> signs = {1, -1, -1};
    Eigen::VectorXf internal;
    Require(convertWaistCommandToPublishInput(command, signs, internal), "Valid waist sign conversion rejected");
    for (int index = 0; index < SIZE_WAIST; ++index) {
        Require(std::abs(internal[index] * signs[index] - command[index]) < kTolerance, "Waist command roundtrip");
    }
    Require(!convertWaistCommandToPublishInput(command, {1}, internal), "Missing sign configuration accepted");
    Require(!convertWaistCommandToPublishInput(Eigen::VectorXf::Zero(1), signs, internal), "Invalid waist dimensions accepted");
}
void TestConfigurationArgumentPaths() {
    std::vector<std::string> arguments = {"ik_ut", "--cfg-dir", "/fixture/config///", "cfg_dir:=/later///"};
    std::vector<char*> pointers;
    for (auto& argument : arguments) pointers.push_back(argument.data());
    Require(resolveCfgDirFromArgs(pointers.size(), pointers.data()) == "/later", "Last configuration path selection");
    Require(trimTrailingSlash("/") == "/" && trimTrailingSlash("").empty(), "Root/empty path preservation");
    Require(joinTopics({"/left", "/right"}) == "/left,/right", "Topic diagnostic order");
    struct HumbleBag { int64_t time_stamp = 1; };
    struct JazzyBag { int64_t recv_timestamp = 2; };
    Require(rosbagRecvTimestamp(HumbleBag()) == 1 && rosbagRecvTimestamp(JazzyBag()) == 2, "ROS bag timestamp compatibility");
    auto pose = Eigen::Matrix4f::Identity().eval();
    Require(!matrixHasNaN(pose), "Finite pose rejected");
    pose(0,0) = std::numeric_limits<float>::quiet_NaN();
    Require(matrixHasNaN(pose), "NaN pose accepted");
}
}
int main() {
    try {
        TestResetFeedbackKeepsMeterAndRadianErrorsSeparate();
        TestWaistOutputSignsRoundTripAndInvalidShape();
        TestConfigurationArgumentPaths();
        std::cout << "3 reset feedback contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Reset feedback contract: " << error.what() << '\n';
        return 1;
    }
}
