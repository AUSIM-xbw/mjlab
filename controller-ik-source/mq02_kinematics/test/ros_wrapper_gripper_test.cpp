#include "hotel_fixture.h"
#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"
#include "transport/ros/analytic_ros.h"
#include "transport/ros/input_executor.h"
#include "common/config/analytic_ik_config.h"
#include "common/config/general_config.h"
#include "common/robot_model/global_params.h"
#include "solver/analytic_ik/hotel/core/kinematic_utils.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"

#include <Eigen/Dense>
#include <geometry_msgs/msg/pose_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace
{

constexpr float kTolerance = 1e-6f;

// Transport fixtures provide only values; geometry is an independent test oracle.
ik::WaistIoDescription waistDescription(const YAML::Node& config)
{
    WaistKinematic waist(config["waist_shoulder"]);
    ik::WaistIoDescription result;
    result.lift = waist.waistType == WaistType::kLift;
    result.direction = waist.waistJointDirection;
    result.output_sign = waist.waistJointOutputSign;
    return result;
}


const YAML::Node & unifiedConfig()
{
  static const YAML::Node config = loadHotelConfig(
    std::string(PROJECT_SOURCE_DIR) + "/config/MZ2501_V1.0/analytic_ik_service_node.yaml");
  return config;
}

bool nearlyEqual(float lhs, float rhs)
{
  return std::fabs(lhs - rhs) < kTolerance;
}

Eigen::Matrix4f loadTargetPoseLink8TEE(const char * section_name)
{
  const YAML::Node matrix = unifiedConfig()[section_name]["target_pose_link8_T_ee"];
  Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
  for (std::size_t row = 0; row < 4; ++row) {
    for (std::size_t col = 0; col < 4; ++col) {
      transform(row, col) = matrix[row][col].as<float>();
    }
  }
  return transform;
}

float loadTargetPoseZOffset()
{
  return unifiedConfig()["general_config"]["target_pose_z_offset"].as<float>();
}

geometry_msgs::msg::PoseArray makeTargetPoseMessage()
{
  geometry_msgs::msg::PoseArray msg;
  msg.poses.resize(3);
  for (auto & pose : msg.poses) {
    pose.orientation.w = 1.0;
  }
  return msg;
}

sensor_msgs::msg::JointState makeGripperMessage(double left, double right)
{
  sensor_msgs::msg::JointState msg;
  msg.name = {whole_body::kLeftGripperJointName, whole_body::kRightGripperJointName};
  msg.position = {left, right};
  return msg;
}

bool waitForTargetGripper(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node,
  const rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr & gripper_publisher,
  const sensor_msgs::msg::JointState & gripper_msg,
  const std::function<bool(const Eigen::Vector2f &)> & done,
  Eigen::Vector2f & last_gripper)
{
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline) {
    gripper_publisher->publish(gripper_msg);

    rclcpp::spin_some(driver_node);
    rclcpp::spin_some(ik_node);

    Eigen::Vector2f target_gripper;
    if (ik_node->takeTargetGripper(target_gripper) && done(target_gripper)) {
      last_gripper = target_gripper;
      return true;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  return false;
}

bool waitForTargetSnapshot(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node,
  const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr & pose_publisher,
  const geometry_msgs::msg::PoseArray & pose_msg,
  MQ02_Ros::TargetPoseSnapshot & snapshot)
{
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline) {
    pose_publisher->publish(pose_msg);

    rclcpp::spin_some(driver_node);
    rclcpp::spin_some(ik_node);

    if (ik_node->takeTargetPose(snapshot)) {
      return true;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  return false;
}

bool expect(bool condition, const char * message)
{
  if (!condition) {
    // 测试不依赖生产日志初始化，失败原因必须直接出现在 CTest 输出中。
    std::fprintf(stderr, "%s\n", message);
    return false;
  }
  return true;
}

bool expectNear(float actual, float expected, const char * message)
{
  if (nearlyEqual(actual, expected)) return true;
  std::fprintf(stderr, "%s: actual=%.9f expected=%.9f\n", message, actual, expected);
  return false;
}

bool expectNaN(double actual, const char * message)
{
  return expect(std::isnan(actual), message);
}

bool expectVectorAllNaN(
  const std::vector<double> & actual,
  std::size_t expected_size,
  const char * message)
{
  if (actual.size() != expected_size) {
    std::fprintf(stderr, "%s: size mismatch %zu != %zu\n", message, actual.size(), expected_size);
    return false;
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (!std::isnan(actual[i])) {
      std::fprintf(stderr, "%s: index %zu is not NaN\n", message, i);
      return false;
    }
  }
  return true;
}

// 旧的 19 个关节仍不指定速度/力矩；新增且有效的头部槽位显式给零。
bool expectBodyNaNAndHeadZero(const std::vector<double> & actual,
  std::size_t expected_size, const char * message)
{
  if (!expect(actual.size() == expected_size && expected_size == 21, message)) {
    return false;
  }
  return expectVectorAllNaN(std::vector<double>(actual.begin(), actual.begin() + 19),
      19, message) && expectNear(actual[19], 0.0f, message) &&
    expectNear(actual[20], 0.0f, message);
}

bool expectMatrixNear(
  const Eigen::Matrix4f & actual,
  const Eigen::Matrix4f & expected,
  const char * message)
{
  const bool same = actual.isApprox(expected, kTolerance);
  if (!same) {
    std::fprintf(stderr, "%s\n", message);
  }
  return same;
}

bool expectVectorNear(
  const std::vector<double> & actual,
  const std::vector<double> & expected,
  const char * message)
{
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "%s: size mismatch %zu != %zu\n", message, actual.size(), expected.size());
    return false;
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const bool actual_nan = std::isnan(actual[i]);
    const bool expected_nan = std::isnan(expected[i]);
    if (actual_nan || expected_nan) {
      if (actual_nan != expected_nan) {
        std::fprintf(stderr, "%s: index %zu NaN mismatch\n", message, i);
        return false;
      }
      continue;
    }
    if (std::fabs(actual[i] - expected[i]) >= kTolerance) {
      std::fprintf(stderr, "%s: index %zu actual=%f expected=%f\n", message, i, actual[i], expected[i]);
      return false;
    }
  }
  return true;
}

bool targetGripperValuesAreExposedWithoutMapping(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node,
  const rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr & gripper_publisher)
{
  Eigen::Vector2f gripper = Eigen::Vector2f::Zero();
  const bool received = waitForTargetGripper(
    ik_node,
    driver_node,
    gripper_publisher,
    makeGripperMessage(0.25, -0.50),
    [](const Eigen::Vector2f & value) {
      return nearlyEqual(value(0), 0.25f) && nearlyEqual(value(1), -0.50f);
    },
    gripper);

  bool passed = true;
  passed = expect(received, "Expected target_gripper to be received") && passed;
  passed = expectNear(gripper(0), 0.25f, "Expected left gripper to be stored without mapping") &&
    passed;
  passed = expectNear(gripper(1), -0.50f, "Expected right gripper to be stored without mapping") &&
    passed;
  return passed;
}

bool gripperDefaultsToOne(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node,
  const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr & pose_publisher)
{
  MQ02_Ros::TargetPoseSnapshot snapshot;
  const bool received = waitForTargetSnapshot(
    ik_node, driver_node, pose_publisher, makeTargetPoseMessage(), snapshot);

  bool passed = true;
  passed = expect(received, "Expected target_pose snapshot for default gripper check") && passed;
  passed = expectNear(snapshot.target_gripper(0), 1.0f,
      "Expected default left gripper command to be one") && passed;
  passed = expectNear(snapshot.target_gripper(1), 1.0f,
      "Expected default right gripper command to be one") && passed;
  return passed;
}

bool nanGripperEntriesKeepPreviousValues(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node,
  const rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr & gripper_publisher)
{
  Eigen::Vector2f gripper = Eigen::Vector2f::Zero();
  const bool left_nan_message_processed = waitForTargetGripper(
    ik_node,
    driver_node,
    gripper_publisher,
    makeGripperMessage(std::numeric_limits<double>::quiet_NaN(), 0.75),
    [](const Eigen::Vector2f & value) {
      return nearlyEqual(value(1), 0.75f);
    },
    gripper);

  bool passed = true;
  passed =
    expect(left_nan_message_processed, "Expected right gripper update to be received") && passed;
  passed = expect(!std::isnan(gripper(0)), "Expected left gripper NaN to be filtered") && passed;
  passed =
    expectNear(gripper(0), 0.25f, "Expected left gripper to keep previous value after NaN") &&
    passed;
  passed = expectNear(gripper(1), 0.75f, "Expected valid right gripper to keep updating") && passed;

  const bool right_nan_message_processed = waitForTargetGripper(
    ik_node,
    driver_node,
    gripper_publisher,
    makeGripperMessage(-0.125, std::numeric_limits<double>::quiet_NaN()),
    [](const Eigen::Vector2f & value) {
      return nearlyEqual(value(0), -0.125f);
    },
    gripper);

  passed =
    expect(right_nan_message_processed, "Expected left gripper update to be received") && passed;
  passed =
    expectNear(gripper(0), -0.125f, "Expected valid left gripper to keep updating") && passed;
  passed = expect(!std::isnan(gripper(1)), "Expected right gripper NaN to be filtered") && passed;
  passed =
    expectNear(gripper(1), 0.75f, "Expected right gripper to keep previous value after NaN") &&
    passed;

  return passed;
}

// Inject steady times to cover exact timeout and backward-clock boundaries
// without depending on scheduler timing or a running ROS executor.
bool armTargetHistoryLatchPreservesInterruptions()
{
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::time_point{} + std::chrono::seconds(1);
    MQ02_Ros::ArmTargetHistoryLatch history;
    bool ok = true;
    history.receivedPose({true, true}, start, 0.2);
    ok = expect(history.take() == std::array<bool, 2>{false, false},
                "First valid pose must not invent an interruption") && ok;
    history.receivedPose({false, true}, start + std::chrono::milliseconds(10), 0.2);
    history.receivedPose({true, true}, start + std::chrono::milliseconds(20), 0.2);
    ok = expect(history.take() == std::array<bool, 2>{true, false},
                "Valid overwrite must preserve only the released arm interruption") && ok;
    ok = expect(history.take() == std::array<bool, 2>{false, false},
                "An interruption must be consumed exactly once") && ok;
    history.receivedPose({true, true}, start + std::chrono::milliseconds(220), 0.2);
    ok = expect(history.take() == std::array<bool, 2>{false, false},
                "Exactly the history timeout must preserve continuity") && ok;
    history.receivedPose({true, true}, start + std::chrono::milliseconds(421), 0.2);
    history.receivedPose({true, true}, start + std::chrono::milliseconds(430), 0.2);
    ok = expect(history.take() == std::array<bool, 2>{true, true},
                "A receive gap must survive later valid overwrites") && ok;
    history.receivedPose({true, true}, start + std::chrono::milliseconds(429), 0.2);
    ok = expect(history.take() == std::array<bool, 2>{true, true},
                "Backward receive time must invalidate both arms") && ok;
    history.clear();
    history.receivedPose({true, true}, start + std::chrono::seconds(2), 0.2);
    ok = expect(history.take() == std::array<bool, 2>{true, true},
                "Explicit discard must invalidate the next consumed target") && ok;
    return ok;
}

// Keep both callbacks accepted while deliberately withholding takeTargetPose:
// the final valid cache entry must still expose an earlier release event.
bool armTargetHistorySurvivesLatestValueCache(
    const std::shared_ptr<MQ02_Ros>& ik,
    const std::shared_ptr<rclcpp::Node>& driver,
    const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr& auto_pose,
    const rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr& gripper_publisher)
{
    bool ok = true;
    const auto model_pose = driver->create_publisher<geometry_msgs::msg::PoseArray>(
        "/model/target_pose", rclcpp::QoS(1).best_effort());
    const auto valid = makeTargetPoseMessage();
    MQ02_Ros::TargetPoseSnapshot snapshot;
    ik->discardTargetPose();
    Eigen::Vector2f gripper;
    ok = waitForTargetGripper(ik, driver, gripper_publisher,
        makeGripperMessage(0.25, 0.75),
        [](const Eigen::Vector2f& value) { return nearlyEqual(value(0), 0.25f); },
        gripper) && ok;
    for (const auto& publisher : {auto_pose, model_pose}) {
        ok = waitForTargetSnapshot(ik, driver, publisher, valid, snapshot) && ok;
        ok = expect(snapshot.arm_history_interrupted == std::array<bool, 2>{true, true},
                    "Discard latch must survive gripper-only consumption") && ok;
    }
    // Model DDS discovery can take longer than the history timeout. Prime both
    // sources again before measuring arm-local invalidation, consuming any gap.
    for (const auto& publisher : {auto_pose, model_pose}) {
        ok = waitForTargetSnapshot(ik, driver, publisher, valid, snapshot) && ok;
    }
    const auto pump_pose = [&](const auto& publisher, const auto& pose) {
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(40);
        do {
            publisher->publish(pose);
            rclcpp::spin_some(driver);
            rclcpp::spin_some(ik);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } while (std::chrono::steady_clock::now() < deadline);
    };
    for (const bool interrupted_model : {false, true}) {
        auto released = valid;
        released.poses[0].position.x = std::numeric_limits<double>::quiet_NaN();
        const auto interrupted = interrupted_model ? model_pose : auto_pose;
        const auto continuous = interrupted_model ? auto_pose : model_pose;
        pump_pose(interrupted, released);
        pump_pose(interrupted, valid);
        pump_pose(continuous, valid);
        int consumed = 0;
        while (ik->takeTargetPose(snapshot)) {
            ++consumed;
            ok = expect(snapshot.arm_pose_valid == std::array<bool, 2>{true, true},
                        "Cache must expose the latest valid target") && ok;
            ok = expect(snapshot.arm_history_interrupted == std::array<bool, 2>{
                            snapshot.from_model == interrupted_model, false},
                        "Release latch must survive overwrite and stay source/arm local") && ok;
            ok = expect(snapshot.received_at != std::chrono::steady_clock::time_point{},
                        "Pose snapshot must carry its steady reception time") && ok;
        }
        ok = expect(consumed == 2, "Both input sources must be consumed") && ok;
    }
    ik->setTargetPoseReceptionEnabled(false);
    ik->setTargetPoseReceptionEnabled(true);
    ok = waitForTargetSnapshot(ik, driver, auto_pose, valid, snapshot) && ok;
    ok = expect(snapshot.arm_history_interrupted == std::array<bool, 2>{true, true},
                "Reception reopening must not reuse either arm history") && ok;
    ik->discardTargetPose();
    return ok;
}

// Exercise the real callback/cache boundary for both sources. Frequent input
// from one source must not hide the other's interruption or consume its latch.
bool targetPoseResyncIsIsolatedBySource(
    const std::shared_ptr<MQ02_Ros>& ik,
    const std::shared_ptr<rclcpp::Node>& driver,
    const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr& auto_pose)
{
    bool ok = true;
    ik->configureTargetPoseResync(0.1);
    const auto pose = makeTargetPoseMessage();
    const auto model_pose = driver->create_publisher<geometry_msgs::msg::PoseArray>(
        "/model/target_pose", rclcpp::QoS(1).best_effort());
    const auto pump = [&]() {
        rclcpp::spin_some(ik);
        rclcpp::spin_some(driver);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (model_pose->get_subscription_count() == 0 &&
           std::chrono::steady_clock::now() < deadline) pump();
    ok = expect(model_pose->get_subscription_count() > 0,
                "Model pose subscription must be discovered") && ok;
    for (const bool interrupted_model : {false, true}) {
        ik->discardTargetPose();
        MQ02_Ros::TargetPoseSnapshot snapshot;
        for (const auto& publisher : {auto_pose, model_pose}) {
            ok = waitForTargetSnapshot(ik, driver, publisher, pose, snapshot) && ok;
            ok = expect(!snapshot.resync_required,
                        "First input must not request resync") && ok;
        }
        const auto continuous = interrupted_model ? auto_pose : model_pose;
        const auto interrupted = interrupted_model ? model_pose : auto_pose;
        for (int frame = 0; frame < 8; ++frame) {
            continuous->publish(pose);
            pump();
            pump();
        }
        interrupted->publish(pose);
        pump();
        pump();
        interrupted->publish(pose);
        pump();
        pump();
        int consumed = 0;
        while (ik->takeTargetPose(snapshot)) {
            ++consumed;
            ok = expect(snapshot.resync_required == (snapshot.from_model == interrupted_model),
                "Callback resync flag lost source isolation or latest-value latch") && ok;
        }
        ok = expect(consumed == 2, "Both source snapshots must survive independently") && ok;
    }
    ik->discardTargetPose();
    ik->configureTargetPoseResync(0.3);
    return ok;
}

bool targetPoseSnapshotIsConsumedOnce(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node,
  const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr & pose_publisher)
{
  MQ02_Ros::TargetPoseSnapshot snapshot;
  const bool received = waitForTargetSnapshot(
    ik_node, driver_node, pose_publisher, makeTargetPoseMessage(), snapshot);

  bool passed = true;
  passed = expect(received, "Expected target_pose snapshot to be received") && passed;
  MQ02_Ros::TargetPoseSnapshot second_snapshot;
  passed = expect(!ik_node->takeTargetPose(second_snapshot),
      "Expected target_pose snapshot to be consumed once") && passed;
  return passed;
}

bool targetPoseNaNFieldsExposeIndependentValidity(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node,
  const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr & pose_publisher)
{
  geometry_msgs::msg::PoseArray msg = makeTargetPoseMessage();
  msg.poses[0].position.x = std::numeric_limits<double>::quiet_NaN();
  msg.poses[2].position.z = 0.23;
  msg.poses[2].orientation.w = std::numeric_limits<double>::quiet_NaN();

  MQ02_Ros::TargetPoseSnapshot snapshot;
  const bool received = waitForTargetSnapshot(ik_node, driver_node, pose_publisher, msg, snapshot);

  bool passed = true;
  passed = expect(received, "Expected target_pose snapshot with NaNs to be received") && passed;
  passed = expect(!snapshot.arm_pose_valid[0], "Expected left arm pose with NaN to be invalid") &&
    passed;
  passed = expect(snapshot.arm_pose_valid[1], "Expected right arm pose to remain valid") && passed;
  passed = expect(snapshot.waist_height_valid, "Expected finite target_pose[2].position.z to be valid") &&
    passed;
  passed = expectNear(snapshot.waist_height, 0.23f, "Expected waist height to come from target_pose z") &&
    passed;
  passed = expect(!snapshot.waist_orientation_valid,
      "Expected waist orientation with NaN to be invalid") && passed;
  return passed;
}

bool targetPoseWaistOrientationIsIndependentFromWaistHeight(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node,
  const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr & pose_publisher)
{
  geometry_msgs::msg::PoseArray msg = makeTargetPoseMessage();
  msg.poses[2].position.z = std::numeric_limits<double>::quiet_NaN();
  msg.poses[2].orientation.w = 1.0;

  MQ02_Ros::TargetPoseSnapshot snapshot;
  const bool received = waitForTargetSnapshot(ik_node, driver_node, pose_publisher, msg, snapshot);
  bool passed = true;
  passed = expect(received, "Expected target_pose snapshot with NaN z to be received") && passed;
  passed = expect(!snapshot.waist_height_valid,
      "Expected NaN target_pose[2].position.z to invalidate Waist1_Joint only") && passed;
  passed = expect(snapshot.waist_orientation_valid,
      "Expected finite target_pose[2].orientation to drive Waist2_Joint and Waist3_Joint") &&
    passed;
  return passed;
}

bool jointCommandAlsoPublishesSinglePointTrajectory(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  constexpr std::size_t kExpectedJointCount = 21;
  bool received_joint_state = false;
  bool received_trajectory = false;
  sensor_msgs::msg::JointState joint_state;
  trajectory_msgs::msg::JointTrajectory trajectory;

  const auto joint_state_subscription =
    driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd",
    1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      joint_state = *msg;
      received_joint_state = true;
    });
  const auto trajectory_subscription =
    driver_node->create_subscription<trajectory_msgs::msg::JointTrajectory>(
    "/ros_wrapper_gripper_test/ik_joint_trajectory_cmd",
    1,
    [&](const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
      trajectory = *msg;
      received_trajectory = true;
    });

  Eigen::VectorXf left_joint_cmd(SIZE_LEFT_ARM);
  left_joint_cmd << 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f;
  Eigen::VectorXf right_joint_cmd(SIZE_RIGHT_ARM);
  right_joint_cmd << -0.1f, -0.2f, -0.3f, -0.4f, -0.5f, -0.6f, -0.7f;

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline &&
         (!received_joint_state || !received_trajectory))
  {
    ik_node->publish_joint_cmd(
      0.15f,
      0.25f,
      -0.35f,
      left_joint_cmd,
      right_joint_cmd,
      0.45f,
      -0.55f,
      true,
      true);

    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  bool passed = true;
  passed = expect(received_joint_state, "Expected JointState command to be published") && passed;
  passed = expect(received_trajectory, "Expected JointTrajectory command to be published") && passed;
  if (!received_joint_state || !received_trajectory) {
    return false;
  }

  passed = expect(trajectory.points.size() == 1, "Expected trajectory to contain one point") &&
    passed;
  if (trajectory.points.empty()) {
    return false;
  }

  passed = expect(trajectory.joint_names == joint_state.name,
      "Expected trajectory joint names to match JointState names") && passed;
  passed = expect(joint_state.name.size() == kExpectedJointCount,
      "Expected command messages to contain 21 joints") && passed;
  passed = expectVectorNear(trajectory.points[0].positions, joint_state.position,
      "Expected trajectory positions to match JointState positions") && passed;
  passed = expectBodyNaNAndHeadZero(joint_state.velocity, kExpectedJointCount,
      "Expected unspecified body velocities and zero head velocities") && passed;
  passed = expectBodyNaNAndHeadZero(joint_state.effort, kExpectedJointCount,
      "Expected unspecified body efforts and zero head efforts") && passed;
  passed = expectBodyNaNAndHeadZero(trajectory.points[0].velocities, kExpectedJointCount,
      "Expected trajectory body/head velocity semantics") && passed;
  passed = expectBodyNaNAndHeadZero(trajectory.points[0].effort, kExpectedJointCount,
      "Expected trajectory body/head effort semantics") && passed;
  passed = expect(trajectory.points[0].accelerations.empty(),
      "Expected trajectory accelerations to remain unspecified") && passed;
  passed = expect(trajectory.header.stamp == joint_state.header.stamp,
      "Expected trajectory header stamp to match JointState stamp") && passed;
  passed = expect(trajectory.points[0].time_from_start.sec == joint_state.header.stamp.sec,
      "Expected trajectory point seconds to use send timestamp") && passed;
  passed = expect(trajectory.points[0].time_from_start.nanosec == joint_state.header.stamp.nanosec,
      "Expected trajectory point nanoseconds to use send timestamp") && passed;
  return passed;
}

bool targetJointCommandMasksFailedOrUncoveredBodyJoints(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  bool received_joint_state = false;
  bool received_trajectory = false;
  sensor_msgs::msg::JointState joint_state;
  trajectory_msgs::msg::JointTrajectory trajectory;

  const auto joint_state_subscription =
    driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd",
    1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      joint_state = *msg;
      received_joint_state = true;
    });
  const auto trajectory_subscription =
    driver_node->create_subscription<trajectory_msgs::msg::JointTrajectory>(
    "/ros_wrapper_gripper_test/ik_joint_trajectory_cmd",
    1,
    [&](const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
      trajectory = *msg;
      received_trajectory = true;
    });

  MQ02_Ros::TargetPoseSnapshot snapshot;
  snapshot.arm_pose_valid = {{true, true}};
  snapshot.waist_height_valid = true;
  snapshot.waist_orientation_valid = false;

  Eigen::VectorXf left_joint_cmd(SIZE_LEFT_ARM);
  left_joint_cmd << 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f;
  Eigen::VectorXf right_joint_cmd(SIZE_RIGHT_ARM);
  right_joint_cmd << -0.1f, -0.2f, -0.3f, -0.4f, -0.5f, -0.6f, -0.7f;

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline &&
         (!received_joint_state || !received_trajectory))
  {
    ik_node->publish_target_joint_cmd(
      snapshot,
      0.15f,
      0.25f,
      -0.35f,
      left_joint_cmd,
      right_joint_cmd,
      0.45f,
      -0.55f,
      false,
      true);

    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  bool passed = true;
  passed = expect(received_joint_state, "Expected masked JointState command to be published") &&
    passed;
  passed = expect(received_trajectory, "Expected masked JointTrajectory command to be published") &&
    passed;
  if (!received_joint_state || !received_trajectory || trajectory.points.empty()) {
    return false;
  }

  passed = expect(joint_state.position.size() == 21, "Expected 21 position commands") && passed;
  if (joint_state.position.size() != 21) {
    return false;
  }

  passed = expectNear(static_cast<float>(joint_state.position[0]), 0.15f,
      "Expected valid target_pose z to publish Waist1_Joint") && passed;
  passed = expectNaN(joint_state.position[1],
      "Expected missing waist orientation to publish NaN for Waist2_Joint") && passed;
  passed = expectNaN(joint_state.position[2],
      "Expected missing waist orientation to publish NaN for Waist3_Joint") && passed;

  for (std::size_t i = 3; i < 10; ++i) {
    passed = expectNaN(joint_state.position[i],
        "Expected failed left IK to publish NaN for left arm") && passed;
  }
  for (int i = 0; i < SIZE_RIGHT_ARM; ++i) {
    passed = expectNear(static_cast<float>(joint_state.position[10 + i]), right_joint_cmd(i),
        "Expected valid right target pose to publish right arm command") && passed;
  }
  passed = expectNear(static_cast<float>(joint_state.position[17]), 0.45f,
      "Expected left gripper to publish despite failed left IK") && passed;
  passed = expectNear(static_cast<float>(joint_state.position[18]), -0.55f,
      "Expected valid right target pose to publish right gripper command") && passed;
  passed = expectVectorNear(trajectory.points[0].positions, joint_state.position,
      "Expected masked trajectory positions to match JointState positions") && passed;

  const std::array<std::array<bool, 2>, 2> remaining_arm_states = {{{true, false}, {false, false}}};
  for (const auto & arm_state : remaining_arm_states) {
    received_joint_state = false;
    received_trajectory = false;
    snapshot.arm_pose_valid = arm_state;
    const auto state_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < state_deadline &&
           (!received_joint_state || !received_trajectory))
    {
      ik_node->publish_target_joint_cmd(
        snapshot,
        0.15f,
        0.25f,
        -0.35f,
        left_joint_cmd,
        right_joint_cmd,
        0.45f,
        -0.55f,
        arm_state[0],
        arm_state[1]);
      rclcpp::spin_some(ik_node);
      rclcpp::spin_some(driver_node);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    passed = expect(received_joint_state && received_trajectory,
        "Expected both command topics for each arm enable combination") && passed;
    if (!received_joint_state || !received_trajectory || trajectory.points.empty()) {
      return false;
    }
    passed = expectNear(static_cast<float>(joint_state.position[17]), 0.45f,
        "Expected left gripper command for every arm validity combination") && passed;
    passed = expectNear(static_cast<float>(joint_state.position[18]), -0.55f,
        "Expected right gripper command for every arm validity combination") && passed;
    passed = expectVectorNear(trajectory.points[0].positions, joint_state.position,
        "Expected trajectory gripper mask to match JointState") && passed;
  }
  return passed;
}

bool gripperCommandMasksAllBodyJoints(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  bool received = false;
  sensor_msgs::msg::JointState joint_state;
  const auto subscription = driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd",
    1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      joint_state = *msg;
      received = true;
    });

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline && !received) {
    ik_node->publish_gripper_cmd(0.2f, -0.3f);
    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  bool passed = true;
  passed = expect(received, "Expected independent gripper command to be published") && passed;
  if (!received || joint_state.position.size() != 21) {
    return false;
  }
  for (std::size_t i = 0; i < 17; ++i) {
    passed = expectNaN(joint_state.position[i],
        "Expected independent gripper command to mask body joints") && passed;
  }
  passed = expectNear(static_cast<float>(joint_state.position[17]), 0.2f,
      "Expected independent left gripper command") && passed;
  passed = expectNear(static_cast<float>(joint_state.position[18]), -0.3f,
      "Expected independent right gripper command") && passed;
  return passed;
}

// 锁定「发布边界输出符号修正」（waist_joint_output_sign）：
// 酒店版 MZ2501 的 Waist3 硬件「指令方向」与「反馈方向」相反，main 分支通过
// publish_joint_cmd 里的索引错位无意间实现了对 Waist3 的全局取反，并以此形态通过了长期
// 实机验证。合并后该行为被显式化为 waist_joint_output_sign，本用例保证它没被"顺手清理"掉：
//   1) MZ2501 配置必须声明 [1, 1, -1]；
//   2) publish_joint_cmd 的最终发布值必须逐位等于 输入 × sign；
//   3) NaN 输入乘任何符号仍是 NaN，掩码语义不受影响。
bool waistOutputSignIsAppliedAtPublishBoundary(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  bool passed = true;

  const YAML::Node sign_node = unifiedConfig()["waist_shoulder"]["waist_joint_output_sign"];
  passed = expect(static_cast<bool>(sign_node),
      "Expected MZ2501 config to declare waist_joint_output_sign") && passed;
  if (!sign_node) {
    return false;
  }
  const std::vector<int> sign = sign_node.as<std::vector<int>>();
  passed = expect(sign.size() == static_cast<std::size_t>(SIZE_WAIST),
      "Expected waist_joint_output_sign to have SIZE_WAIST entries") && passed;
  if (sign.size() != static_cast<std::size_t>(SIZE_WAIST)) {
    return false;
  }
  passed = expect(sign[0] == 1 && sign[1] == 1 && sign[2] == -1,
      "Expected MZ2501 waist_joint_output_sign to stay [1, 1, -1] (main real-machine baseline)") &&
    passed;

  bool received_joint_state = false;
  bool received_trajectory = false;
  sensor_msgs::msg::JointState joint_state;
  trajectory_msgs::msg::JointTrajectory trajectory;

  const auto joint_state_subscription =
    driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd",
    1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      joint_state = *msg;
      received_joint_state = true;
    });
  const auto trajectory_subscription =
    driver_node->create_subscription<trajectory_msgs::msg::JointTrajectory>(
    "/ros_wrapper_gripper_test/ik_joint_trajectory_cmd",
    1,
    [&](const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
      trajectory = *msg;
      received_trajectory = true;
    });

  Eigen::VectorXf left_joint_cmd(SIZE_LEFT_ARM);
  left_joint_cmd << 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f;
  Eigen::VectorXf right_joint_cmd(SIZE_RIGHT_ARM);
  right_joint_cmd << -0.1f, -0.2f, -0.3f, -0.4f, -0.5f, -0.6f, -0.7f;

  constexpr float kWaistHeight = 0.15f;
  constexpr float kWaistPitch = 0.25f;
  constexpr float kWaistYaw = -0.35f;

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline &&
         (!received_joint_state || !received_trajectory))
  {
    ik_node->publish_joint_cmd(
      kWaistHeight,
      kWaistPitch,
      kWaistYaw,
      left_joint_cmd,
      right_joint_cmd,
      0.45f,
      -0.55f,
      true,
      true);

    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  passed = expect(received_joint_state && received_trajectory,
      "Expected waist output sign probe to publish both command topics") && passed;
  if (!received_joint_state || !received_trajectory || trajectory.points.empty()) {
    return false;
  }
  passed = expect(joint_state.position.size() == 21, "Expected 21 position commands") && passed;
  if (joint_state.position.size() != 21) {
    return false;
  }

  passed = expectNear(static_cast<float>(joint_state.position[0]),
      kWaistHeight * static_cast<float>(sign[0]),
      "Expected Waist1_Joint command to carry waist_joint_output_sign[0]") && passed;
  passed = expectNear(static_cast<float>(joint_state.position[1]),
      kWaistPitch * static_cast<float>(sign[1]),
      "Expected Waist2_Joint command to carry waist_joint_output_sign[1]") && passed;
  passed = expectNear(static_cast<float>(joint_state.position[2]),
      kWaistYaw * static_cast<float>(sign[2]),
      "Expected Waist3_Joint command to carry waist_joint_output_sign[2]") && passed;
  passed = expectVectorNear(trajectory.points[0].positions, joint_state.position,
      "Expected signed trajectory positions to match JointState positions") && passed;

  // reset_home_waist_qpos 是录制的最终 /ik_joint_cmd 命令空间。reset 仍然走
  // publish_joint_cmd 这个统一出口，因此发布前输入需要反补偿 output sign，
  // 否则酒店 Waist3 会在 reset 终点被多乘一次 -1。
  const std::array<float, SIZE_WAIST> recorded_reset_waist_cmd = {0.16f, 0.21f, 0.37f};
  std::array<float, SIZE_WAIST> reset_publish_input = recorded_reset_waist_cmd;
  for (std::size_t i = 0; i < static_cast<std::size_t>(SIZE_WAIST); ++i) {
    reset_publish_input[i] = recorded_reset_waist_cmd[i] / static_cast<float>(sign[i]);
  }

  received_joint_state = false;
  received_trajectory = false;
  const auto reset_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < reset_deadline &&
         (!received_joint_state || !received_trajectory))
  {
    ik_node->publish_joint_cmd(
      reset_publish_input[0],
      reset_publish_input[1],
      reset_publish_input[2],
      left_joint_cmd,
      right_joint_cmd,
      0.45f,
      -0.55f,
      true,
      true);

    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  passed = expect(received_joint_state && received_trajectory,
      "Expected reset waist publish-space probe to publish both command topics") && passed;
  if (!received_joint_state || joint_state.position.size() != 21) {
    return false;
  }
  for (std::size_t i = 0; i < static_cast<std::size_t>(SIZE_WAIST); ++i) {
    passed = expectNear(static_cast<float>(joint_state.position[i]),
        recorded_reset_waist_cmd[i],
        "Expected reset waist command-space target to survive output sign correction") && passed;
  }

  // NaN 掩码不受符号修正影响。
  const float nan_value = std::numeric_limits<float>::quiet_NaN();
  received_joint_state = false;
  received_trajectory = false;
  const auto nan_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < nan_deadline &&
         (!received_joint_state || !received_trajectory))
  {
    ik_node->publish_joint_cmd(
      nan_value,
      nan_value,
      nan_value,
      left_joint_cmd,
      right_joint_cmd,
      0.45f,
      -0.55f,
      true,
      true);

    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  passed = expect(received_joint_state && received_trajectory,
      "Expected NaN waist probe to publish both command topics") && passed;
  if (!received_joint_state || joint_state.position.size() != 21) {
    return false;
  }
  for (std::size_t i = 0; i < static_cast<std::size_t>(SIZE_WAIST); ++i) {
    passed = expectNaN(joint_state.position[i],
        "Expected NaN waist command to stay NaN after output sign correction") && passed;
  }
  return passed;
}

bool targetPoseLink8TransformsAndZOffsetComeFromYaml(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node,
  const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr & pose_publisher)
{
  MQ02_Ros::TargetPoseSnapshot snapshot;
  const bool received = waitForTargetSnapshot(
    ik_node, driver_node, pose_publisher, makeTargetPoseMessage(), snapshot);

  bool passed = true;
  passed = expect(received, "Expected target_pose to be received") && passed;

  if (!received) {
    return false;
  }

  std::array<Eigen::Matrix4f, 3> expected = {
    loadTargetPoseLink8TEE("left_arm"),
    loadTargetPoseLink8TEE("right_arm"),
    loadTargetPoseLink8TEE("waist_shoulder")
  };
  const float z_offset = loadTargetPoseZOffset();
  for (auto & transform : expected) {
    transform(2, 3) += z_offset;
  }

  passed = expect(snapshot.arm_pose_valid[0], "Expected left target pose to be valid") && passed;
  passed = expect(snapshot.arm_pose_valid[1], "Expected right target pose to be valid") && passed;
  passed = expect(snapshot.waist_orientation_valid, "Expected waist target orientation to be valid") &&
    passed;
  passed = expect(snapshot.waist_height_valid, "Expected default target_pose z to be valid") && passed;
  passed = expectMatrixNear(snapshot.target_poses[0], expected[0], "Expected left target transform from YAML") &&
    passed;
  passed = expectMatrixNear(snapshot.target_poses[1], expected[1], "Expected right target transform from YAML") &&
    passed;
  passed = expectMatrixNear(snapshot.target_poses[2], expected[2], "Expected waist target transform from YAML") &&
    passed;
  return passed;
}

// 操作员被动控制腰不依赖 /target_pose[2]；force_waist_valid 必须为 lift
// 一并放行 Waist1(height)，同时继续经过 direction * output_sign 发布链路。
bool forcedWaistValidReleasesLiftHeightAtPublishBoundary(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  sensor_msgs::msg::JointState joint_state;
  bool received = false;
  const auto subscription = driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd", 1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      joint_state = *msg;
      received = true;
    });

  Eigen::VectorXf left = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
  Eigen::VectorXf right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
  MQ02_Ros::TargetPoseSnapshot snapshot;
  snapshot.arm_pose_valid = {{true, true}};
  snapshot.waist_height_valid = false;
  snapshot.waist_orientation_valid = false;

  constexpr float kWaist1 = 0.16f;
  constexpr float kWaist2 = 0.25f;
  constexpr float kWaist3 = -0.35f;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline && !received) {
    ik_node->publish_target_joint_cmd(
      snapshot, kWaist1, kWaist2, kWaist3, left, right,
      1.0f, 1.0f, true, true,
      /*force_waist_valid=*/{true, true, true});
    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  bool passed = expect(received && joint_state.position.size() == 21,
      "Expected forced lift waist command to publish 21 positions");
  if (!received || joint_state.position.size() != 21) {
    return false;
  }
  const auto direction =
    unifiedConfig()["waist_shoulder"]["waist_joint_direction"].as<std::vector<int>>();
  const auto sign =
    unifiedConfig()["waist_shoulder"]["waist_joint_output_sign"].as<std::vector<int>>();
  const float input[SIZE_WAIST] = {kWaist1, kWaist2, kWaist3};
  for (int i = 0; i < SIZE_WAIST; ++i) {
    passed = expectNear(
      static_cast<float>(joint_state.position[i]),
      input[i] * static_cast<float>(direction[i] * sign[i]),
      "Expected forced lift waist slot to retain direction and output sign") && passed;
  }
  return passed;
}

// 被动求解器输出的是运动学槽位，发布接口还会继续乘 direction * output_sign。
// MZ2501 Waist3 的 output_sign=-1；如果不在进入发布接口前做逆变换，最终腰部命令
// 虽可保持稳定，但双臂会按相反的 yaw 假设求解。MZ2603 缺省全 +1 必须逐位不变。
bool passiveWaistKinematicTargetSurvivesPublishBoundary(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  const auto direction =
    unifiedConfig()["waist_shoulder"]["waist_joint_direction"].as<std::vector<int>>();
  const auto sign =
    unifiedConfig()["waist_shoulder"]["waist_joint_output_sign"].as<std::vector<int>>();
  const std::array<float, SIZE_WAIST> kinematic = {0.16f, 0.21f, 0.37f};
  std::array<float, SIZE_WAIST> publish_input{};
  bool passed = expect(
    passiveWaistKinematicToPublishInput(kinematic, sign, publish_input),
    "Expected valid MZ2501 passive waist conversion");

  const YAML::Node mz2603_config = loadHotelConfig(
    std::string(PROJECT_SOURCE_DIR) +
    "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
  WaistKinematic mz2603_waist(mz2603_config["waist_shoulder"]);
  const std::vector<int> & mz2603_sign = mz2603_waist.waistJointOutputSign;
  passed = expect(
    mz2603_sign == std::vector<int>({1, 1, 1}),
    "MZ2603 must retain the default all-positive output sign") && passed;
  std::array<float, SIZE_WAIST> mz2603_publish_input{};
  passed = expect(
    passiveWaistKinematicToPublishInput(
      kinematic, mz2603_sign, mz2603_publish_input),
    "Expected valid MZ2603 passive waist conversion") && passed;
  for (int i = 0; i < SIZE_WAIST; ++i) {
    passed = expectNear(
      mz2603_publish_input[i], kinematic[i],
      "MZ2603 all-positive output sign must stay unchanged") && passed;
  }

  sensor_msgs::msg::JointState joint_state;
  bool received = false;
  const auto subscription = driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd", 1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      joint_state = *msg;
      received = true;
    });
  MQ02_Ros::TargetPoseSnapshot snapshot;
  const Eigen::VectorXf left = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
  const Eigen::VectorXf right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline && !received) {
    ik_node->publish_target_joint_cmd(
      snapshot, publish_input[0], publish_input[1], publish_input[2], left, right,
      1.0f, 1.0f, true, true,
      /*force_waist_valid=*/{true, true, true});
    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  passed = expect(received && joint_state.position.size() == 21,
      "Expected converted passive waist command") && passed;
  if (!received || joint_state.position.size() != 21) {
    return false;
  }
  for (int i = 0; i < SIZE_WAIST; ++i) {
    passed = expectNear(
      static_cast<float>(joint_state.position[i]),
      kinematic[i] * static_cast<float>(direction[i]),
      "Passive waist publish must match the waist assumed by arm IK") && passed;
  }
  return passed;
}

// 吸引配置和 reset 使用最终关节空间；依次经过运动学转换和真实 ROS 发布后，
// 三轴必须回到配置值。非零正负 pitch/yaw 可同时检出漏转 direction 和重复转 output_sign。
bool attractionTargetCommandSurvivesPublishBoundary(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  sensor_msgs::msg::JointState joint_state;
  bool received = false;
  const auto subscription = driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd", 1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      joint_state = *msg;
      received = true;
    });
  const auto & direction = ik_node->waistIo().direction;
  const auto & sign = ik_node->waistIo().output_sign;
  const Eigen::VectorXf left = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
  const Eigen::VectorXf right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
  MQ02_Ros::TargetPoseSnapshot snapshot;
  bool passed = true;

  for (const float pitch : {-0.31f, 0.31f}) {
    for (const float yaw : {-0.20f, 0.20f}) {
      YAML::Node config = YAML::Clone(unifiedConfig()["general_config"]);
      config["attraction_target_waist1"] = 0.16f;
      config["attraction_target_waist2"] = pitch;
      config["attraction_target_waist3"] = yaw;
      const auto general = loadGeneralConfig(config);
      passed = expect(general.attraction_target_waist_explicit,
          "Expected explicit attraction target from general config") && passed;
      const auto kinematic = waistCommandToKinematic(
        general.attraction_target_waist, direction);
      std::array<float, SIZE_WAIST> publish_input{};
      if (!expect(passiveWaistKinematicToPublishInput(kinematic, sign, publish_input),
          "Expected configured attraction target to support passive publication")) {
        return false;
      }

      // 等到本用例的指令，避免上一组值仍在 DDS 队列中导致误判；错误符号会超时失败。
      received = false;
      const auto matches_target = [&]() {
        if (!received || joint_state.position.size() != 21) {
          return false;
        }
        for (int i = 0; i < SIZE_WAIST; ++i) {
          if (!nearlyEqual(static_cast<float>(joint_state.position[i]),
              general.attraction_target_waist[i])) {
            return false;
          }
        }
        return true;
      };
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
      while (std::chrono::steady_clock::now() < deadline && !matches_target()) {
        ik_node->publish_target_joint_cmd(
          snapshot, publish_input[0], publish_input[1], publish_input[2], left, right,
          1.0f, 1.0f, true, true,
          /*force_waist_valid=*/{true, true, true});
        rclcpp::spin_some(ik_node);
        rclcpp::spin_some(driver_node);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      passed = expect(matches_target(),
          "Published passive waist target must equal configured joint-space attraction target") && passed;
    }
  }
  return passed;
}

// 用最终关节空间的独立区间检查真实 ROS 输出，避免只验证内部运动学裁剪。
// 每款机型分别覆盖对称区间兼容性、两个单边 pitch 区间，以及 output_sign=-1 的 yaw。
bool waistCommandLimitsSurvivePublishBoundary(const char * version)
{
  bool passed = true;
  for (int profile = 0; profile < 3; ++profile) {
    YAML::Node config = loadHotelConfig(std::string(PROJECT_SOURCE_DIR) +
      "/config/" + version + "/analytic_ik_service_node.yaml");
    // 固定测试区间，避免使用者本地试验的非对称限位改变兼容性用例。
    for (const char * axis : {"pitch", "yaw"}) {
      config["waist_shoulder"][axis]["lower_bound"] = -1.57f;
      config["waist_shoulder"][axis]["upper_bound"] = 1.57f;
    }
    if (profile != 0) {
      config["waist_shoulder"]["pitch"]["lower_bound"] = profile == 1 ? -1.57f : 0.0f;
      config["waist_shoulder"]["pitch"]["upper_bound"] = profile == 1 ? 0.0f : 1.57f;
      config["waist_shoulder"]["yaw"]["lower_bound"] = -0.8f;
      config["waist_shoulder"]["yaw"]["upper_bound"] = 0.2f;
    }
    const std::string topic = "/ros_wrapper_waist_limits/ik_joint_cmd";
    auto ik_node = std::make_shared<MQ02_Ros>(
      "ros_wrapper_waist_limits_ik", waistDescription(config), config,
      std::vector<std::string>(3, "/ros_wrapper_waist_limits/target_pose"),
      std::vector<std::string>(3, "/ros_wrapper_waist_limits/target_gripper"),
      "/ros_wrapper_waist_limits/body_state", topic,
      "/ros_wrapper_waist_limits/trajectory", "/ros_wrapper_waist_limits/result", 0.0f);
    auto driver = std::make_shared<rclcpp::Node>("ros_wrapper_waist_limits_driver");
    const auto & direction = ik_node->waistIo().direction;
    const auto & sign = ik_node->waistIo().output_sign;
    const Eigen::VectorXf left = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
    const Eigen::VectorXf right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
    sensor_msgs::msg::JointState latest;
    bool received = false;
    const auto subscription = driver->create_subscription<sensor_msgs::msg::JointState>(
      topic, 1, [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
        latest = *msg;
        received = true;
      });

    // 底层几何作为独立夹具；wrapper 仅消费裁剪后的值。
    WaistKinematic waist_model(config["waist_shoulder"]);
    const auto check_output = [&](std::array<float, 3> input,
        const std::array<float, 3> & expected, bool passive, bool active,
        std::array<bool, 3> forced) {
      if (passive) {
        waist_model.clampJoints(input[0], input[1], input[2]);
        std::array<float, 3> publish_input{};
        if (!passiveWaistKinematicToPublishInput(input, sign, publish_input)) {
          return expect(false, "Passive limit regression conversion failed");
        }
        input = publish_input;
      } else {
        waist_model.clampPublishInput(input[0], input[1], input[2]);
      }
      MQ02_Ros::TargetPoseSnapshot snapshot;
      snapshot.waist_height_valid = active;
      snapshot.waist_orientation_valid = active;
      received = false;
      const auto matches = [&]() {
        if (!received || latest.position.size() != 21) {
          return false;
        }
        for (int axis = 0; axis < SIZE_WAIST; ++axis) {
          const float actual = static_cast<float>(latest.position[axis]);
          if (std::isnan(expected[axis]) ? !std::isnan(actual) :
              !nearlyEqual(actual, expected[axis])) {
            return false;
          }
        }
        return true;
      };
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
      while (std::chrono::steady_clock::now() < deadline && !matches()) {
        ik_node->publish_target_joint_cmd(snapshot, input[0], input[1], input[2],
          left, right, 1.0f, 1.0f, true, true, forced);
        rclcpp::spin_some(ik_node);
        rclcpp::spin_some(driver);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      if (!matches()) {
        std::fprintf(stderr, "Waist limit publish regression failed: model=%s profile=%d passive=%d active=%d\n",
          version, profile, passive, active);
      }
      return expect(matches(), "Final waist command must preserve valid values and obey command limits");
    };

    if (profile == 0) {
      passed = check_output({0.16f, 0.31f, 0.20f}, {0.16f, -0.31f, -0.20f},
          false, true, {false, false, false}) && passed;
      continue;
    }
    std::array<float, 3> lower{}, upper{};
    const std::array<const char *, 3> names = {"height", "pitch", "yaw"};
    for (int axis = 0; axis < SIZE_WAIST; ++axis) {
      lower[axis] = config["waist_shoulder"][names[axis]]["lower_bound"].as<float>();
      upper[axis] = config["waist_shoulder"][names[axis]]["upper_bound"].as<float>();
    }
    for (bool passive : {false, true}) {
      for (float outside : {-2.0f, 2.0f}) {
        std::array<float, 3> input{}, expected{};
        for (int axis = 0; axis < SIZE_WAIST; ++axis) {
          input[axis] = outside / static_cast<float>(direction[axis]);
          if (!passive) {
            input[axis] /= static_cast<float>(sign[axis]);
          }
          expected[axis] = std::clamp(outside, lower[axis], upper[axis]);
        }
        passed = check_output(input, expected, passive, !passive,
            {passive, passive, passive}) && passed;
      }
      const std::array<float, 3> home = {
        0.16f, profile == 1 ? -0.31f : 0.31f, -0.25f};
      std::array<float, 3> input{};
      for (int axis = 0; axis < SIZE_WAIST; ++axis) {
        input[axis] = home[axis] / static_cast<float>(direction[axis]);
        if (!passive) {
          input[axis] /= static_cast<float>(sign[axis]);
        }
      }
      // hold 和被动保持须逐位保留合法 home，不能在零位边界把 pitch 裁成零。
      passed = check_output(input, home, passive, false, {true, true, true}) && passed;
      for (int held_axis = 0; held_axis < SIZE_WAIST; ++held_axis) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::array<float, 3> expected = {nan, nan, nan};
        std::array<bool, 3> forced = {false, false, false};
        expected[held_axis] = home[held_axis];
        forced[held_axis] = true;
        passed = check_output(input, expected, passive, false, forced) && passed;
      }
    }
  }
  return passed;
}

// 主动模式只关闭 Waist1 时，手臂使能帧中的无效头显姿态不能让非零的
// /body_state 腰部反馈经过输出符号再次变成 Waist2/3 指令。
bool activeWaistHeightHoldDoesNotUnmaskOrientation(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  sensor_msgs::msg::JointState joint_state;
  bool received = false;
  const auto subscription = driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd", 1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      joint_state = *msg;
      received = true;
    });

  MQ02_Ros::TargetPoseSnapshot snapshot;
  snapshot.arm_pose_valid = {{true, true}};
  snapshot.waist_height_valid = false;
  snapshot.waist_orientation_valid = false;
  const Eigen::VectorXf left = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
  const Eigen::VectorXf right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
  constexpr float kResetHeight = 0.16f;
  constexpr float kFeedbackYaw = -0.319618f;

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline && !received) {
    ik_node->publish_target_joint_cmd(
      snapshot, kResetHeight, 0.0f, kFeedbackYaw, left, right,
      1.0f, 1.0f, true, true,
      /*force_waist_valid=*/{true, false, false});
    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  bool passed = expect(received && joint_state.position.size() == 21,
      "Expected active waist hold frame to publish 21 positions");
  if (!received || joint_state.position.size() != 21) {
    return false;
  }
  passed = expectNear(static_cast<float>(joint_state.position[0]), kResetHeight,
      "Disabled Waist1 should publish reset height") && passed;
  passed = expectNaN(joint_state.position[1],
      "Missing waist orientation must leave enabled Waist2 uncovered") && passed;
  passed = expectNaN(joint_state.position[2],
      "Missing waist orientation must not publish sign-flipped feedback to Waist3") && passed;
  passed = expectNear(static_cast<float>(joint_state.position[3]), 0.0f,
      "Valid arm command must remain publishable") && passed;

  // 各轴 hold 掩码不可互相放行；Waist3 的输出符号为负，正好覆盖原故障路径。
  received = false;
  const auto waist3_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < waist3_deadline && !received) {
    ik_node->publish_target_joint_cmd(
      snapshot, kResetHeight, 0.0f, kFeedbackYaw, left, right,
      1.0f, 1.0f, true, true,
      /*force_waist_valid=*/{false, false, true});
    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  passed = expect(received && joint_state.position.size() == 21,
      "Expected Waist3-only hold frame") && passed;
  if (!received || joint_state.position.size() != 21) {
    return false;
  }
  passed = expectNaN(joint_state.position[0], "Waist3 hold must not unmask Waist1") && passed;
  passed = expectNaN(joint_state.position[1], "Waist3 hold must not unmask Waist2") && passed;
  passed = expectNear(static_cast<float>(joint_state.position[2]), -kFeedbackYaw,
      "Waist3 hold should retain the configured output sign") && passed;

  snapshot.waist_orientation_valid = true;
  received = false;
  const auto active_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < active_deadline && !received) {
    ik_node->publish_target_joint_cmd(
      snapshot, kResetHeight, 0.25f, kFeedbackYaw, left, right,
      1.0f, 1.0f, true, true,
      /*force_waist_valid=*/{true, false, false});
    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  passed = expect(received && joint_state.position.size() == 21,
      "Expected valid operator orientation frame") && passed;
  if (!received || joint_state.position.size() != 21) {
    return false;
  }
  passed = expectNear(static_cast<float>(joint_state.position[0]), kResetHeight,
      "Waist1 hold should remain at reset height") && passed;
  passed = expectNear(static_cast<float>(joint_state.position[1]), -0.25f,
      "Valid operator orientation should command Waist2") && passed;
  passed = expectNear(static_cast<float>(joint_state.position[2]), -kFeedbackYaw,
      "Valid operator orientation should command Waist3 with output sign") && passed;
  return passed;
}

// 混合模式只强制被动角轴有效，不能把缺失的主动高度变成反馈或旧指令。
// 同时验证高度恢复后可独立发布，不依赖 orientation 的有效性。
bool mixedWaistKeepsActiveHeightValidity(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  sensor_msgs::msg::JointState command;
  bool received = false;
  const auto subscription = driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd", 1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      command = *msg;
      received = true;
    });
  const Eigen::VectorXf joints = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
  bool passed = true;
  for (bool height_valid : {false, true}) {
    MQ02_Ros::TargetPoseSnapshot snapshot;
    snapshot.waist_height_valid = height_valid;
    snapshot.waist_orientation_valid = false;
    received = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!received && std::chrono::steady_clock::now() < deadline) {
      ik_node->publish_target_joint_cmd(
        snapshot, 0.23f, 0.04f, 0.05f, joints, joints,
        1.0f, 1.0f, false, false, {false, true, true});
      rclcpp::spin_some(ik_node);
      rclcpp::spin_some(driver_node);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!expect(received && command.position.size() == 21, "Expected mixed waist command")) {
      return false;
    }
    passed = (height_valid
      ? expectNear(command.position[0], 0.23f, "Active height must remain independently publishable")
      : expectNaN(command.position[0], "Passive angular gates must not unmask absent height")) && passed;
    passed = expectNear(command.position[1], -0.04f, "Passive pitch must still publish") && passed;
    passed = expectNear(command.position[2], -0.05f, "Passive yaw must retain output sign") && passed;
    passed = expectNaN(command.position[3], "Mixed waist must not unmask uncovered arm") && passed;
  }
  return passed;
}

// 被动腰部 held arm 没有本帧 /target_pose，但必须发布补偿关节角；主动模式默认掩码
// 仍保持 false，只有调用方显式放行的 held 侧可以越过 target_pose 有效位。
bool forcedArmValidPublishesHeldArmCompensation(
  const std::shared_ptr<MQ02_Ros> & ik_node,
  const std::shared_ptr<rclcpp::Node> & driver_node)
{
  sensor_msgs::msg::JointState joint_state;
  bool received = false;
  const auto subscription = driver_node->create_subscription<sensor_msgs::msg::JointState>(
    "/ros_wrapper_gripper_test/ik_joint_cmd", 1,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg) {
      joint_state = *msg;
      received = true;
    });

  MQ02_Ros::TargetPoseSnapshot snapshot;
  snapshot.arm_pose_valid = {{false, true}};
  Eigen::VectorXf left(SIZE_LEFT_ARM);
  left << 0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f;
  Eigen::VectorXf right(SIZE_RIGHT_ARM);
  right << -0.11f, -0.12f, -0.13f, -0.14f, -0.15f, -0.16f, -0.17f;

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline && !received) {
    ik_node->publish_target_joint_cmd(
      snapshot, 0.16f, 0.0f, 0.0f, left, right,
      1.0f, 1.0f, true, true,
      /*force_waist_valid=*/{false, false, false},
      /*force_arm_valid=*/{true, false});
    rclcpp::spin_some(ik_node);
    rclcpp::spin_some(driver_node);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  bool passed = expect(received && joint_state.position.size() == 21,
      "Expected held-arm compensation frame to publish 21 positions");
  if (!received || joint_state.position.size() != 21) {
    return false;
  }
  for (int i = 0; i < SIZE_LEFT_ARM; ++i) {
    passed = expectNear(static_cast<float>(joint_state.position[3 + i]), left(i),
        "Explicitly held left arm must publish compensation command") && passed;
    passed = expectNear(static_cast<float>(joint_state.position[10 + i]), right(i),
        "Operator-enabled right arm must keep publishing its command") && passed;
  }
  return passed;
}

// 独立话题隔离旧用例；所有观测均经过真实 ROS 消息边界。
class HeadCommandFixture {
public:
  explicit HeadCommandFixture(const YAML::Node & config, bool model_input = false)
  {
    static int next_id = 0;
    const std::string suffix = std::to_string(next_id++);
    const std::string prefix = "/head_compensation_test_" + suffix;
    ik = std::make_shared<MQ02_Ros>("head_compensation_ik_" + suffix, waistDescription(config), config,
      std::vector<std::string>{prefix + "/pose"},
      std::vector<std::string>{prefix + "/gripper"}, prefix + "/feedback",
      prefix + "/command", prefix + "/trajectory", prefix + "/result", 0.0f,
      model_input);
    driver = std::make_shared<rclcpp::Node>("head_compensation_driver_" + suffix);
    feedback_publisher = driver->create_publisher<sensor_msgs::msg::JointState>(
      prefix + "/feedback", rclcpp::QoS(1).best_effort());
    pose_publisher = driver->create_publisher<geometry_msgs::msg::PoseArray>(
      prefix + "/pose", rclcpp::QoS(1).best_effort());
    command_subscription_ = driver->create_subscription<sensor_msgs::msg::JointState>(
      prefix + "/command", 1, [this](sensor_msgs::msg::JointState::SharedPtr msg) {
        command = *msg;
        ++command_count;
      });
    trajectory_subscription_ = driver->create_subscription<trajectory_msgs::msg::JointTrajectory>(
      prefix + "/trajectory", 1, [this](trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
        trajectory = *msg;
        ++trajectory_count_;
      });
  }

  // 与旧幂等补偿用例不同，跟随状态每帧只提交一次；先等 DDS 发现，再发布
  // 一次并等待同时间戳输出，避免重试旧快照推进切换计时或速度历史。
  bool publishOnce(const std::function<bool()> & publish, bool model = false)
  {
    const auto discovery_deadline = std::chrono::steady_clock::now() +
      std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < discovery_deadline &&
        (command_subscription_->get_publisher_count() == 0 ||
          trajectory_subscription_->get_publisher_count() == 0 ||
          (model && model_subscription_->get_publisher_count() == 0))) {
      spin();
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    spin();
    const auto previous = model ? model_trajectory_count : trajectory_count_;
    const auto previous_commands = command_count;
    if (!expect(publish(), "Head target publication unexpectedly rejected")) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline) {
      spin();
      if (model && model_trajectory_count > previous) return true;
      if (!model && command_count > previous_commands && trajectory_count_ > previous &&
          command.header.stamp == trajectory.header.stamp) {
        return expectEquivalentMessages();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return expect(false, "Single head target publication was not received");
  }

  // 接收原始 EE 姿态并一次性取得同帧快照，所有时间由真实回调赋值。
  bool receive(const geometry_msgs::msg::PoseArray & message,
    MQ02_Ros::TargetPoseSnapshot & snapshot,
    const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr & publisher = {})
  {
    return waitForTargetSnapshot(ik, driver,
      publisher ? publisher : pose_publisher, message, snapshot);
  }

  void observeModel()
  {
    model_subscription_ = driver->create_subscription<trajectory_msgs::msg::JointTrajectory>(
      "/model/ik_joint_trajectory_cmd", 1,
      [this](trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
        model_trajectory = *msg;
        ++model_trajectory_count;
      });
  }

  // 反馈与发布分离：发送者可提供不完整腰臂帧；等待两类输出的同一时间戳，
  // 避免把上一轮 DDS 消息误认为本轮。超时返回失败，不直接读取私有缓存。
  bool exchange(const sensor_msgs::msg::JointState * feedback,
    const std::function<bool(const sensor_msgs::msg::JointState &)> & ready,
    const std::function<void()> & publish = {})
  {
    spin();
    const auto start_count = command_count;
    const auto start_trajectory_count = trajectory_count_;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline) {
      if (feedback != nullptr) {
        feedback_publisher->publish(*feedback);
      }
      spin();
      if (publish) {
        publish();
      } else {
        ik->publish_gripper_cmd(0.23f, 0.37f);
      }
      spin();
      if (command_count > start_count && trajectory_count_ > start_trajectory_count &&
          command.header.stamp == trajectory.header.stamp && ready(command)) {
        return expectEquivalentMessages();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return expect(false, "Timed out waiting for expected head command on both topics");
  }

  // 有效头关节需要零速度/力矩；对应腰指令无效时三种字段一起置 NaN。
  bool exchangeHead(const sensor_msgs::msg::JointState * feedback, double pitch, double yaw,
    const std::function<void()> & publish = {})
  {
    const auto matches = [](double actual, double expected) {
      return std::isnan(expected) ? std::isnan(actual) : nearlyEqual(actual, expected);
    };
    const bool received = exchange(feedback, [&](const auto & msg) {
      return msg.position.size() == 21 && matches(msg.position[19], pitch) &&
        matches(msg.position[20], yaw);
    }, publish);
    if (!received) {
      return false;
    }
    bool passed = expect(command.name[19] == "Head1_Joint" &&
      command.name[20] == "Head2_Joint", "Expected appended Head1/Head2 names");
    for (std::size_t i = 19; i < 21; ++i) {
      const double expected = std::isnan(command.position[i])
        ? std::numeric_limits<double>::quiet_NaN() : 0.0;
      passed = expect(matches(command.velocity[i], expected) &&
        matches(command.effort[i], expected), "Head velocity/effort validity mismatch") && passed;
    }
    return passed;
  }

  void spin()
  {
    rclcpp::spin_some(ik);
    rclcpp::spin_some(driver);
  }

  std::shared_ptr<MQ02_Ros> ik;
  std::shared_ptr<rclcpp::Node> driver;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr feedback_publisher;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr pose_publisher;
  sensor_msgs::msg::JointState command;
  trajectory_msgs::msg::JointTrajectory trajectory;
  std::size_t command_count = 0;
  trajectory_msgs::msg::JointTrajectory model_trajectory;
  std::size_t model_trajectory_count = 0;

private:
  // 两种输出必须等长、同名、逐字段一致，旧 19 槽的检查仍由原有用例覆盖。
  bool expectEquivalentMessages()
  {
    const auto count = command.name.size();
    if (!expect(command.position.size() == count && command.velocity.size() == count &&
        command.effort.size() == count && trajectory.points.size() == 1,
        "Expected complete, same-length command fields")) {
      return false;
    }
    return expect(trajectory.joint_names == command.name, "Head trajectory names differ") &&
      expectVectorNear(trajectory.points[0].positions, command.position,
        "Head trajectory positions differ") &&
      expectVectorNear(trajectory.points[0].velocities, command.velocity,
        "Head trajectory velocities differ") &&
      expectVectorNear(trajectory.points[0].effort, command.effort,
        "Head trajectory efforts differ");
  }

  std::size_t trajectory_count_ = 0;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr command_subscription_;
  rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr trajectory_subscription_;
  rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr model_subscription_;
};

// 配置从所选 general 段读取开关，共享限位与型号目录名无关；非法输入必须抛错，
// 不能落入旧 general_config 的异常回退后静默关闭功能。
bool headCompensationConfigurationIsStrict()
{
  bool passed = true;
  const auto rejects = [](const std::function<void()> & load) {
    try {
      load();
    } catch (const std::exception &) {
      return true;
    }
    return false;
  };
  YAML::Node config = YAML::Clone(unifiedConfig());
  config["general_config"]["enable_head_compensation"] = true;
  config["auto_general_config"]["enable_head_compensation"] = false;
  passed = expect(loadGeneralConfig(config["general_config"]).enable_head_compensation &&
    !loadGeneralConfig(config["auto_general_config"]).enable_head_compensation,
    "Expected independent selected general/auto head switches") && passed;
  config["general_config"].remove("enable_head_compensation");
  passed = expect(!loadGeneralConfig(config["general_config"]).enable_head_compensation,
    "Missing head switch must default false") && passed;
  for (const char * value : {"banana", "[true]", "{enabled: true}", "null"}) {
    config["general_config"]["enable_head_compensation"] = YAML::Load(value);
    passed = expect(rejects([&] { loadGeneralConfig(config["general_config"]); }),
      "Malformed head switch must throw") && passed;
  }

  config.remove("head_control");
  passed = expect(rejects([&] { loadHeadCompensationConfig(config, true); }),
    "Enabled compensation must require shared head limits") && passed;
  const auto defaults = loadHeadCompensationConfig(config, false);
  passed = expectNear(defaults.joint_lower_bound[0], -0.5f,
    "Absent optional head limits should retain default pitch lower limit") && passed;
  config["head_control"] = YAML::Load(
    "{joint_lower_bound: [-0.2, -0.3], joint_upper_bound: [0.25, 0.35]}");
  const auto limits = loadHeadCompensationConfig(config, true);
  passed = expectNear(limits.joint_lower_bound[1], -0.3f,
    "Expected configured head lower limit") && passed;
  passed = expectNear(limits.joint_upper_bound[0], 0.25f,
    "Expected configured head upper limit") && passed;
  for (const char * invalid : {
      "null", "[]", "{}", "{joint_lower_bound: [-0.2, -0.3]}",
      "{joint_lower_bound: [-0.2], joint_upper_bound: [0.2, 0.3]}",
      "{joint_lower_bound: [-0.2, -0.3], joint_upper_bound: [0.2, 0.3, 0.4]}",
      "{joint_lower_bound: [.nan, -0.3], joint_upper_bound: [0.2, 0.3]}",
      "{joint_lower_bound: [-0.2, -0.3], joint_upper_bound: [0.2, .inf]}",
      "{joint_lower_bound: [0.4, -0.3], joint_upper_bound: [0.2, 0.3]}",
      "{joint_lower_bound: [0.1, -0.3], joint_upper_bound: [0.2, 0.3]}"}) {
    config["head_control"] = YAML::Load(invalid);
    for (bool required : {false, true}) {
      passed = expect(rejects([&] { loadHeadCompensationConfig(config, required); }),
        "Malformed shared head limits must throw even when disabled") && passed;
    }
  }
  for (const char * key : {"pitch_base_position", "yaw_base_position"}) {
    config["head_control"] = YAML::Load(
      "{joint_lower_bound: [-0.2, -0.3], joint_upper_bound: [0.25, 0.35]}");
    const auto zero_bases = loadHeadCompensationConfig(config, true);
    passed = expectNear(zero_bases.pitch_base_position, 0.0f,
      "Old config must default pitch base to zero") && passed;
    passed = expectNear(zero_bases.yaw_base_position, 0.0f,
      "Old config must default yaw base to zero") && passed;
    config["head_control"][key] = -0.1f;
    const auto bases = loadHeadCompensationConfig(config, true);
    passed = expectNear(key == std::string("pitch_base_position")
      ? bases.pitch_base_position : bases.yaw_base_position, -0.1f,
      "Explicit base must load independently") && passed;
    for (const char * invalid : {".nan", ".inf", "-.inf", "banana", "[0]", "{}",
        "null", "true", "-0.31", "0.36"}) {
      config["head_control"][key] = YAML::Load(invalid);
      for (bool required : {false, true}) {
        passed = expect(rejects([&] { loadHeadCompensationConfig(config, required); }),
          "Malformed/nonfinite/out-of-bounds base must throw even when disabled") && passed;
      }
    }
    for (float boundary : {key == std::string("pitch_base_position") ? -0.2f : -0.3f,
        key == std::string("pitch_base_position") ? 0.25f : 0.35f}) {
      config["head_control"][key] = boundary;
      passed = expect(!rejects([&] { loadHeadCompensationConfig(config, true); }),
        "Base exactly on a joint bound must be accepted") && passed;
    }
  }
  // 旧部署配置仍可单独加载；共享段迁移后不能同时存在两套约束来源。
  YAML::Node legacy;
  legacy["head_compensation"] = YAML::Load(
    "{joint_lower_bound: [-0.2, -0.3], joint_upper_bound: [0.25, 0.35]}");
  passed = expectNear(loadHeadControlConfig(legacy, true).joint_upper_bound[1],
    0.35f, "Legacy-only head limits must remain loadable") && passed;
  legacy["head_control"] = YAML::Clone(legacy["head_compensation"]);
  passed = expect(rejects([&] { loadHeadControlConfig(legacy, false); }),
    "New and legacy shared head limits must not coexist") && passed;
  return passed;
}

// 使用真实发布消息验证最终腰部符号、偏置、独立掩码和所有发布路径的公共出口。
// 反馈刻意与指令不同；不可通过继续使用 body_state 或发布前腰角满足预期。
bool headCompensationUsesFinalWaistCommands(const char * version)
{
    YAML::Node config = loadHotelConfig(std::string(PROJECT_SOURCE_DIR) +
        "/config/" + version + "/analytic_ik_service_node.yaml");
    config["head_control"] = YAML::Load(
        "{joint_lower_bound: [-0.25, -0.35], joint_upper_bound: [0.30, 0.40]}");
    HeadCommandFixture fixture(config);
    auto limits = loadHeadCompensationConfig(config, true);
    float pitch = -0.1f;
    float yaw = 0.2f;
    const auto publish_direct = [&] {
        fixture.ik->publish_joint_cmd(0.16f, pitch, yaw,
            Eigen::VectorXf::Constant(7, 0.2f), Eigen::VectorXf::Constant(7, 0.4f),
            0.23f, 0.37f, true, true);
    };
    fixture.ik->configureHeadCompensation(false, limits);
    if (!fixture.exchangeHead(nullptr, 0.0, 0.0, publish_direct)) {
        return false;
    }
    const auto original_names = fixture.command.name;
    const auto original_body = std::vector<double>(fixture.command.position.begin(),
        fixture.command.position.begin() + 19);
    fixture.ik->configureHeadCompensation(true, limits);
    bool passed = fixture.exchangeHead(nullptr, 0.1, 0.2, publish_direct);
    passed = expect(fixture.command.name == original_names,
        "Head compensation must keep existing command names") && passed;
    passed = expectVectorNear(std::vector<double>(fixture.command.position.begin(),
        fixture.command.position.begin() + 19), original_body,
        "Head compensation must not alter the first 19 positions") && passed;
    passed = expectNear(static_cast<float>(fixture.command.position[2]), -0.2f,
        "Head yaw must use the final waist output sign") && passed;

    sensor_msgs::msg::JointState feedback;
    feedback.name = {"Waist3_Joint", "Waist2_Joint"};
    feedback.position = {0.4, 0.3};
    passed = fixture.exchangeHead(&feedback, 0.1, 0.2, publish_direct) && passed;
    MQ02_Ros::BodyStateSnapshot body;
    passed = expect(!fixture.ik->getBodyStateSnapshot(body),
        "Partial feedback must not make the original body snapshot valid") && passed;

    // 基准从 YAML 加载到实际输出；零腰位与非零腰位均验证。
    config["head_control"]["pitch_base_position"] = 0.08f;
    config["head_control"]["yaw_base_position"] = -0.06f;
    limits = loadHeadCompensationConfig(config, true);
    fixture.ik->configureHeadCompensation(true, limits);
    passed = fixture.exchangeHead(&feedback, 0.18, 0.14, publish_direct) && passed;
    pitch = 0.0f;
    yaw = 0.0f;
    passed = fixture.exchangeHead(nullptr, 0.08, -0.06, publish_direct) && passed;

    // 基准须先叠加，再裁剪；非对称区间锁定上下界顺序。
    pitch = -1.0f;
    yaw = 1.0f;
    passed = fixture.exchangeHead(nullptr, 0.30, 0.40, publish_direct) && passed;
    pitch = 1.0f;
    yaw = -1.0f;
    passed = fixture.exchangeHead(nullptr, -0.25, -0.35, publish_direct) && passed;
    pitch = -0.25f;
    yaw = 0.38f;
    passed = fixture.exchangeHead(nullptr, 0.30, 0.32, publish_direct) && passed;

    // 正常目标发布经过 direction 和 output_sign；失败手臂不得影响有效腰/头。
    MQ02_Ros::TargetPoseSnapshot snapshot;
    snapshot.waist_orientation_valid = true;
    snapshot.arm_pose_valid = {{true, true}};
    std::array<bool, SIZE_WAIST> force_waist = {{false, false, false}};
    const auto publish_target = [&] {
        fixture.ik->publish_target_joint_cmd(snapshot, 0.16f, 0.12f, 0.18f,
            Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7),
            0.23f, 0.37f, false, false, force_waist);
    };
    passed = fixture.exchangeHead(&feedback, 0.20, 0.12, publish_target) && passed;
    passed = expectNear(static_cast<float>(fixture.command.position[1]), -0.12f,
        "Head pitch must use waist direction already applied by target publication") && passed;
    passed = expectNear(static_cast<float>(fixture.command.position[2]), -0.18f,
        "Head yaw must use output_sign already applied by target publication") && passed;
    passed = expectVectorAllNaN(std::vector<double>(fixture.command.position.begin() + 3,
        fixture.command.position.begin() + 17), 14,
        "Failed arms must remain masked with valid head targets") && passed;

    const double nan = std::numeric_limits<double>::quiet_NaN();
    snapshot.waist_orientation_valid = false;
    force_waist = {{false, true, false}};
    passed = fixture.exchangeHead(&feedback, 0.20, nan, publish_target) && passed;
    force_waist = {{false, false, true}};
    passed = fixture.exchangeHead(&feedback, nan, 0.12, publish_target) && passed;
    force_waist = {{true, false, false}};
    passed = fixture.exchangeHead(&feedback, nan, nan, publish_target) && passed;
    passed = fixture.exchangeHead(&feedback, nan, nan) && passed;
    passed = expectVectorAllNaN(std::vector<double>(fixture.command.position.begin(),
        fixture.command.position.begin() + 17), 17,
        "Gripper-only publication must keep all waist/arm fields masked") && passed;

    // 非有限腰指令逐轴保持；随后有限新指令立即恢复，不复用旧命令。
    pitch = std::numeric_limits<float>::quiet_NaN();
    yaw = 0.2f;
    passed = fixture.exchangeHead(nullptr, nan, 0.14, publish_direct) && passed;
    pitch = -0.1f;
    yaw = std::numeric_limits<float>::infinity();
    passed = fixture.exchangeHead(nullptr, 0.18, nan, publish_direct) && passed;
    pitch = -std::numeric_limits<float>::infinity();
    yaw = 0.2f;
    passed = fixture.exchangeHead(nullptr, nan, 0.14, publish_direct) && passed;
    pitch = -0.1f;
    passed = fixture.exchangeHead(nullptr, 0.18, 0.14, publish_direct) && passed;

    // reset/qpos 共用直接发布出口，按每帧腰插值目标计算，不能跳到最终基准。
    pitch = -0.05f;
    yaw = 0.1f;
    passed = fixture.exchangeHead(nullptr, 0.13, 0.04, publish_direct) && passed;
    pitch = 0.0f;
    yaw = 0.0f;
    passed = fixture.exchangeHead(nullptr, 0.08, -0.06, publish_direct) && passed;

    // 完整/坏/陈旧反馈均不改变有效指令补偿，原 body_state 校验仍生效。
    feedback.name = whole_body::actuatedBodyJointNames();
    feedback.position.assign(17, 0.0);
    passed = fixture.exchangeHead(&feedback, 0.08, -0.06, publish_direct) && passed;
    passed = expect(fixture.ik->getBodyStateSnapshot(body),
        "Complete feedback must remain accepted") && passed;
    feedback.position.pop_back();
    passed = fixture.exchangeHead(&feedback, 0.08, -0.06, publish_direct) && passed;
    passed = expect(!fixture.ik->getBodyStateSnapshot(body),
        "Malformed feedback must still invalidate body snapshot") && passed;
    const auto previous_sequence = body.sequence;
    const auto previous_received_at = body.received_at;
    passed = expect(fixture.ik->getBodyStateSnapshot(body, false) &&
                    !body.latest_message_valid && body.sequence == previous_sequence &&
                    body.received_at == previous_received_at,
        "Ordinary IK fallback must retain old frame age and invalid latest-message status") && passed;
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    passed = fixture.exchangeHead(nullptr, 0.08, -0.06, publish_direct) && passed;

    // 非零基准也不改变“关闭发零”；非法程序配置不得覆盖已安装的有效配置。
    auto invalid_limits = limits;
    invalid_limits.pitch_base_position = 1.0f;
    bool rejected = false;
    try {
        fixture.ik->configureHeadCompensation(false, invalid_limits);
    } catch (const std::exception &) {
        rejected = true;
    }
    passed = expect(rejected, "Out-of-bounds base must reject configuration") && passed;
    passed = fixture.exchangeHead(nullptr, 0.08, -0.06, publish_direct) && passed;
    fixture.ik->configureHeadCompensation(false, limits);
    passed = fixture.exchangeHead(&feedback, nan, nan) && passed;
    fixture.ik->configureHeadCompensation(true, limits);
    fixture.spin();
    const auto before = fixture.command_count;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    while (std::chrono::steady_clock::now() < deadline) {
        fixture.feedback_publisher->publish(feedback);
        fixture.spin();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    passed = expect(fixture.command_count == before,
        "Feedback alone must not trigger an extra head/body command") && passed;
    return passed;
}

// 双功能关闭保留物流原有布局；开启补偿后追加头槽，yaw 必须取 Waist1，
// 不得误取与酒店同索引的 Waist3/roll。
bool rotationWaistRetainsOriginalCommandShape()
{
  const YAML::Node config = loadHotelConfig(std::string(PROJECT_SOURCE_DIR) +
    "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
  HeadCommandFixture fixture(config);
  HeadControlConfig limits;
  fixture.ik->configureHeadCompensation(false, limits);
  bool passed = fixture.exchange(nullptr, [](const auto & msg) {
    return msg.name.size() == 19;
  });
  passed = expect(fixture.command.name == whole_body::canonicalBodyJointNames(),
    "Disabled rotation head functions must retain original names") && passed;
  passed = expectVectorAllNaN(fixture.command.velocity, 19,
    "Rotation velocities must remain unspecified") && passed;
  passed = expectVectorAllNaN(fixture.command.effort, 19,
    "Rotation efforts must remain unspecified") && passed;
  fixture.ik->configureHeadCompensation(true, limits);
  passed = fixture.exchangeHead(nullptr, 0.12, -0.20, [&] {
    fixture.ik->publish_joint_cmd(0.20f, -0.12f, 0.30f,
      Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7),
      0.23f, 0.37f, true, true);
  }) && passed;
  fixture.ik->configureHeadCompensation(false, limits);
  passed = fixture.exchange(nullptr, [](const auto & msg) {
    return msg.name.size() == 19;
  }) && passed;
  return passed;
}

// 同一只有效手在中心边界附近反复穿越时，真实双话题输出必须保持当前区域角度。
// 使用快照接收时间推进确认窗口，DDS 等待不参与 200 ms 的防抖判定。
bool headFollowZonesRejectBoundaryChatter()
{
  HeadCommandFixture fixture(unifiedConfig());
  HeadControlConfig control;
  HeadFollowHandConfig following;
  following.negative_y_yaw_position = -0.325;
  following.positive_y_yaw_position = 0.325;
  following.yaw_max_velocity = 1000000.0;
  fixture.ik->configureHeadControl(false, true, control, following);
  auto message = makeTargetPoseMessage();
  message.poses[1].position.x = std::numeric_limits<double>::quiet_NaN();
  const auto origin = std::chrono::steady_clock::now();
  MQ02_Ros::TargetPoseSnapshot snapshot;
  const auto frame = [&](int elapsed_ms, double y) {
    message.poses[0].position.y = y;
    if (!fixture.receive(message, snapshot)) return false;
    snapshot.received_at = origin + std::chrono::milliseconds(elapsed_ms);
    snapshot.resync_required = false;
    return fixture.publishOnce([&] {
      return fixture.ik->publish_target_joint_cmd(snapshot, 0.16f, 0.0f, 0.0f,
        Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7), 1.0f, 1.0f,
        true, true, {{true, true, true}});
    });
  };
  bool passed = true;
  for (int elapsed_ms = 0; elapsed_ms <= 400; elapsed_ms += 20) {
    if (!frame(elapsed_ms, elapsed_ms % 40 == 0 ? 0.14 : 0.16)) return false;
    passed = expectNear(fixture.command.position[20], 0.0f,
      "Same-hand boundary chatter must not move the center yaw target") && passed;
  }
  if (!frame(420, 0.20) || !frame(619, 0.20)) return false;
  passed = expectNear(fixture.command.position[20], 0.0f,
    "A new zone must remain pending for its full confirmation window") && passed;
  if (!frame(620, 0.20)) return false;
  passed = expectNear(fixture.command.position[20], 0.325f,
    "Confirmed positive region must use its configured yaw position") && passed;
  // 返回需越过 0.15-0.03；只在名义边界两侧摆动不能反复切回中心区域。
  for (int elapsed_ms = 640; elapsed_ms <= 1040; elapsed_ms += 20) {
    if (!frame(elapsed_ms, elapsed_ms % 40 == 0 ? 0.14 : 0.16)) return false;
    passed = expectNear(fixture.command.position[20], 0.325f,
      "Confirmed positive region must survive return-boundary chatter") && passed;
  }
  if (!frame(1060, 0.10) || !frame(1259, 0.10)) return false;
  passed = expectNear(fixture.command.position[20], 0.325f,
    "Return to center also requires continuous confirmation") && passed;
  if (!frame(1260, 0.10)) return false;
  return expectNear(fixture.command.position[20], 0.0f,
    "Confirmed return crossing must restore the center yaw target") && passed;
}

// 原始 EE 缓存经过真实接收，跟随输出经过真实双话题发布；旋转末端偏置、
// held 掩码、失败试发和夹爪事件均不能偷偷替换兴趣点或推进跟随历史。
bool headFollowUsesRawOperatorTargetsAndHolds(const char * version)
{
  YAML::Node config = loadHotelConfig(std::string(PROJECT_SOURCE_DIR) +
    "/config/" + version + "/analytic_ik_service_node.yaml");
  config["left_arm"]["target_pose_link8_T_ee"] = YAML::Load(
    "[[1,0,0,0.25],[0,1,0,0],[0,0,1,0],[0,0,0,1]]");
  HeadCommandFixture fixture(config);
  HeadControlConfig control;
  control.pitch_base_position = 0.04f;
  // 非零零位、非对称限位和独立区域目标防止恢复中点推导或重复叠加零位。
  control.yaw_base_position = 0.10f;
  control.joint_lower_bound[1] = -0.60f;
  control.joint_upper_bound[1] = 0.80f;
  HeadFollowHandConfig following;
  following.negative_y_yaw_position = -0.38;
  following.positive_y_yaw_position = 0.56;
  // 本用例检查坐标与事件集成；确定性速率、切换边界由独立状态机单测负责。
  following.yaw_max_velocity = 1000000.0;
  fixture.ik->configureHeadControl(true, true, control, following);
  auto message = makeTargetPoseMessage();
  message.poses[0].position.y = 0.30;
  message.poses[1].position.x = std::numeric_limits<double>::quiet_NaN();
  MQ02_Ros::TargetPoseSnapshot snapshot;
  const auto origin = std::chrono::steady_clock::now();
  const auto receive_frame = [&](int elapsed_ms) {
    if (!fixture.receive(message, snapshot)) return false;
    snapshot.received_at = origin + std::chrono::milliseconds(elapsed_ms);
    snapshot.resync_required = false;
    return true;
  };
  if (!receive_frame(0)) return false;
  bool passed = expectNear(snapshot.raw_hand_positions[0].y(), 0.30f,
    "Raw hand cache must retain original EE Y") &&
    expect(snapshot.received_at.time_since_epoch().count() > 0,
      "Head snapshot must carry steady receive time");
  float pitch = 0.0f;
  float yaw = 0.0f;
  const bool rotation_waist = config["waist_shoulder"]["waist_type"].as<std::string>() ==
    "rotation";
  const auto publish = [&] {
    // 两款机型保持同一物理 yaw 夹具；物流 Waist1 不能接收酒店的升降高度。
    return fixture.ik->publish_target_joint_cmd(snapshot,
      rotation_waist ? yaw : 0.16f, pitch, rotation_waist ? 0.0f : yaw,
      Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7), 0.23f, 0.37f,
      true, true, {{true, true, true}}, {{false, true}});
  };
  passed = fixture.publishOnce(publish) && passed;
  passed = expectNear(fixture.command.position[20], 0.10f,
    "First follow frame must not obtain an unbounded slew allowance") && passed;
  if (!receive_frame(200)) return false;
  // force_arm_valid 放行 held 臂的关节输出，不代表该侧存在操作员兴趣点。
  snapshot.raw_hand_positions[1] = Eigen::Vector3f(0.0f, -10.0f, 0.0f);
  passed = fixture.publishOnce(publish) && passed;
  passed = expectNear(fixture.command.position[19], 0.04f,
    "Pitch base must be shared exactly once") && passed;
  passed = expectNear(fixture.command.position[20], 0.56f,
    "Held-arm force mask must not compete with valid operator hand") && passed;

  // 相同 EE 位置仅旋转手腕，解析腕点 Y 随偏置变化，头角必须保持一致。
  message.poses[0].orientation.z = std::sqrt(0.5);
  message.poses[0].orientation.w = std::sqrt(0.5);
  if (!receive_frame(220)) return false;
  passed = expect(std::abs(snapshot.target_poses[0](1, 3) -
    snapshot.raw_hand_positions[0].y()) > 0.20f,
    "Rotated analytic wrist offset must differ from raw EE interest point") && passed;
  passed = fixture.publishOnce(publish) && passed;
  passed = expectNear(fixture.command.position[20], 0.56f,
    "Wrist rotation must not move the raw-EE head interest point") && passed;

  message.poses[0].position.x = std::numeric_limits<double>::quiet_NaN();
  if (!receive_frame(240)) return false;
  pitch = 0.2f;
  // 补偿后至少一侧区域目标越限，保留最终头部限位裁剪的发布回归。
  yaw = 0.5f;
  passed = fixture.publishOnce(publish) && passed;
  passed = expectNear(fixture.command.position[19], 0.04f,
    "No valid hands must freeze final pitch despite changed waist") && passed;
  passed = expectNear(fixture.command.position[20], 0.56f,
    "No valid hands must freeze final yaw despite changed waist") && passed;
  passed = fixture.publishOnce([&] {
    fixture.ik->publish_gripper_cmd(0.4f, 0.6f);
    return true;
  }) && passed;
  passed = expectNaN(fixture.command.position[19],
    "Gripper-only event must not command head pitch") && passed;
  passed = expectNaN(fixture.command.position[20],
    "Gripper-only event must not command head yaw") && passed;
  // 重发同一无效快照只验证历史保持，不授予新的时间或伪造新目标。
  passed = fixture.publishOnce(publish) && passed;
  passed = expectNear(fixture.command.position[20], 0.56f,
    "Gripper event must not overwrite retained head command") && passed;

  message.poses[0].position.x = 0.0;
  message.poses[0].position.y = -0.30;
  if (!receive_frame(260)) return false;
  const auto before = fixture.command_count;
  const bool rejected = !fixture.ik->publish_target_joint_cmd(snapshot,
    0.16f, pitch, yaw, Eigen::VectorXf::Zero(6), Eigen::VectorXf::Zero(7),
    0.23f, 0.37f, true, true, {{true, true, true}});
  fixture.spin();
  passed = expect(rejected && fixture.command_count == before,
    "Invalid arm dimensions must reject before publishing head history") && passed;
  // 之后同一帧恢复合法输入应正常发布，不能被失败试解当作已消费帧。
  passed = fixture.publishOnce(publish) && passed;
  // 酒店的 output_sign 会翻转 yaw；预期叠加必须使用该帧最终命令，
  // 不能把发布前 yaw 输入当成两款机型共用的物理腰指令。
  const float final_waist_yaw = fixture.command.position[rotation_waist ? 0 : 2];
  const float positive_compensated_yaw = std::clamp(0.56f - final_waist_yaw,
    -0.60f, 0.80f);
  const float negative_compensated_yaw = std::clamp(-0.38f - final_waist_yaw,
    -0.60f, 0.80f);
  passed = expectNear(fixture.command.position[20], positive_compensated_yaw,
    "Rejected trial must not consume compensation or start zone confirmation") && passed;
  if (!receive_frame(459) || !fixture.publishOnce(publish)) return false;
  passed = expectNear(fixture.command.position[20], positive_compensated_yaw,
    "Recovered target must start a fresh full zone confirmation window") && passed;
  if (!receive_frame(460) || !fixture.publishOnce(publish)) return false;
  passed = expectNear(fixture.command.position[20], negative_compensated_yaw,
    "Confirmed opposite region must include same-frame waist compensation and limits") && passed;
  return passed;
}

// 两个输入来源共享求解器但不能共享主导手、上次发布时间或头角历史。
// model 保持既有专用 trajectory 输出，不允许镜像成 auto 的 JointState。
bool headFollowSourcesAreIndependent()
{
  HeadCommandFixture fixture(unifiedConfig(), true);
  fixture.observeModel();
  auto model_pose = fixture.driver->create_publisher<geometry_msgs::msg::PoseArray>(
    "/model/target_pose", rclcpp::QoS(1).best_effort());
  HeadControlConfig control;
  HeadFollowHandConfig following;
  following.negative_y_yaw_position = -0.325;
  following.positive_y_yaw_position = 0.325;
  following.yaw_max_velocity = 1000000.0;
  fixture.ik->configureHeadControl(false, true, control, following);
  auto message = makeTargetPoseMessage();
  message.poses[0].position.y = 0.30;
  message.poses[1].position.x = std::numeric_limits<double>::quiet_NaN();
  MQ02_Ros::TargetPoseSnapshot snapshot;
  const auto origin = std::chrono::steady_clock::now();
  const auto receive_frame = [&](int elapsed_ms, bool model) {
    if (!fixture.receive(message, snapshot,
        model ? model_pose : fixture.pose_publisher)) return false;
    snapshot.received_at = origin + std::chrono::milliseconds(elapsed_ms);
    snapshot.resync_required = false;
    return true;
  };
  const auto publish = [&] {
    return fixture.ik->publish_target_joint_cmd(snapshot, 0.16f, 0.0f, 0.0f,
      Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7), 1.0f, 1.0f,
      true, true, {{true, true, true}});
  };
  if (!receive_frame(0, false) || !fixture.publishOnce(publish)) return false;
  if (!receive_frame(200, false) || !fixture.publishOnce(publish)) return false;
  bool passed = expectNear(fixture.command.position[20], 0.325f,
    "Auto source must reach its own positive interest point");
  const auto auto_count = fixture.command_count;
  message.poses[0].position.y = -0.30;
  if (!receive_frame(0, true) ||
      !expect(snapshot.from_model, "Model pose must preserve source") ||
      !fixture.publishOnce(publish, true)) return false;
  if (!expect(fixture.model_trajectory.points.size() == 1 &&
      fixture.model_trajectory.points[0].positions.size() == 21,
      "Enabled model head must append two trajectory slots")) return false;
  passed = expectNear(fixture.model_trajectory.points[0].positions[20], 0.0f,
    "First model frame must start from its own base and timing") && passed;
  if (!receive_frame(200, true) ||
      !fixture.publishOnce(publish, true)) return false;
  passed = expectNear(fixture.model_trajectory.points[0].positions[20], -0.325f,
    "Model head history must follow its own negative target") && passed;
  passed = expect(fixture.command_count == auto_count,
    "Model head publications must not mirror into auto JointState") && passed;
  message.poses[0].position.x = std::numeric_limits<double>::quiet_NaN();
  if (!receive_frame(220, false) || !fixture.publishOnce(publish)) return false;
  passed = expectNear(fixture.command.position[20], 0.325f,
    "Invalid auto hands must retain auto head rather than model head") && passed;
  return passed;
}

// 丢弃目标和关停接收都属于发布历史边界：两来源保留角度，但必须重新选手
// 并从零速率额度恢复，不能借用复位前已接近完成的切换确认。
bool headFollowResetBoundariesClearBothSources()
{
  HeadCommandFixture fixture(unifiedConfig(), true);
  fixture.observeModel();
  const auto model_pose = fixture.driver->create_publisher<geometry_msgs::msg::PoseArray>(
    "/model/target_pose", rclcpp::QoS(1).best_effort());
  HeadControlConfig control;
  HeadFollowHandConfig following;
  following.negative_y_yaw_position = -0.325;
  following.positive_y_yaw_position = 0.325;
  following.yaw_max_velocity = 1000000.0;
  bool passed = true;
  // Public reset boundaries affect both source histories. Snapshot arrival
  // times control both confirmation windows independently of DDS wait time.
  for (bool model : {false, true}) {
    for (bool reception_transition : {false, true}) {
      fixture.ik->configureHeadControl(false, true, control, following);
      const auto arrival_origin = std::chrono::steady_clock::now();
      auto message = makeTargetPoseMessage();
      message.poses[0].position.y = 0.30;
      MQ02_Ros::TargetPoseSnapshot snapshot;
      const auto publish_frame = [&](int elapsed_ms, double right_y) {
        message.poses[1].position.y = right_y;
        if (!fixture.receive(message, snapshot,
            model ? model_pose : fixture.pose_publisher)) return false;
        snapshot.received_at = arrival_origin + std::chrono::milliseconds(elapsed_ms);
        snapshot.resync_required = false;
        return fixture.publishOnce([&] {
          return fixture.ik->publish_target_joint_cmd(snapshot, 0.16f, 0.0f, 0.0f,
            Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7), 1.0f, 1.0f,
            true, true, {{true, true, true}});
        }, model);
      };
      const auto observed_yaw = [&] {
        return model ? fixture.model_trajectory.points[0].positions[20]
                     : fixture.command.position[20];
      };
      if (!publish_frame(0, -0.20)) return false;
      if (!publish_frame(200, -0.20) || !publish_frame(220, -0.40) ||
          !publish_frame(419, -0.40)) return false;
      passed = expectNear(observed_yaw(), 0.325f,
        "199ms target switch must still be pending before public reset") && passed;
      if (reception_transition) {
        fixture.ik->setTargetPoseReceptionEnabled(false);
        fixture.ik->setTargetPoseReceptionEnabled(true);
      } else {
        fixture.ik->discardTargetPose();
      }
      if (!publish_frame(420, -0.40)) return false;
      passed = expectNear(observed_yaw(), 0.325f,
        "Public discard/reception reset must preserve position and grant zero first-frame slew") && passed;
      // 恢复后先选择右手；右手回到中心再进入负侧，必须重新完整确认。
      // 再次进入负侧后两手 |Y| 差不足切换阈值，旧的左手选择会错误保持正角。
      if (!publish_frame(440, -0.10) || !publish_frame(460, -0.32) ||
          !publish_frame(659, -0.32)) return false;
      passed = expectNear(observed_yaw(), 0.325f,
        "A changed recovery zone must restart its own full confirmation") && passed;
      if (!publish_frame(660, -0.32)) return false;
      passed = expectNear(observed_yaw(), -0.325f,
        "Public reset must clear the old source selector and confirm the negative region") && passed;
    }
  }
  return passed;
}

// arm-base 输入只有经过同帧实测腰部的 body->shoulder 链后，才能与 body Y
// 工作区比较；输出腰目标刻意与反馈不同，不能拿发布目标代替当前参考。
bool headFollowArmBaseConsumesBodyPositions()
{
  const auto& config = unifiedConfig();
  HeadCommandFixture fixture(config);
  HeadControlConfig control;
  HeadFollowHandConfig following;
  following.negative_y_yaw_position = -0.325;
  following.positive_y_yaw_position = 0.325;
  following.yaw_max_velocity = 1000000.0;
  fixture.ik->configureHeadControl(false, true, control, following, 0.3, true);
  const std::array<float, SIZE_WAIST> feedback = {{0.16f, 0.10f, 0.20f}};
  float waist1 = feedback[0];
  float waist2 = feedback[1];
  float waist3 = feedback[2];
  Eigen::Matrix4f left_shoulder;
  Eigen::Matrix4f right_shoulder;
  Eigen::Matrix4f body_waist;
  WaistKinematic waist_model(config["waist_shoulder"],
    loadAnalyticIkShoulderOffset(config).joint2, loadAnalyticIkShoulderOffset(config).joint2);
  waist_model.forward(waist1, waist2, waist3,
    left_shoulder, right_shoulder, body_waist);
  const Eigen::Matrix4f body_arm_base = left_shoulder *
    WholeBodyKinematic::armBaseLinkToShoulderTransform(true);
  const Eigen::Vector4f body_point(0.40f, 0.30f, 0.65f, 1.0f);
  const Eigen::Vector4f arm_base_point = body_arm_base.inverse() * body_point;
  const std::array<Eigen::Vector3f, 2> body_positions = {
    body_point.head<3>(), Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN())};
  auto message = makeTargetPoseMessage();
  message.poses[0].position.x = arm_base_point.x();
  message.poses[0].position.y = arm_base_point.y();
  message.poses[0].position.z = arm_base_point.z();
  message.poses[1].position.x = std::numeric_limits<double>::quiet_NaN();
  MQ02_Ros::TargetPoseSnapshot snapshot;
  const auto publish = [&] {
    return fixture.ik->publish_target_joint_cmd(snapshot, 0.0f, 0.0f, 0.0f,
      Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7), 1.0f, 1.0f,
      true, true, {{true, true, true}}, {{false, false}}, &body_positions);
  };
  if (!fixture.receive(message, snapshot)) return false;
  const auto origin = snapshot.received_at;
  if (!fixture.publishOnce(publish) || !fixture.receive(message, snapshot)) return false;
  snapshot.received_at = origin + std::chrono::milliseconds(200);
  snapshot.resync_required = false;
  if (!fixture.publishOnce(publish)) return false;
  return expectNear(fixture.command.position[20], 0.325f,
    "Arm-base head interest must consume the Solver body-frame EE Y");
}

bool gripperWaitsForActivePoseStream(
    const std::shared_ptr<MQ02_Ros>& ik,
    const std::shared_ptr<rclcpp::Node>& driver,
    const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr& pose,
    const rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr& gripper)
{
    MQ02_Ros::TargetPoseSnapshot snapshot;
    bool ok = waitForTargetSnapshot(ik, driver, pose, makeTargetPoseMessage(), snapshot);
    gripper->publish(makeGripperMessage(0.37, 0.63));
    // Wait for DDS delivery without consuming the event. The next pose must
    // carry the deferred value rather than losing it to a gripper-only frame.
    for (int n = 0; n < 10; ++n) {
        rclcpp::spin_some(ik);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    Eigen::Vector2f values;
    bool source = false;
    ok = expect(!ik->takeTargetGripper(values, source),
        "Active pose stream must defer a cross-loop gripper event") && ok;
    ok = waitForTargetSnapshot(ik, driver, pose, makeTargetPoseMessage(), snapshot) && ok;
    ok = expectNear(snapshot.target_gripper[0], 0.37f,
        "Next pose must carry the deferred gripper") && ok;
    std::this_thread::sleep_for(std::chrono::milliseconds(45));
    ok = expect(!ik->takeTargetGripper(values, source),
        "Pose consumption must clear the merged gripper event") && ok;

    ok = waitForTargetSnapshot(ik, driver, pose, makeTargetPoseMessage(), snapshot) && ok;
    gripper->publish(makeGripperMessage(0.41, 0.59));
    for (int n = 0; n < 30; ++n) {
        rclcpp::spin_some(ik);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    ok = expect(ik->takeTargetGripper(values, source) && !source,
        "Stopped pose stream must release the pending gripper") && ok;
    ok = expectNear(values[0], 0.41f, "Released gripper retains latest value") && ok;
    return ok;
}

bool modelAndAutoAreIsolated(
    const std::shared_ptr<MQ02_Ros>& ik,
    const std::shared_ptr<rclcpp::Node>& driver,
    const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr& auto_pose,
    const rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr& auto_gripper)
{
    analytic_ik_service::InputExecutor receiver(*ik, ik->inputCallbackGroup());
    const auto qos = rclcpp::QoS(1).best_effort();
    auto model_pose = driver->create_publisher<geometry_msgs::msg::PoseArray>("/model/target_pose", qos);
    auto model_gripper = driver->create_publisher<std_msgs::msg::Float64MultiArray>("/model/target_gripper", qos);
    auto model_gripper_message = [](double left, double right) {
        std_msgs::msg::Float64MultiArray message;
        message.data = {left, right};
        return message;
    };
    int auto_count = 0, model_count = 0;
    trajectory_msgs::msg::JointTrajectory last_model;
    auto auto_sub = driver->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        "/ros_wrapper_gripper_test/ik_joint_trajectory_cmd", 10,
        [&](trajectory_msgs::msg::JointTrajectory::SharedPtr) { ++auto_count; });
    auto model_sub = driver->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        "/model/ik_joint_trajectory_cmd", 10,
        [&](trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
            ++model_count;
            last_model = *msg;
        });
    auto pump = [&]() {
        rclcpp::spin_some(ik);
        rclcpp::spin_some(driver);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    };
    for (int n = 0; n < 50; ++n) pump();
    Eigen::Vector2f values;
    bool source = false;
    while (ik->takeTargetGripper(values, source)) {}
    MQ02_Ros::TargetPoseSnapshot snapshot;
    while (ik->takeTargetPose(snapshot)) {}

    // Distinct gripper caches, including NaN retaining only its own source's value.
    auto_gripper->publish(makeGripperMessage(0.2, 0.3));
    model_gripper->publish(model_gripper_message(0.8, 0.9));
    for (int n = 0; n < 20; ++n) pump();
    bool seen_auto = false, seen_model = false, ok = true;
    while (ik->takeTargetGripper(values, source)) {
        seen_model |= source;
        seen_auto |= !source;
        ok = expectNear(values[0], source ? 0.8f : 0.2f, "source gripper cache") && ok;
    }
    ok = expect(seen_auto && seen_model, "Both gripper sources must remain pending") && ok;
    model_gripper->publish(model_gripper_message(NAN, 0.7));
    for (int n = 0; n < 20; ++n) pump();
    ok = expect(ik->takeTargetGripper(values, source) && source,
                "model gripper-only event retains source") && ok;
    ok = expectNear(values[0], 0.8f, "NaN must not borrow auto gripper") && ok;

    auto auto_msg = makeTargetPoseMessage();
    auto model_msg = auto_msg;
    auto_msg.header.stamp.sec = 111;
    auto_msg.header.stamp.nanosec = 111111111;
    model_msg.header.stamp.sec = 222;
    model_msg.header.stamp.nanosec = 222222222;
    MQ02_Ros::TargetPoseSnapshot model_snapshot;
    auto_msg.poses[2].position.z = 0.16;
    model_msg.poses[2].position.z = 0.25;
    auto_pose->publish(auto_msg);
    model_pose->publish(model_msg);
    for (int n = 0; n < 20; ++n) pump();
    seen_auto = seen_model = false;
    while (ik->takeTargetPose(snapshot)) {
        seen_model |= snapshot.from_model;
        seen_auto |= !snapshot.from_model;
        ok = expectNear(snapshot.waist_height, snapshot.from_model ? 0.25f : 0.16f,
                        "Pose caches must not overwrite each other") && ok;
        ok = expect(snapshot.source_stamp.has_value() && *snapshot.source_stamp ==
            (snapshot.from_model ? model_msg.header.stamp : auto_msg.header.stamp),
            "Pose source stamp must remain isolated with its contents") && ok;
        if (snapshot.from_model) model_snapshot = snapshot;
        ok = expectNear(snapshot.target_gripper[0], snapshot.from_model ? 0.8f : 0.2f,
                        "Pose must carry same-source grippers") && ok;
    }
    ok = expect(seen_auto && seen_model, "Both pose sources must be consumed") && ok;

    auto_count = model_count = 0;
    snapshot = model_snapshot;
    snapshot.from_model = true;
    snapshot.arm_pose_valid = {{true, true}};
    snapshot.waist_height_valid = true;
    snapshot.waist_orientation_valid = true;
    ik->publish_target_joint_cmd(snapshot, 0.16f, 0.f, 0.f,
        Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7), 0.8f, 0.7f, false, true);
    for (int n = 0; n < 20; ++n) pump();
    ok = expect(model_count == 1 && auto_count == 0, "Model IK must not broadcast to auto") && ok;
    ok = expect(last_model.header.stamp == model_msg.header.stamp,
                "Model output must retain its consumed model pose stamp") && ok;
    if (!last_model.points.empty()) {
        ok = expect(last_model.points[0].time_from_start.sec == model_msg.header.stamp.sec &&
                    last_model.points[0].time_from_start.nanosec == model_msg.header.stamp.nanosec,
                    "Model point time must match its source header") && ok;
        ok = expectNear(last_model.points[0].positions[0], 0.16f *
            ik->waistIo().direction[0] * ik->waistIo().output_sign[0],
            "Model routing must preserve the original valid waist command") && ok;
        ok = expectNaN(last_model.points[0].positions[3], "Failed model left arm remains NaN") && ok;
        ok = expectNear(last_model.points[0].positions[10], 0.f, "Successful right arm remains valid") && ok;
        ok = expectNear(last_model.points[0].positions[17], 0.8f, "Gripper survives arm IK failure") && ok;
    }
    ik->publish_gripper_cmd(0.2f, 0.3f, false);
    for (int n = 0; n < 20; ++n) pump();
    ok = expect(model_count == 1 && auto_count == 1, "Auto gripper must not publish to model") && ok;
    snapshot.waist_height_valid = false;
    snapshot.waist_orientation_valid = false;
    ik->publish_target_joint_cmd(snapshot, 0.16f, 0.f, 0.f,
        Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7), 0.8f, 0.7f, true, true);
    for (int n = 0; n < 20; ++n) pump();
    for (int index = 0; index < 3; ++index)
        ok = expectNaN(last_model.points[0].positions[index], "Original missing-target waist mask") && ok;
    ik->publish_target_joint_cmd(snapshot, 0.16f, 0.f, 0.f,
        Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7), 0.8f, 0.7f, true, true,
        {{true, true, true}});
    for (int n = 0; n < 20; ++n) pump();
    ok = expectNear(last_model.points[0].positions[0], 0.16f *
        ik->waistIo().direction[0] * ik->waistIo().output_sign[0],
        "Original IK force-valid waist policy must remain effective for model routing") && ok;
    ik->publish_gripper_cmd(0.8f, 0.7f, true);
    for (int n = 0; n < 20; ++n) pump();
    ok = expect(model_count == 4 && auto_count == 1, "Model gripper-only output routing") && ok;
    return ok;
}

// Real ROS delivery while the solver thread intentionally does not spin.
bool independentReceiverPreservesBoundaries(
    const std::shared_ptr<MQ02_Ros>& ik,
    const std::shared_ptr<rclcpp::Node>& driver,
    const rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr& pose,
    const rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr& gripper)
{
    analytic_ik_service::InputExecutor receiver(*ik, ik->inputCallbackGroup());
    rclcpp::executors::SingleThreadedExecutor main_executor;
    main_executor.add_node(ik);
    std::atomic<int> default_callbacks{0};
    std::atomic<bool> wrong_thread{false};
    const auto main_thread = std::this_thread::get_id();
    auto timer = ik->create_wall_timer(std::chrono::milliseconds(1), [&] {
        ++default_callbacks;
        if (std::this_thread::get_id() != main_thread) wrong_thread.store(true);
    });
    auto model_pose = driver->create_publisher<geometry_msgs::msg::PoseArray>(
        "/model/target_pose", rclcpp::QoS(1).best_effort());
    auto model_gripper = driver->create_publisher<std_msgs::msg::Float64MultiArray>(
        "/model/target_gripper", rclcpp::QoS(1).best_effort());
    auto body = driver->create_publisher<sensor_msgs::msg::JointState>(
        "/ros_wrapper_gripper_test/body_state", rclcpp::QoS(1).best_effort());
    auto settle = [] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while ((model_pose->get_subscription_count() == 0 ||
            model_gripper->get_subscription_count() == 0 || body->get_subscription_count() == 0)
           && std::chrono::steady_clock::now() < deadline) settle();
    bool ok = expect(model_pose->get_subscription_count() > 0 &&
                     model_gripper->get_subscription_count() > 0 &&
                     body->get_subscription_count() > 0, "receiver subscriptions discovered");
    ik->discardTargetPose();
    Eigen::Vector2f values;
    bool source = false;
    while (ik->takeTargetGripper(values, source)) {}
    auto message = makeTargetPoseMessage();
    // Several input frames arrive while no solve/consume takes place.
    for (int n = 0; n < 12; ++n) {
        message.poses[2].position.z = 0.10 + n * 0.01;
        pose->publish(message);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    settle();
    MQ02_Ros::TargetPoseSnapshot snapshot;
    ok = expect(ik->waitForTargetPoseUntil(std::chrono::steady_clock::now()),
                "Pending pose bypasses even an expired polling deadline") && ok;
    ok = expect(ik->waitForTargetPoseUntil(std::chrono::steady_clock::now()),
                "Waiting must not consume the newest pose") && ok;
    ok = expect(ik->takeTargetPose(snapshot), "receiver progresses without main spin") && ok;
    ok = expectNear(snapshot.waist_height, 0.21f, "only newest pose survives solver stall") && ok;
    ok = expect(!ik->takeTargetPose(snapshot), "consumed target is not repeated") && ok;
    ok = expect(default_callbacks.load() == 0, "default/reset group must not run on receiver") && ok;
    // spin_some 只做一次非阻塞收集；新建 timer 的 guard condition 可能先于
    // timer 本身被收集。限定等待 100 ms，仍逐次检查实际回调及其执行线程。
    const auto callback_deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(100);
    while (default_callbacks.load() == 0 &&
           std::chrono::steady_clock::now() < callback_deadline) {
        main_executor.spin_some();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ok = expect(default_callbacks.load() > 0 && !wrong_thread.load(),
                "default/reset group executes on main thread") && ok;
    timer->cancel();

    // Coordinate a blocked solver-side wait with real DDS input. A generous
    // margin separates notification from deadline polling without imposing a
    // scheduler latency bound comparable to the production 20 ms period.
    auto waitDuringInput = [&](const auto& publish, bool pose_expected) {
        const auto wait_deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(pose_expected ? 1000 : 300);
        std::promise<void> entered;
        auto entered_future = entered.get_future();
        auto result = std::async(std::launch::async, [&] {
            entered.set_value();
            return ik->waitForTargetPoseUntil(wait_deadline);
        });
        bool passed = expect(
            entered_future.wait_until(wait_deadline) ==
                std::future_status::ready,
            "Target waiter must start before its deadline");
        passed = expect(
            result.wait_for(std::chrono::milliseconds(30)) ==
                std::future_status::timeout,
            "Consumed pose must not end a new wait") && passed;
        publish();
        if (pose_expected) {
            passed = expect(
                result.wait_until(
                    wait_deadline - std::chrono::milliseconds(200)) ==
                    std::future_status::ready,
                "New pose must wake the waiter before its deadline") && passed;
        }
        return expect(result.get() == pose_expected,
                      "Only accepted poses satisfy the wait") && passed;
    };
    for (const bool from_model : {false, true}) {
        ok = waitDuringInput(
            [&] { (from_model ? model_pose : pose)->publish(message); }, true)
            && ok;
        // The fixture intentionally subscribes three times to the auto topic;
        // let all callbacks complete before checking single-consumption state.
        settle();
        ok = expect(
            ik->takeTargetPose(snapshot) && snapshot.from_model == from_model,
            "Pose source identity survives wakeup") && ok;
    }
    sensor_msgs::msg::JointState feedback;
    feedback.name = whole_body::actuatedBodyJointNames();
    feedback.position.assign(17, 0.0);
    feedback.position[0] = 0.12;
    ok = waitDuringInput([&] {
        body->publish(feedback);
        gripper->publish(makeGripperMessage(0.21, 0.31));
    }, false) && ok;
    MQ02_Ros::BodyStateSnapshot state;
    const bool feedback_received = ik->getBodyStateSnapshot(state);
    ok = expect(feedback_received,
                "Feedback progresses during pose wait") && ok;
    if (feedback_received) {
        ok = expectNear(state.qpos[0], 0.12f,
                        "Waiting preserves the latest feedback") && ok;
    }
    ok = expect(ik->takeTargetGripper(values, source) && !source,
                "Gripper remains pending after pose wait") && ok;

    // Closing discards already pending poses; input during reset/seed recovery
    // cannot re-arm them. Both sources' grippers and feedback must still arrive.
    pose->publish(message);
    settle();
    ik->setTargetPoseReceptionEnabled(false);
    ok = waitDuringInput([&] {
        pose->publish(message);
        model_pose->publish(message);
    }, false) && ok;
    std_msgs::msg::Float64MultiArray model_values;
    model_values.data = {0.81, 0.91};
    feedback.position.assign(17, 0.0);
    for (int n = 0; n < 5; ++n) {
        pose->publish(message);
        model_pose->publish(message);
        gripper->publish(makeGripperMessage(0.21, 0.31));
        model_gripper->publish(model_values);
        body->publish(feedback);
        settle();
    }
    ok = expect(!ik->takeTargetPose(snapshot), "reset blocks both pose sources") && ok;
    ok = expect(ik->getBodyStateSnapshot(state), "feedback reception continues during reset") && ok;
    ik->discardTargetPose();
    ik->setTargetPoseReceptionEnabled(true);
    ok = expect(!ik->takeTargetPose(snapshot), "exit cannot replay reset-period pose") && ok;
    ok = expect(!ik->waitForTargetPoseUntil(std::chrono::steady_clock::now()),
                "Reopening cannot revive a reset-period pose") && ok;
    bool seen_auto = false, seen_model = false;
    while (ik->takeTargetGripper(values, source)) {
        seen_auto |= !source;
        seen_model |= source;
        ok = expectNear(values[0], source ? 0.81f : 0.21f,
                        "reset preserves same-source pending grippers") && ok;
    }
    ok = expect(seen_auto && seen_model, "neither gripper source lost at reset exit") && ok;

    auto model_message = message;
    model_message.poses[2].position.z = 0.25;
    pose->publish(message);
    model_pose->publish(model_message);
    settle();
    seen_auto = seen_model = false;
    while (ik->takeTargetPose(snapshot)) {
        seen_auto |= !snapshot.from_model;
        seen_model |= snapshot.from_model;
        ok = expectNear(snapshot.waist_height, snapshot.from_model ? 0.25f : 0.21f,
                        "concurrent pose caches remain source isolated") && ok;
        ok = expectNear(snapshot.target_gripper[0], snapshot.from_model ? 0.81f : 0.21f,
                        "concurrent snapshots carry same-source gripper") && ok;
        if (seen_auto != seen_model) {
            ok = expect(
                ik->waitForTargetPoseUntil(std::chrono::steady_clock::now()),
                "Other source remains ready after one consume") && ok;
        }
    }
    ok = expect(seen_auto && seen_model, "both sources resume after reset") && ok;
    ok = expect(!ik->waitForTargetPoseUntil(std::chrono::steady_clock::now()),
                "Consumed source caches cannot cause repeated solves") && ok;
    pose->publish(message);
    settle();
    ok = expect(ik->takeTargetPose(snapshot) && !snapshot.from_model,
                "new post-reset target resumes") && ok;
    // Simulate a solve in flight: a new event must survive publication of the
    // earlier snapshot, and there is no pose-activity waiting window.
    gripper->publish(makeGripperMessage(0.41, 0.51));
    model_gripper->publish(model_values);
    settle();
    ik->publish_target_joint_cmd(snapshot, 0.16f, 0.f, 0.f,
        Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7),
        snapshot.target_gripper[0], snapshot.target_gripper[1], false, false);
    seen_auto = seen_model = false;
    while (ik->takeTargetGripper(values, source)) {
        seen_auto |= !source;
        seen_model |= source;
        ok = expectNear(values[0], source ? 0.81f : 0.41f,
                        "in-flight gripper event survives old snapshot publication") && ok;
    }
    ok = expect(seen_auto && seen_model, "in-flight events remain independently pending") && ok;
    receiver.stop();
    return ok;
}

}  // namespace

// 经真实接收与发布验证源时间：A 被取出后让 B 覆盖缓存，再发布 A，
// 同时区分显式零时间与没有 pose 来源的事件。所有异步阶段都有截止时间。
bool targetCommandRetainsConsumedPoseStamp()
{
    auto ik = std::make_shared<MQ02_Ros>("source_stamp_ik", waistDescription(unifiedConfig()), unifiedConfig(),
        std::vector<std::string>{"/source_stamp_test/pose"},
        std::vector<std::string>{"/source_stamp_test/gripper"},
        "/source_stamp_test/feedback", "/source_stamp_test/command",
        "/source_stamp_test/trajectory", "/source_stamp_test/result", 0.0f);
    auto driver = std::make_shared<rclcpp::Node>("source_stamp_driver");
    auto publisher = driver->create_publisher<geometry_msgs::msg::PoseArray>(
        "/source_stamp_test/pose", rclcpp::QoS(1).best_effort());
    sensor_msgs::msg::JointState command;
    trajectory_msgs::msg::JointTrajectory trajectory;
    bool got_command = false, got_trajectory = false;
    auto command_sub = driver->create_subscription<sensor_msgs::msg::JointState>(
        "/source_stamp_test/command", 1,
        [&](sensor_msgs::msg::JointState::SharedPtr msg) {
            command = *msg;
            got_command = true;
        });
    auto trajectory_sub = driver->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        "/source_stamp_test/trajectory", 1,
        [&](trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
            trajectory = *msg;
            got_trajectory = true;
        });
    const auto pump = [&] {
        rclcpp::spin_some(ik);
        rclcpp::spin_some(driver);
    };
    const auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while ((ik->count_subscribers("/source_stamp_test/command") == 0 ||
            ik->count_subscribers("/source_stamp_test/trajectory") == 0 ||
            publisher->get_subscription_count() == 0) &&
           std::chrono::steady_clock::now() < ready_deadline) {
        pump();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto receive = [&](const geometry_msgs::msg::PoseArray& pose,
                             MQ02_Ros::TargetPoseSnapshot& snapshot) {
        publisher->publish(pose);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < deadline) {
            pump();
            if (ik->takeTargetPose(snapshot)) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };
    // 一次发送后等待两话题，避免反复发布把旧帧混入下一阶段。
    const auto observe = [&](const std::function<void()>& publish,
                             const builtin_interfaces::msg::Time* source_stamp) {
        pump();
        got_command = got_trajectory = false;
        const auto before = ik->now();
        publish();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while ((!got_command || !got_trajectory) &&
               std::chrono::steady_clock::now() < deadline) {
            pump();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!expect(got_command && got_trajectory && trajectory.points.size() == 1,
                    "Timed out observing both timestamped IK outputs")) return false;
        bool passed = expect(command.header.stamp == trajectory.header.stamp &&
            command.header.stamp.sec == trajectory.points[0].time_from_start.sec &&
            command.header.stamp.nanosec == trajectory.points[0].time_from_start.nanosec,
            "Both headers and absolute point time must agree");
        if (source_stamp != nullptr) {
            passed = expect(command.header.stamp == *source_stamp,
                "Target command must retain its consumed pose stamp") && passed;
        } else {
            const rclcpp::Time event_time(command.header.stamp);
            passed = expect(event_time >= before && event_time <= ik->now(),
                "Non-pose command must keep its own publication event time") && passed;
        }
        return passed;
    };
    ik->discardTargetPose();
    auto pose_a = makeTargetPoseMessage();
    pose_a.header.stamp.sec = 123;
    pose_a.header.stamp.nanosec = 987654321;
    pose_a.poses[2].position.z = 0.16;
    MQ02_Ros::TargetPoseSnapshot snapshot_a, snapshot_b;
    if (!expect(receive(pose_a, snapshot_a),
                "Expected source-stamped pose A")) return false;

    auto pose_b = pose_a;
    pose_b.header.stamp.sec = 456;
    pose_b.header.stamp.nanosec = 123456789;
    pose_b.poses[2].position.z = 0.25;
    publisher->publish(pose_b);
    const auto pending_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!ik->waitForTargetPoseUntil(std::chrono::steady_clock::now()) &&
           std::chrono::steady_clock::now() < pending_deadline) {
        pump();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!expect(ik->waitForTargetPoseUntil(std::chrono::steady_clock::now()),
                "Pose B must reach the cache while A is being solved")) return false;
    const Eigen::VectorXf joints = Eigen::VectorXf::Constant(7, 0.12f);
    const auto publish_target = [&](const MQ02_Ros::TargetPoseSnapshot& snapshot) {
        ik->publish_target_joint_cmd(snapshot, snapshot.waist_height, 0.f, 0.f,
            joints, joints, 0.3f, 0.4f, false, true);
    };
    bool ok = observe([&] { publish_target(snapshot_a); }, &pose_a.header.stamp);
    ok = expect(ik->takeTargetPose(snapshot_b), "B must remain pending after publishing A") && ok;
    ok = expectNear(snapshot_b.waist_height, 0.25f, "B contents must accompany B stamp") && ok;
    ok = observe([&] { publish_target(snapshot_b); }, &pose_b.header.stamp) && ok;
    ok = expectNaN(command.position[3], "Failed arm mask must survive source stamping") && ok;
    ok = expectNear(command.position[10], 0.12f, "Successful arm value must survive source stamping") && ok;
    ok = expect(!ik->takeTargetPose(snapshot_b), "Source stamping must not replay consumed poses") && ok;

    // 源字段按原样透传，不把零、重复、回退或未来时间静默换成 now。
    for (int seconds : {0, 0, 99, 50, 2000000000}) {
        auto pose = pose_a;
        pose.header.stamp.sec = seconds;
        pose.header.stamp.nanosec = seconds == 0 ? 0 : 123456789;
        if (!expect(receive(pose, snapshot_b),
                    "Expected pose with explicit source time")) return false;
        ok = observe([&] { publish_target(snapshot_b); }, &pose.header.stamp) && ok;
    }
    ok = observe([&] { ik->publish_gripper_cmd(0.3f, 0.4f); }, nullptr) && ok;
    ok = observe([&] {
        ik->publish_joint_cmd(0.16f, 0.f, 0.f, joints, joints, 0.3f, 0.4f, true, true);
    }, nullptr) && ok;
    return ok;
}

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  bool ok = true;
  ok = armTargetHistoryLatchPreservesInterruptions() && ok;
  {
    auto config = YAML::Clone(unifiedConfig());
    auto gate = config["solver_params"]["solver_params"]["waist_ik"]["return_gate"];
    gate["enabled"] = true;
    gate["retract_window_frames"] = 8;
    gate["retract_noise_tolerance_m"] = 0.0005;
    gate["retract_min_distance_m"] = 0.010;
    gate["retract_max_wait_frames"] = 50;
    auto ik_node = std::make_shared<MQ02_Ros>(
      "ros_wrapper_gripper_test_ik",
      waistDescription(config), config,
      std::vector<std::string>(3, "/ros_wrapper_gripper_test/target_pose"),
      std::vector<std::string>(3, "/ros_wrapper_gripper_test/target_gripper"),
      "/ros_wrapper_gripper_test/body_state",
      "/ros_wrapper_gripper_test/ik_joint_cmd",
      "/ros_wrapper_gripper_test/ik_joint_trajectory_cmd",
      "/ros_wrapper_gripper_test/ik_result",
      loadTargetPoseZOffset(), true);

    auto driver_node = std::make_shared<rclcpp::Node>("ros_wrapper_gripper_test_driver");
    auto qos = rclcpp::QoS(rclcpp::KeepLast(1))
      .reliability(RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);
    auto pose_publisher = driver_node->create_publisher<geometry_msgs::msg::PoseArray>(
      "/ros_wrapper_gripper_test/target_pose", qos);
    auto gripper_publisher = driver_node->create_publisher<sensor_msgs::msg::JointState>(
      "/ros_wrapper_gripper_test/target_gripper", qos);

    ok = targetCommandRetainsConsumedPoseStamp() && ok;
    ok = gripperDefaultsToOne(ik_node, driver_node, pose_publisher) && ok;
    ok = targetGripperValuesAreExposedWithoutMapping(
      ik_node, driver_node, gripper_publisher) && ok;
    ok = nanGripperEntriesKeepPreviousValues(
      ik_node, driver_node, gripper_publisher) && ok;
    ok = targetPoseSnapshotIsConsumedOnce(ik_node, driver_node, pose_publisher) && ok;
    ok = targetPoseResyncIsIsolatedBySource(ik_node, driver_node, pose_publisher) && ok;
    ok = armTargetHistorySurvivesLatestValueCache(
        ik_node, driver_node, pose_publisher, gripper_publisher) && ok;
    ok = targetPoseNaNFieldsExposeIndependentValidity(
      ik_node, driver_node, pose_publisher) && ok;
    ok = targetPoseWaistOrientationIsIndependentFromWaistHeight(
      ik_node, driver_node, pose_publisher) && ok;
    ok = jointCommandAlsoPublishesSinglePointTrajectory(ik_node, driver_node) && ok;
    ok = targetJointCommandMasksFailedOrUncoveredBodyJoints(ik_node, driver_node) && ok;
    ok = gripperCommandMasksAllBodyJoints(ik_node, driver_node) && ok;
    ok = waistOutputSignIsAppliedAtPublishBoundary(ik_node, driver_node) && ok;
    ok = forcedWaistValidReleasesLiftHeightAtPublishBoundary(ik_node, driver_node) && ok;
    ok = passiveWaistKinematicTargetSurvivesPublishBoundary(ik_node, driver_node) && ok;
    ok = attractionTargetCommandSurvivesPublishBoundary(ik_node, driver_node) && ok;
    ok = activeWaistHeightHoldDoesNotUnmaskOrientation(ik_node, driver_node) && ok;
    ok = mixedWaistKeepsActiveHeightValidity(ik_node, driver_node) && ok;
    ok = forcedArmValidPublishesHeldArmCompensation(ik_node, driver_node) && ok;
    ok = targetPoseLink8TransformsAndZOffsetComeFromYaml(
      ik_node, driver_node, pose_publisher) && ok;
    ok = gripperWaitsForActivePoseStream(ik_node, driver_node, pose_publisher, gripper_publisher) && ok;
    ok = modelAndAutoAreIsolated(ik_node, driver_node, pose_publisher, gripper_publisher) && ok;
    ok = independentReceiverPreservesBoundaries(
        ik_node, driver_node, pose_publisher, gripper_publisher) && ok;
  }

  for (const char * version : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
    ok = waistCommandLimitsSurvivePublishBoundary(version) && ok;
    ok = headCompensationUsesFinalWaistCommands(version) && ok;
    ok = headFollowUsesRawOperatorTargetsAndHolds(version) && ok;
  }
  ok = headCompensationConfigurationIsStrict() && ok;
  ok = rotationWaistRetainsOriginalCommandShape() && ok;
  ok = headFollowUsesRawOperatorTargetsAndHolds("MZ2603_V1.0") && ok;
  ok = headFollowSourcesAreIndependent() && ok;
  ok = headFollowZonesRejectBoundaryChatter() && ok;
  ok = headFollowResetBoundariesClearBothSources() && ok;
  ok = headFollowArmBaseConsumesBodyPositions() && ok;

  rclcpp::shutdown();
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
