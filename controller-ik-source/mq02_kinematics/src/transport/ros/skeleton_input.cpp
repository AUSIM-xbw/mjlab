#include "transport/ros/skeleton_ros.h"
#include "common/robot_model/global_params.h"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <filesystem>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace analytic_ik_service {
Status adaptPicoFrame(const geometry_msgs::msg::PoseArray& input,
                      const RetargetRuntimeConfig& config, HumanMotionCaptureData& output)
{
    if (input.poses.size() != 30 || input.header.frame_id != config.input_frame) {
        return {false, "expected 30 global poses in " + config.input_frame};
    }
    // Anatomical binding, not BVH hierarchy traversal. The two arm08 targets
    // are independent of wrist points used for SEW.
    static const std::array<const char*, 30> names{
        "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1",
        "LeftFoot", "RightFoot", "Spine2", "LeftToeBase", "RightToeBase", "Neck",
        "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm", "LeftForeArm",
        "RightForeArm", "LeftHand", "RightHand", "LeftFingers", "RightFingers",
        "WaistTracker", "LeftAnkleTracker", "RightAnkleTracker", "HeadDevice",
        "RobotLeftEETarget", "RobotRightEETarget"};
    HumanMotionCaptureData pending;
    const auto disabled = [](const geometry_msgs::msg::Pose& pose) {
        return std::isnan(pose.position.x) && std::isnan(pose.position.y) &&
            std::isnan(pose.position.z) && std::isnan(pose.orientation.x) &&
            std::isnan(pose.orientation.y) && std::isnan(pose.orientation.z) &&
            std::isnan(pose.orientation.w);
    };
    pending.enabled = {!disabled(input.poses[28]), !disabled(input.poses[29])};
    // An all-NaN release/disconnect frame needs no skeleton mapping. Keep the
    // length/frame/time contract, but do not reject its unused body coordinates.
    if (!pending.enabled.any()) {
        output = std::move(pending);
        return {true, {}};
    }
    for (std::size_t index = 0; index < input.poses.size(); ++index) {
        if ((index == 28 && !pending.enabled.left) ||
            (index == 29 && !pending.enabled.right)) continue;
        const auto& source = input.poses[index];
        Eigen::Quaterniond rotation(source.orientation.w, source.orientation.x,
                                     source.orientation.y, source.orientation.z);
        const Eigen::Vector3d position(source.position.x, source.position.y, source.position.z);
        const double norm = rotation.norm();
        if (!position.allFinite() || !rotation.coeffs().allFinite() ||
            !std::isfinite(norm) || norm < 1e-10 ||
            std::abs(norm - 1.0) > config.quaternion_norm_tolerance) {
            // Separate trackers 24..27 are optional and unused by the SMPL
            // retarget mapping. A disconnected tracker may report NaN; omit
            // that coordinate instead of rejecting valid skeleton/controllers
            // or inventing an identity pose. Required mapping entries still
            // fail later if a custom mapping explicitly depends on this point.
            if (index >= 24 && index <= 27) {
                continue;
            }
            return {false, "invalid position/quaternion at PICO index " + std::to_string(index)};
        }
        Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
        pose.topLeftCorner<3, 3>() = rotation.normalized().toRotationMatrix();
        pose.topRightCorner<3, 1>() = position;
        if (index == 28 || index == 29) {
            // Raw controller -> arm08, before the later world and analytic EE
            // conversions. Translation is in the ORIGINAL controller axes.
            pose *= config.pico_controller_T_link8;
        }
        Eigen::Matrix4d converted = config.human_world_T_pico_world * pose;
        if (index < 24) {
            converted *= config.pico_joint_T_human_joint;
        }
        pending.coordinates.emplace(names[index], converted);
    }
    output = std::move(pending);
    return {true, {}};
}

RetargetRosInterface::RetargetRosInterface(rclcpp::Node& node, RetargetRuntimeConfig config,
    std::shared_ptr<ik::Preprocess> preprocess)
    : node_(node), config_(std::move(config)), preprocess_(std::move(preprocess))
{
    std::shared_ptr<ik::AnalyticPreprocess> analytic;
    if (preprocess_) analytic = std::dynamic_pointer_cast<ik::AnalyticPreprocess>(preprocess_->adapter("analytic"));
    else preprocess_ = std::make_shared<ik::Preprocess>();
    preprocess_->attach("skeleton", std::make_shared<ik::SkeletonPreprocess>(config_, analytic));
    publisher_ = node_.create_publisher<trajectory_msgs::msg::JointTrajectory>(config_.output_topic, 1);
    diagnostics_ = node_.create_publisher<diagnostic_msgs::msg::DiagnosticArray>(config_.diagnostics_topic, 1);
    subscription_ = node_.create_subscription<geometry_msgs::msg::PoseArray>(
        config_.input_topic, rclcpp::SensorDataQoS().keep_last(1),
        [this](geometry_msgs::msg::PoseArray::ConstSharedPtr message) {
            ik::SkeletonEvent event;
            event.frame.received = std::chrono::steady_clock::now();
            event.frame.header = message->header;
            const auto status = adaptPicoFrame(*message, config_, event.frame.motion);
            if (!status.ok) event.error = status.message;
            preprocess_->pushDecoded("skeleton", event);
        });
    const auto receive_odom = [this](nav_msgs::msg::Odometry::ConstSharedPtr message, bool chassis) {
        ik::SkeletonOdomEvent event;
        event.chassis = chassis;
        event.received = std::chrono::steady_clock::now();
        const auto& p = message->pose.pose.position;
        const auto& q = message->pose.pose.orientation;
        event.pose.x = p.x;
        event.pose.y = p.y;
        event.pose.yaw = std::atan2(2.0 * (q.w*q.z + q.x*q.y), 1.0 - 2.0 * (q.y*q.y + q.z*q.z));
        preprocess_->pushDecoded("skeleton", event);
    };
    base_odom_subscription_ = node_.create_subscription<nav_msgs::msg::Odometry>(
        config_.base_odom_topic, rclcpp::SensorDataQoS().keep_last(1),
        [receive_odom](nav_msgs::msg::Odometry::ConstSharedPtr message) { receive_odom(message, false); });
    if (config_.chassis_cmd.enable) {
        chassis_publisher_ = node_.create_publisher<geometry_msgs::msg::Twist>(config_.chassis_cmd.cmd_vel_topic, 1);
        odom_subscription_ = node_.create_subscription<nav_msgs::msg::Odometry>(
            config_.chassis_cmd.odom_topic, rclcpp::SensorDataQoS().keep_last(1),
            [receive_odom](nav_msgs::msg::Odometry::ConstSharedPtr message) { receive_odom(message, true); });
    }
}
bool RetargetRosInterface::latestBaseOdom(human2robot::BasePose& pose, double& age) const {
    return static_cast<ik::SkeletonPreprocess&>(*preprocess_->adapter("skeleton")).latestOdom(false, pose, age);
}
bool RetargetRosInterface::latestOdom(RetargetChassisPose& pose, double& age) const {
    human2robot::BasePose value;
    if (!static_cast<ik::SkeletonPreprocess&>(*preprocess_->adapter("skeleton")).latestOdom(true, value, age)) return false;
    pose = {value.x, value.y, value.yaw};
    return true;
}
void RetargetRosInterface::reportPreparation(const ik::PreparedInput& prepared) {
    const auto context = std::dynamic_pointer_cast<const ik::SkeletonPublication>(prepared.publication);
    if (!context || !context->target || prepared.message.empty()) return;
    if (prepared.kind == ik::PreparedInput::Kind::Rejected) reportFailure(context->target->header, prepared.message);
    else report(context->target->header, prepared.message, nullptr, RetargetDiagMode::Idle);
}
std::optional<RetargetFrame> RetargetRosInterface::takeFrame() {
    const auto prepared = preprocess_->takePrepared("skeleton", node_.now().nanoseconds(),
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    reportPreparation(prepared);
    if (prepared.kind != ik::PreparedInput::Kind::Solve) return std::nullopt;
    return std::dynamic_pointer_cast<const ik::SkeletonPublication>(prepared.publication)->target;
}
}
