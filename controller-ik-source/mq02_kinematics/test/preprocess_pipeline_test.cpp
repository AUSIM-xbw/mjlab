// Test the production input boundary without a ROS executor or robot hardware.
#include "preprocess/adapters/analytic_preprocess.h"
#include "preprocess/adapters/skeleton_preprocess.h"
#include "preprocess/adapters/wbc_preprocess.h"
#include "solver/analytic_ik/analytic_types.h"
#include "solver/skeleton_wbc/skeleton_wbc_solver.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using Kind = ik::PreparedInput::Kind;
using Clock = std::chrono::steady_clock;
constexpr int64_t kSecond = 1000000000LL;
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
int64_t ns(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}
ik::AnalyticJointEvent body(Clock::time_point time) {
    ik::AnalyticJointEvent event;
    event.received_at = time;
    for (const auto& [name, index] : whole_body::bodyStateJointNameToQposIndex()) {
        if (index >= 0 && index < 17) {
            event.name.push_back(name);
            event.position.push_back(0.01 * index);
        }
    }
    return event;
}
ik::AnalyticJointEvent gripper(double left, bool model = false) {
    ik::AnalyticJointEvent event;
    event.kind = ik::AnalyticJointEvent::Kind::Gripper;
    event.name = {whole_body::kLeftGripperJointName, whole_body::kRightGripperJointName};
    event.position = {left, left + 0.1};
    event.received_at = Clock::now();
    event.from_model = model;
    return event;
}
void analyticBoundary() {
    ik::Preprocess pipeline;
    auto adapter = std::make_shared<ik::AnalyticPreprocess>(ik::WaistIoDescription{}, 0.0f);
    pipeline.attach("analytic", adapter);
    const auto t = Clock::now();
    pipeline.pushDecoded("analytic", body(t));
    pipeline.pushDecoded("analytic", gripper(0.2));
    pipeline.pushDecoded("analytic", gripper(0.7, true));
    ik::AnalyticPoseEvent pose;
    pose.poses.resize(3);
    pose.poses[0].position.x = 0.3;
    pose.received_at = t;
    pose.stamp.sec = 10;
    pipeline.pushDecoded("analytic", pose);
    const auto first = pipeline.takePrepared("analytic", 10*kSecond, ns(t));
    const auto input = std::dynamic_pointer_cast<const ik::AnalyticInput>(first.frame.payload);
    const auto publication = std::dynamic_pointer_cast<const ik::AnalyticPublication>(first.publication);
    require(first.kind == Kind::Solve && input && publication, "analytic complete snapshot");
    require(first.frame.input.targets.size() == 1 && first.frame.input.targets[0].data &&
        first.frame.input.feedback.size() == 3 && first.frame.input.sequence == 1,
        "analytic must expose the actual FIFO selection, not empty metadata");
    require(input->feedback.latest_message_valid && input->feedback.qpos.size() == 17, "analytic feedback");
    require(std::abs(publication->target.target_gripper[0] - 0.2f) < 1e-6f, "primary gripper isolation");

    // A new reception and a malformed feedback cannot mutate a delivered value.
    auto invalid = body(t + std::chrono::milliseconds(10));
    invalid.position.back() = std::numeric_limits<double>::quiet_NaN();
    pipeline.pushDecoded("analytic", invalid);
    pose.poses[0].position.x = 0.6;
    pose.received_at += std::chrono::milliseconds(20);
    pose.stamp.sec = 11;
    pipeline.pushDecoded("analytic", pose);
    require(std::abs(input->targets[0](0,3) - 0.3f) < 1e-6f &&
        input->feedback.latest_message_valid && first.frame.input.source_stamp_ns == 10*kSecond,
        "delivered analytic snapshot mutated");
    const auto model = pipeline.takePrepared("analytic", 11*kSecond, ns(t));
    const auto model_context = std::dynamic_pointer_cast<const ik::AnalyticPublication>(model.publication);
    require(model.kind == Kind::OutputOnly && model_context->target.from_model &&
        std::abs(model_context->target.target_gripper[0] - 0.7f) < 1e-6f, "model gripper event lost");
    const auto second = pipeline.takePrepared("analytic", 11*kSecond, ns(pose.received_at));
    const auto input2 = std::dynamic_pointer_cast<const ik::AnalyticInput>(second.frame.payload);
    require(input2 && !input2->feedback.latest_message_valid &&
        input2->feedback.received_steady_ns == ns(t), "invalid arrival refreshed complete feedback age");
    const auto history = adapter->feedbackHistory();
    require(history.size() == 2 && history[0].latest_message_valid && !history[1].latest_message_valid &&
        !history[1].qpos.allFinite(), "invalid feedback must retain its FIFO slot and data");
    require(pipeline.takePrepared("analytic", 11*kSecond, ns(t)).kind == Kind::Empty,
        "analytic repeats a consumed pose");
    for (int i = 0; i < 80; ++i) pipeline.pushDecoded("analytic", invalid);
    require(adapter->feedbackHistory().size() == 64, "feedback FIFO must be bounded");
    ik::AnalyticPreprocess::BodyStateSnapshot evicted;
    require(!adapter->getBodyStateSnapshot(evicted, false), "analytic read evicted feedback from an independent cache");
    pipeline.declareSolverRequirements("analytic", {"analytic", 1, 0, false, {}});
    pose.stamp.sec = 12;
    pipeline.pushDecoded("analytic", pose);
    auto history_window = pipeline.takePrepared("analytic", 12*kSecond, ns(t));
    require(history_window.kind == Kind::Solve && history_window.frame.input.targets.size() == 2 &&
        history_window.frame.input.anchor_offset == 1, "analytic backend requirements did not control FIFO window");

    // Missing feedback must not suppress a gripper-only event.
    ik::Preprocess empty;
    empty.attach("analytic", std::make_shared<ik::AnalyticPreprocess>(ik::WaistIoDescription{}, 0.0f));
    empty.pushDecoded("analytic", gripper(0.4));
    require(empty.takePrepared("analytic", 0, ns(t)).kind == Kind::OutputOnly, "gripper needs no feedback");
}
void skeletonBoundary() {
    ik::Preprocess pipeline;
    auto analytic = std::make_shared<ik::AnalyticPreprocess>(ik::WaistIoDescription{}, 0.0f);
    pipeline.attach("analytic", analytic);
    analytic_ik_service::RetargetRuntimeConfig config;
    config.check_timestamp = true;
    config.timeout_sec = 0.5;
    config.mapping.chassis_follows = false;
    config.base_odom_timeout_sec = 0.2;
    pipeline.attach("skeleton", std::make_shared<ik::SkeletonPreprocess>(config, analytic));
    const auto t = Clock::now();
    ik::SkeletonOdomEvent odom;
    odom.received = t;
    odom.pose = {1, 2, 0.3};
    pipeline.pushDecoded("skeleton", odom);
    odom.chassis = true;
    pipeline.pushDecoded("skeleton", odom);
    ik::SkeletonEvent target;
    target.frame.header.stamp.sec = 10;
    target.frame.received = t;
    target.frame.motion.enabled = {true, false};
    pipeline.pushDecoded("skeleton", target);
    pipeline.pushDecoded("analytic", gripper(0.25));
    const auto first = pipeline.takePrepared("skeleton", 10*kSecond, ns(t));
    auto input = std::dynamic_pointer_cast<const ik::SkeletonInput>(first.frame.payload);
    auto output = std::dynamic_pointer_cast<const ik::SkeletonPublication>(first.publication);
    require(first.kind == Kind::Solve && input->measured_odom && output->gripper_event &&
        output->chassis_odom && input->measured_odom->x == 1, "skeleton frozen odom/gripper");
    odom.pose.x = 9;
    pipeline.pushDecoded("skeleton", odom);
    require(output->chassis_odom->pose.x == 1, "skeleton snapshot changed after reception");
    require(pipeline.takePrepared("skeleton", 10*kSecond, ns(t)).kind == Kind::Empty, "skeleton repeats old target");
    pipeline.pushDecoded("skeleton", target);
    require(pipeline.takePrepared("skeleton", 10*kSecond, ns(t)).kind == Kind::Rejected, "duplicate stamp accepted");
    target.frame.header.stamp.nanosec = 100000000;
    target.error = "invalid decoded skeleton";
    pipeline.pushDecoded("skeleton", target);
    pipeline.pushDecoded("analytic", gripper(0.6));
    auto rejected = pipeline.takePrepared("skeleton", 101*kSecond/10, ns(t));
    auto rejected_output = std::dynamic_pointer_cast<const ik::SkeletonPublication>(rejected.publication);
    require(rejected.kind == Kind::Rejected && rejected_output->gripper_event,
        "bad skeleton discards independent gripper event");
    // Taking a later frame never revokes a previously delivered valid frame.
    require(first.kind == Kind::Solve && input->human->enabled.left, "delivered skeleton revoked");
    require(first.frame.input.targets.size() == 1 && first.frame.input.feedback.size() == 3,
        "skeleton bypassed common FIFO selection");
    // Raw gripper arrivals deferred by a pose must not replace the accepted
    // Skeleton gripper, including after the raw input FIFO wraps.
    ik::AnalyticPoseEvent pending_pose;
    pending_pose.poses.resize(3);
    pending_pose.received_at = Clock::now() + std::chrono::seconds(1);
    pipeline.pushDecoded("analytic", pending_pose);
    for (int i = 0; i < 80; ++i) pipeline.pushDecoded("analytic", gripper(0.9));
    target.error.clear();
    target.frame.header.stamp.nanosec = 200000000;
    pipeline.pushDecoded("skeleton", target);
    auto held = pipeline.takePrepared("skeleton", 102*kSecond/10, ns(t));
    auto held_output = std::dynamic_pointer_cast<const ik::SkeletonPublication>(held.publication);
    require(held.kind == Kind::Solve && !held_output->gripper_event &&
        std::abs(held_output->gripper[0] - 0.6f) < 1e-6f,
        "deferred gripper FIFO wrap changed Skeleton accepted gripper");

}
void wbcBoundary() {
    using namespace embodied_robot_deploy;
    ik::Preprocess pipeline;
    auto model = std::make_shared<ik::JacobianModelDescription>();
    model->joint_names = {"Waist2_Joint", "arm"};
    model->body_state_names = model->joint_names;
    model->zero_state.qpos = Eigen::VectorXd::Zero(2);
    model->zero_state.qvel = Eigen::VectorXd::Zero(2);
    model->reference_state = model->zero_state;
    WbcPreprocessConfig config;
    config.exec_step_s_ = 0.01;
    config.target_stale_timeout_s_ = 0.2;
    config.baselink_target_pose_stale_timeout_s_ = 0.1;
    config.baselink_target_pose_enable_ = true;
    config.lazy_base_enable_ = true;
    config.realtime_reference_enable_ = true;
    config.realtime_reference_stale_timeout_s_ = 0.1;
    config.realtime_reference_overrides_yaw_ = true;
    config.input_cfg_.feedforward_filter_alpha = 1.0;
    pipeline.attach("jacobian", std::make_shared<WbcPreprocess>(config, model));
    WbcBodyEvent body;
    body.name = model->joint_names;
    body.position = {0.1, std::numeric_limits<double>::quiet_NaN()};
    body.velocity = {101, 1};
    pipeline.pushDecoded("jacobian", body);
    WbcResourcesEvent resources;
    resources.valid_tf = true;
    resources.stamp = rclcpp::Time(kSecond, RCL_ROS_TIME);
    pipeline.pushDecoded("jacobian", resources);
    WbcTargetEvent target;
    embodied_robot_model::EndEffectorPose hand;
    hand.link_name = "hand";
    hand.position = Eigen::Vector3d(0.1, 0, 0);
    hand.orientation = Eigen::Matrix3d::Identity();
    target.targets = {hand};
    target.stamp = target.received = rclcpp::Time(kSecond, RCL_ROS_TIME);
    pipeline.pushDecoded("jacobian", target);
    require(pipeline.takePrepared("jacobian", kSecond, 0).kind == Kind::Empty, "unseen nonfinite joint allowed");
    body.name = {"arm"}; body.position = {0.2}; body.velocity = {0.5};
    pipeline.pushDecoded("jacobian", body);
    WbcReferenceEvent reference;
    reference.sample = {{"arm", "base_yaw"}, {0.4, 0.5}, "map"};
    reference.received = target.received;
    pipeline.pushDecoded("jacobian", reference);
    WbcBaseTargetEvent base;
    base.value = {1, 2, 0.3}; base.received = target.received;
    pipeline.pushDecoded("jacobian", base);
    const auto first = pipeline.takePrepared("jacobian", kSecond, 0);
    const auto input = std::dynamic_pointer_cast<const ik::JacobianInput>(first.frame.payload);
    require(first.kind == Kind::Solve && input->request.current_state.qvel[0] == 1.0 &&
        input->request.time_step == 0.01 && input->chassis_target &&
        input->request.reference_state.qpos[1] == 0.4 && input->request.options.chassis_reference_yaw == 0.5,
        "WBC complete state/reference snapshot");
    require(pipeline.takePrepared("jacobian", kSecond, 0).kind == Kind::Solve, "WBC lost periodic semantics");
    const auto valid_feedback = pipeline.feedbackView("jacobian/body").latest_complete;
    body.position = {std::numeric_limits<double>::quiet_NaN()};
    body.received_steady_ns = 100;
    pipeline.pushDecoded("jacobian", body);
    const auto invalid_feedback = pipeline.feedbackView("jacobian/body");
    require(!invalid_feedback.latest_message_valid && invalid_feedback.latest_complete &&
        invalid_feedback.latest_complete->sequence == valid_feedback->sequence &&
        invalid_feedback.latest_complete->received_steady_ns == valid_feedback->received_steady_ns,
        "invalid WBC arrival refreshed valid feedback provenance");
    const auto carried = pipeline.takePrepared("jacobian", kSecond, 100);
    const auto carried_input = std::dynamic_pointer_cast<const ik::JacobianInput>(carried.frame.payload);
    require(carried.kind == Kind::Solve && carried_input->request.current_state.qpos[1] == 0.2,
        "invalid partial arrival discarded WBC cumulative fields");
    const auto valid_reference = pipeline.feedbackView("jacobian/reference").latest_complete;
    reference.sample.position = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    reference.received = rclcpp::Time(kSecond + 50000000, RCL_ROS_TIME);
    pipeline.pushDecoded("jacobian", reference);
    const auto invalid_reference = pipeline.feedbackView("jacobian/reference");
    require(!invalid_reference.latest_message_valid && invalid_reference.latest_complete &&
        invalid_reference.latest_complete->sequence == valid_reference->sequence,
        "invalid reference arrival refreshed valid FIFO metadata");
    target.targets[0].position.x() = 0.3;
    target.stamp = target.received = rclcpp::Time(kSecond + 100000000, RCL_ROS_TIME);
    pipeline.pushDecoded("jacobian", target);
    auto second = pipeline.takePrepared("jacobian", kSecond + 100000000, 0);
    auto input2 = std::dynamic_pointer_cast<const ik::JacobianInput>(second.frame.payload);
    require(input2->request.target_velocities[0].linear.x() == 1.0 &&
        input->request.target_poses[0].position.x() == 0.1, "WBC feedforward/clamp/frozen input");
    auto reused = pipeline.takePrepared("jacobian", kSecond + 100000000, 0);
    const auto reused_input = std::dynamic_pointer_cast<const ik::JacobianInput>(reused.frame.payload);
    require(reused.frame.input.sequence == second.frame.input.sequence && reused.frame.input.targets.size() == 1 &&
        reused.frame.input.feedback.size() == 6 &&
        reused_input->request.target_velocities[0].linear == input2->request.target_velocities[0].linear,
        "periodic WBC must reuse FIFO target without advancing ingress differentiation");
    auto fallback = pipeline.takePrepared("jacobian", kSecond + 150000000, 0);
    auto fallback_input = std::dynamic_pointer_cast<const ik::JacobianInput>(fallback.frame.payload);
    require(!fallback_input->chassis_target && !fallback_input->request.options.chassis_reference_yaw &&
        fallback_input->request.reference_state.qpos[1] == 0, "stale reference/base target did not fall back");
    require(pipeline.takePrepared("jacobian", 2*kSecond, 0).kind == Kind::Stop, "missing one-off stop");
    require(pipeline.takePrepared("jacobian", 2*kSecond, 0).kind == Kind::Empty, "stop repeated");
    target.stamp = target.received = rclcpp::Time(2*kSecond, RCL_ROS_TIME);
    pipeline.pushDecoded("jacobian", target);
    auto resumed = pipeline.takePrepared("jacobian", 2*kSecond, 0);
    require(resumed.kind == Kind::Solve && resumed.reset_solver, "resume did not request solver reset");
    require(!pipeline.takePrepared("jacobian", 2*kSecond, 0).reset_solver, "resume reset repeated");
    resources.valid_tf = false;
    pipeline.pushDecoded("jacobian", resources);
    require(pipeline.takePrepared("jacobian", 2*kSecond, 0).kind == Kind::Empty, "failed TF reused old resource");
}
}
int main() {
    try {
        analyticBoundary();
        skeletonBoundary();
        wbcBoundary();
        std::cout << "production preprocessing snapshot contracts passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
