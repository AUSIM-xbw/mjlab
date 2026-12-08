#include "transport/ros/analytic_ros.h"

bool MQ02_Ros::waitForTargetPoseUntil(std::chrono::steady_clock::time_point deadline)
{ return inputs().waitForTargetPoseUntil(deadline); }
bool MQ02_Ros::takeTargetPose(TargetPoseSnapshot& snapshot)
{ return inputs().takeTargetPose(snapshot); }
void MQ02_Ros::discardTargetPose()
{
    inputs().discardTargetPose();
    std::lock_guard<std::mutex> lock(head_control_mutex_);
    postprocess_.resetTracking();
}
void MQ02_Ros::setTargetPoseReceptionEnabled(bool enabled)
{
    if (inputs().setTargetPoseReceptionEnabled(enabled)) {
        std::lock_guard<std::mutex> lock(head_control_mutex_);
        postprocess_.resetTracking();
    }
}
void MQ02_Ros::configureTargetPoseJumpFilter(double position_m, double orientation_rad, bool arm_base)
{ inputs().configureTargetPoseJumpFilter(position_m, orientation_rad, arm_base); }
void MQ02_Ros::configureTargetPoseResync(double timeout)
{ inputs().configureTargetPoseResync(timeout); }
bool MQ02_Ros::getBodyStateSnapshot(BodyStateSnapshot& snapshot, bool require_latest_valid)
{ return inputs().getBodyStateSnapshot(snapshot, require_latest_valid); }
bool MQ02_Ros::takeTargetGripper(Eigen::Vector2f& value)
{ return inputs().takeTargetGripper(value); }
bool MQ02_Ros::takeTargetGripper(Eigen::Vector2f& value, bool& model)
{ return inputs().takeTargetGripper(value, model); }
bool MQ02_Ros::getInitialBodyState(Eigen::VectorXf& waist, Eigen::VectorXf& left, Eigen::VectorXf& right)
{ return inputs().getInitialBodyState(waist, left, right); }
bool MQ02_Ros::getCurrentBodyState(Eigen::VectorXf& waist, Eigen::VectorXf& left, Eigen::VectorXf& right)
{ return inputs().getCurrentBodyState(waist, left, right); }

void MQ02_Ros::target_pose_callback(const geometry_msgs::msg::PoseArray::SharedPtr msg, bool model)
{
    ik::AnalyticPoseEvent event;
    event.received_at = std::chrono::steady_clock::now();
    event.stamp = msg->header.stamp;
    event.from_model = model;
    event.poses.reserve(msg->poses.size());
    for (const auto& pose : msg->poses) {
        event.poses.push_back({{pose.position.x, pose.position.y, pose.position.z},
            {pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w}});
    }
    preprocess_->pushDecoded("analytic", event);
}
void MQ02_Ros::target_gripper_callback(const sensor_msgs::msg::JointState::SharedPtr msg, bool model)
{
    ik::AnalyticJointEvent event;
    event.kind = ik::AnalyticJointEvent::Kind::Gripper;
    event.received_at = std::chrono::steady_clock::now();
    event.from_model = model;
    event.name = msg->name;
    event.position = msg->position;
    preprocess_->pushDecoded("analytic", event);
}
void MQ02_Ros::model_gripper_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
{
    if (msg->data.size() != 2) return;
    ik::AnalyticJointEvent event;
    event.kind = ik::AnalyticJointEvent::Kind::Gripper;
    event.received_at = std::chrono::steady_clock::now();
    event.from_model = true;
    event.name = {whole_body::kLeftGripperJointName, whole_body::kRightGripperJointName};
    event.position = msg->data;
    preprocess_->pushDecoded("analytic", event);
}
void MQ02_Ros::body_state_callback(const sensor_msgs::msg::JointState::SharedPtr msg)
{
    ik::AnalyticJointEvent event;
    event.received_at = std::chrono::steady_clock::now();
    event.name = msg->name;
    event.position = msg->position;
    preprocess_->pushDecoded("analytic", event);
}
