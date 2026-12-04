#pragma once
#include "preprocess/input_adapter.h"
#include "preprocess/adapters/realtime_reference.h"
#include "solver/jacobian_wbc/jacobian_wbc_solver.h"
#include "common/config/wbc_input_config.h"
#include <mutex>
namespace embodied_robot_deploy {
using embodied_robot_model::RobotState;
using embodied_robot_model::EndEffectorPose;
using embodied_robot_model::EndEffectorVelocity;
struct WbcPreprocessConfig {
    std::string map_frame_id_{};
    std::string left_end_effector_link_{};
    std::string right_end_effector_link_{};
    std::string body_state_topic_{};
    double exec_step_s_{};
    double realtime_reference_stale_timeout_s_{};
    double realtime_reference_max_xy_jump_m_{};
    double baselink_target_pose_stale_timeout_s_{};
    double target_stale_timeout_s_{};
    bool chassis_yaw_follow_hand_midpoint_{};
    bool realtime_reference_enable_{};
    bool realtime_reference_overrides_yaw_{};
    bool realtime_reference_require_map_frame_{};
    bool baselink_target_pose_enable_{};
    bool lazy_base_enable_{};
    InputSourceConfig input_cfg_{};
};
struct WbcBodyEvent : ik::DecodedInput {
    std::vector<std::string> name;
    std::vector<double> position, velocity;
    ik::Preprocess::TimeNs source_stamp_ns = 0, received_steady_ns = 0;
};
struct WbcTargetEvent : ik::DecodedInput {
    std::vector<EndEffectorPose> targets;
    ik::Preprocess::TimeNs received_steady_ns = 0;
    rclcpp::Time stamp{0,0,RCL_ROS_TIME}, received{0,0,RCL_ROS_TIME};
};
struct WbcReferenceEvent : ik::DecodedInput {
    ReferenceSample sample;
    rclcpp::Time received{0,0,RCL_ROS_TIME};
};
struct WbcGripperEvent : ik::DecodedInput { Eigen::Vector2d value{0,0}; };
struct WbcBaseTargetEvent : ik::DecodedInput {
    Eigen::Vector3d value{0,0,0};
    rclcpp::Time received{0,0,RCL_ROS_TIME};
};
struct WbcResourcesEvent : ik::DecodedInput {
    bool valid_tf = false;
    bool environment_source = false;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    rclcpp::Time stamp{0,0,RCL_ROS_TIME};
    std::shared_ptr<const embodied_robot_model::ESDFMap> environment;
};
struct WbcPublication : ik::PublicationInput {
    RobotState state;
    std::vector<EndEffectorPose> targets;
    Eigen::Vector2d gripper{0,0};
};
class WbcPreprocess final : public ik::InputAdapter, private WbcPreprocessConfig {
public:
    WbcPreprocess(WbcPreprocessConfig config, std::shared_ptr<const ik::JacobianModelDescription> model);
    void push(const ik::DecodedInput& event) override;
    ik::PreparedInput prepare(ik::Preprocess::TimeNs ros_now, ik::Preprocess::TimeNs steady_now) override;
private:
    void configure() override;
    struct BodyRecord {
        RobotState state;
        std::vector<bool> observed;
        bool complete = false;
        // Identify carried fields without treating a partial update as a new
        // measurement of every joint in the normalized record.
        std::vector<bool> updated;
        std::vector<std::uint64_t> field_sequence;
    };
    struct TargetRecord {
        std::vector<EndEffectorPose> target_poses;
        rclcpp::Time last_pose_update{0, 0, RCL_ROS_TIME};
        rclcpp::Time sample_time{0, 0, RCL_ROS_TIME};
        std::vector<EndEffectorVelocity> target_velocities;
    };
    struct TfRecord {
        bool valid = false;
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
        Eigen::Vector3d linear_velocity = Eigen::Vector3d::Zero();
        Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero();
        rclcpp::Time stamp{0, 0, RCL_ROS_TIME};
    };
    struct EnvironmentRecord {
        bool source = false;
        std::shared_ptr<const embodied_robot_model::ESDFMap> map;
    };
    void ingestBody(const WbcBodyEvent& event);
    void ingestResources(const WbcResourcesEvent& event);
    void ingestReference(const WbcReferenceEvent& event);
    void UpdateTargetVelocities(TargetRecord& state,
        const std::vector<EndEffectorPose>& targets, const rclcpp::Time& stamp,
        const InputSourceConfig& cfg, const rclcpp::Time& received);
    std::shared_ptr<const ik::JacobianModelDescription> model_description_;
    std::unordered_map<std::string, std::size_t> active_joint_index_by_name_;
    bool realtime_reference_stale_ = false;
    bool realtime_reference_yaw_active_ = false;
    bool baselink_target_active_ = false;
    bool target_stale_ = false;

};
}
