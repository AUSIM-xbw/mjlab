#pragma once
// 部署节点：/body_state + TF + /target_pose + /target_gripper → /mpc_trajectory (22关节)

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "whole_body_ik_deploy_node"
#endif
#include "log_manager.h"

#include "transport/ros/environment/environment_map.hpp"
#include "preprocess/adapters/wbc_preprocess.h"
#include "transport/ros/environment/whole_body_ik_point_cloud.hpp"
#include "runtime/wbc_runtime.h"
#include "solver/jacobian_wbc/jacobian_wbc_solver.h"


#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/config/wbc_input_config.h"
#include "postprocess/wbc/wbc_postprocess.h"
namespace fs = std::filesystem;
namespace embodied_robot_deploy {
using embodied_robot_model::CollisionAvoidanceOptions;
using embodied_robot_model::EndEffectorPose;
using embodied_robot_model::EndEffectorVelocity;
using embodied_robot_model::LazyBaseOptions;
using embodied_robot_model::RobotModelOptions;
using embodied_robot_model::RobotState;
using embodied_robot_model::WholeBodyIKOptions;
using embodied_robot_model::WholeBodyIKRequest;

constexpr double kSolveRateHz = 50.0;

// Minimum distance (m) between the chassis position and the hand midpoint before a
// chassis yaw reference is produced; below this the B→A direction is unstable.
constexpr double kChassisYawReferenceMinDistance = 0.05;

class WholeBodyIKDeployNode : public rclcpp::Node {
public:
    // whole_body_cfg is the `whole_body:` section of the analytic IK YAML and must
    // contain deploy_config. config_yaml_path is that same file, handed to RobotModel
    // because it reads activeJoints/links from the file's TOP level.
    explicit WholeBodyIKDeployNode(
        const YAML::Node& whole_body_cfg,
        const std::string& config_yaml_path,
        const std::string& node_name,
        const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

private:
    // One zero-velocity hold frame on whichever output link is active, built with
    // the same conventions as the normal solve output (wheel-centre base pose,
    // 17 body joints, gripper pass-through).
    void PublishHoldFrame(const RobotState& state, const Eigen::Vector2d& gripper);

    void SolveAndPublish();
    void OnBodyState(const sensor_msgs::msg::JointState::SharedPtr msg);
    void OnTargetPose(const geometry_msgs::msg::PoseArray::SharedPtr msg);
    void OnTargetGripper(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
    void OnRealtimeReference(const sensor_msgs::msg::JointState::SharedPtr msg);
    void OnPointCloud(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    // Explicit chassis target (see baselink_target_pose_enable_). Requires exactly
    // one pose; frame_id must be map_frame_id_ or base_frame_id_ (TF-converted to
    // map, same convention as ParseTargetPoses). All-NaN pose is dropped (treated
    // as "no target this message", not an error). Extracts yaw only — z/roll/pitch
    // are ignored, matching the planar chassis assumption elsewhere in this file.
    void OnBaselinkTargetPose(const geometry_msgs::msg::PoseArray::SharedPtr msg);

    bool ReceiveExternalInputs();
    std::vector<EndEffectorPose> ParseTargetPoses(
        const geometry_msgs::msg::PoseArray& msg,
        bool keep_unspecified_hand_at_current_pose);

    // Returns true if ALL 7 components (xyz + xyzw) are NaN → hand intentionally disabled.
    // Throws std::invalid_argument if only SOME components are NaN (partial NaN = data error).
    static bool IsPoseDisabled(const geometry_msgs::msg::Pose& pose);
    // Query TF map→link_name directly and fill out_target; returns false on TF failure.
    bool SynthesizeHandPoseFromTF(const std::string& link_name, EndEffectorPose& out_target);

    void PublishIterationInputs(
        const std::vector<EndEffectorPose>& targets,
        const RobotState& state,
        const Eigen::Vector3d& base_pos,
        const Eigen::Matrix3d& base_rot,
        const rclcpp::Time& stamp,
        const InputSourceConfig& active_cfg);

    WbcOutputOptions outputOptions() const;

    // Parameters — global (physical constraints + output config)
    std::string urdf_path_;
    std::string config_yaml_path_;
    std::string map_frame_id_;
    std::string base_frame_id_;
    std::string left_end_effector_link_;
    std::string right_end_effector_link_;
    double time_step_;
    // ik_options.publish_period_s. Zero means "follow time_step_" so an unconfigured
    // deployment behaves exactly as before.
    double publish_period_s_ = 0.0;
    // The spacing between published points, and therefore the speed the
    // downstream plays them at: mpc_controller drives its playback cursor off the
    // points' absolute times, advancing one point per spacing. time_step_ -- which
    // is also the wall timer period and the lazy_base filter dt -- is the wrong
    // quantity for that. Resolved once in the constructor.
    double exec_step_s_ = 0.0;
    double base_link_to_vehicle_x_;
    double base_link_to_vehicle_y_;
    bool publish_velocity_;
    double cmd_vel_deadzone_;
    // Global: reference task drives base_yaw toward the midpoint of the two hands.
    bool chassis_yaw_follow_hand_midpoint_;
    // Optional live reference-state input. Disabled by default so deployments keep
    // the existing YAML-only reference behavior unless explicitly enabled.
    bool realtime_reference_enable_ = false;
    double realtime_reference_stale_timeout_s_ = 0.5;
    bool realtime_reference_overrides_yaw_ = true;
    double realtime_reference_max_xy_jump_m_ = 0.0;
    bool realtime_reference_require_map_frame_ = true;
    std::string realtime_reference_topic_;
    bool use_rm_ctrn_base_joints_;  // global: affects output joint names + rm_ctrn velocity
    bool publish_iteration_inputs_;
    bool enable_trajectory_smoothing_;
    int smoothing_max_iterations_;
    // Lazy base: pose-level deadzone + 2nd-order low-pass on the chassis command.
    // Off by default; when off the refinement loop takes the original code path.
    bool lazy_base_enable_ = false;
    // When true (default) the refinement loop alternates full-body and fixed-base
    // solves. When false every iteration keeps the chassis enabled and only the
    // filter integration differs from the non-lazy path — useful for isolating
    // whether a convergence change comes from the deadzone or from the alternation.
    bool lazy_base_alternate_ = true;
    // Length (in refinement iterations) of each full-body / fixed-base block when
    // lazy_base_alternate_ is on. 1 reproduces the original per-iteration
    // interleave, which puts BOTH solve modes inside the published window
    // (publish_last_m_points trailing iterations) and therefore publishes a
    // trajectory whose arm velocities flip sign every point -- the two modes
    // disagree about whether the base or the arms supply the yaw, so adjacent
    // points command opposite arm motion. Setting this to at least the published
    // window length keeps the whole published window in one mode.
    int lazy_base_alternate_period_ = 1;
    // When true, the filter's own internal state (q_d, q_b, velocities, axis
    // states) persists across real control cycles instead of being reset to the
    // measured pose every cycle (see NudgeFilteredPoseToward below for the only
    // remaining use of the measurement). Off by default: with this false the
    // node calls InitFrom() every cycle exactly as before, so the switch cannot
    // change behavior unless explicitly turned on.
    bool lazy_base_persist_across_ticks_ = false;
    // Gain (0..1) for nudging the filtered pose q_b toward the measured chassis
    // pose once per cycle when persistence is on, to bound long-run drift
    // without discarding accumulated demand the way a hard reset would.
    // Only consulted when lazy_base_persist_across_ticks_ is true.
    double lazy_base_drift_correction_gain_ = 0.0;
    // Explicit chassis target pose (/baselink_target_pose): when enabled and fresh,
    // the arms' own solve always runs fixed-base (enable_chassis=false) and the lazy
    // base filter's q_d is assigned directly from this topic (UpdateTarget) instead
    // of being integrated from the arm-driven chassis velocity (Update). Off by
    // default; requires lazy_base_enable_ so there is a filter to feed. See
    // WbcPreprocess for the per-cycle snapshot and OnBaselinkTargetPose for
    // the subscription callback.
    bool baselink_target_pose_enable_ = false;
    std::string baselink_target_pose_topic_ = "/baselink_target_pose";
    // If no message has been received within this many seconds, the cycle falls
    // back to the existing arm-driven chassis path exactly as if this feature were
    // disabled. <= 0 would mean "never fall back", which is refused at load time —
    // an explicit chassis target source going silent must not be treated as "still
    // valid forever".
    double baselink_target_pose_stale_timeout_s_ = 1.0;
    // Target-stream watchdog. When the input source has not delivered a
    // target_pose for longer than this many seconds the stream is considered dead
    // (source died, bag ended, publisher paused) and the node stops solving:
    // on the transition into the stale state it publishes exactly one
    // zero-velocity hold frame, then goes quiet until messages resume.
    // <= 0 disables the watchdog entirely.
    double target_stale_timeout_s_ = 3.0;
    // Configuration only; filter state and iteration advancement belong to Solver.
    embodied_robot_model::LazyBaseOptions lazy_base_options_;

    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr baselink_target_pose_sub_;

    std::array<double, 22> acceleration_limits_;
    std::string mpc_trajectory_topic_;
    // Untrimmed iteration trajectory, published alongside mpc_trajectory_topic_.
    std::string full_wbc_mpc_trajectory_topic_;
    std::string body_state_topic_;

    // Environment collision avoidance (global)
    std::unique_ptr<embodied_robot_ros::EnvironmentMap> environment_map_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
    std::string cloud_topic_;  // empty = disabled
    // Single input source configuration (YAML deploy_config.input_source).
    // The former per-source vector (model/auto/default) has been collapsed to one.
    InputSourceConfig input_cfg_;

    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr target_pose_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr target_gripper_sub_;
    std::shared_ptr<ik::Preprocess> preprocess_;

    // Core
    std::shared_ptr<const ik::JacobianModelDescription> model_description_;
    std::unique_ptr<ik::Solver> solver_;
    std::shared_ptr<const ik::SolverState> published_history_;
    // TF
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;

    // ROS
    // solve_cb_group_: MutuallyExclusive group for the solve timer only.
    // sub_cb_group_: separate MutuallyExclusive group for input subscriptions.
    //   Callbacks decode messages into Preprocess events; the adapter lock
    //   serializes reception with complete snapshot preparation.
    // cloud_cb_group_: separate MutuallyExclusive group for point cloud subscription.
    //   Isolated to prevent TF lookup blocking in OnPointCloud from delaying
    //   critical input callbacks (body_state, target_pose).
    rclcpp::CallbackGroup::SharedPtr cb_group_;       // solve timer
    rclcpp::CallbackGroup::SharedPtr sub_cb_group_;   // input subscriptions
    rclcpp::CallbackGroup::SharedPtr cloud_cb_group_; // point cloud subscription
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr body_state_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr realtime_reference_sub_;
    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr mpc_trajectory_pub_;
    // Full (untrimmed) iteration trajectory. Never smoothed, so point i maps 1:1 to
    // refinement iteration i.
    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr
        full_wbc_mpc_trajectory_pub_;

    // Input snapshot publishers (enabled by publish_iteration_inputs)
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr target_pose_input_pub_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr body_state_input_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr tf_map_base_input_pub_;
    // /ik_config_input: transient_local so late subscribers get the config immediately
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr ik_config_input_pub_;

    rclcpp::TimerBase::SharedPtr solve_timer_;
};
}
