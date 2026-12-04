#ifndef _MPC_H_
#define _MPC_H_

#include <vector>
#include <string>
#include <mutex>
#include <atomic>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <array>
#include <utility>

#include <rclcpp/rclcpp.hpp>
#include <Eigen/Eigen>

#include "morphi_msgs/msg/nav_poly_traj.hpp"
#include "morphi_msgs/msg/ddi_snapshot_trigger_msg.hpp"
#include "morphi_msgs/msg/fsm_state.hpp"
#include "mpc_controller/msg/teacher_acceleration.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/int8.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"

#include "mpc_common.h"
#include "four_wis_kinematics.h"
#include "pure_rotation_steer_policy.h"
#include "ddr_chain.h"
#include "wb_chain.h"
#include "viservo_chain.h"
#include "wheel_odom.h"
#include "controller_command_pipeline.h"
#include "controller_coordinator.h"
#include "controller_inbox.h"
#include "controller_ddi_monitors.h"
#include "work_chain_state_machine.h"
#include "controller_parameter_loader.h"
#include "chassis_parameter_loader.h"
#include "wb_relative_frame.h"
#include "force_control/forcectrl_processor.hpp"
#include "force_control/shared_trajectory.hpp"

namespace mpc_controller {
bool isRk3588();
}

// 发布线程独占的 4WIS 参数与历史，供停车死区和 MODEL 独立速度复用。
// MpcController owns this independently of WbChain/DdrChain/VIservo_chain's steer history,
// so applyChassisGoalDeadzone can re-solve the chassis motors from the (partially) zeroed
// cmd_vel without double-updating any active chain's PD state.
struct ChassisDeadzoneIK {
    // Geometry
    double length = 0.32, width = 0.25, wheel_radius = 0.075;
    // Velocity limits
    double vx_limit = 1.5, vy_limit = 1.5, omega_z_limit = 2.5;
    // Direction compensation
    double omega_z_dir_sign = 1.0;
    std::array<int, 4> hub_signs = {1, -1, -1, 1};
    // Steer PD gains and limits
    double steer_kp = 6.0, steer_kd = 0.5;
    double steer_max_vel = 6.283;
    double steer_static_hold_error_deadband = 0.001;
    double steer_static_hold_target_delta_threshold = 0.000001;
    std::array<std::pair<double, double>, 4> steer_limits =
        {{{-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}}};
    // 发布线程独占舵角历史；MODEL 新会话初始化后由 4WIS 逆解更新。
    std::array<double, 4> last_steer_position_rad = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> last_steer_position_error_rad = {0.0, 0.0, 0.0, 0.0};
    bool has_steer_target_history = false;
    bool pure_rotation_steer_lock_enabled = false;
    mpc_controller::PureRotationSteerPolicy pure_rotation_steer_policy;
    // Four-wheel independent steering kinematics solver
    std::unique_ptr<mpc_controller::FourWISKinematics> kinematics;
};

class MpcController : public rclcpp::Node {

    public:
        MpcController();
        ~MpcController();

    private:
        // ---- state machine (shared with chains by reference) ----
        WorkChainStateMachine state_machine_;

        std::atomic<int> chassis_goal_deadzone_scale_x10_{10};

        // ---- chains ----
        std::unique_ptr<DdrChain> ddr_chain_;
        std::unique_ptr<WbChain>  wb_chain_;
        bool force_mode_ = false; // startup selection shared by both chains and torque feedforward
        bool forcectrl_processor_enabled_ = true;
        bool waist_velocity_reduction_enabled_ = false; // body_state ingress only
        std::unique_ptr<VIservo_chain> viservo_chain_;
        std::unique_ptr<force_control::SharedTrajectory> shared_trajectory_;
        std::unique_ptr<force_control::ForcectrlProcessor> forcectrl_processor_;
        force_control::SharedTrajectory* sharedTrajectory() const noexcept {
            return shared_trajectory_.get();
        }
        enum class DistillationMode { Off, Teacher, Policy };
        DistillationMode distillation_mode_ = DistillationMode::Off;
        rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr policy_acceleration_sub_;
        rclcpp::Publisher<mpc_controller::msg::TeacherAcceleration>::SharedPtr teacher_acceleration_pub_;
        std::pair<uint64_t, uint64_t> last_teacher_frame_{};
        bool teacher_has_reference_{false};  // guarded by shared_trajectory_mutex_
        class BrakeLogWriter;
        std::unique_ptr<BrakeLogWriter> brake_log_writer_;
        // Serializes FSM stops, source transitions and actual actuator publication,
        // including configurations without the shared trajectory backend.
        std::mutex shared_trajectory_mutex_;
    std::int64_t shared_source_event_stamp_ns_{0};
        ControllerInbox inbox_;
        std::atomic<uint64_t> solved_model_epoch_{0};
        std::atomic<uint64_t> solved_stop_revision_{0};
        ControllerCoordinator coordinator_;
        WbRelativeFrame wb_relative_frame_;
        sensor_msgs::msg::JointState last_published_body_cmd_;
        std::unordered_map<std::string, double> stop_hold_positions_;
        uint64_t stop_reference_sequence_{0};

        // Topic names are parameterized while keeping the original hard-coded
        // names as C++ defaults.
        std::string emergency_stop_topic_;
        std::string controller_stop_request_topic_;
        std::string cmd_vel_topic_;
        std::string odom_topic_;
        std::string ddr_traj_topic_;
        bool ddi_traj_stale_enabled_ = true;
        std::int64_t ddi_traj_stale_threshold_ms_ = 300;
        DdrTrajectoryAgeMonitor ddr_trajectory_age_monitor_;
        std::string wb_traj_topic_;
        std::string body_state_topic_;
        std::string gripper_ctrl_topic_;
        std::string fsm_state_topic_;
        std::string sequence_topic_;
        std::string cmd_vel_stamped_topic_;
        std::string body_cmd_topic_;
        std::string ref_path_topic_;
        std::string whole_body_base_path_topic_;
        std::string cmd_path_topic_;
        std::string ref_velocity_topic_;
        std::string real_velocity_topic_;
        std::string mpc_finish_sign_topic_;

        // VISERVO topic names from five command sources.
        std::string manual_ik_topic_;
        std::string auto_ik_topic_;
        std::string model_ik_topic_;
        std::string manual_cmd_vel_topic_;
        std::string model_cmd_vel_topic_;
        std::string model_chassis_cmd_vel_topic_;
        int64_t model_chassis_timeout_ns_ = 200000000;
        double model_chassis_linear_deadband_ = 0.01;   // vx/vy 死区，单位 m/s
        double model_chassis_angular_deadband_ = 0.05;  // wz 死区，单位 rad/s
        // 以下历史仅由发布线程访问；新 MODEL epoch 从当前舵角重新初始化。
        uint64_t model_chassis_publish_epoch_ = 0;
        bool model_chassis_was_active_ = false;
        std::string auto_cmd_vel_topic_;

        std::string wb_ik_override_topic_;

        // ---- subscriptions ----
        rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
        rclcpp::Subscription<morphi_msgs::msg::NavPolyTraj>::SharedPtr ddr_traj_sub_;
        rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr wb_traj_sub_;
        rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr body_state_sub_;
        rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr gripper_ctrl_sub_;
        rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr emergency_stop_sub_;
        rclcpp::Subscription<morphi_msgs::msg::FsmState>::SharedPtr fsm_state_sub_;
        rclcpp::Subscription<std_msgs::msg::Int8>::SharedPtr controller_stop_request_sub_;

        // VISERVO subscriptions from five command sources.
        rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr manual_ik_sub_;
        rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr auto_ik_sub_;
        rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr model_ik_sub_;
        rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr manual_cmd_vel_sub_;
        rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr model_cmd_vel_sub_;
        rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr model_chassis_cmd_vel_sub_;
        rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr auto_cmd_vel_sub_;

        rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr wb_ik_override_sub_;

        void OdomCallback(const nav_msgs::msg::Odometry::SharedPtr msg);
        void TrajCallback(const morphi_msgs::msg::NavPolyTraj::SharedPtr msg);
        void WholeBodyTrajCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg);
        void BodyStateCallback(sensor_msgs::msg::JointState::SharedPtr msg);
        void GripperCtrlCallback(const sensor_msgs::msg::JointState::SharedPtr msg);
        void emergencyStop(const std_msgs::msg::Bool::SharedPtr msg);
        void FsmStateCallback(const morphi_msgs::msg::FsmState::SharedPtr msg);
        void ControllerStopRequestCallback(const std_msgs::msg::Int8::SharedPtr msg);

        // VISERVO callbacks from five command sources.
        void ManualIkCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg);
        void AutoIkCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg);
        void ModelIkCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg);
        void ManualCmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg);
        void ModelCmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg);
        void ModelChassisCmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg);
        void AutoCmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg);

        void WbIkOverrideCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg);

        // ROS graph setup stays owned by the node, while its implementation lives
        // in mpc_ros_io.cpp with the callback adapters.
        void createSubscriptions(const ControllerQosParams& qos_params);
        void createPublishers(const ControllerTopicParams& topic_params);

        // ---- shared publishers ----
        rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
        rclcpp::Publisher<morphi_msgs::msg::DdiSnapshotTriggerMsg>::SharedPtr ddi_traj_stale_pub_;
        rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_vel_stamped_pub_;
        rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr body_cmd_pub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr sequence_pub_;
        rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr Ref_path_pub_;
        rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr Ref_path_wb_pub_;
        rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr whole_body_base_path_pub_;
        rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr cmd_path_pub_;
        rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr Ref_velocity_pub_;
        rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr Real_velocity_pub_;

        // Published (Int8, data=1) on the solve thread when any active chain finishes,
        // i.e. on a non-IDLE -> IDLE edge (WB_ACTIVE or DDR_ACTIVE -> IDLE).
        rclcpp::Publisher<std_msgs::msg::Int8>::SharedPtr mpc_finish_sign_pub_;

        // ---- threads ----
        std::atomic<bool> running_{false};
        std::thread solve_thread_;
        std::thread publish_thread_;

        std::thread odom_thread_;
        rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr      wheel_odom_pub_;
        rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr wheel_vel_pub_;
        rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr          wheel_odom_path_pub_;
        std::unique_ptr<WheelOdomComputer>                        wheel_odom_;

        double solve_rate_hz_ = 100.0;    // matches original CmdCallback rate
        double publish_rate_hz_ = 200.0;  // publish at 2× solve rate
        // Chassis goal deadzone thresholds (see applyChassisGoalDeadzone).
        double chassis_goal_deadzone_radius_xy_ = 0.02;   // meters
        double chassis_goal_deadzone_yaw_rad_ = 5.0 * M_PI / 180.0;  // radians (5 deg)
        // Chassis inverse-kinematics (params + state) for in-deadzone re-solve.
        ChassisDeadzoneIK chassis_dz_ik_;
        // Upper-body velocity deadzone (see applyUpperBodyVelocityDeadzone).
        double upper_body_velocity_deadzone_ = 0.02;   // rad/s; |v| below this -> 0
        double last_body_point_trust_delay_sec_ = 0.3;
        ControllerCommandPipeline command_pipeline_;
        std::unordered_set<std::string> publish_joint_names_;  // Supported joints present in the startup URDF.
        // Publish-thread fallback for joints outside the shared MPC owner.
        std::unordered_map<std::string,double> fallback_hold_positions_;
        void solveLoop();
        void publishLoop();
        void publishTeacherLoop();
        bool publishBodyCommand(sensor_msgs::msg::JointState& body_cmd);
        void publishTeacherAcceleration();
        void PolicyAccelerationCallback(const trajectory_msgs::msg::JointTrajectory& msg);
        void updateFeedbackAndState(FeedbackSnapshot& fb,
                                    WorkChainState& chain_state,
                                    UpperHoldState& hold_state);
        void clearPlansOnTransition();
        void recordLastPublishedCommands(const sensor_msgs::msg::JointState& body_cmd);  // 替代 stripChassisAndRecordBodyPoint
        void updateLastPublishedBodyPointFromBodyState(const std::unordered_map<std::string, double>& body_state_pos_map);
        void fillMissingJointsFromLastCommandOrNaN(
            sensor_msgs::msg::JointState& body_cmd,
            bool trajectory_viservo_active = false);
        void applyFeedbackFaultMask(sensor_msgs::msg::JointState& body_cmd,
                                    force_control::BodyCmdAux* aux = nullptr);
        void buildStoppedCommand(ControllerInbox::StopMode mode, const FeedbackSnapshot& feedback,
                                  sensor_msgs::msg::JointState& command, force_control::BodyCmdAux& aux);
        void augmentWithGripperCtrl(sensor_msgs::msg::JointState& body_cmd);
        // Publish-thread deadzone: when odom is within radius_xy + yaw_tol of the active
        // chain's trajectory endpoint (carried in FeedbackSnapshot), force the 8 chassis
        // motors to hold (position = body_state feedback, velocity = 0). Overwrites present
        // joints, appends missing.
        void applyChassisGoalDeadzone(sensor_msgs::msg::JointState& body_cmd,
                                      geometry_msgs::msg::Twist& cmd_vel,
                                      const FeedbackSnapshot& fb);
        // 4WIS inverse kinematics: solve the 8 chassis motors from a base_link-frame v/w and
        // overwrite them into body_cmd. 1:1 port of WbCommandPublisher::fillBodyCmdChassisFromVW (kp+kd
        // steer PD, static-hold deadband, ±π candidate selection against the last commanded
        // steer target) but backed by MpcController's OWN steer history members
        // (deadzone_last_steer_*), which no chain touches — so calling it in the publish thread
        // after readControlInto already ran the active chain's IK does not double-update any
        // chain's PD history.
        void solveChassisMotorsFromVW(const geometry_msgs::msg::Twist& cmd_vel,
                                      sensor_msgs::msg::JointState& body_cmd,
                                      const FeedbackSnapshot& fb);
        bool applyModelChassisCmdVel(sensor_msgs::msg::JointState& body_cmd,
                                      geometry_msgs::msg::Twist& cmd_vel,
                                      const FeedbackSnapshot& feedback, uint64_t epoch);
        void loadGripperCommandParams();
        void updateGripperCommandFromTrajectory(const trajectory_msgs::msg::JointTrajectory& traj,
                                                const char* source);
        void applyLegacyEffortDefaults(sensor_msgs::msg::JointState& body_cmd,
                                       bool trajectory_viservo_active) const;
        void applyGripperMitCommand(sensor_msgs::msg::JointState& body_cmd,
                                    const FeedbackSnapshot& fb);

        enum class GripperProfile {
            kLegacy,
            kMappingOnly,
        };
        GripperProfile gripper_profile_ = GripperProfile::kLegacy;

        // Legacy profile: configurable mapping and MIT defaults.
        bool gripper_mapping_enabled_ = false;
        double gripper_input_min_ = 0.0;
        double gripper_input_max_ = 1.0;
        double gripper_output_min_ = 0.0;
        double gripper_output_max_ = 1.0;
        double gripper_command_default_velocity_ = 90.0;
        double gripper_command_default_effort_ = 1.0;
        std::atomic<double> gripper_command_velocity_{90.0};
        std::atomic<double> gripper_command_effort_{1.0};
        std::array<GripperCommandValues, 2> gripper_joint_commands_;

        // mapping_only: map normalized targets and generate MIT velocity.
        double gripper_command_max_velocity_ = 9.42477796076938;
        double gripper_position_output_min_ = 0.05;
        double gripper_position_output_max_ = 0.95;

        // ---- logging ----
        void logPipelineState(const WorkChainState& cs, const UpperHoldState& hs);

        // ---- param helpers ----
        void declareParameters();
        void applyTopicParameters(const ControllerTopicParams& params);
        DdrParams loadDdrParams();
        WbParams  loadWbParams();
        ViservoParams loadViservoParams();
};

#endif
