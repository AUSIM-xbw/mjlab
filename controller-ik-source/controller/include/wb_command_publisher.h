#ifndef MPC_CONTROLLER_WB_COMMAND_PUBLISHER_H_
#define MPC_CONTROLLER_WB_COMMAND_PUBLISHER_H_

#include <array>
#include <atomic>
#include <memory>

#include <Eigen/Eigen>
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "four_wis_kinematics.h"
#include "direct_cmd_vel_smoother.h"
#include "mpc_common.h"
#include "wb_relative_frame.h"

struct WbParams;

// Publish-thread-only conversion of a solved WB plan into actuator commands.
// The plan itself is owned and synchronized by WbChain; this class owns only
// state that is updated while publishing (PD and steering histories).
class WbCommandPublisher {
public:
    WbCommandPublisher(const WbParams& params,
                       rclcpp::Clock::SharedPtr clock,
                       rclcpp::Logger logger,
                       const WbRelativeFrame* relative_frame = nullptr);

    void applyLimitAndFill(sensor_msgs::msg::JointState& body_cmd,
                           geometry_msgs::msg::Twist& cmd_vel,
                           const WbControlPlan& plan,
                           int idx,
                           const FeedbackSnapshot& fb,
                           bool drop_chassis);
    void requestDirectCmdVelReset() {
        direct_cmd_vel_reset_requested_.store(true, std::memory_order_release);
    }
    // Chassis stage shared by both backends; never changes upper-body q/v/a.
    void fillChassis(sensor_msgs::msg::JointState& body_cmd,
                     geometry_msgs::msg::Twist& cmd_vel,
                     const geometry_msgs::msg::Twist& velocity,
                     bool has_base, bool base_direct,
                     const FeedbackSnapshot& fb);

private:
    geometry_msgs::msg::Twist transformPlanarVelocityToBaseLink(
        const geometry_msgs::msg::Twist& world_velocity,
        double base_yaw_in_world) const;

    bool buildBodyCmdFromPoint(const sensor_msgs::msg::JointState& point,
                               sensor_msgs::msg::JointState& body_cmd,
                               const FeedbackSnapshot& fb);

    void fillBodyCmdChassisFromVW(const geometry_msgs::msg::Twist& cmd_vel,
                                  sensor_msgs::msg::JointState& body_cmd,
                                  const FeedbackSnapshot& fb);

    const WbParams& p_;
    rclcpp::Clock::SharedPtr clock_;
    rclcpp::Logger logger_;
    const WbRelativeFrame* relative_frame_ = nullptr;

    Eigen::VectorXd last_body_cmd_pos_;
    Eigen::VectorXd last_body_err_pos_;
    std::array<double, 4> last_steer_position_rad_ = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> last_steer_position_error_rad_ = {0.0, 0.0, 0.0, 0.0};
    bool has_steer_target_history_ = false;
    DirectCmdVelSmoother direct_cmd_vel_smoother_;
    std::atomic<bool> direct_cmd_vel_reset_requested_{false};
    std::unique_ptr<mpc_controller::FourWISKinematics> kinematics_;
};

#endif  // MPC_CONTROLLER_WB_COMMAND_PUBLISHER_H_
