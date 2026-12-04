#ifndef MPC_CONTROLLER_DIRECT_CMD_VEL_SMOOTHER_H_
#define MPC_CONTROLLER_DIRECT_CMD_VEL_SMOOTHER_H_

#include "geometry_msgs/msg/twist.hpp"

struct DirectCmdVelSmootherConfig {
    bool enabled = false;
    double tau_sec = 0.25;
    double dt_cap_sec = 0.05;
    double max_accel_x = 0.25;
    double max_accel_y = 0.25;
    double max_domega = 0.20;
};

// Publish-thread-owned deterministic transform. Time is supplied by the caller;
// this object owns no ROS clock, publisher, mutex, or cross-thread lifecycle.
class DirectCmdVelSmoother {
public:
    explicit DirectCmdVelSmoother(
        const DirectCmdVelSmootherConfig& config = {});

    geometry_msgs::msg::Twist update(
        const geometry_msgs::msg::Twist& target, double now_sec);
    static void applyDeadband(
        geometry_msgs::msg::Twist& command,
        double linear_deadband,
        double angular_deadband);
    void reset();
    bool hasHistory() const { return has_history_; }

private:
    DirectCmdVelSmootherConfig config_;
    geometry_msgs::msg::Twist last_command_;
    double last_time_sec_ = 0.0;
    bool has_history_ = false;
};

#endif  // MPC_CONTROLLER_DIRECT_CMD_VEL_SMOOTHER_H_
