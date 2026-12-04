#ifndef VISERVO_BODY_COMMAND_LIMITER_H
#define VISERVO_BODY_COMMAND_LIMITER_H

#include <string>
#include <unordered_map>
#include <vector>

#include "mpc_common.h"
#include "sensor_msgs/msg/joint_state.hpp"

struct ViservoBodyCommandLimiterConfig {
    double position_feedback_kp = 3.0;
    double position_feedback_kd = 0.0;
    double fallback_dt_sec = 0.01;
    std::unordered_map<std::string, JointLimitConfig> joint_limits;
};

struct ViservoBodyCommandLimiterResult {
    bool ok = true;
    std::string missing_limit_joint;
    std::vector<std::string> dropped_nonfinite_feedback;
    std::vector<std::string> position_risk_joints;
};

// Publish-thread-owned VISERVO upper-body PD and safety history.
class ViservoBodyCommandLimiter {
public:
    explicit ViservoBodyCommandLimiter(ViservoBodyCommandLimiterConfig config);

    ViservoBodyCommandLimiterResult apply(
        sensor_msgs::msg::JointState& command,
        const std::unordered_map<std::string, double>& measured_positions,
        double now_sec);

    void reset();

private:
    static bool usesAccelerationLimit(const std::string& joint_name);
    double validDt(double now_sec) const;
    void resetForJointOrder(const std::vector<std::string>& names);

    ViservoBodyCommandLimiterConfig config_;
    std::vector<std::string> joint_order_;
    std::vector<double> last_command_positions_;
    std::vector<double> last_position_errors_;
    std::vector<double> last_command_velocities_;
    double last_command_time_sec_ = 0.0;
    bool has_velocity_history_ = false;
};

#endif  // VISERVO_BODY_COMMAND_LIMITER_H
