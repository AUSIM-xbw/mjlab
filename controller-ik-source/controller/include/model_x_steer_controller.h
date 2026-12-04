#ifndef MPC_MODEL_X_STEER_CONTROLLER_H_
#define MPC_MODEL_X_STEER_CONTROLLER_H_

#include <array>

#include "mpc_common.h"
#include "sensor_msgs/msg/joint_state.hpp"

struct ModelXSteerConfig {
    bool enabled = false;
    double chassis_length = 0.32;
    double chassis_width = 0.25;
    double kp = 2.0;
    double kd = 0.12;
    double max_velocity_rad_s = 1.20;
    double error_deadband = 0.003;
    double target_delta_threshold = 0.0005;
};

// Publish-thread-owned MODEL-mode steering override. It owns the derivative
// history so leaving/re-entering MODEL cannot inherit stale error state.
class ModelXSteerController {
public:
    void configure(const ModelXSteerConfig& config);
    bool apply(sensor_msgs::msg::JointState& body_cmd,
               const FeedbackSnapshot& feedback,
               bool model_active);
    void reset();

    std::array<double, 4> targets() const;

private:
    ModelXSteerConfig config_;
    std::array<double, 4> last_error_ = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> last_target_ = {0.0, 0.0, 0.0, 0.0};
    bool was_active_ = false;
};

#endif  // MPC_MODEL_X_STEER_CONTROLLER_H_
