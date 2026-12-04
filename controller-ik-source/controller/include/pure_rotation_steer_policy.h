#ifndef MPC_CONTROLLER_PURE_ROTATION_STEER_POLICY_H_
#define MPC_CONTROLLER_PURE_ROTATION_STEER_POLICY_H_

#include <array>
#include <optional>

namespace mpc_controller {

struct CanonicalPureRotationCommand {
    std::array<double, 4> steer_targets{};
    std::array<double, 4> hub_velocities{};
    bool lock_entry = false;
};

// Publish-thread-owned confirmation state for the one accepted physical steer
// representation of in-place rotation. Frames before confirmation deliberately
// return no override so the existing continuity IK remains authoritative.
class PureRotationSteerPolicy {
public:
    explicit PureRotationSteerPolicy(bool enabled = false,
                                     int confirmation_frames = 5);

    void setEnabled(bool enabled);
    bool enabled() const { return enabled_; }
    int consecutiveFrames() const { return consecutive_frames_; }
    void reset();

    std::optional<CanonicalPureRotationCommand> update(
        double vx,
        double vy,
        double omega,
        double chassis_length,
        double chassis_width,
        double wheel_radius,
        const std::array<int, 4>& hub_direction_signs);

private:
    bool enabled_ = false;
    int confirmation_frames_ = 5;
    int consecutive_frames_ = 0;
};

}  // namespace mpc_controller

#endif  // MPC_CONTROLLER_PURE_ROTATION_STEER_POLICY_H_
