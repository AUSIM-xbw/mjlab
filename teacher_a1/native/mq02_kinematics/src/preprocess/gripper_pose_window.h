#ifndef ANALYTIC_IK_SERVICE_GRIPPER_POSE_WINDOW_H
#define ANALYTIC_IK_SERVICE_GRIPPER_POSE_WINDOW_H

#include <chrono>
#include <optional>

// Per-source receipt time, not header time: independent gripper events remain pending
// while a pose stream is active. This is a bounded coalescing delay, not a pose replay.
class GripperPoseWindow
{
public:
    using Clock = std::chrono::steady_clock;

    void receivedPose(Clock::time_point now) { last_pose_ = now; }
    void clear() { last_pose_.reset(); }
    bool deferGripper(Clock::time_point now) const
    {
        return last_pose_ && now - *last_pose_ < std::chrono::milliseconds(40);
    }

private:
    std::optional<Clock::time_point> last_pose_;
};

#endif
