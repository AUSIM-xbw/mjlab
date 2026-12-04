#ifndef MPC_CONTROLLER_WB_TRAJECTORY_MANAGER_H_
#define MPC_CONTROLLER_WB_TRAJECTORY_MANAGER_H_

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>

#include <rclcpp/rclcpp.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "mpc_common.h"
#include "work_chain_state_machine.h"

struct WbParams;

// Solve-thread-owned lifecycle manager for WB trajectories. It deliberately
// does not solve, publish, or lock the plan snapshot used by the publish thread.
class WbTrajectoryManager {
public:
    WbTrajectoryManager(const WbParams& params,
                        rclcpp::Clock::SharedPtr clock,
                        rclcpp::Logger logger,
                        WorkChainStateMachine& state_machine,
                        std::atomic<int>& chassis_goal_deadzone_scale_x10,
                        bool accept_future_references = false);

    void ingestPending(const WbRuntimeData& data, double start_sec);
    ActivateResult activateIfReady(double now_sec, bool has_odom, bool has_body_state,
                                   bool& finish_sign_published,
                                   const std::function<bool(const PendingData<WbRuntimeData>&)>& admit = {});

    void resetPending() { pending_.reset(); }
    void resetHolding() { holding_.reset(); }
    bool pendingReady(double now_sec) const {
        return pending_.valid && (accept_future_references_ || pending_.ready(now_sec));
    }
    bool pendingValid() const { return pending_.valid; }
    bool pendingStop() const { return pending_.valid && pending_.traj.stop_requested; }
    double pendingStartTimeSec() const { return pending_.start_time_sec; }
    double runningStartTimeSec() const { return running_.start_time_sec; }
    uint64_t runningRevision() const { return running_revision_; }
    double lastReferenceUpdateSec() const { return last_reference_update_sec_; }

    PendingData<WbRuntimeData>& running() { return running_; }
    const PendingData<WbRuntimeData>& running() const { return running_; }
    PendingData<WbRuntimeData>& holding() { return holding_; }
    const PendingData<WbRuntimeData>& holding() const { return holding_; }
    void setHolding(const WbRuntimeData& data, double start_sec) {
        holding_.set(data, start_sec);
    }

    void ingestIkOverride(
        const std::shared_ptr<trajectory_msgs::msg::JointTrajectory>& ik);
    void activateIkOverride();
    bool hasActiveIkOverride() const { return ik_override_active_ != nullptr; }
    void applyActiveIkOverride();

private:
    const WbParams& params_;
    rclcpp::Clock::SharedPtr clock_;
    rclcpp::Logger logger_;
    WorkChainStateMachine& state_machine_;
    std::atomic<int>& chassis_goal_deadzone_scale_x10_;

    const bool accept_future_references_ = false;
    uint64_t running_revision_=0; // successful reference activation or IK patch
    double last_reference_update_sec_ = -1e9; // solver-thread owned, never reset by rolling input
    PendingData<WbRuntimeData> pending_;
    PendingData<WbRuntimeData> running_;
    PendingData<WbRuntimeData> holding_;
    std::shared_ptr<trajectory_msgs::msg::JointTrajectory> ik_override_pending_;
    std::shared_ptr<trajectory_msgs::msg::JointTrajectory> ik_override_active_;
};

#endif
