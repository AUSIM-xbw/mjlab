#pragma once
#include "runtime/reset/reset_types.h"
#include "runtime/startup/startup.h"
#include "common/solver.h"
namespace ik::runtime {
class SolverExecutor;
// Owns physical reset orchestration; Solver::reset only recovers algorithm state.
// All action callbacks and process() execute on the runtime main thread.
class ResetCoordinator {
public:
    ResetCoordinator(const std::shared_ptr<MQ02_Ros>& node, SolverExecutor& solver,
        const MQ02GeneralConfig& config, JointCommands& commands);
    bool process(std::chrono::steady_clock::time_point loop_start,
        std::shared_ptr<const ik::SolverState>& published_history);
private:
    bool syncAfterReset(const MQ02_Ros::BodyStateSnapshot& feedback, bool completed);
    const std::shared_ptr<MQ02_Ros> mq02_ros_node;
    SolverExecutor& solver;
    const MQ02GeneralConfig& generalConfig;
    Eigen::VectorXf& waistJointCmd;
    Eigen::VectorXf& leftJointCmd;
    Eigen::VectorXf& rightJointCmd;
    float& leftGripperCmd;
    float& rightGripperCmd;
    std::chrono::nanoseconds mainLoopPeriod;
    std::chrono::nanoseconds resetPublishPeriod;
    ResetExecutionState reset_state;
    Eigen::VectorXf resetHomeWaistPublishInput;
    bool resetThetaSeedSyncPending = false;
    rclcpp_action::Server<ResetToHome>::SharedPtr reset_action_server;
};
}
