#include "transport/ros/wbc_node.h"
namespace embodied_robot_deploy {
void WholeBodyIKDeployNode::SolveAndPublish() {
    if (!ReceiveExternalInputs()) return;
    auto prepared = preprocess_->takePrepared("jacobian", now().nanoseconds(),
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    if (prepared.reset_solver) {
        solver_->reset({prepared.message});
        published_history_.reset();
    }
    const auto context = std::dynamic_pointer_cast<const WbcPublication>(prepared.publication);
    if (!context) {
        if (!prepared.message.empty()) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 20000, "%s", prepared.message.c_str());
        }
        return;
    }
    if (prepared.kind == ik::PreparedInput::Kind::Stop) {
        PublishHoldFrame(context->state, context->gripper);
        LOG_WARN("%s", prepared.message.c_str());
        return;
    }
    if (prepared.kind != ik::PreparedInput::Kind::Solve) return;
    const auto& state_snapshot = context->state;
    const auto& targets_snapshot = context->targets;
    const auto& gripper_snapshot = context->gripper;
    const auto* active_cfg = &input_cfg_;
    const int iter_max = active_cfg->refinement_iterations;
    const double iter_tms = active_cfg->max_iteration_time_ms;
    const auto solved = solver_->step(prepared.frame, {0, published_history_});
    const auto output = std::dynamic_pointer_cast<const ik::JacobianOutput>(solved.output);
    if (solved.status != ik::SolverStatus::Ready || !output) {
        LOG_WARN("Jacobian Solver failed: %s", solved.message.c_str());
        return;
    }
    for (std::size_t i = 0; i < output->iterations.size(); ++i) {
        if (output->iterations[i].solve_ms > iter_tms) {
            LOG_WARN("Iteration %zu/%d took %.2fms (> %.1fms threshold)",
                i + 1, iter_max, output->iterations[i].solve_ms, iter_tms);
        }
    }
    const double cycle_period_ms = time_step_ * 1000.0;
    if (output->total_solve_ms > cycle_period_ms) {
        LOG_WARN("Total iteration time %.2fms exceeds cycle period %.2fms (N=%d)",
                 output->total_solve_ms, cycle_period_ms, iter_max);
    }

    const auto plan = WbcPostprocess(outputOptions()).prepare(*output, *active_cfg,
        state_snapshot, targets_snapshot, gripper_snapshot, now());
    if (publish_iteration_inputs_) {
        PublishIterationInputs(targets_snapshot, state_snapshot,
            state_snapshot.base_pos, state_snapshot.base_rot, plan.command.header.stamp, *active_cfg);
    }
    mpc_trajectory_pub_->publish(plan.command);
    if (plan.diagnostic) full_wbc_mpc_trajectory_pub_->publish(*plan.diagnostic);
    ik::recordPublication(solved, true, published_history_);
}
}
