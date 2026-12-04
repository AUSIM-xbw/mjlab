#include "solver/skeleton_wbc/retarget_solver.h"

#include <chrono>
#include <cmath>
#include <limits>

namespace analytic_ik_service {

void RetargetSolverState::commit(const RetargetSolution& solution)
{
    if (solution.valid && solution.body.enabled.any()) {
        if (solution.body.enabled.left) {
            left_reference = solution.left;
            left_theta = solution.body.leftTheta;
            has_left = true;
        }
        if (solution.body.enabled.right) {
            right_reference = solution.right;
            right_theta = solution.body.rightTheta;
            has_right = true;
        }
        committed = solution;
        has_committed = true;
    }
}

RetargetSolution solveRetargetFrame(
    WholeBodyKinematic& solver,
    const human2robot::AnalyticIKInput& input,
    const RetargetSolveOptions& options,
    const RetargetSolverState& state)
{
    RetargetSolution result;
    result.requested = input;
    result.body = input;
    const auto enabled = input.enabled;
    if (!enabled.any()) {
        result.error = "no enabled arms";
        return result;
    }
    if (solver.pWaistKine->waistType != WaistType::kLift ||
        !std::isfinite(options.theta_step) || options.theta_step <= 0.0f ||
        (enabled.left && (!input.leftAnalyticEE.allFinite() || !std::isfinite(input.leftTheta))) ||
        (enabled.right && (!input.rightAnalyticEE.allFinite() || !std::isfinite(input.rightTheta)))) {
        result.error = "invalid IK input/options or unsupported non-lift waist";
        return result;
    }
    for (float value : {input.chassisX, input.chassisY, input.chassisYaw,
                       input.waistHeight, input.waistPitch, input.waistYaw}) {
        if (!std::isfinite(value)) {
            result.error = "non-finite IK input";
            return result;
        }
    }
    if (enabled.left && state.has_left) result.left = state.left_reference;
    if (enabled.right && state.has_right) result.right = state.right_reference;
    auto& body = result.body;
    // The low-level APIs transform both matrices before checking enable flags.
    // Keep unused arguments finite without treating them as real constraints.
    if (!enabled.left) {
        body.leftAnalyticEE.setIdentity();
        body.leftTheta = 0.0f;
    }
    if (!enabled.right) {
        body.rightAnalyticEE.setIdentity();
        body.rightTheta = 0.0f;
    }
    // Match the original adapter: physical waist limits apply before IK and
    // the same clipped body state is published. Keep the original in diagnostics.
    solver.pWaistKine->clampJoints(body.waistHeight, body.waistPitch, body.waistYaw);
    result.waist_clamped = body.waistHeight != input.waistHeight ||
        body.waistPitch != input.waistPitch || body.waistYaw != input.waistYaw;
    const auto start = std::chrono::steady_clock::now();
    std::pair<bool, bool> success;
    // Both modes receive world analytic EE targets calibrated by retarget.cpp
    // from the unified left/right_arm.target_pose_link8_T_ee. Only change the
    // world/base reference frame here; never reapply the local EE calibration.
    if (options.mode == RetargetSolverMode::Theta) {
        Eigen::Matrix4f world_base = Eigen::Matrix4f::Identity();
        world_base.topLeftCorner<3, 3>() =
            Eigen::AngleAxisf(body.chassisYaw, Eigen::Vector3f::UnitZ()).toRotationMatrix();
        world_base(0, 3) = body.chassisX;
        world_base(1, 3) = body.chassisY;
        // retarget 链路刻意不走连续 IK 重构：本链路的目标由人体骨架反算，相对当前
        // 关节位置是【跳变】的，而重构版以「上一发布指令」为 reference 做连续小步推进，
        // 语义不匹配（实测每帧 44 个分支全被拒、IK 恒失败）。因此这里走酒店版的自由
        // 求解入口 solveWithThetaSamplingFree，无 continuity / reference 锚定。
        success = solver.solveWithThetaSamplingFree(
            result.left, result.right,
            world_base.inverse() * body.leftAnalyticEE,
            world_base.inverse() * body.rightAnalyticEE,
            enabled.left, enabled.right, body.waistHeight, body.waistPitch, body.waistYaw,
            body.leftTheta, body.rightTheta, options.theta_step, &result.arms);
    } else {
        ChassisWaistIkInput candidate;
        candidate.chassis = {body.chassisX, body.chassisY, body.chassisYaw};
        candidate.waistHeight = body.waistHeight;
        candidate.waistPitch = body.waistPitch;
        candidate.waistYaw = body.waistYaw;
        candidate.leftTheta = body.leftTheta;
        candidate.rightTheta = body.rightTheta;
        candidate.worldTLeftTarget = body.leftAnalyticEE;
        candidate.worldTRightTarget = body.rightAnalyticEE;
        if (options.temporal_smoothing && state.has_committed) {
            const auto& previous = state.committed.body;
            candidate.hasPreviousBodyState = true;
            candidate.previousChassis = {previous.chassisX, previous.chassisY, previous.chassisYaw};
            candidate.previousWaistHeight = previous.waistHeight;
            candidate.previousWaistPitch = previous.waistPitch;
            candidate.previousWaistYaw = previous.waistYaw;
        }
        success = solver.solveWithChassisWaistSampling(
            result.left, result.right, candidate, enabled.left, enabled.right, result.search);
        result.arms = result.search.armDetail;
        body.chassisX = result.search.chassis.x;
        body.chassisY = result.search.chassis.y;
        body.chassisYaw = result.search.chassis.yaw;
        body.waistHeight = result.search.waistHeight;
        body.waistPitch = result.search.waistPitch;
        body.waistYaw = result.search.waistYaw;
    }
    result.solve_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    result.valid =
        (!enabled.left || (success.first && result.left.size() == 7 && result.left.allFinite())) &&
        (!enabled.right || (success.second && result.right.size() == 7 && result.right.allFinite()));
    result.exact = result.valid &&
        (!enabled.left || (result.arms.leftExact && !result.arms.leftReachClamped)) &&
        (!enabled.right || (result.arms.rightExact && !result.arms.rightReachClamped));
    // Disabled arms are not solved results, even though the low-level API
    // returns success=true for them to express a vacuously satisfied constraint.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    if (!enabled.left) {
        result.left.setConstant(nan);
        result.arms.leftSuccess = false;
        body.leftTheta = 0.0f;
    }
    if (!enabled.right) {
        result.right.setConstant(nan);
        result.arms.rightSuccess = false;
        body.rightTheta = 0.0f;
    }
    if (!result.valid) {
        result.error = "no finite IK solution for all enabled arms";
    }
    return result;
}

}  // namespace analytic_ik_service
