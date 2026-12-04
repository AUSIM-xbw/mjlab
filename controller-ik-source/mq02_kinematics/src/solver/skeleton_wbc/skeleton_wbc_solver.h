#ifndef IK_SKELETON_WBC_SOLVER_H
#define IK_SKELETON_WBC_SOLVER_H

#include "common/solver.h"
#include "solver/skeleton_wbc/retarget_solver.h"

namespace ik {

struct SkeletonOptions : SolverOptions {
    YAML::Node config;
    analytic_ik_service::RetargetSolveOptions solve_options;
    std::optional<analytic_ik_service::RetargetConfig> mapping;
    // Startup validation for the legacy publisher's configured physical home.
    std::optional<std::array<float, 3>> reset_home;
};
struct SkeletonInput : SolverInput {
    // Exactly one representation is required. Decoded human input is mapped
    // inside this backend; already mapped input supports the legacy boundary.
    std::optional<analytic_ik_service::HumanMotionCaptureData> human;
    std::optional<human2robot::AnalyticIKInput> mapped;
    std::optional<human2robot::BasePose> measured_odom;
};
struct SkeletonState : SolverState {
    analytic_ik_service::RetargetSolverState retarget;
};
struct SkeletonOutput : SolverOutput {
    analytic_ik_service::RetargetSolution solution;
    std::optional<human2robot::RobotConstraints> constraints;
};

class SkeletonWbcSolver final : public Solver {
protected:
    InitResult initialize(const SolverInit& request) override;
    SolverResult solve(const PreparedFrame& frame, const SolverContext& context) override;
    ResetResult clearSession(const ResetContext& context) override;

private:
    std::unique_ptr<WholeBodyKinematic> model_;
    std::unique_ptr<analytic_ik_service::Human2RobotRetarget> mapper_;
    std::optional<analytic_ik_service::RetargetConfig> mapping_;
    analytic_ik_service::RetargetSolveOptions options_;
    bool reset_pending_ = true;
    std::shared_ptr<const SolverState> reset_proposal_;
};

}  // namespace ik
#endif
