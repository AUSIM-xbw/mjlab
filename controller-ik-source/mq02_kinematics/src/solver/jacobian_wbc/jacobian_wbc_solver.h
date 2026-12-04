#ifndef IK_JACOBIAN_WBC_SOLVER_H
#define IK_JACOBIAN_WBC_SOLVER_H

#include "common/solver.h"
#include "embodied_robot_model/whole_body_ik.hpp"
#include "embodied_robot_model/lazy_base_filter.hpp"

namespace ik {

struct JacobianModelDescription : SolverModelDescription {
    std::vector<std::string> joint_names;
    std::vector<std::string> body_state_names;
    embodied_robot_model::RobotState reference_state;
    embodied_robot_model::RobotState zero_state;
};

struct JacobianOptions : SolverOptions {
    embodied_robot_model::RobotModelOptions model;
    int iterations = 1;
    double integration_dt = 0.02;
    // Kept separate from integration_dt and request.time_step.
    double lazy_base_dt = 0.02;
    double velocity_gain = 1.0;
    bool lazy_base = false;
    bool alternate = false;
    int alternate_period = 1;
    bool persist_lazy_base = false;
    double drift_correction_gain = 1.0;
    embodied_robot_model::LazyBaseOptions lazy_options;
};
struct JacobianInput : SolverInput {
    embodied_robot_model::WholeBodyIKRequest request;
    embodied_robot_model::CollisionAvoidanceOptions collision;
    std::shared_ptr<const embodied_robot_model::ESDFMap> environment;
    std::optional<Eigen::Vector3d> chassis_target;  // world x, y, yaw
};
struct JacobianState : SolverState {
    std::optional<embodied_robot_model::LazyBaseFilterState> lazy_base;
};
struct JacobianIteration {
    embodied_robot_model::RobotState state;
    Eigen::VectorXd velocity;  // full base(6) + active joints
    double solve_ms = 0.0;
};
struct JacobianOutput : SolverOutput {
    embodied_robot_model::WholeBodyIKResult selected;
    // Diagnostic rollout. TargetCmd postprocess emits only selected as an
    // execution point; legacy output may select its existing trailing window.
    std::vector<JacobianIteration> iterations;
    std::vector<Eigen::Vector3d> base_velocities;
    double total_solve_ms = 0.0;
};

class JacobianWbcSolver final : public Solver {
protected:
    InitResult initialize(const SolverInit& request) override;
    SolverResult solve(const PreparedFrame& frame, const SolverContext& context) override;
    ResetResult clearSession(const ResetContext& context) override;

private:
    JacobianOptions options_;
    std::unique_ptr<embodied_robot_model::WholeBodyIK> model_;
    bool reset_pending_ = true;
    std::shared_ptr<const SolverState> reset_proposal_;
};

}  // namespace ik
#endif
