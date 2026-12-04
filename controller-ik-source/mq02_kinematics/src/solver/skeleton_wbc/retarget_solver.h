#pragma once

#include "solver/analytic_ik/hotel/core/kinematic.h"
#include "solver/skeleton_wbc/retarget.h"

namespace analytic_ik_service {

enum class RetargetSolverMode { Theta, ChassisWaist };

struct RetargetSolveOptions {
    RetargetSolverMode mode = RetargetSolverMode::Theta;
    bool temporal_smoothing = false;
    float theta_step = 0.05f;
};

struct RetargetSolution {
    bool valid = false;
    bool exact = false;
    bool waist_clamped = false;
    std::string error;
    human2robot::AnalyticIKInput requested;
    human2robot::AnalyticIKInput body;
    Eigen::VectorXf left = Eigen::VectorXf::Zero(7);
    Eigen::VectorXf right = Eigen::VectorXf::Zero(7);
    WholeBodySolveResult arms;
    ChassisWaistIkResult search;
    double solve_ms = 0.0;
};

// Only the caller's successfully published solution may be used as history.
// Failed/dropped frames never modify this state.
struct RetargetSolverState {
    bool has_committed = false;
    RetargetSolution committed;
    // Per-arm references survive disabled frames; wire NaNs are never IK seeds.
    bool has_left = false;
    bool has_right = false;
    float left_theta = 0.0f;
    float right_theta = 0.0f;
    Eigen::VectorXf left_reference = Eigen::VectorXf::Zero(7);
    Eigen::VectorXf right_reference = Eigen::VectorXf::Zero(7);
    void commit(const RetargetSolution& solution);
};

RetargetSolution solveRetargetFrame(
    WholeBodyKinematic& solver,
    const human2robot::AnalyticIKInput& input,
    const RetargetSolveOptions& options,
    const RetargetSolverState& state);

}  // namespace analytic_ik_service
