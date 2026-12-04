#include "wb_mpc_solver.h"

#include "wb_chain.h"

#include <algorithm>

namespace {

int baseJointKind(const std::string& name) {
    if (name == "base_x_joint") return 0;
    if (name == "base_y_joint") return 1;
    if (name == "base_yaw_joint") return 2;
    return -1;
}

}  // namespace

WbMpcSolver::WbMpcSolver(const WbParams& params, rclcpp::Logger logger)
    : p_(params), logger_(logger) {}

void WbMpcSolver::resetIfJointOrderChanged(const std::vector<std::string>& joint_order) {
    if (joint_signature_ == joint_order) return;
    solver_.reset();
    joint_signature_ = joint_order;
    RCLCPP_INFO(logger_,
        "[whole-body mpc] solver reset requested: joint signature changed.");
}

bool WbMpcSolver::ensureConfigured(
    int horizon,
    int active_joint_count,
    const std::vector<std::string>& joint_order,
    const mpc_base::MpcWeights& weights,
    std::string& fail_reason) {
    if (solver_) return true;

    const int N = std::max(1, horizon);
    const int nx = static_cast<int>(joint_order.size());
    const int nu = nx;
    const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(nx, nx);
    const Eigen::MatrixXd B = p_.wb_dt * Eigen::MatrixXd::Identity(nx, nu);

    Eigen::VectorXd u_lo(nu), u_hi(nu);
    for (int i = 0; i < nu; ++i) {
        const auto& joint_name = joint_order[static_cast<size_t>(i)];
        const int base_kind = baseJointKind(joint_name);
        if (base_kind == 0) {
            u_lo[i] = -p_.vx_limit; u_hi[i] = p_.vx_limit;
        } else if (base_kind == 1) {
            u_lo[i] = -p_.vy_limit; u_hi[i] = p_.vy_limit;
        } else if (base_kind == 2) {
            u_lo[i] = -p_.omega_z_limit; u_hi[i] = p_.omega_z_limit;
        } else {
            const auto limit_it = p_.body_joint_limit_map.find(joint_name);
            if (limit_it == p_.body_joint_limit_map.end()) {
                RCLCPP_ERROR(logger_,
                    "[whole-body mpc] limit lookup failed for joint '%s'.",
                    joint_name.c_str());
                fail_reason = "u_box_limit_missing:" + joint_name;
                return false;
            }
            const double velocity_limit = std::max(1e-6, limit_it->second.dq_max);
            u_lo[i] = -velocity_limit;
            u_hi[i] = velocity_limit;
        }
    }

    Eigen::VectorXd x_lo(nx), x_hi(nx);
    for (int i = 0; i < nx; ++i) {
        const auto& joint_name = joint_order[static_cast<size_t>(i)];
        if (baseJointKind(joint_name) >= 0) {
            x_lo[i] = -1e9;
            x_hi[i] = 1e9;
        } else {
            const auto limit_it = p_.body_joint_limit_map.find(joint_name);
            if (limit_it == p_.body_joint_limit_map.end()) {
                RCLCPP_ERROR(logger_,
                    "[whole-body mpc] x bound lookup failed for joint '%s'.",
                    joint_name.c_str());
                fail_reason = "x_box_limit_missing:" + joint_name;
                return false;
            }
            x_lo[i] = limit_it->second.q_min;
            x_hi[i] = limit_it->second.q_max;
        }
    }

    solver_.emplace(N, p_.wb_dt, A, B, x_lo, x_hi, u_lo, u_hi, weights);
    mpc_base::OsqpSolver::Settings settings;
    settings.verbosity = false;
    settings.warm_start = true;
    settings.max_iteration = 10000;
    settings.abs_tolerance = 1e-5;
    settings.rel_tolerance = 1e-5;
    solver_->setSolverSettings(settings);

    if (N > 1) {
        const int variable_count = N * nx + N * nu;
        const int control_offset = N * nx;
        const int constraint_count = (N - 1) * nu;
        mpc_base::ExtraConstraint constraint;
        constraint.Cc.resize(constraint_count, variable_count);
        constraint.lb_c.resize(constraint_count);
        constraint.ub_c.resize(constraint_count);
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(static_cast<size_t>(constraint_count * 2));

        std::vector<double> delta_limits(static_cast<size_t>(nu));
        for (int i = 0; i < nu; ++i) {
            const auto& joint_name = joint_order[static_cast<size_t>(i)];
            const int base_kind = baseJointKind(joint_name);
            if (base_kind == 0) {
                delta_limits[static_cast<size_t>(i)] = p_.max_accel_x * p_.wb_dt;
            } else if (base_kind == 1) {
                delta_limits[static_cast<size_t>(i)] = p_.max_accel_y * p_.wb_dt;
            } else if (base_kind == 2) {
                delta_limits[static_cast<size_t>(i)] = p_.max_domega * p_.wb_dt;
            } else {
                const auto limit_it = p_.body_joint_limit_map.find(joint_name);
                if (limit_it == p_.body_joint_limit_map.end()) {
                    RCLCPP_ERROR(logger_,
                        "[whole-body mpc] ddq limit lookup failed for joint '%s'.",
                        joint_name.c_str());
                    fail_reason = "du_limit_missing:" + joint_name;
                    return false;
                }
                delta_limits[static_cast<size_t>(i)] =
                    limit_it->second.ddq_max * p_.wb_dt;
            }
        }

        for (int k = 1; k < N; ++k) {
            for (int i = 0; i < nu; ++i) {
                const int row = (k - 1) * nu + i;
                triplets.push_back({row, control_offset + k * nu + i, 1.0});
                triplets.push_back({row, control_offset + (k - 1) * nu + i, -1.0});
                constraint.lb_c(row) = -delta_limits[static_cast<size_t>(i)];
                constraint.ub_c(row) = delta_limits[static_cast<size_t>(i)];
            }
        }
        constraint.Cc.setFromTriplets(triplets.begin(), triplets.end());
        solver_->setExtraConstraints(constraint);
    }

    RCLCPP_INFO(logger_,
        "[whole-body mpc] solver rebuilt: J=%d nx=%d N=%d",
        active_joint_count, nx, N);
    return true;
}

mpc_base::MpcStatus WbMpcSolver::solve(
    const Eigen::VectorXd& initial_state,
    const Eigen::MatrixXd& state_reference,
    const Eigen::MatrixXd& control_reference,
    Eigen::MatrixXd& optimized_state,
    Eigen::MatrixXd& optimized_control) {
    return solver_->solve(
        initial_state, state_reference, control_reference,
        optimized_state, optimized_control);
}
