#ifndef MPC_CONTROLLER_WB_MPC_SOLVER_H_
#define MPC_CONTROLLER_WB_MPC_SOLVER_H_

#include <optional>
#include <string>
#include <vector>

#include <Eigen/Eigen>
#include <rclcpp/rclcpp.hpp>

#include "mpc_base/mpc_solver.h"

struct WbParams;

// Solve-thread-only owner of the WB MPC/OSQP instance and its structural constraints.
class WbMpcSolver {
public:
    WbMpcSolver(const WbParams& params, rclcpp::Logger logger);

    void resetIfJointOrderChanged(const std::vector<std::string>& joint_order);

    bool ensureConfigured(int horizon,
                          int active_joint_count,
                          const std::vector<std::string>& joint_order,
                          const mpc_base::MpcWeights& weights,
                          std::string& fail_reason);

    mpc_base::MpcStatus solve(const Eigen::VectorXd& initial_state,
                              const Eigen::MatrixXd& state_reference,
                              const Eigen::MatrixXd& control_reference,
                              Eigen::MatrixXd& optimized_state,
                              Eigen::MatrixXd& optimized_control);

private:
    const WbParams& p_;
    rclcpp::Logger logger_;
    std::optional<mpc_base::MpcSolver> solver_;
    std::vector<std::string> joint_signature_;
};

#endif  // MPC_CONTROLLER_WB_MPC_SOLVER_H_
