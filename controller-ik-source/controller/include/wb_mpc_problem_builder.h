#ifndef MPC_CONTROLLER_WB_MPC_PROBLEM_BUILDER_H_
#define MPC_CONTROLLER_WB_MPC_PROBLEM_BUILDER_H_

#include <string>
#include <vector>

#include <Eigen/Eigen>

#include "mpc_base/mpc_solver.h"
struct WbParams;

// Pure, solve-thread-local construction of the WB MPC cost weights.
// The builder owns no ROS handles, locks, publishers, or mutable execution state.
class WbMpcProblemBuilder {
public:
    explicit WbMpcProblemBuilder(const WbParams& params) : params_(params) {}

    mpc_base::MpcWeights buildWeights(
        const std::vector<std::string>& qp_joint_order,
        int horizon) const;

    void reshapeReferences(const Eigen::VectorXd& state_reference,
                           const Eigen::VectorXd& control_reference,
                           int horizon,
                           int state_dim,
                           Eigen::MatrixXd& state_matrix,
                           Eigen::MatrixXd& control_matrix) const;

private:
    const WbParams& params_;
};

#endif  // MPC_CONTROLLER_WB_MPC_PROBLEM_BUILDER_H_
