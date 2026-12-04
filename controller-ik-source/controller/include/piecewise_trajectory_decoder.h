#ifndef MPC_CONTROLLER_PIECEWISE_TRAJECTORY_DECODER_H_
#define MPC_CONTROLLER_PIECEWISE_TRAJECTORY_DECODER_H_

#include <Eigen/Core>

#include <string>
#include <vector>

#include "gcopter/minco.hpp"
#include "morphi_msgs/msg/nav_poly_traj.hpp"

namespace mpc_controller {

struct DecodedPiecewiseTrajectory {
    Eigen::VectorXd piece_times;
    std::vector<Piece<5, 2>::CoefficientMat> coefficient_mats;
};

// Decode the fixed NavPolyTraj wire layout. On failure `output` is unchanged
// and `error` contains a stable diagnostic suitable for a throttled log.
bool decodePiecewiseTrajectory(
    const morphi_msgs::msg::NavPolyTraj& message,
    DecodedPiecewiseTrajectory& output,
    std::string& error);

}  // namespace mpc_controller

#endif  // MPC_CONTROLLER_PIECEWISE_TRAJECTORY_DECODER_H_
