#ifndef MPC_CONTROLLER_ROTATION_REFERENCE_FILTER_H_
#define MPC_CONTROLLER_ROTATION_REFERENCE_FILTER_H_

#include <Eigen/Core>

#include <string>
#include <vector>

namespace mpc_controller {

struct RotationPhaseMetadata {
    bool has_start_rotation = false;
    double start_rotation_end_time = 0.0;
    bool has_terminal_rotation = false;
    double terminal_rotation_start_time = 0.0;
};

bool validateRotationPhaseMetadata(
    const RotationPhaseMetadata& metadata,
    double trajectory_duration,
    std::string& error);

// Masks describe only newly solved columns. A mask index of zero maps to
// output column max(0, delay_num), never to delay-buffer history.
void buildRotationReferenceMasks(
    double current_trajectory_time,
    int horizon_steps,
    double step_dt,
    int delay_num,
    const RotationPhaseMetadata& metadata,
    std::vector<bool>& start_rotation_mask,
    std::vector<bool>& terminal_rotation_mask);

// Post-solve policy: suppress translation for an explicit rotation reference
// while preserving angular commands and historical delay-buffer columns.
void filterRotationReferenceLinearVelocity(
    Eigen::MatrixXd& output,
    const std::vector<bool>& start_rotation_mask,
    const std::vector<bool>& terminal_rotation_mask,
    int delay_num);

}  // namespace mpc_controller

#endif  // MPC_CONTROLLER_ROTATION_REFERENCE_FILTER_H_
