#include "rotation_reference_filter.h"

#include <algorithm>
#include <cmath>

namespace mpc_controller {

bool validateRotationPhaseMetadata(
    const RotationPhaseMetadata& metadata,
    const double trajectory_duration,
    std::string& error) {
    if (!std::isfinite(trajectory_duration) || trajectory_duration < 0.0) {
        error = "trajectory duration must be finite and non-negative";
        return false;
    }
    if (metadata.has_start_rotation &&
        (!std::isfinite(metadata.start_rotation_end_time) ||
         metadata.start_rotation_end_time < 0.0 ||
         metadata.start_rotation_end_time > trajectory_duration)) {
        error = "start rotation end time is outside trajectory duration";
        return false;
    }
    if (metadata.has_terminal_rotation &&
        (!std::isfinite(metadata.terminal_rotation_start_time) ||
         metadata.terminal_rotation_start_time < 0.0 ||
         metadata.terminal_rotation_start_time > trajectory_duration)) {
        error = "terminal rotation start time is outside trajectory duration";
        return false;
    }
    error.clear();
    return true;
}

void buildRotationReferenceMasks(
    const double current_trajectory_time,
    const int horizon_steps,
    const double step_dt,
    const int delay_num,
    const RotationPhaseMetadata& metadata,
    std::vector<bool>& start_rotation_mask,
    std::vector<bool>& terminal_rotation_mask) {
    start_rotation_mask.clear();
    terminal_rotation_mask.clear();
    const int first_new_step = std::max(0, delay_num);
    const int new_step_count = std::max(0, horizon_steps - first_new_step);
    start_rotation_mask.reserve(static_cast<size_t>(new_step_count));
    terminal_rotation_mask.reserve(static_cast<size_t>(new_step_count));

    for (int step = first_new_step; step < horizon_steps; ++step) {
        const double reference_time =
            current_trajectory_time + static_cast<double>(step + 1) * step_dt;
        start_rotation_mask.push_back(
            metadata.has_start_rotation && reference_time >= 0.0 &&
            reference_time <= metadata.start_rotation_end_time);
        terminal_rotation_mask.push_back(
            metadata.has_terminal_rotation &&
            reference_time >= metadata.terminal_rotation_start_time);
    }
}

void filterRotationReferenceLinearVelocity(
    Eigen::MatrixXd& output,
    const std::vector<bool>& start_rotation_mask,
    const std::vector<bool>& terminal_rotation_mask,
    const int delay_num) {
    const int first_new_column = std::max(0, delay_num);
    if (first_new_column >= output.cols()) return;
    const int mask_count = static_cast<int>(
        std::max(start_rotation_mask.size(), terminal_rotation_mask.size()));
    const int count = std::min(
        static_cast<int>(output.cols()) - first_new_column, mask_count);
    for (int mask_index = 0; mask_index < count; ++mask_index) {
        const bool is_start_rotation =
            mask_index < static_cast<int>(start_rotation_mask.size()) &&
            start_rotation_mask[static_cast<size_t>(mask_index)];
        const bool is_terminal_rotation =
            mask_index < static_cast<int>(terminal_rotation_mask.size()) &&
            terminal_rotation_mask[static_cast<size_t>(mask_index)];
        if (is_start_rotation || is_terminal_rotation) {
            output(0, first_new_column + mask_index) = 0.0;
        }
    }
}

}  // namespace mpc_controller
