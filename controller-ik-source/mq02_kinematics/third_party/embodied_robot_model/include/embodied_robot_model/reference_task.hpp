#pragma once

#include "embodied_robot_model/ik_types.hpp"

namespace embodied_robot_model {

class ReferenceTask {
public:
    TaskProperty Compute(
        const RobotState& current_state,
        const RobotState& reference_state,
        const WholeBodyIKOptions& options) const;
};

}  // namespace embodied_robot_model
