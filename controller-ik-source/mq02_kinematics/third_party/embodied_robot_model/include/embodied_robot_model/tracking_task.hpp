#pragma once

#include "embodied_robot_model/ik_types.hpp"
#include "embodied_robot_model/robot_model.hpp"

#include <vector>

namespace embodied_robot_model {

class TrackingTask {
public:
    explicit TrackingTask(const RobotModel& robot_model);

    TaskProperty Track(
        const RobotState& current_state,
        const std::vector<EndEffectorPose>& target_poses,
        const WholeBodyIKOptions& options,
        const std::vector<EndEffectorVelocity>& target_velocities = {}) const;

    TaskProperty Track(
        const RobotKinematicsSnapshot& kinematics,
        const std::vector<EndEffectorPose>& target_poses,
        const WholeBodyIKOptions& options,
        const std::vector<EndEffectorVelocity>& target_velocities = {}) const;

    std::vector<EndEffectorPose> GetEndEffectorPose(const RobotState& state) const;

private:
    const RobotModel& robot_model_;
};

}  // namespace embodied_robot_model
