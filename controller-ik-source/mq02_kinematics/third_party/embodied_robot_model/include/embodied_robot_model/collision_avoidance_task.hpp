#pragma once

#include "embodied_robot_model/esdf_map.hpp"
#include "embodied_robot_model/ik_types.hpp"
#include "embodied_robot_model/robot_model.hpp"

#include <memory>
#include <vector>

namespace embodied_robot_model {

struct CollisionAvoidanceOptions {
    double safety_distance = 0.05;
    double gain = 1.0;
    bool enable_environment = true;
    bool enable_self_collision = true;
};

class CollisionAvoidanceTask {
public:
    CollisionAvoidanceTask(const RobotModel& robot_model, const ESDFMap* esdf_map = nullptr);
    ~CollisionAvoidanceTask();

    void SetESDFMap(const ESDFMap* esdf_map);

    std::vector<TaskProperty> Compute(
        const RobotState& state,
        const WholeBodyIKOptions& ik_options,
        const CollisionAvoidanceOptions& options);

    std::vector<TaskProperty> Compute(
        const RobotKinematicsSnapshot& kinematics,
        const WholeBodyIKOptions& ik_options,
        const CollisionAvoidanceOptions& options);

    const std::vector<SelfCollisionContactDiagnostic>&
    GetLastSelfCollisionDiagnostics() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace embodied_robot_model
