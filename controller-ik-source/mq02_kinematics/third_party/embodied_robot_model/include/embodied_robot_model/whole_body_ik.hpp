#pragma once

#include "embodied_robot_model/collision_avoidance_task.hpp"
#include "embodied_robot_model/esdf_map.hpp"
#include "embodied_robot_model/ik_types.hpp"
#include "embodied_robot_model/robot_model.hpp"

#include <memory>

namespace embodied_robot_model {

class WholeBodyIK {
public:
    explicit WholeBodyIK(const RobotModelOptions& options);

    const RobotModel& GetRobotModel() const;
    RobotModel& GetRobotModel();

    void SetESDFMap(const ESDFMap* esdf_map);

    WholeBodyIKResult Solve(
        const WholeBodyIKRequest& request,
        const CollisionAvoidanceOptions& collision_options = CollisionAvoidanceOptions{});

private:
    RobotModel robot_model_;
    CollisionAvoidanceTask collision_task_;
};

}  // namespace embodied_robot_model
