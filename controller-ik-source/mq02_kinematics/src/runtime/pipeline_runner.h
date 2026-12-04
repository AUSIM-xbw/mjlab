#pragma once
#include "transport/ros/analytic_ros.h"
#include "transport/ros/skeleton_ros.h"
namespace ik::runtime {
class SolverExecutor;
int runAnalytic(const std::shared_ptr<MQ02_Ros>& node, SolverExecutor& solver,
    const MQ02GeneralConfig& config, const HeadControlConfig& head,
    const HeadFollowHandConfig& follow, const char* config_section, bool isolated_solver);
int runSkeleton(const std::shared_ptr<MQ02_Ros>& node, SolverExecutor& solver,
    const analytic_ik_service::RetargetRuntimeConfig& config);
}
