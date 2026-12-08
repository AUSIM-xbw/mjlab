#pragma once

#include "data/config_loader.h"
#include <yaml-cpp/yaml.h>

// Resolve ordinary motor limits from URDF; parallel structural coordinate_ranges
// and actuator motor_config limits remain authoritative in their own spaces.
YAML::Node withUrdfJointLimits(const YAML::Node& root,
    const std::vector<ParallelMechanismConfig>& mechanisms);
