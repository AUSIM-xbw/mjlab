#pragma once

#include <string>

#include "parallel_joint_kinematics/config.hpp"

namespace parallel_joint_kinematics
{

// Load and validate a versioned geometry YAML file. Lengths are meters and
// angles are radians; the loader rejects files with a different unit contract.
ParallelJointConfig loadConfigYaml(const std::string & path);

}  // namespace parallel_joint_kinematics
