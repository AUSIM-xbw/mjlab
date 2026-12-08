#include "data/urdf_joint_limits.h"

#include <tinyxml2.h>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {
using JointIndex = std::unordered_map<std::string, const tinyxml2::XMLElement*>;
using Range = std::array<float, 2>;
constexpr float kDefaultRevoluteLimitMarginRad = 0.05f;

float readBound(const tinyxml2::XMLElement& limit, const char* key, const std::string& joint)
{
    const char* raw = limit.Attribute(key);
    std::istringstream input(raw ? raw : "");
    input.imbue(std::locale::classic());
    float value;
    if (!(input >> value) || !std::isfinite(value) || !(input >> std::ws).eof())
        throw std::runtime_error(joint + " has invalid URDF limit " + key);
    return value;
}

Range jointLimits(const JointIndex& joints, const std::string& name, float margin_rad)
{
    const auto it = joints.find(name);
    if (it == joints.end()) throw std::runtime_error("missing URDF joint " + name);
    const auto& joint = *it->second;
    const auto* limit = joint.FirstChildElement("limit");
    if ((!joint.Attribute("type", "revolute") && !joint.Attribute("type", "prismatic")) || !limit)
        throw std::runtime_error(name + " has no bounded revolute/prismatic URDF limit");
    Range range{readBound(*limit, "lower", name), readBound(*limit, "upper", name)};
    if (range[0] > range[1]) throw std::runtime_error(name + " has reversed URDF limits");
    if (joint.Attribute("type", "revolute")) {
        range[0] += margin_rad;
        range[1] -= margin_rad;
        if (range[0] >= range[1])
            throw std::runtime_error(name + " has no usable range after urdf_revolute_limit_margin_rad=" + std::to_string(margin_rad));
    }
    return range;
}
}

YAML::Node withUrdfJointLimits(const YAML::Node& root,
    const std::vector<ParallelMechanismConfig>& mechanisms)
{
    const auto params = root["comm_proxy"]["ros__parameters"];
    const auto path_node = params["urdf_path"];
    if (!path_node.IsDefined()) return root;  // Legacy configurations use motor_config limits.
    const auto margin_node = params["urdf_revolute_limit_margin_rad"];
    const float margin_rad = margin_node.IsDefined() ? margin_node.as<float>() : kDefaultRevoluteLimitMarginRad;
    if (!std::isfinite(margin_rad) || margin_rad < 0.0f)
        throw std::runtime_error("urdf_revolute_limit_margin_rad must be finite and non-negative");
    const auto path = path_node.as<std::string>();
    tinyxml2::XMLDocument document;
    if (document.LoadFile(path.c_str()) != tinyxml2::XML_SUCCESS)
        throw std::runtime_error("cannot read URDF " + path + ": " + document.ErrorStr());
    const auto* robot = document.RootElement();
    if (!robot || std::string(robot->Name()) != "robot") throw std::runtime_error("expected <robot> in " + path);
    JointIndex joints;
    for (auto* joint = robot->FirstChildElement("joint"); joint; joint = joint->NextSiblingElement("joint")) {
        const char* name = joint->Attribute("name");
        if (!name || !*name) throw std::runtime_error("unnamed URDF joint in " + path);
        if (!joints.emplace(name, joint).second) throw std::runtime_error("duplicate URDF joint " + std::string(name));
    }

    YAML::Node resolved = YAML::Clone(root);
    auto parameters = resolved["comm_proxy"]["ros__parameters"];
    std::unordered_set<std::string> actuators;
    for (const auto& mechanism : mechanisms) {
        actuators.insert(mechanism.actuator_joints.begin(), mechanism.actuator_joints.end());
        auto geometry = parameters["comm_proxy"]["parallel_mechanisms"][mechanism.name]["geometry"];
        const auto original = geometry["coordinate_ranges"];
        YAML::Node ranges(YAML::NodeType::Sequence);
        for (size_t i = 0; i < mechanism.structural_joints.size(); ++i) {
            // Structural workspace is calibrated in coordinate_ranges. Preserve it
            // even when the nominal URDF excludes a reachable installed pose.
            const auto& name = mechanism.structural_joints[i];
            const auto axis = original.IsMap() ? original[i == 0 ? "roll" : "pitch"] : original[i];
            const float minimum = (axis.IsMap() ? axis["min"] : axis[0]).as<float>();
            const float maximum = (axis.IsMap() ? axis["max"] : axis[1]).as<float>();
            if (!std::isfinite(minimum) || !std::isfinite(maximum))
                throw std::runtime_error(name + " has non-finite parallel geometry limits");
            if (minimum >= maximum)
                throw std::runtime_error(name + " has no feasible parallel joint range");
            ranges.push_back(Range{minimum, maximum});
        }
        geometry["coordinate_ranges"] = ranges;
    }
    for (const auto& controller : parameters["controllers"]) {
        for (const auto& entry : controller.second["joint_config"]) {
            auto motor = entry.second["motor_config"];
            const auto name = entry.second["name"].as<std::string>();
            if (motor["location"] && motor["location"].as<std::string>() != name)
                throw std::runtime_error(name + " conflicts with motor_config.location");
            // Gripper stroke and parallel actuator bounds are motor configuration values.
            if (name == "Lgripper_Joint" || name == "Rgripper_Joint" || actuators.count(name)) continue;
            auto range = jointLimits(joints, name, margin_rad);
            if (motor["invert_direction"].as<bool>(false)) range = {-range[1], -range[0]};
            motor["pos_limit"] = range;
        }
    }
    return resolved;
}
