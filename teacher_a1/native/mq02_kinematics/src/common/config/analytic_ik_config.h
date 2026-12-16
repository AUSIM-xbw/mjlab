#ifndef ANALYTIC_IK_CONFIG_H
#define ANALYTIC_IK_CONFIG_H

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <cmath>

#include <yaml-cpp/yaml.h>

inline YAML::Node requireAnalyticIkConfigSection(
    const YAML::Node& root,
    const std::string& sectionName,
    const std::string& sourcePath)
{
    const YAML::Node section = root[sectionName];
    if (!section || !section.IsMap()) {
        throw std::runtime_error(
            "required section '" + sectionName + "' is missing or invalid in " + sourcePath);
    }
    return section;
}

inline void requireAnalyticIkConfigKeys(
    const YAML::Node& section,
    const std::initializer_list<const char*>& keys,
    const std::string& sectionName,
    const std::string& sourcePath)
{
    for (const char* key : keys) {
        if (!section[key]) {
            throw std::runtime_error(
                "required key '" + std::string(key) + "' is missing from section '" +
                sectionName + "' in " + sourcePath);
        }
    }
}

inline YAML::Node loadAnalyticIkConfig(const std::string& configPath)
{
    YAML::Node root;
    try {
        root = YAML::LoadFile(configPath);
    } catch (const YAML::Exception& e) {
        throw std::runtime_error(
            "failed to parse unified IK config '" + configPath + "': " + e.what());
    }

    if (!root || !root.IsMap()) {
        throw std::runtime_error("unified IK config root must be a map: " + configPath);
    }

    requireAnalyticIkConfigSection(root, "general_config", configPath);
    const YAML::Node waist = requireAnalyticIkConfigSection(root, "waist_shoulder", configPath);
    requireAnalyticIkConfigKeys(
        waist,
        {"left_waist_T_shoulder", "right_waist_T_shoulder", "pitch", "yaw",
         "joint_names", "waist_joint_direction"},
        "waist_shoulder",
        configPath);
    // rotation 模式需要 "roll"，lift 模式需要 "height"
    const bool isRotation = waist["waist_type"]
        && waist["waist_type"].as<std::string>() == "rotation";
    requireAnalyticIkConfigKeys(
        waist,
        {isRotation ? "roll" : "height"},
        "waist_shoulder",
        configPath);

    for (const char* armName : {"left_arm", "right_arm"}) {
        const YAML::Node arm = requireAnalyticIkConfigSection(root, armName, configPath);
        requireAnalyticIkConfigKeys(
            arm,
            {"l1", "l2", "elbow_direction", "num_joints", "joint_names",
             "joint_lower_bound", "joint_upper_bound", "shoulder_sequence", "shoulder_joint_id",
             "elbow_joint_id", "wrist_sequence", "wrist_joint_id", "joint_direction"},
            armName,
            configPath);
    }

    // Optional shoulder offsets are expressed in radians.  If omitted, retain
    // the legacy zero-offset behaviour.  A present section is intentionally
    // strict so malformed robot descriptions fail during startup.
    if (root["shoulder_offset"]) {
        const YAML::Node offsets = root["shoulder_offset"];
        const bool hasLeft = offsets.IsMap() && (offsets["left"] || offsets["left_joint2_offset"]);
        const bool hasRight = offsets.IsMap() && (offsets["right"] || offsets["right_joint2_offset"]);
        if (!offsets.IsMap() || !offsets["joint2_offset"] || !hasLeft || !hasRight) {
            throw std::runtime_error(
                "shoulder_offset must be a map containing finite joint2_offset, left/right values in " + configPath);
        }
        const double left = (offsets["left"] ? offsets["left"] : offsets["left_joint2_offset"]).as<double>();
        const double right = (offsets["right"] ? offsets["right"] : offsets["right_joint2_offset"]).as<double>();
        const double joint2 = offsets["joint2_offset"].as<double>();
        if (!std::isfinite(joint2) || !std::isfinite(left) || !std::isfinite(right)) {
            throw std::runtime_error("shoulder_offset values must be finite in " + configPath);
        }
    }
    return root;
}

struct AnalyticIkShoulderOffset {
    float joint2 = 0.0f;
    float left = 0.0f;
    float right = 0.0f;
};

inline AnalyticIkShoulderOffset loadAnalyticIkShoulderOffset(const YAML::Node& root)
{
    AnalyticIkShoulderOffset result;
    const YAML::Node offsets = root["shoulder_offset"];
    if (!offsets) {
        return result;
    }
    const bool hasLeft = offsets.IsMap() && (offsets["left"] || offsets["left_joint2_offset"]);
    const bool hasRight = offsets.IsMap() && (offsets["right"] || offsets["right_joint2_offset"]);
    if (!offsets.IsMap() || !offsets["joint2_offset"] || !hasLeft || !hasRight) {
        throw std::runtime_error("shoulder_offset must contain left and right values");
    }
    result.joint2 = offsets["joint2_offset"].as<float>();
    result.left = (offsets["left"] ? offsets["left"] : offsets["left_joint2_offset"]).as<float>();
    result.right = (offsets["right"] ? offsets["right"] : offsets["right_joint2_offset"]).as<float>();
    if (!std::isfinite(result.joint2) || !std::isfinite(result.left) || !std::isfinite(result.right)) {
        throw std::runtime_error("shoulder_offset values must be finite");
    }
    return result;
}

#endif  // ANALYTIC_IK_CONFIG_H
