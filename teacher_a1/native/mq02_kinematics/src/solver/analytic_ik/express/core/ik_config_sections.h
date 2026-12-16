// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace ik::express_core {
// importing any demo_express search, scoring, fallback or ROS behavior.
inline YAML::Node requireIkMap(const YAML::Node& parent, const std::string& key)
{
    const auto value = parent[key];
    if (!value || !value.IsMap())
        throw std::runtime_error("missing or invalid IK configuration section: " + key);
    return YAML::Clone(value);
}

inline YAML::Node unifiedIkSection(const YAML::Node& root, const std::string& section)
{
    if (section == "solver_params" || section == "self_collision_check") {
        return requireIkMap(requireIkMap(root, "wbs_solver"), section);
    }
    auto result = requireIkMap(root, section);
    if (section != "waist_shoulder") return result;
    if (root["shoulder_offset"]) result["shoulder_offset"] = YAML::Clone(root["shoulder_offset"]);
    const auto sampling = requireIkMap(requireIkMap(root, "wbs_solver"), "waist_sampling");
    const bool rotation = result["waist_type"] && result["waist_type"].as<std::string>() == "rotation";
    const char* physical[] = {rotation ? "yaw" : "height", "pitch", rotation ? "roll" : "yaw"};
    const char* slots[] = {"waist_height", "waist_pitch", "waist_yaw"};
    const auto directions = result["waist_joint_direction"].as<std::vector<int>>();
    if (directions.size() != 3) throw std::runtime_error("waist_joint_direction must have three entries");
    for (int i = 0; i < 3; ++i) {
        if (directions[i] != -1 && directions[i] != 1)
            throw std::runtime_error("waist_joint_direction must be -1 or 1");
        const auto bounds = requireIkMap(result, physical[i]);
        const double lower = bounds["lower_bound"].as<double>();
        const double upper = bounds["upper_bound"].as<double>();
        if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper)
            throw std::runtime_error("invalid physical waist bounds");
        const double a = lower / directions[i], b = upper / directions[i];
        result.remove(physical[i]);
        result[slots[i]]["lower_bound"] = std::min(a, b);
        result[slots[i]]["upper_bound"] = std::max(a, b);
    }
    for (const auto& entry : sampling) {
        const auto key = entry.first.as<std::string>();
        if (key == "waist_height" || key == "waist_pitch" || key == "waist_yaw") {
            if (!entry.second.IsMap()) throw std::runtime_error("waist sampling axis must be a map");
            for (const auto& field : entry.second) {
                const auto name = field.first.as<std::string>();
                if (name != "search_lower_bound" && name != "search_upper_bound" && name != "search_step")
                    throw std::runtime_error("physical waist bounds belong in waist_shoulder, not waist_sampling");
                result[key][name] = YAML::Clone(field.second);
            }
        } else {
            result[key] = YAML::Clone(entry.second);
        }
    }
    return result;
}

// Existing path-based callers identify a section with <directory>/<section>.yaml.
// Unified files take precedence; historical split replay snapshots still work.
// No temporary YAML files are generated on the production path.
inline YAML::Node loadIkConfigSection(const std::string& sectionPath)
{
    const std::filesystem::path path(sectionPath);
    const auto unified = path.parent_path() / "analytic_ik_service_node.yaml";
    if (!std::filesystem::exists(unified)) return YAML::LoadFile(sectionPath);
    try {
        return unifiedIkSection(YAML::LoadFile(unified.string()), path.stem().string());
    } catch (const std::exception& e) {
        throw std::runtime_error(unified.string() + ": " + e.what());
    }
}
}  // namespace ik::express_core
