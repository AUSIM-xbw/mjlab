// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include <cmath>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace ik::express_core {
struct AnalyticIkShoulderOffset {
    float joint2 = 0.0f;
    float left = 0.0f;
    float right = 0.0f;
};

// Same parameter semantics as main. The unified configuration adapter injects
// top-level shoulder_offset into the waist section; historical split files keep
// it there directly. Both paths supply the same waist and arm constructors.
inline AnalyticIkShoulderOffset loadAnalyticIkShoulderOffset(const YAML::Node& root)
{
    AnalyticIkShoulderOffset result;
    const YAML::Node offsets = root["shoulder_offset"];
    if (!offsets) {
        return result;
    }
    if (!offsets.IsMap()) {
        throw std::invalid_argument("shoulder_offset must be a map");
    }
    const bool hasLeft = offsets["left"] || offsets["left_joint2_offset"];
    const bool hasRight = offsets["right"] || offsets["right_joint2_offset"];
    if (!offsets["joint2_offset"] || !hasLeft || !hasRight) {
        throw std::invalid_argument(
            "shoulder_offset must contain joint2_offset and left/right values");
    }
    result.joint2 = offsets["joint2_offset"].as<float>();
    result.left = (offsets["left"] ? offsets["left"] : offsets["left_joint2_offset"]).as<float>();
    result.right = (offsets["right"] ? offsets["right"] : offsets["right_joint2_offset"]).as<float>();
    if (!std::isfinite(result.joint2) || !std::isfinite(result.left) || !std::isfinite(result.right)) {
        throw std::invalid_argument("shoulder_offset values must be finite");
    }
    return result;
}
}  // namespace ik::express_core
