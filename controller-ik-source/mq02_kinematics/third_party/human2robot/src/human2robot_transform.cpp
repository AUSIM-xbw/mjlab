#include "human2robot/human2robot_transform.h"
#include "geometry.h"
#include <yaml-cpp/yaml.h>

namespace human2robot {
namespace {
Eigen::Matrix4d matrix(const YAML::Node& node, const std::string& name) {
    if (!node.IsSequence() || node.size() != 4) throw detail::Error(name, "expected four matrix rows");
    Eigen::Matrix4d t;
    for (int i = 0; i < 4; ++i) {
        if (!node[i].IsSequence() || node[i].size() != 4) throw detail::Error(name, "expected four columns");
        for (int j = 0; j < 4; ++j) t(i,j) = node[i][j].as<double>();
    }
    return t;
}
std::array<double,2> limits(const YAML::Node& node, const std::string& name) {
    if (!node.IsSequence() || node.size() != 2) throw detail::Error(name, "expected [lower, upper]");
    std::array<double,2> r{node[0].as<double>(), node[1].as<double>()};
    if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || r[0] > r[1])
        throw detail::Error(name, "invalid limits");
    return r;
}
}
Human2RobotTransform::Human2RobotTransform(const std::string& path,
                                         const HumanMotionCaptureData& ref) : humanReference_(ref) {
    try {
        const auto yaml = YAML::LoadFile(path);
        const auto model = yaml["human_model"];
        if (!model["name"] || model["name"].as<std::string>().empty())
            throw detail::Error("human_model", "missing model name");
        const auto placement = yaml["chassis_placement"];
        if (placement) {
            const auto offset = placement["hip_projection_to_base_xy_m"];
            if (!offset.IsSequence() || offset.size() != 2)
                throw detail::Error("chassis_placement", "hip_projection_to_base_xy_m must be [x, y]");
            hipProjectionToBaseXY_ << offset[0].as<double>(), offset[1].as<double>();
            if (!hipProjectionToBaseXY_.allFinite())
                throw detail::Error("chassis_placement", "hip projection offset must be finite");
        }
        const auto list = yaml["coordinate_transforms"];
        if (!list.IsSequence()) throw detail::Error("coordinate_transforms", "expected list");
        for (const auto& item : list) {
            CoordinateTransform c;
            c.robotCoordinateName = item["robot"].as<std::string>();
            c.humanCoordinateName = item["human"].as<std::string>();
            if (c.robotCoordinateName.empty() || c.humanCoordinateName.empty())
                throw detail::Error("coordinate_transforms", "empty name");
            c.T_robot_human = matrix(item["matrix"], c.robotCoordinateName);
            detail::validatePose(c.T_robot_human, c.robotCoordinateName);
            if (!mappings_.emplace(c.robotCoordinateName, c).second)
                throw detail::Error(c.robotCoordinateName, "duplicate mapping");
            if (c.robotCoordinateName != "robot_world")
                localInverses_.emplace(c.robotCoordinateName, detail::inverse(c.T_robot_human));
        }
        for (const auto* name : {"robot_world", "hip", "leftTorsoAnchor", "rightTorsoAnchor",
             "leftShoulder", "rightShoulder", "leftElbow", "rightElbow", "leftWrist", "rightWrist", "leftEE", "rightEE"})
            if (!get(name)) throw detail::Error(name, "missing required mapping");
        if (get("robot_world")->humanCoordinateName != "human_world")
            throw detail::Error("robot_world", "world mapping must name human_world");
        const auto fixed = yaml["robot_transforms"];
        if (!fixed.IsSequence()) throw detail::Error("robot_transforms", "expected list");
        for (const auto& item : fixed) {
            const auto parent = item["parent"].as<std::string>(), child = item["child"].as<std::string>();
            if (parent.empty() || child.empty()) throw detail::Error("robot_transforms", "empty name");
            auto t = matrix(item["matrix"], parent + "/" + child);
            detail::validatePose(t, parent + "/" + child);
            if (!robotTransforms_.emplace(std::make_pair(parent,child), t).second)
                throw detail::Error(parent + "/" + child, "duplicate fixed transform");
        }
        for (const auto& pair : {std::make_pair("robotBase","waistZero"), {"waist","leftShoulder"},
             {"waist","rightShoulder"}, {"leftEE","leftAnalyticEE"}, {"rightEE","rightAnalyticEE"}})
            if (!robotTransforms_.count(pair)) throw detail::Error(pair.first, "missing fixed transform to " + std::string(pair.second));
        const auto lim = yaml["diagnostic_limits"];
        int i = 0;
        for (const auto* n : {"waistHeight", "waistPitch", "waistYaw"}) waistLimits_[i++] = limits(lim[n], n);
        i = 0;
        for (const auto* n : {"leftTheta", "rightTheta"}) thetaRanges_[i++] = limits(lim[n], n);
        RetargetDiagnostics d;
        if (!transformFrame(ref, reference_, d)) throw detail::Error(d.errors.front().context, d.errors.front().message);
        referenceTorso_ = detail::torso(reference_);
    } catch (const YAML::Exception& e) {
        throw std::invalid_argument(path + ": " + e.what());
    }
}
const CoordinateTransform* Human2RobotTransform::get(const std::string& name) const {
    const auto it = mappings_.find(name);
    return it == mappings_.end() ? nullptr : &it->second;
}
const Eigen::Matrix4d& Human2RobotTransform::getRobotTransform(const std::string& p, const std::string& c) const {
    return robotTransforms_.at({p,c});
}
const RobotCoordinateFrame& Human2RobotTransform::referenceFrame() const { return reference_; }
bool Human2RobotTransform::insert(const CoordinateTransform& c) {
    if (c.robotCoordinateName.empty() || c.humanCoordinateName.empty() || get(c.robotCoordinateName)) return false;
    try {
        detail::validatePose(c.T_robot_human, c.robotCoordinateName);
        const auto it = humanReference_.coordinates.find(c.humanCoordinateName);
        if (it == humanReference_.coordinates.end()) return false;
        detail::validatePose(it->second, c.humanCoordinateName);
        const Eigen::Matrix4d inv = detail::inverse(c.T_robot_human);
        const Eigen::Matrix4d converted = get("robot_world")->T_robot_human * it->second * inv;
        detail::validatePose(converted, c.robotCoordinateName);
        // Prepare all allocations before committing, including the reference cache.
        auto maps = mappings_; auto inverses = localInverses_; auto reference = reference_;
        maps.emplace(c.robotCoordinateName, c); inverses.emplace(c.robotCoordinateName, inv);
        reference.coordinates.emplace(c.robotCoordinateName, converted);
        mappings_.swap(maps); localInverses_.swap(inverses); reference_.coordinates.swap(reference.coordinates);
        return true;
    } catch (const detail::Error&) { return false; }
}
bool Human2RobotTransform::transformFrame(const HumanMotionCaptureData& input, RobotCoordinateFrame& output,
                                          RetargetDiagnostics& diagnostics) const {
    RobotCoordinateFrame pending;
    bool ok = true;
    for (const auto& [name, inv] : localInverses_) {
        // Torso/shoulder landmarks remain required even for single-arm input.
        if ((name == "leftEE" && !input.enabled.left) ||
            (name == "rightEE" && !input.enabled.right)) continue;
        const auto& human = mappings_.at(name).humanCoordinateName;
        try {
            const auto it = input.coordinates.find(human);
            if (it == input.coordinates.end()) throw detail::Error(human, "missing human coordinate for " + name);
            detail::validatePose(it->second, human);
            Eigen::Matrix4d t = get("robot_world")->T_robot_human * it->second * inv;
            detail::validatePose(t, name);
            pending.coordinates.emplace(name, std::move(t));
        } catch (const detail::Error& e) {
            diagnostics.errors.push_back({e.context, e.what()}); ok = false;
        }
    }
    if (ok) output.coordinates.swap(pending.coordinates);
    return ok;
}
} // namespace human2robot
