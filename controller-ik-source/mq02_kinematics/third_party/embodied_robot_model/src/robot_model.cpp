#include "embodied_robot_model/robot_model.hpp"

#include "embodied_robot_model/utility.hpp"

#include <tinyxml2.h>
#include <yaml-cpp/yaml.h>

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/multibody/joint/joint-free-flyer.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace embodied_robot_model {

namespace {

struct JointXmlInfo {
    std::string name;
    std::string type;
    std::string parent_link_name;
    std::string child_link_name;
};

struct ActiveJointMapping {
    std::string joint_name;
    std::string child_link_name;
    pinocchio::JointIndex joint_id = 0;
    int q_index = 0;
    int q_size = 0;
    int v_index = 0;
    int v_size = 0;
};

using LinkPair = std::pair<std::string, std::string>;

LinkPair CanonicalLinkPair(
    const std::string& first_link_name,
    const std::string& second_link_name)
{
    return first_link_name < second_link_name
        ? LinkPair{first_link_name, second_link_name}
        : LinkPair{second_link_name, first_link_name};
}

std::string AttributeOrEmpty(const tinyxml2::XMLElement* element, const char* attribute_name)
{
    if (element == nullptr || element->Attribute(attribute_name) == nullptr) {
        return "";
    }
    return element->Attribute(attribute_name);
}

Eigen::Isometry3d ToIsometry(const pinocchio::SE3& transform)
{
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    result.linear() = transform.rotation();
    result.translation() = transform.translation();
    return result;
}

Eigen::Vector3d ParseVector3Node(
    const YAML::Node& node,
    const std::string& context)
{
    if (!node.IsSequence() || node.size() != 3) {
        throw std::runtime_error(context + " must contain exactly 3 elements");
    }

    return Eigen::Vector3d(
        node[0].as<double>(),
        node[1].as<double>(),
        node[2].as<double>());
}

double ReadPositiveDouble(
    const YAML::Node& map,
    const std::string& key,
    const double fallback)
{
    const YAML::Node value = map[key];
    if (!value) {
        return fallback;
    }
    const double parsed = value.as<double>();
    if (!std::isfinite(parsed) || parsed <= 0.0) {
        throw std::runtime_error("command_limits." + key + " must be finite and positive");
    }
    return parsed;
}

JointLimit ParseJointLimit(
    const YAML::Node& limit_node,
    const std::vector<std::string>& active_joint_names)
{
    JointLimit limit;
    limit.joint_name = limit_node["jointName"].as<std::string>();
    if (std::find(
            active_joint_names.begin(),
            active_joint_names.end(),
            limit.joint_name) == active_joint_names.end()) {
        throw std::runtime_error(
            "jointLimits references unknown joint: " + limit.joint_name);
    }

    limit.lower = limit_node["lower"].as<double>();
    limit.upper = limit_node["upper"].as<double>();
    if (!std::isfinite(limit.lower) || !std::isfinite(limit.upper) ||
        limit.lower >= limit.upper) {
        throw std::runtime_error(
            "Invalid jointLimits range for joint: " + limit.joint_name);
    }

    const YAML::Node max_velocity = limit_node["maxVelocityRadps"];
    if (!max_velocity) {
        throw std::runtime_error(
            "Missing dynamic joint limit for joint: " + limit.joint_name);
    }
    limit.max_velocity_radps = max_velocity.as<double>();
    if (!std::isfinite(limit.max_velocity_radps) ||
        limit.max_velocity_radps <= 0.0) {
        throw std::runtime_error(
            "Invalid dynamic joint limit for joint: " + limit.joint_name);
    }
    // Acceleration limiting removed: maxAccelerationRadps2 is now optional and
    // unused. Parse it if present (backward compat), otherwise leave default.
    const YAML::Node max_acceleration = limit_node["maxAccelerationRadps2"];
    if (max_acceleration) {
        limit.max_acceleration_radps2 = max_acceleration.as<double>();
    }
    limit.has_position_limits = true;
    return limit;
}

}  // namespace

struct RobotModel::Impl {
    explicit Impl(const RobotModelOptions& options)
    {
        LoadUrdfMetadata(options.urdf_path);
        BuildPinocchioModel(options.urdf_path);
        LoadYamlConfig(options.config_yaml_path);
        // Selection and name resolution must precede ALL state/Jacobian mappings.
        BuildPinocchioMappings();
    }

    void LoadUrdfMetadata(const std::string& urdf_path)
    {
        tinyxml2::XMLDocument document;
        if (document.LoadFile(urdf_path.c_str()) != tinyxml2::XML_SUCCESS) {
            throw std::runtime_error("Failed to load URDF: " + urdf_path);
        }

        const tinyxml2::XMLElement* robot = document.FirstChildElement("robot");
        if (robot == nullptr) {
            throw std::runtime_error("URDF does not contain a robot root element: " + urdf_path);
        }

        std::unordered_set<std::string> child_link_names;
        for (const tinyxml2::XMLElement* link = robot->FirstChildElement("link");
             link != nullptr;
             link = link->NextSiblingElement("link")) {
            const std::string link_name = AttributeOrEmpty(link, "name");
            if (link_name.empty()) {
                continue;
            }

            LinkModel link_model;
            link_model.link_name = link_name;

            const tinyxml2::XMLElement* visual = link->FirstChildElement("visual");
            while (visual != nullptr) {
                const tinyxml2::XMLElement* geometry = visual->FirstChildElement("geometry");
                const tinyxml2::XMLElement* mesh =
                    geometry == nullptr ? nullptr : geometry->FirstChildElement("mesh");
                if (mesh != nullptr && mesh->Attribute("filename") != nullptr) {
                    link_model.mesh_uri = mesh->Attribute("filename");
                    break;
                }
                visual = visual->NextSiblingElement("visual");
            }

            link_names.push_back(link_name);
            link_model_by_name.emplace(link_name, std::move(link_model));
        }

        for (const tinyxml2::XMLElement* joint = robot->FirstChildElement("joint");
             joint != nullptr;
             joint = joint->NextSiblingElement("joint")) {
            JointXmlInfo joint_info;
            joint_info.name = AttributeOrEmpty(joint, "name");
            joint_info.type = AttributeOrEmpty(joint, "type");

            const tinyxml2::XMLElement* parent = joint->FirstChildElement("parent");
            const tinyxml2::XMLElement* child = joint->FirstChildElement("child");
            joint_info.parent_link_name = AttributeOrEmpty(parent, "link");
            joint_info.child_link_name = AttributeOrEmpty(child, "link");
            if (joint_info.name.empty() || joint_info.child_link_name.empty()) {
                continue;
            }

            child_link_names.insert(joint_info.child_link_name);
            joint_info_by_child_link.emplace(joint_info.child_link_name, joint_info);

            auto link_it = link_model_by_name.find(joint_info.child_link_name);
            if (link_it != link_model_by_name.end()) {
                link_it->second.parent_joint_name = joint_info.name;
            }

            if (joint_info.type != "fixed") {
                active_joint_names.push_back(joint_info.name);
                active_joint_child_links.push_back(joint_info.child_link_name);
            }
        }

        std::vector<std::string> root_candidates;
        for (const std::string& link_name : link_names) {
            if (child_link_names.count(link_name) == 0U) {
                root_candidates.push_back(link_name);
            }
        }

        if (root_candidates.size() != 1U) {
            std::ostringstream oss;
            oss << "Expected exactly one root link, got " << root_candidates.size();
            throw std::runtime_error(oss.str());
        }

        root_link_name = root_candidates.front();
    }

    void BuildPinocchioModel(const std::string& urdf_path)
    {
        pinocchio::urdf::buildModel(
            urdf_path,
            pinocchio::JointModelFreeFlyer(),
            model);
    }

    void BuildPinocchioMappings()
    {
        frame_id_by_link_name.clear();
        for (const std::string& link_name : link_names) {
            const pinocchio::FrameIndex frame_id =
                model.getFrameId(link_name, pinocchio::BODY);
            if (frame_id == model.nframes) {
                throw std::runtime_error("Pinocchio frame not found for link: " + link_name);
            }
            frame_id_by_link_name.emplace(link_name, frame_id);
        }

        joint_mappings.clear();
        for (std::size_t i = 0; i < active_joint_names.size(); ++i) {
            const std::string& joint_name = resolved_joint_names[i];
            const std::string& child_link_name = active_joint_child_links[i];

            const pinocchio::JointIndex joint_id = model.getJointId(joint_name);
            if (!model.existJointName(joint_name) || joint_id == 0 || joint_id >= static_cast<pinocchio::JointIndex>(model.njoints)) {
                throw std::runtime_error("Pinocchio joint not found: " + joint_name);
            }

            ActiveJointMapping mapping;
            mapping.joint_name = joint_name;
            mapping.child_link_name = child_link_name;
            mapping.joint_id = joint_id;
            mapping.q_index = model.idx_qs[joint_id];
            mapping.q_size = model.nqs[joint_id];
            mapping.v_index = model.idx_vs[joint_id];
            mapping.v_size = model.nvs[joint_id];
            joint_mappings.push_back(mapping);
        }
    }

    void LoadYamlConfig(const std::string& config_yaml_path)
    {
        const YAML::Node config = YAML::LoadFile(config_yaml_path);
        LoadActiveJoints(config["activeJoints"]);
        LoadCommandLimits(config["command_limits"]);
        LoadJointLimits(config["jointLimits"]);
        LoadReferenceState(config["reference_state"]);
        const YAML::Node links_node = config["links"];
        if (!links_node || !links_node.IsSequence()) {
            throw std::runtime_error("Config YAML must contain a sequence at key 'links'");
        }

        for (const YAML::Node& link_node : links_node) {
            const std::string link_name = link_node["linkName"].as<std::string>();
            auto link_it = link_model_by_name.find(link_name);
            if (link_it == link_model_by_name.end()) {
                throw std::runtime_error("Config references unknown link: " + link_name);
            }

            LinkModel& link_model = link_it->second;
            link_model.is_end_effector = link_node["isEndEffector"].as<bool>(false);
            link_model.collision_spheres.clear();

            const YAML::Node collision_spheres = link_node["collisionSpheres"];
            if (!collision_spheres) {
                continue;
            }
            if (!collision_spheres.IsSequence()) {
                throw std::runtime_error("collisionSpheres must be a sequence for link: " + link_name);
            }

            for (const YAML::Node& sphere_node : collision_spheres) {
                CollisionSphere sphere;
                sphere.center_in_link =
                    ParseVector3Node(sphere_node["center"], "collision sphere center for " + link_name);
                sphere.radius = sphere_node["radius"].as<double>();
                link_model.collision_spheres.push_back(sphere);
            }
        }

        LoadSelfCollisionConfig(config["selfCollision"]);
        ValidateFunctionalAncestors();
    }

    void LoadActiveJoints(const YAML::Node& active_joints_node)
    {
        if (!active_joints_node) {
            active_joint_body_state_names = active_joint_names;
            resolved_joint_names = active_joint_names;
            return;
        }
        if (!active_joints_node.IsSequence() || active_joints_node.size() == 0) {
            throw std::runtime_error("activeJoints must be a nonempty sequence");
        }

        active_joint_names.clear();
        active_joint_body_state_names.clear();
        active_joint_child_links.clear();
        resolved_joint_names.clear();
        std::unordered_set<std::string> canonical_names;
        std::unordered_set<std::string> feedback_names;
        std::unordered_set<std::string> selected_names;
        for (const YAML::Node& entry : active_joints_node) {
            const std::string canonical = entry["urdfName"].as<std::string>();
            const std::string feedback = entry["bodyStateName"].as<std::string>();
            if (canonical.empty() || feedback.empty() ||
                !canonical_names.insert(canonical).second ||
                !feedback_names.insert(feedback).second) {
                throw std::runtime_error("Duplicate or empty activeJoints identity: " + canonical);
            }

            const bool has_binding = entry["urdfChildLink"] || entry["urdfParentLink"] ||
                entry["urdfJointType"];
            const JointXmlInfo* named = nullptr;
            for (const auto& pair : joint_info_by_child_link) {
                if (pair.second.name == canonical) {
                    named = &pair.second;
                    break;
                }
            }
            const JointXmlInfo* resolved = named;
            if (has_binding) {
                // Joint names are labels; this explicit parent/child/type identity
                // permits a pure rename without guessing by order, case or prefix.
                // If the old name was reused elsewhere, fail rather than bind the
                // feedback/limits to an unrelated joint with a familiar spelling.
                if (!entry["urdfChildLink"] || !entry["urdfParentLink"] ||
                    !entry["urdfJointType"]) {
                    throw std::runtime_error("Incomplete activeJoints binding: " + canonical);
                }
                const auto child = joint_info_by_child_link.find(
                    entry["urdfChildLink"].as<std::string>());
                if (child == joint_info_by_child_link.end() ||
                    child->second.parent_link_name != entry["urdfParentLink"].as<std::string>() ||
                    child->second.type != entry["urdfJointType"].as<std::string>() ||
                    (named != nullptr && named != &child->second)) {
                    throw std::runtime_error("URDF joint binding mismatch: " + canonical);
                }
                resolved = &child->second;
            }
            if (resolved == nullptr || resolved->type == "fixed") {
                throw std::runtime_error(
                    "activeJoints references unknown or fixed joint (not in URDF): " + canonical);
            }
            if (!selected_names.insert(resolved->name).second) {
                throw std::runtime_error("Duplicate resolved URDF joint: " + resolved->name);
            }
            active_joint_names.push_back(canonical);
            active_joint_body_state_names.push_back(feedback);
            active_joint_child_links.push_back(resolved->child_link_name);
            resolved_joint_names.push_back(resolved->name);
        }
    }

    void ValidateFunctionalAncestors() const
    {
        const std::unordered_set<std::string> selected(
            resolved_joint_names.begin(), resolved_joint_names.end());
        for (const auto& item : link_model_by_name) {
            const LinkModel& link = item.second;
            if (!link.is_end_effector && link.collision_spheres.empty()) {
                continue;
            }
            std::string current = link.link_name;
            while (current != root_link_name) {
                const auto ancestor = joint_info_by_child_link.find(current);
                if (ancestor == joint_info_by_child_link.end()) {
                    throw std::runtime_error("Broken functional link chain: " + current);
                }
                const JointXmlInfo& joint = ancestor->second;
                // A non-selected branch may stay at neutral only when no task or
                // collision geometry depends on it. Never silently freeze a waist
                // or arm ancestor merely to make a partial config loadable.
                if (joint.type != "fixed" && selected.count(joint.name) == 0U) {
                    throw std::runtime_error(
                        "WBC link has unselected movable ancestor: " + joint.name);
                }
                current = joint.parent_link_name;
            }
        }
    }

    void LoadCommandLimits(const YAML::Node& limits)
    {
        if (!limits) {
            return;
        }
        if (!limits.IsMap()) {
            throw std::runtime_error("command_limits must be a map");
        }
        if (limits["max_joint_velocity_radps"] ||
            limits["max_joint_acceleration_radps2"]) {
            throw std::runtime_error(
                "Global joint command limits are unsupported; configure "
                "jointLimits.maxVelocityRadps and maxAccelerationRadps2");
        }
        command_limits.max_base_linear_velocity_mps = ReadPositiveDouble(
            limits, "max_base_linear_velocity_mps",
            command_limits.max_base_linear_velocity_mps);
        command_limits.max_base_angular_velocity_radps = ReadPositiveDouble(
            limits, "max_base_angular_velocity_radps",
            command_limits.max_base_angular_velocity_radps);
        command_limits.max_base_linear_acceleration_mps2 = ReadPositiveDouble(
            limits, "max_base_linear_acceleration_mps2",
            command_limits.max_base_linear_acceleration_mps2);
        command_limits.max_base_angular_acceleration_radps2 = ReadPositiveDouble(
            limits, "max_base_angular_acceleration_radps2",
            command_limits.max_base_angular_acceleration_radps2);
    }

    void LoadReferenceState(const YAML::Node& reference_state)
    {
        reference_joint_positions.resize(0);
        reference_joint_enabled.clear();
        reference_state_enabled = false;
        if (!reference_state) {
            return;
        }
        if (!reference_state.IsMap()) {
            throw std::runtime_error("reference_state must be a map");
        }
        if (!reference_state["enabled"].as<bool>(false)) {
            return;
        }

        const YAML::Node positions = reference_state["jointPositions"];
        if (!positions || !positions.IsSequence()) {
            throw std::runtime_error(
                "reference_state.jointPositions must be a sequence");
        }

        std::unordered_map<std::string, double> positions_by_name;
        std::unordered_map<std::string, bool> enabled_by_name;
        for (const YAML::Node& position_node : positions) {
            const std::string joint_name = position_node["jointName"].as<std::string>();
            if (std::find(active_joint_names.begin(), active_joint_names.end(), joint_name) ==
                active_joint_names.end()) {
                throw std::runtime_error(
                    "reference_state references unknown joint: " + joint_name);
            }
            const double position = position_node["position"].as<double>();
            if (!std::isfinite(position)) {
                throw std::runtime_error(
                    "reference_state position must be finite for joint: " + joint_name);
            }
            if (!positions_by_name.emplace(joint_name, position).second) {
                throw std::runtime_error(
                    "Duplicate reference_state joint: " + joint_name);
            }
            enabled_by_name.emplace(
                joint_name,
                position_node["followReference"].as<bool>(true));
        }

        reference_joint_positions.resize(static_cast<Eigen::Index>(active_joint_names.size()));
        reference_joint_enabled.resize(active_joint_names.size());
        for (Eigen::Index index = 0; index < reference_joint_positions.size(); ++index) {
            const std::string& joint_name =
                active_joint_names[static_cast<std::size_t>(index)];
            const auto position = positions_by_name.find(joint_name);
            if (position == positions_by_name.end()) {
                throw std::runtime_error(
                    "Missing reference_state position for joint: " + joint_name);
            }
            reference_joint_positions(index) = position->second;
            reference_joint_enabled[static_cast<std::size_t>(index)] =
                enabled_by_name.at(joint_name);
        }
        reference_state_enabled = true;
    }

    void LoadJointLimits(const YAML::Node& joint_limits)
    {
        if (!joint_limits || !joint_limits.IsSequence()) {
            throw std::runtime_error(
                "Config YAML must contain a sequence at key 'jointLimits'");
        }

        std::unordered_map<std::string, JointLimit> limits_by_name;
        for (const YAML::Node& limit_node : joint_limits) {
            JointLimit limit = ParseJointLimit(limit_node, active_joint_names);
            const std::string joint_name = limit.joint_name;
            if (!limits_by_name.emplace(joint_name, std::move(limit)).second) {
                throw std::runtime_error(
                    "Duplicate jointLimits entry: " + joint_name);
            }
        }

        active_joint_limits.clear();
        active_joint_limits.reserve(active_joint_names.size());
        for (const std::string& joint_name : active_joint_names) {
            const auto limit = limits_by_name.find(joint_name);
            if (limit == limits_by_name.end()) {
                throw std::runtime_error("Missing jointLimits entry: " + joint_name);
            }
            active_joint_limits.push_back(limit->second);
        }
    }

    void LoadSelfCollisionConfig(const YAML::Node& self_collision)
    {
        if (!self_collision) {
            return;
        }
        if (!self_collision.IsMap()) {
            throw std::runtime_error("selfCollision must be a map");
        }

        const YAML::Node ignore_parent_child =
            self_collision["ignoreParentChildLinks"];
        if (ignore_parent_child) {
            ignore_parent_child_links = ignore_parent_child.as<bool>();
        }

        const YAML::Node disabled_pairs = self_collision["disabledLinkPairs"];
        if (!disabled_pairs) {
            return;
        }
        if (!disabled_pairs.IsSequence()) {
            throw std::runtime_error("selfCollision.disabledLinkPairs must be a sequence");
        }

        for (const YAML::Node& pair_node : disabled_pairs) {
            if (!pair_node.IsSequence() || pair_node.size() != 2U) {
                throw std::runtime_error(
                    "Each selfCollision.disabledLinkPairs entry must contain two links");
            }

            const std::string first_link_name = pair_node[0].as<std::string>();
            const std::string second_link_name = pair_node[1].as<std::string>();
            ValidateLinkName(first_link_name);
            ValidateLinkName(second_link_name);
            if (first_link_name == second_link_name) {
                throw std::runtime_error(
                    "selfCollision.disabledLinkPairs cannot contain the same link twice");
            }

            const LinkPair pair =
                CanonicalLinkPair(first_link_name, second_link_name);
            if (!disabled_self_collision_pairs.insert(pair).second) {
                throw std::runtime_error(
                    "Duplicate selfCollision.disabledLinkPairs entry: " +
                    pair.first + ", " + pair.second);
            }
        }
    }

    void ValidateLinkName(const std::string& link_name) const
    {
        if (link_model_by_name.find(link_name) == link_model_by_name.end()) {
            throw std::out_of_range("Unknown link name: " + link_name);
        }
    }

    bool IsParentChildPair(
        const std::string& first_link_name,
        const std::string& second_link_name) const
    {
        const auto first_joint = joint_info_by_child_link.find(first_link_name);
        if (first_joint != joint_info_by_child_link.end() &&
            first_joint->second.parent_link_name == second_link_name) {
            return true;
        }

        const auto second_joint = joint_info_by_child_link.find(second_link_name);
        return second_joint != joint_info_by_child_link.end() &&
               second_joint->second.parent_link_name == first_link_name;
    }

    Eigen::VectorXd BuildConfigurationVector(const RobotState& state) const
    {
        ValidateStateDimensions(state, static_cast<Eigen::Index>(active_joint_names.size()));

        Eigen::VectorXd q = pinocchio::neutral(model);
        q.segment<3>(0) = state.base_pos;

        Eigen::Quaterniond base_quaternion(state.base_rot);
        base_quaternion.normalize();
        q(3) = base_quaternion.x();
        q(4) = base_quaternion.y();
        q(5) = base_quaternion.z();
        q(6) = base_quaternion.w();

        for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(joint_mappings.size()); ++i) {
            const ActiveJointMapping& mapping = joint_mappings[static_cast<std::size_t>(i)];
            const double qpos = state.qpos(i);
            if (mapping.q_size == 1) {
                q(mapping.q_index) = qpos;
            } else if (mapping.q_size == 2) {
                q(mapping.q_index) = std::cos(qpos);
                q(mapping.q_index + 1) = std::sin(qpos);
            } else {
                std::ostringstream oss;
                oss << "Unsupported joint nq=" << mapping.q_size
                    << " for joint " << mapping.joint_name;
                throw std::runtime_error(oss.str());
            }
        }

        return q;
    }

    Eigen::VectorXd BuildVelocityVector(const RobotState& state) const
    {
        ValidateStateDimensions(state, static_cast<Eigen::Index>(active_joint_names.size()));

        Eigen::VectorXd v = Eigen::VectorXd::Zero(model.nv);
        v.segment<3>(0) = state.base_lin_vel;
        v.segment<3>(3) = state.base_ang_vel;

        for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(joint_mappings.size()); ++i) {
            const ActiveJointMapping& mapping = joint_mappings[static_cast<std::size_t>(i)];
            if (mapping.v_size != 1) {
                std::ostringstream oss;
                oss << "Unsupported joint nv=" << mapping.v_size
                    << " for joint " << mapping.joint_name;
                throw std::runtime_error(oss.str());
            }
            v(mapping.v_index) = state.qvel(i);
        }

        return v;
    }

    std::vector<std::string> active_joint_names;
    std::vector<std::string> resolved_joint_names;
    std::vector<std::string> active_joint_child_links;
    std::vector<std::string> active_joint_body_state_names;
    std::vector<JointLimit> active_joint_limits;
    WholeBodyIKCommandLimits command_limits;
    Eigen::VectorXd reference_joint_positions;
    std::vector<bool> reference_joint_enabled;
    std::vector<std::string> link_names;
    std::unordered_map<std::string, LinkModel> link_model_by_name;
    std::unordered_map<std::string, JointXmlInfo> joint_info_by_child_link;
    std::unordered_map<std::string, pinocchio::FrameIndex> frame_id_by_link_name;
    std::vector<ActiveJointMapping> joint_mappings;
    bool ignore_parent_child_links = true;
    bool reference_state_enabled = false;
    std::set<LinkPair> disabled_self_collision_pairs;
    std::string root_link_name;
    pinocchio::Model model;
};

struct RobotKinematicsSnapshot::Impl {
    Impl(const RobotModel& robot_model_in, const RobotState& state)
        : robot_model(robot_model_in)
        , data(robot_model.impl_->model)
    {
        const Eigen::VectorXd q = robot_model.impl_->BuildConfigurationVector(state);
        robot_model.impl_->BuildVelocityVector(state);
        pinocchio::forwardKinematics(robot_model.impl_->model, data, q);
        pinocchio::computeJointJacobians(robot_model.impl_->model, data, q);
        pinocchio::updateFramePlacements(robot_model.impl_->model, data);
    }

    const RobotModel& robot_model;
    pinocchio::Data data;
};

RobotModel::RobotModel(const RobotModelOptions& options)
    : impl_(std::make_unique<Impl>(options))
{
}

RobotModel::~RobotModel() = default;
RobotModel::RobotModel(RobotModel&&) noexcept = default;
RobotModel& RobotModel::operator=(RobotModel&&) noexcept = default;

RobotKinematicsSnapshot::RobotKinematicsSnapshot(
    const RobotModel& robot_model,
    const RobotState& state)
    : impl_(std::make_unique<Impl>(robot_model, state))
{
}

RobotKinematicsSnapshot::~RobotKinematicsSnapshot() = default;
RobotKinematicsSnapshot::RobotKinematicsSnapshot(RobotKinematicsSnapshot&&) noexcept = default;
RobotKinematicsSnapshot& RobotKinematicsSnapshot::operator=(
    RobotKinematicsSnapshot&&) noexcept = default;

const std::vector<std::string>& RobotModel::GetActiveJointNames() const
{
    return impl_->active_joint_names;
}

const std::vector<std::string>& RobotModel::GetActiveJointBodyStateNames() const
{
    return impl_->active_joint_body_state_names;
}

const std::vector<JointLimit>& RobotModel::GetActiveJointLimits() const
{
    return impl_->active_joint_limits;
}

const WholeBodyIKCommandLimits& RobotModel::GetCommandLimits() const
{
    return impl_->command_limits;
}

const std::vector<std::string>& RobotModel::GetLinkNames() const
{
    return impl_->link_names;
}

const LinkModel& RobotModel::GetLinkModel(const std::string& link_name) const
{
    impl_->ValidateLinkName(link_name);
    return impl_->link_model_by_name.at(link_name);
}

bool RobotModel::HasLink(const std::string& link_name) const
{
    return impl_->link_model_by_name.find(link_name) != impl_->link_model_by_name.end();
}

bool RobotModel::IsSelfCollisionPairEnabled(
    const std::string& first_link_name,
    const std::string& second_link_name) const
{
    impl_->ValidateLinkName(first_link_name);
    impl_->ValidateLinkName(second_link_name);
    if (first_link_name == second_link_name) {
        return false;
    }
    if (impl_->disabled_self_collision_pairs.count(
            CanonicalLinkPair(first_link_name, second_link_name)) != 0U) {
        return false;
    }
    return !impl_->ignore_parent_child_links ||
           !impl_->IsParentChildPair(first_link_name, second_link_name);
}

std::vector<LinkModel> RobotModel::GetEndEffectorLinks() const
{
    std::vector<LinkModel> result;
    for (const std::string& link_name : impl_->link_names) {
        const LinkModel& link_model = impl_->link_model_by_name.at(link_name);
        if (link_model.is_end_effector) {
            result.push_back(link_model);
        }
    }
    return result;
}

RobotState RobotModel::MakeZeroState() const
{
    RobotState state;
    const Eigen::Index joint_count =
        static_cast<Eigen::Index>(impl_->active_joint_names.size());
    state.qpos = Eigen::VectorXd::Zero(joint_count);
    state.qvel = Eigen::VectorXd::Zero(joint_count);
    state.base_pos = Eigen::Vector3d::Zero();
    state.base_rot = Eigen::Matrix3d::Identity();
    state.base_lin_vel = Eigen::Vector3d::Zero();
    state.base_ang_vel = Eigen::Vector3d::Zero();
    return state;
}

RobotState RobotModel::MakeNeutralState() const
{
    RobotState state = MakeZeroState();
    state.base_pos.z() = 0.3;
    return state;
}

RobotState RobotModel::MakeReferenceState() const
{
    if (!impl_->reference_state_enabled) {
        return RobotState{};
    }

    RobotState state = MakeNeutralState();
    state.qpos = impl_->reference_joint_positions;
    state.qvel = Eigen::VectorXd::Zero(state.qpos.size());
    return state;
}

const std::vector<bool>& RobotModel::GetReferenceJointEnabledMask() const
{
    return impl_->reference_joint_enabled;
}

RobotKinematicsSnapshot RobotModel::ComputeKinematics(const RobotState& state) const
{
    return RobotKinematicsSnapshot(*this, state);
}

Eigen::Isometry3d RobotModel::GetLinkPoseInBase(
    const std::string& link_name,
    const RobotState& state) const
{
    const RobotKinematicsSnapshot kinematics = ComputeKinematics(state);
    return kinematics.GetLinkPoseInWorld(impl_->root_link_name).inverse() *
           kinematics.GetLinkPoseInWorld(link_name);
}

Eigen::Isometry3d RobotModel::GetLinkPoseInWorld(
    const std::string& link_name,
    const RobotState& state) const
{
    return ComputeKinematics(state).GetLinkPoseInWorld(link_name);
}

Eigen::MatrixXd RobotModel::GetLinkJacobian(
    const std::string& link_name,
    const RobotState& state) const
{
    return ComputeKinematics(state).GetLinkJacobian(link_name);
}

Eigen::Isometry3d RobotKinematicsSnapshot::GetLinkPoseInWorld(
    const std::string& link_name) const
{
    const RobotModel::Impl& model = *impl_->robot_model.impl_;
    model.ValidateLinkName(link_name);
    return ToIsometry(impl_->data.oMf[model.frame_id_by_link_name.at(link_name)]);
}

Eigen::MatrixXd RobotKinematicsSnapshot::GetLinkJacobian(
    const std::string& link_name) const
{
    const RobotModel::Impl& model = *impl_->robot_model.impl_;
    model.ValidateLinkName(link_name);

    Eigen::MatrixXd pinocchio_jacobian =
        Eigen::MatrixXd::Zero(6, model.model.nv);
    pinocchio::getFrameJacobian(
        model.model,
        impl_->data,
        model.frame_id_by_link_name.at(link_name),
        pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED,
        pinocchio_jacobian);

    Eigen::MatrixXd jacobian =
        Eigen::MatrixXd::Zero(6, 6 + static_cast<Eigen::Index>(model.joint_mappings.size()));
    jacobian.leftCols<6>() = pinocchio_jacobian.leftCols<6>();

    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(model.joint_mappings.size()); ++i) {
        const ActiveJointMapping& mapping =
            model.joint_mappings[static_cast<std::size_t>(i)];
        if (mapping.v_size != 1) {
            std::ostringstream oss;
            oss << "Unsupported joint nv=" << mapping.v_size
                << " for joint " << mapping.joint_name;
            throw std::runtime_error(oss.str());
        }
        jacobian.col(6 + i) = pinocchio_jacobian.col(mapping.v_index);
    }

    return jacobian;
}

std::vector<Eigen::Vector3d> RobotModel::GetCollisionSphereCentersInWorld(
    const std::string& link_name,
    const RobotState& state) const
{
    const LinkModel& link_model = GetLinkModel(link_name);
    if (link_model.collision_spheres.empty()) {
        return {};
    }
    return ComputeKinematics(state).GetCollisionSphereCentersInWorld(link_name);
}

std::vector<Eigen::Vector3d>
RobotKinematicsSnapshot::GetCollisionSphereCentersInWorld(
    const std::string& link_name) const
{
    const LinkModel& link_model = impl_->robot_model.GetLinkModel(link_name);
    if (link_model.collision_spheres.empty()) {
        return {};
    }
    const Eigen::Isometry3d pose = GetLinkPoseInWorld(link_name);

    std::vector<Eigen::Vector3d> result;
    result.reserve(link_model.collision_spheres.size());
    for (const CollisionSphere& sphere : link_model.collision_spheres) {
        result.push_back(pose.linear() * sphere.center_in_link + pose.translation());
    }
    return result;
}

}  // namespace embodied_robot_model
