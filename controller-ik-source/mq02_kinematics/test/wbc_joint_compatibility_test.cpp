// Independent URDF joint tree: no analytic-model geometry is used as ground truth.
#include <embodied_robot_model/whole_body_ik.hpp>
#include <tinyxml2.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <vector>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>

using namespace embodied_robot_model;
namespace fs = std::filesystem;
namespace {

void Require(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct Files {
    fs::path dir = fs::temp_directory_path() /
        ("wbc-joints-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    Files() { fs::create_directory(dir); }
    ~Files()
    {
        // Cleanup must not throw while reporting a failed test/setup exception.
        std::error_code error;
        fs::remove_all(dir, error);
    }
    std::string Config(const YAML::Node& config, const std::string& name) const
    {
        const auto path = dir / (name + ".yaml");
        std::ofstream(path) << config;
        return path.string();
    }
};

bool Required(const std::string& name)
{
    return name.rfind("Waist", 0) == 0 ||
        ((name.rfind("Larm", 0) == 0 || name.rfind("Rarm", 0) == 0) &&
         name.find("_Joint") != std::string::npos);
}

std::string Variant(Files& files, const std::string& name,
                    bool rename_required, bool remove_optional)
{
    tinyxml2::XMLDocument doc;
    Require(doc.LoadFile((std::string(PROJECT_SOURCE_DIR) +
        "/test/fixtures/wbc_mz2501_v1_2.urdf").c_str()) == 0, "fixture XML");
    auto* root = doc.RootElement();
    for (auto* joint = root->FirstChildElement("joint"); joint;) {
        auto* next = joint->NextSiblingElement("joint");
        const std::string old = joint->Attribute("name");
        if (std::string(joint->Attribute("type")) != "fixed") {
            if (!Required(old) && remove_optional) {
                // Removing only the joint leaves its child as a disconnected root;
                // prune the entire irrelevant branch below instead.
                joint->SetAttribute("name", ("ignored_" + old).c_str());
            } else if (rename_required || !Required(old)) {
                joint->SetAttribute("name", ("upstream_" + old).c_str());
            }
        }
        joint = next;
    }
    if (remove_optional) {
        // The fixture's optional branches contain no required descendant.
        std::vector<std::string> removed;
        bool changed = true;
        while (changed) {
            changed = false;
            for (auto* joint = root->FirstChildElement("joint"); joint;) {
                auto* next = joint->NextSiblingElement("joint");
                const std::string n = joint->Attribute("name");
                const std::string parent = joint->FirstChildElement("parent")->Attribute("link");
                if (n.rfind("ignored_", 0) == 0 ||
                    std::find(removed.begin(), removed.end(), parent) != removed.end()) {
                    removed.push_back(joint->FirstChildElement("child")->Attribute("link"));
                    root->DeleteChild(joint);
                    changed = true;
                }
                joint = next;
            }
        }
        for (auto* link = root->FirstChildElement("link"); link;) {
            auto* next = link->NextSiblingElement("link");
            if (std::find(removed.begin(), removed.end(), link->Attribute("name")) != removed.end()) {
                root->DeleteChild(link);
            }
            link = next;
        }
    }
    const auto path = files.dir / (name + ".urdf");
    Require(doc.SaveFile(path.c_str()) == 0, "save fixture variant");
    return path.string();
}

void Reject(const std::function<void()>& action, const std::string& diagnostic)
{
    try {
        action();
    } catch (const std::exception& e) {
        Require(std::string(e.what()).find(diagnostic) != std::string::npos,
                "wrong failure: " + std::string(e.what()));
        return;
    }
    throw std::runtime_error("expected rejection: " + diagnostic);
}

RobotState Interior(const RobotModel& model)
{
    RobotState state = model.MakeZeroState();
    const auto& limits = model.GetActiveJointLimits();
    for (Eigen::Index i = 0; i < state.qpos.size(); ++i) {
        state.qpos(i) = 0.43 * limits[i].lower + 0.57 * limits[i].upper;
    }
    return state;
}

void Compare(WholeBodyIK& a, WholeBodyIK& b)
{
    const auto& ma = a.GetRobotModel();
    const auto& mb = b.GetRobotModel();
    Require(ma.GetActiveJointNames() == mb.GetActiveJointNames(), "stable internal names/order");
    Require(ma.GetActiveJointBodyStateNames() == mb.GetActiveJointBodyStateNames(), "stable feedback names");
    Require(ma.GetActiveJointNames().size() == 17, "only 17 functional joints");
    const auto state = Interior(ma);
    WholeBodyIKRequest request;
    request.current_state = state;
    request.reference_state = ma.MakeReferenceState();
    request.time_step = 0.02;
    request.options.command_limits = ma.GetCommandLimits();
    for (const auto& link : ma.GetEndEffectorLinks()) {
        const auto pa = ma.GetLinkPoseInWorld(link.link_name, state);
        const auto pb = mb.GetLinkPoseInWorld(link.link_name, state);
        Require((pa.matrix() - pb.matrix()).norm() < 1e-12, "FK changed after rename/removal");
        const auto ja = ma.GetLinkJacobian(link.link_name, state);
        Require((ja - mb.GetLinkJacobian(link.link_name, state)).norm() < 1e-12,
                "Jacobian changed after rename/removal");
        // Check every selected column against the independent URDF FK chain.
        for (Eigen::Index i = 0; i < state.qpos.size(); ++i) {
            auto perturbed = state;
            perturbed.qpos(i) += 1e-7;
            const auto p = mb.GetLinkPoseInWorld(link.link_name, perturbed);
            const Eigen::Vector3d dp = (p.translation() - pb.translation()) / 1e-7;
            const Eigen::AngleAxisd rotation(p.linear() * pb.linear().transpose());
            Require((dp - ja.col(6 + i).head<3>()).norm() < 1e-6,
                    "joint position/Jacobian index mismatch");
            Require((rotation.axis() * rotation.angle() / 1e-7 - ja.col(6 + i).tail<3>()).norm() < 1e-6,
                    "joint rotation/Jacobian index mismatch");
        }
        request.target_poses.push_back({link.link_name,
            pa.translation() + Eigen::Vector3d(0.01, -0.02, 0.015), pa.linear()});
    }
    for (const bool chassis : {false, true}) {
        request.options.enable_chassis = chassis;
        for (const bool collisions : {false, true}) {
            CollisionAvoidanceOptions collision;
            collision.enable_self_collision = collisions;
            collision.enable_environment = false;
            const auto ra = a.Solve(request, collision);
            const auto rb = b.Solve(request, collision);
            Require(ra.qvel_cmd.allFinite() && ra.qvel_cmd.norm() > 1e-8, "nontrivial finite solve");
            Require((ra.qvel_cmd - rb.qvel_cmd).norm() < 1e-10, "solve velocities changed");
            Require((ra.state.qpos - rb.state.qpos).norm() < 1e-12, "integrated positions changed");
        }
    }
}

}  // namespace

int RunTests()
{
    Files files;
    int failures = 0;
    auto test = [&](const char* name, const std::function<void()>& action) {
        try { action(); std::cout << "PASS " << name << '\n'; }
        catch (const std::exception& e) {
            ++failures;
            std::cerr << "FAIL " << name << ": " << e.what() << '\n';
        }
    };
    const std::string source = PROJECT_SOURCE_DIR;
    const std::string fixture = source + "/test/fixtures/wbc_mz2501_v1_2.urdf";
    const std::string config_path = source + "/config/MZ2501_V1.2/analytic_ik_service_node.yaml";
    test("production functional joint scope", [&] {
        for (const auto* model : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
            const auto cfg = YAML::LoadFile(source + "/config/" + model + "/analytic_ik_service_node.yaml");
            Require(cfg["activeJoints"].size() == 17, std::string(model) + " still requires head/wheels");
            Require(cfg["jointLimits"].size() == 17, "irrelevant joint limits remain");
            Require(cfg["reference_state"]["jointPositions"].size() == 17, "irrelevant references remain");
            for (const auto& joint : cfg["activeJoints"]) {
                Require(Required(joint["urdfName"].as<std::string>()), "unexpected WBC joint");
                Require(joint["urdfChildLink"] && joint["urdfParentLink"] &&
                        joint["urdfJointType"], "missing structural binding");
            }
        }
    });
    test("excluded joints have zero task/collision Jacobian columns", [&] {
        auto cfg = YAML::LoadFile(config_path);
        tinyxml2::XMLDocument doc;
        Require(doc.LoadFile(fixture.c_str()) == 0, "fixture XML");
        // Build an independent all-joint model only for this proof. Production
        // state/reference/limits must continue to contain just the selected 17.
        for (auto* joint = doc.RootElement()->FirstChildElement("joint"); joint;
             joint = joint->NextSiblingElement("joint")) {
            const std::string name = joint->Attribute("name");
            if (std::string(joint->Attribute("type")) == "fixed" || Required(name)) continue;
            YAML::Node active;
            active["urdfName"] = name;
            active["bodyStateName"] = name;
            cfg["activeJoints"].push_back(active);
            YAML::Node limit;
            limit["jointName"] = name;
            limit["lower"] = -10.0;
            limit["upper"] = 10.0;
            limit["maxVelocityRadps"] = 0.001;
            cfg["jointLimits"].push_back(limit);
        }
        cfg["reference_state"]["enabled"] = false;
        RobotModel model({fixture, files.Config(cfg, "all-joints-proof")});
        Require(model.GetActiveJointNames().size() == 27, "proof covers all ten excluded joints");
        const std::string full_path = files.Config(cfg, "all-joints-proof");
        WholeBodyIK full({fixture, full_path});
        WholeBodyIK selected({fixture, config_path});
        auto selected_state = Interior(selected.GetRobotModel());
        auto full_state = model.MakeZeroState();
        full_state.qpos.head(17) = selected_state.qpos;
        WholeBodyIKRequest request;
        request.time_step = 0.02;
        request.options.command_limits = model.GetCommandLimits();
        const auto pose = model.GetLinkPoseInWorld("Larm08_link", full_state);
        request.target_poses.push_back({"Larm08_link", pose.translation() + Eigen::Vector3d(0.01, 0, 0), pose.linear()});
        for (const bool chassis : {false, true}) {
            request.options.enable_chassis = chassis;
            for (const bool self_collision : {false, true}) {
                CollisionAvoidanceOptions collision;
                collision.enable_self_collision = self_collision;
                collision.enable_environment = false;
                request.current_state = full_state;
                const auto full_result = full.Solve(request, collision);
                request.current_state = selected_state;
                const auto selected_result = selected.Solve(request, collision);
                Require((full_result.qvel_cmd.head(selected_result.qvel_cmd.size()) -
                         selected_result.qvel_cmd).norm() < 1e-10,
                        "excluding unused coordinates changes functional solve");
                Require(full_result.qvel_cmd.tail(10).norm() < 1e-12, "unused coordinate has tracking/collision demand");
            }
        }
        const auto initial = Interior(model);
        auto moved = initial;
        moved.qpos.tail(10).setConstant(0.73);
        for (const auto& link : cfg["links"]) {
            const auto name = link["linkName"].as<std::string>();
            const auto a = model.GetLinkPoseInWorld(name, initial);
            const auto b = model.GetLinkPoseInWorld(name, moved);
            Require((a.matrix() - b.matrix()).norm() < 1e-12, "excluded state changes functional geometry");
            Require(model.GetLinkJacobian(name, moved).rightCols(10).norm() < 1e-12,
                    "excluded joint can move task/collision link");
        }
    });
    test("optional rename/removal and required rename preserve computations", [&] {
        WholeBodyIK old({fixture, config_path});
        Require(old.GetRobotModel().GetActiveJointNames().size() == 17, "expected 17 active joints");
        for (const auto& variant : {
                 Variant(files, "new-optional", false, false),
                 Variant(files, "no-optional", false, true),
                 Variant(files, "renamed-required", true, false)}) {
            WholeBodyIK changed({variant, config_path});
            Compare(old, changed);
        }
    });
    test("selection order cannot follow URDF traversal order", [&] {
        auto config = YAML::LoadFile(config_path);
        YAML::Node reversed(YAML::NodeType::Sequence);
        for (std::size_t i = config["activeJoints"].size(); i > 0; --i) {
            reversed.push_back(config["activeJoints"][i - 1]);
        }
        config["activeJoints"] = reversed;
        RobotModel original({fixture, config_path});
        RobotModel reverse({fixture, files.Config(config, "reversed")});
        auto state = Interior(original);
        auto swapped = reverse.MakeZeroState();
        swapped.qpos = state.qpos.reverse().eval();
        const auto a = original.GetLinkPoseInWorld("Larm08_link", state);
        const auto b = reverse.GetLinkPoseInWorld("Larm08_link", swapped);
        Require((a.matrix() - b.matrix()).norm() < 1e-12, "FK uses stale URDF-order mappings");
    });
    test("required identity and limits fail closed", [&] {
        const auto clean = YAML::LoadFile(config_path);
        auto config = YAML::Clone(clean);
        config["activeJoints"][0]["urdfChildLink"] = "missing_link";
        Reject([&] { RobotModel m({fixture, files.Config(config, "missing")}); }, "binding");
        config = YAML::Clone(clean);
        config["activeJoints"][0]["urdfParentLink"] = "waist03_link";
        Reject([&] { RobotModel m({fixture, files.Config(config, "parent")}); }, "binding");
        config = YAML::Clone(clean);
        config["activeJoints"][0]["urdfJointType"] = "revolute";
        Reject([&] { RobotModel m({fixture, files.Config(config, "type")}); }, "binding");
        config = YAML::Clone(clean);
        config["activeJoints"][0].remove("urdfParentLink");
        Reject([&] { RobotModel m({fixture, files.Config(config, "partial")}); }, "binding");
        config = YAML::Clone(clean);
        config["activeJoints"][1]["bodyStateName"] = "Waist1_Joint";
        Reject([&] { RobotModel m({fixture, files.Config(config, "duplicate")}); }, "Duplicate");
        config = YAML::Clone(clean);
        auto duplicate = YAML::Clone(config["activeJoints"][0]);
        duplicate["urdfName"] = "another_waist1";
        duplicate["bodyStateName"] = "another_feedback";
        config["activeJoints"].push_back(duplicate);
        Reject([&] { RobotModel m({fixture, files.Config(config, "duplicate-resolved")}); }, "Duplicate resolved");
        tinyxml2::XMLDocument doc;
        Require(doc.LoadFile(fixture.c_str()) == 0, "fixture XML");
        for (auto* joint = doc.RootElement()->FirstChildElement("joint"); joint;
             joint = joint->NextSiblingElement("joint")) {
            const std::string name = joint->Attribute("name");
            if (name == "Waist1_Joint") joint->SetAttribute("name", "new_waist1");
            if (name == "Head02_Joint") joint->SetAttribute("name", "Waist1_Joint");
        }
        const auto hijacked = files.dir / "hijacked.urdf";
        Require(doc.SaveFile(hijacked.c_str()) == 0, "save hijacked URDF");
        Reject([&] { RobotModel m({hijacked.string(), config_path}); }, "binding");
        Require(doc.LoadFile(fixture.c_str()) == 0, "fixture XML");
        for (auto* joint = doc.RootElement()->FirstChildElement("joint"); joint;
             joint = joint->NextSiblingElement("joint")) {
            if (std::string(joint->Attribute("name")) == "Waist1_Joint") {
                joint->SetAttribute("type", "fixed");
            }
        }
        const auto fixed = files.dir / "fixed-waist.urdf";
        Require(doc.SaveFile(fixed.c_str()) == 0, "save fixed URDF");
        Reject([&] { RobotModel m({fixed.string(), config_path}); }, "binding");
        config = YAML::Clone(clean);
        config["jointLimits"][0]["jointName"] = "missing_joint";
        Reject([&] { RobotModel m({fixture, files.Config(config, "limit")}); }, "unknown joint");
        config = YAML::Clone(clean);
        YAML::Node subset(YAML::NodeType::Sequence);
        for (std::size_t i = 1; i < clean["activeJoints"].size(); ++i) subset.push_back(clean["activeJoints"][i]);
        config["activeJoints"] = subset;
        // Remove associated config so the ancestor guard, not stale limits, catches this.
        for (const auto* key : {"jointLimits"}) {
            YAML::Node entries(YAML::NodeType::Sequence);
            for (std::size_t i = 1; i < clean[key].size(); ++i) entries.push_back(clean[key][i]);
            config[key] = entries;
        }
        config["reference_state"]["enabled"] = false;
        Reject([&] { RobotModel m({fixture, files.Config(config, "ancestor")}); }, "unselected movable ancestor");
    });
    return failures ? 1 : 0;
}

int main()
{
    try {
        return RunTests();
    } catch (const std::exception& e) {
        std::cerr << "FAIL test setup: " << e.what() << '\n';
        return 1;
    }
}
