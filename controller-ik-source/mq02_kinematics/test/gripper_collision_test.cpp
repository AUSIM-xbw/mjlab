#include "solver/analytic_ik/hotel/core/kinematic.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

YAML::Node config(bool gripper = true)
{
    auto node = YAML::Load(
        "body_capsule: {radius: 0.0625}\narm_capsule: {radius: 0.0625}\n");
    if (gripper) {
        node["gripper_capsules"] = YAML::Load(
            "left: {p1: [0, 0, 0], p2: [0, 0, 1], radius: 0.0625}\n"
            "right: {p1: [0, 0, 0], p2: [0, 0, 1], radius: 0.0625}\n");
    }
    return node;
}

Eigen::Matrix4f pose(float x, float y = 0, float z = 0)
{
    Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
    transform.block<3, 1>(0, 3) = Vector3f(x, y, z);
    return transform;
}

void isolateBody(CollisionChecker& checker)
{
    checker.setBodyCapsule(Vector3f(100, 100, 100), Vector3f(100, 100, 101));
}

// Legacy forearms stay remote, exposing the gripper-only collision blind spot.
void checkNewCollisionPairs()
{
    const Vector3f a(3, 0, 0), b(3, 0, 1), c(-3, 0, 0), d(-3, 0, 1);
    auto cfg = config();
    cfg["chassis_spheres_link"] = "base_link";
    const auto links = YAML::Load(
        "- linkName: base_link\n  collisionSpheres:\n"
        "  - {center: [0, 0, 0.5], radius: 0.0625}\n");
    auto old = YAML::Clone(cfg);
    old.remove("gripper_capsules");
    CollisionChecker legacy(old, links), checker(cfg, links);
    isolateBody(legacy);
    isolateBody(checker);
    const auto at_origin = pose(0), remote = pose(-5);
    require(!legacy.gripperCapsulesEnabled() && checker.gripperCapsulesEnabled(),
            "missing gripper config must preserve legacy behavior");
    require(legacy.checkCollision(a, b, c, d, true, false),
            "legacy forearm geometry must admit gripper-only chassis collision");
    require(!checker.checkCollision(a, b, c, d, true, false, &at_origin),
            "gripper must collide with chassis sphere");
    const auto tangent = pose(0.125f), clearance = pose(0.1251f);
    require(!checker.checkCollision(a, b, c, d, true, false, &tangent),
            "gripper sphere tangency must collide");
    require(checker.checkCollision(a, b, c, d, true, false, &clearance),
            "positive gripper sphere clearance must remain safe");

    CollisionChecker pairs(config());
    isolateBody(pairs);
    const auto on_right = pose(-3), on_left = pose(3);
    require(pairs.checkCollision(a, b, c, d, true, false, &on_left),
            "same-side gripper and forearm must remain exempt");
    require(!pairs.checkCollision(a, b, c, d, true, true, &on_right, &remote),
            "left gripper must collide with opposite forearm");
    require(!pairs.checkCollision(a, b, c, d, true, true, &remote, &on_left),
            "right gripper must collide with opposite forearm");
    const auto adjacent = pose(0.125f);
    require(!pairs.checkCollision(a, b, c, d, true, true, &at_origin, &adjacent),
            "opposite gripper tangency must collide");
    require(pairs.checkCollision(a, b, c, d, true, false, &on_right, nullptr),
            "disabled opposite forearm and gripper must be ignored");
    pairs.setBodyCapsule(Vector3f(0.125f, 0, 0), Vector3f(0.125f, 0, 1));
    require(!pairs.checkCollision(a, b, c, d, true, false, &at_origin),
            "gripper body tangency must collide");
}

// Only enabled sides require finite rigid transforms; disabled data can contain
// unavailable feedback and must not suppress the other side's safe command.
void checkPoseValidation()
{
    CollisionChecker checker(config());
    isolateBody(checker);
    const Vector3f a(3, 0, 0), b(3, 0, 1), c(-3, 0, 0), d(-3, 0, 1);
    const auto safe = pose(0);
    require(!checker.checkCollision(a, b, c, d, true, false),
            "enabled gripper with missing pose must fail closed");
    require(!checker.checkCollision(a, b, c, d, false, true, &safe),
            "right enabled gripper with missing pose must fail closed");
    for (float value : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity()}) {
        auto bad = safe;
        bad(0, 0) = value;
        require(!checker.checkCollision(a, b, c, d, true, false, &bad),
                "nonfinite enabled gripper transform must fail closed");
        require(checker.checkCollision(a, b, c, d, true, false, &safe, &bad),
                "disabled gripper transform must be ignored");
    }
    require(checker.checkCollision(a, b, c, d, false, false),
            "disabled arms must not require gripper transforms");
    auto scaled = safe;
    scaled(0, 0) = 2;
    require(!checker.checkCollision(a, b, c, d, true, false, &scaled),
            "scaled matrix must not masquerade as a rigid gripper transform");
    auto projective = safe;
    projective(3, 0) = 0.2f;
    require(!checker.checkCollision(a, b, c, d, true, false, &projective),
            "projective last row must not masquerade as a rigid transform");
}

// An interior crossing has no nearby endpoint, while almost parallel segments
// stress cancellation in the stationary-point denominator.
void checkCapsuleDistanceBoundaries()
{
    auto cfg = config();
    for (const std::string side : {"left", "right"}) {
        cfg["gripper_capsules"][side]["p1"] = YAML::Load("[-1, 0, 0]");
        cfg["gripper_capsules"][side]["p2"] = YAML::Load("[1, 0, 0]");
    }
    const Vector3f a(3, 3, 3), b(3, 3, 4), c(-3, 3, 3), d(-3, 3, 4);
    CollisionChecker checker(cfg);
    isolateBody(checker);
    const auto left = pose(0);
    auto crossing = pose(0);
    crossing.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(1.57079632679f, Vector3f::UnitZ()).toRotationMatrix();
    require(!checker.checkCollision(a, b, c, d, true, true, &left, &crossing),
            "interior crossing must collide even when endpoints are distant");
    auto parallel = pose(0, 0.12499f);
    parallel.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(0.000001f, Vector3f::UnitZ()).toRotationMatrix();
    require(!checker.checkCollision(a, b, c, d, true, true, &left, &parallel),
            "nearly parallel overlapping capsules must collide");
    parallel(1, 3) = 0.12501f;
    require(checker.checkCollision(a, b, c, d, true, true, &left, &parallel),
            "nearly parallel capsules with positive clearance must stay safe");
    cfg["gripper_capsules"]["left"]["p1"] = YAML::Load("[0, 0, 0]");
    cfg["gripper_capsules"]["left"]["p2"] = YAML::Load("[0, 0, 0]");
    CollisionChecker point_capsule(cfg);
    isolateBody(point_capsule);
    auto tangent = pose(0, 0.125f);
    require(!point_capsule.checkCollision(a, b, c, d, true, true, &left, &tangent),
            "sphere-degenerate gripper tangent to capsule must collide");
    tangent(1, 3) = 0.12501f;
    require(point_capsule.checkCollision(a, b, c, d, true, true, &left, &tangent),
            "sphere-degenerate gripper with clearance must remain safe");
}

// Partial or malformed geometry must never silently revert to forearm-only.
void checkConfigurationValidation()
{
    const auto invalid = [](const YAML::Node& cfg) {
        bool rejected = false;
        try { CollisionChecker checker(cfg); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "malformed gripper geometry was accepted");
    };
    auto cfg = config();
    cfg["gripper_capsules"].remove("right");
    invalid(cfg);
    for (const std::string field : {"p1", "p2", "radius"}) {
        cfg = config();
        cfg["gripper_capsules"]["left"].remove(field);
        invalid(cfg);
    }
    for (const std::string bad : {"[0, 0]", "[0, 0, 0, 0]", "[.nan, 0, 0]",
                                  "[0, .inf, 0]", "oops"}) {
        cfg = config();
        cfg["gripper_capsules"]["right"]["p2"] = YAML::Load(bad);
        invalid(cfg);
    }
    for (const std::string bad : {"0", "-1", ".nan", ".inf", "oops"}) {
        cfg = config();
        cfg["gripper_capsules"]["left"]["radius"] = YAML::Load(bad);
        invalid(cfg);
    }
    cfg = config();
    cfg["gripper_capsules"] = YAML::Load("[]");
    invalid(cfg);
    cfg = config();
    cfg["gripper_capsules"]["left"]["p2"] = YAML::Load("[0, 0, 0]");
    CollisionChecker point_capsule(cfg);
    require(point_capsule.gripperCapsulesEnabled(),
            "coincident capsule endpoints remain a valid sphere");
}

// Production enablement must cover both node configurations through the shared
// top-level checker config, while loading remains read-only for WBC link data.
void checkProductionConfiguration()
{
    for (const std::string model : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
        const auto root = YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) +
            "/config/" + model + "/analytic_ik_service_node.yaml");
        const auto before = YAML::Dump(root);
        CollisionChecker checker(root["self_collision_check"], root["links"]);
        require(checker.gripperCapsulesEnabled(), model + " must enable gripper geometry");
        for (const std::string side : {"left", "right"}) {
            const auto capsule = root["self_collision_check"]["gripper_capsules"][side];
            require(capsule["p1"][2].as<double>() == 0.01 &&
                        capsule["p2"][2].as<double>() == 0.20 &&
                        capsule["radius"].as<double>() == 0.025,
                    model + " production gripper dimensions must match approved geometry");
        }
        require(YAML::Dump(root) == before, model + " checker must not mutate shared YAML");
    }
}

// Gripper geometry is expressed in the topic tool frame; without a trustworthy
// analytic-to-tool transform the node must refuse startup rather than defer
// detection until its first target arrives.
void checkWholeBodyStartupTransformValidation()
{
    const auto production = YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    const auto rejected = [](const YAML::Node& root) {
        bool threw = false;
        try { WholeBodyKinematic model(root); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "enabled gripper with invalid tool transform must reject startup");
    };
    for (const std::string side : {"left_arm", "right_arm"}) {
        auto root = YAML::Clone(production);
        root[side].remove("target_pose_link8_T_ee");
        rejected(root);
        root["self_collision_check"].remove("gripper_capsules");
        WholeBodyKinematic legacy(root);
        require(!legacy.pCollisionChecker->gripperCapsulesEnabled(),
                "missing transform must retain legacy constructor behavior without gripper");
        root = YAML::Clone(production);
        root[side]["target_pose_link8_T_ee"] = YAML::Load("[[1, 0], [0, 1]]");
        rejected(root);
        root = YAML::Clone(production);
        root[side]["target_pose_link8_T_ee"][0][0] = 2.0;
        rejected(root);
        root = YAML::Clone(production);
        root[side]["target_pose_link8_T_ee"][3][0] = 0.2;
        rejected(root);
        root = YAML::Clone(production);
        root[side]["target_pose_link8_T_ee"][1][3] =
            std::numeric_limits<double>::quiet_NaN();
        rejected(root);
    }
}

Eigen::Matrix4f offset(const YAML::Node& root, bool left)
{
    Eigen::Matrix4f result;
    const auto data = root[left ? "left_arm" : "right_arm"]["target_pose_link8_T_ee"];
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col) result(row, col) = data[row][col].as<float>();
    return result;
}

// Real FK drives the obstacle location. The obstacle misses the forearm but
// occupies the tool; tiny continuity bounds prevent numerical/hold escape.
void checkSolverUsesActualToolFrame()
{
    auto root = YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    root["self_collision_check"] = config();
    root["self_collision_check"]["gripper_capsules"] = YAML::Load(
        "left: {p1: [0, 0, 0.5], p2: [0, 0, 0.55], radius: 0.01}\n"
        "right: {p1: [0, 0, 0.5], p2: [0, 0, 0.55], radius: 0.01}\n");
    auto old_root = YAML::Clone(root);
    old_root["self_collision_check"].remove("gripper_capsules");
    WholeBodyKinematic model(old_root);
    Eigen::VectorXf left(7), right(7);
    for (int i = 0; i < 7; ++i) {
        left[i] = root["general_config"]["reset_home_left_qpos"][i].as<float>();
        right[i] = root["general_config"]["reset_home_right_qpos"][i].as<float>();
    }
    left[3] -= 0.15f;
    right[3] += 0.15f;
    for (bool left_side : {true, false}) {
        for (int joint_id : {4, 5, 6}) {
            auto left_q = left, right_q = right;
            (left_side ? left_q : right_q)[joint_id] += 0.03f;
            Eigen::Matrix4f left_target, right_target;
            require(model.forwardBodyTargetPose(left_q, true, 0, 0, 0, left_target) &&
                        model.forwardBodyTargetPose(right_q, false, 0, 0, 0, right_target),
                    "real wrist-joint FK must succeed");
            const Eigen::Matrix4f tool = (left_side ? left_target : right_target) *
                offset(root, left_side).inverse();
            const Eigen::Vector3f point = (tool * Eigen::Vector4f(0, 0, 0.525f, 1)).head<3>();
            auto links = YAML::Load(
                "- linkName: base_link\n  collisionSpheres:\n"
                "  - {center: [0, 0, 0], radius: 0.01}\n");
            for (int axis = 0; axis < 3; ++axis)
                links[0]["collisionSpheres"][0]["center"][axis] = point[axis];
            root["links"] = links;
            root["self_collision_check"]["chassis_spheres_link"] = "base_link";
            auto legacy_root = YAML::Clone(root);
            legacy_root["self_collision_check"].remove("gripper_capsules");
            WholeBodyKinematic legacy(legacy_root), protected_model(root);
            ArmCommandContinuity history;
            history.maxJointStep = 0.0001f;
            history.reference[0] = left_q;
            history.reference[1] = right_q;
            const auto run = [&](WholeBodyKinematic& solver) {
                auto l = left_q, r = right_q;
                float ls = 0.2f, rs = 2.0f;
                return solver.solveWithThetaSampling(history, l, r,
                    left_target, right_target, true, true, 0, 0, 0,
                    ls, rs, 0.05f, nullptr, false);
            };
            const auto before = run(legacy), after = run(protected_model);
            require(before.first && before.second,
                    "legacy forearm checker must admit FK tool-only obstacle");
            require(left_side ? (!after.first && after.second) :
                                (after.first && !after.second),
                    "actual J5/J6/J7 tool FK must reject blocked side and preserve safe arm");
        }
    }
}

// Two individually safe grippers share a remote world point. Free theta can
// change elbow shape but cannot separate tools at these exact target poses.
void checkFreeFinalPairAndSeedRestoration()
{
    auto root = YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    root["self_collision_check"] = config(false);
    WholeBodyKinematic baseline(root);
    Eigen::VectorXf left(7), right(7);
    for (int i = 0; i < 7; ++i) {
        left[i] = root["general_config"]["reset_home_left_qpos"][i].as<float>();
        right[i] = root["general_config"]["reset_home_right_qpos"][i].as<float>();
    }
    left[3] -= 0.15f;
    right[3] += 0.15f;
    Eigen::Matrix4f left_target, right_target;
    require(baseline.forwardBodyTargetPose(left, true, 0, 0, 0, left_target) &&
                baseline.forwardBodyTargetPose(right, false, 0, 0, 0, right_target),
            "free pair fixture FK must succeed");
    for (bool is_left : {true, false}) {
        const auto side = is_left ? "left" : "right";
        const Eigen::Matrix4f tool = (is_left ? left_target : right_target) *
            offset(root, is_left).inverse();
        const Eigen::Vector3f point =
            (tool.inverse() * Eigen::Vector4f(1, 0, 1, 1)).head<3>();
        for (const std::string endpoint : {"p1", "p2"}) {
            for (int i = 0; i < 3; ++i)
                root["self_collision_check"]["gripper_capsules"][side][endpoint][i] = point[i];
        }
        root["self_collision_check"]["gripper_capsules"][side]["radius"] = 0.01;
    }
    WholeBodyKinematic protected_model(root);
    const float left_seed_input = 2.0f * std::acos(-1.0f) + 0.2f;
    const float right_seed_input = 2.0f * std::acos(-1.0f) + 2.0f;
    const auto run = [&](bool enable_left, bool enable_right) {
        auto l = left, r = right;
        float ls = left_seed_input, rs = right_seed_input;
        const auto result = protected_model.solveWithThetaSamplingFree(l, r,
            left_target, right_target, enable_left, enable_right,
            0, 0, 0, ls, rs, 0.05f);
        if (enable_left && !result.first)
            require(ls == left_seed_input, "free left failure must preserve equivalent seed without projection");
        if (enable_right && !result.second)
            require(rs == right_seed_input, "free right failure must preserve equivalent seed without projection");
        return result;
    };
    require(run(true, false).first && run(false, true).second,
            "free solver must admit each individually safe gripper posture");
    const auto paired = run(true, true);
    require(!paired.first && !paired.second,
            "free final paired command must reject mutually colliding grippers");
}

}  // namespace

int main()
{
    try {
        checkNewCollisionPairs();
        checkPoseValidation();
        checkCapsuleDistanceBoundaries();
        checkConfigurationValidation();
        checkProductionConfiguration();
        checkWholeBodyStartupTransformValidation();
        checkSolverUsesActualToolFrame();
        checkFreeFinalPairAndSeedRestoration();
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "gripper_collision_test: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
