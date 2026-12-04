#include "solver/analytic_ik/hotel/core/kinematic.h"
#include "solver/analytic_ik/hotel/core/self_collision_check.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Keep legacy capsules remote so every failure below is attributable to chassis.
void isolateBody(CollisionChecker& checker)
{
    checker.setBodyCapsule(Vector3f(100, 100, 100), Vector3f(100, 100, 101));
}

YAML::Node collisionConfig(bool enabled = true)
{
    YAML::Node config = YAML::Load(
        "body_capsule: {radius: 0.01}\narm_capsule: {radius: 0.0625}\n");
    if (enabled) {
        config["chassis_spheres_link"] = "base_link";
    }
    return config;
}

YAML::Node singleSphere()
{
    return YAML::Load(
        "- linkName: base_link\n"
        "  collisionSpheres:\n"
        "  - center: [0, 0, 0]\n"
        "    radius: 0.125\n");
}

// Binary-exact radii make tangent assertions independent of decimal rounding.
void checkGeometryAndMasks()
{
    const auto config = collisionConfig();
    CollisionChecker checker(config, singleSphere());
    isolateBody(checker);
    const Vector3f remote_a(3, 3, 3), remote_b(3, 3, 4);
    const auto leftFree = [&](const Vector3f& a, const Vector3f& b) {
        return checker.checkCollision(a, b, remote_a, remote_b, true, false);
    };
    require(!leftFree(Vector3f(-1, 0, 0), Vector3f(1, 0, 0)),
            "segment interior must collide with sphere");
    require(!leftFree(Vector3f(0.1875f, 0, 0), Vector3f(1, 0, 0)),
            "endpoint tangency must collide");
    require(!leftFree(Vector3f(-1, 0.1875f, 0), Vector3f(1, 0.1875f, 0)),
            "interior tangency must collide");
    require(leftFree(Vector3f(-1, 0.1876f, 0), Vector3f(1, 0.1876f, 0)),
            "positive clearance must remain available");
    require(!leftFree(Vector3f::Zero(), Vector3f::Zero()),
            "zero-length capsule inside sphere must collide");
    require(leftFree(remote_a, remote_a),
            "zero-length capsule outside sphere must remain safe");
    require(!checker.checkCollision(remote_a, remote_b, Vector3f::Zero(),
                                   Vector3f::Zero(), false, true),
            "right arm must receive the same chassis checks");
    require(!checker.checkCollision(Vector3f::Zero(), Vector3f::Zero(),
                                   remote_a, remote_b, true, true),
            "enabling both arms must not skip chassis");
    require(checker.checkCollision(Vector3f::Zero(), Vector3f::Zero(),
                                  remote_a, remote_b, false, true),
            "disabled left arm must not cause chassis rejection");
    require(checker.checkCollision(remote_a, remote_b,
                                  Vector3f::Zero(), Vector3f::Zero(), true, false),
            "disabled right arm must not cause chassis rejection");
    require(checker.checkCollision(Vector3f::Zero(), Vector3f::Zero(),
                                  Vector3f::Zero(), Vector3f::Zero(), false, false),
            "both disabled arms must not be checked");
    for (const float invalid : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity()}) {
        const Vector3f bad(invalid, 0, 0);
        require(!leftFree(bad, Vector3f::Zero()) &&
                    !leftFree(Vector3f::Zero(), bad),
                "enabled chassis must reject nonfinite endpoints");
        require(!checker.checkCollision(remote_a, remote_b, bad,
                                        Vector3f::Zero(), false, true),
                "right chassis checks must reject nonfinite endpoints");
        require(checker.checkCollision(bad, bad, remote_a, remote_b, false, true),
                "nonfinite disabled left endpoints must not reject safe right");
        require(checker.checkCollision(remote_a, remote_b, bad, bad, true, false),
                "nonfinite disabled right endpoints must not reject safe left");
    }
    Eigen::Matrix4f waist = Eigen::Matrix4f::Identity();
    waist.block<3, 1>(0, 3) = Vector3f(20, 20, 20);
    waist.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(0.7f, Vector3f::UnitY()).toRotationMatrix();
    checker.setBodyCapsuleFromTransforms(waist, waist, waist);
    require(!leftFree(Vector3f::Zero(), Vector3f::Zero()),
            "waist rotation/lift must not move base_link spheres");
    require(leftFree(Vector3f(0, 0, 2), Vector3f(0, 0, 3)),
            "moving body must not extrude chassis along lift");

    CollisionChecker legacy(collisionConfig(false));
    isolateBody(legacy);
    require(legacy.checkCollision(Vector3f::Zero(), Vector3f::Zero(),
                                 remote_a, remote_b, true, false),
            "missing chassis reference must retain legacy geometry");

    auto moved_links = singleSphere();
    moved_links[0]["collisionSpheres"][0]["center"][0] = 2.0f;
    moved_links[0]["collisionSpheres"][0]["radius"] = 0.25f;
    CollisionChecker moved(config, moved_links);
    isolateBody(moved);
    require(moved.checkCollision(Vector3f::Zero(), Vector3f::Zero(),
                                remote_a, remote_b, true, false),
            "new instance must follow modified sphere center");
    require(!moved.checkCollision(Vector3f(2.3f, 0, 0), Vector3f(2.3f, 0, 0),
                                 remote_a, remote_b, true, false),
            "new instance must follow modified sphere radius");
}

// Invalid enabled geometry must fail at construction, never silently disable.
void expectInvalid(const YAML::Node& config, const YAML::Node& links,
                   const std::string& label)
{
    bool rejected = false;
    try {
        CollisionChecker checker(config, links);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "invalid chassis configuration accepted: " + label);
}

void checkInvalidConfiguration()
{
    const auto config = collisionConfig();
    expectInvalid(config, YAML::Node(), "missing links");
    expectInvalid(config, YAML::Load("[]"), "empty links");
    expectInvalid(config, YAML::Load("{}"), "links map");
    auto links = singleSphere();
    links.push_back(YAML::Clone(links[0]));
    expectInvalid(config, links, "duplicate link");
    links = singleSphere();
    links[0]["linkName"] = "waist01_link";
    expectInvalid(config, links, "missing base_link");
    links = singleSphere();
    links[0]["collisionSpheres"] = YAML::Load("[]");
    expectInvalid(config, links, "empty sphere group");
    links[0].remove("collisionSpheres");
    expectInvalid(config, links, "missing sphere group");
    auto unsupported = collisionConfig();
    unsupported["chassis_spheres_link"] = "waist01_link";
    expectInvalid(unsupported, singleSphere(), "unsupported moving frame");
    unsupported["chassis_spheres_link"] = YAML::Load("[base_link]");
    expectInvalid(unsupported, singleSphere(), "nonscalar reference");
    links = singleSphere();
    links[0]["collisionSpheres"][0].remove("radius");
    expectInvalid(config, links, "missing radius");
    for (const std::string center : {"[0, 0]", "[0, 0, 0, 0]", "oops",
                                       "[.nan, 0, 0]", "[0, .inf, 0]"}) {
        links = singleSphere();
        links[0]["collisionSpheres"][0]["center"] = YAML::Load(center);
        expectInvalid(config, links, "center " + center);
    }
    for (const std::string radius : {"0", "-1", ".nan", ".inf", "oops"}) {
        links = singleSphere();
        links[0]["collisionSpheres"][0]["radius"] = YAML::Load(radius);
        expectInvalid(config, links, "radius " + radius);
    }
    bool rejected = false;
    try {
        CollisionChecker checker(config);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "single-argument constructor cannot ignore enabled reference");
}

// Iterate the actual WBC data; hard-coded sphere counts/coordinates could conceal
// accidentally reading one model's geometry for every MZ2501 variant.
void checkProductionSphereGroups()
{
    for (const std::string model : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
        const std::string path = std::string(PROJECT_SOURCE_DIR) + "/config/" +
            model + "/analytic_ik_service_node.yaml";
        auto root = YAML::LoadFile(path);
        require(root["self_collision_check"]["chassis_spheres_link"] &&
                    root["self_collision_check"]["chassis_spheres_link"].as<std::string>() ==
                        "base_link", model + " production reference must be enabled");
        const std::string original_yaml = YAML::Dump(root);
        auto chassis_only = YAML::Clone(root["self_collision_check"]);
        chassis_only.remove("gripper_capsules");
        CollisionChecker checker(chassis_only, root["links"]);
        isolateBody(checker);
        int count = 0;
        for (const auto& link : root["links"]) {
            if (link["linkName"].as<std::string>() != "base_link") {
                continue;
            }
            for (const auto& sphere : link["collisionSpheres"]) {
                const auto center = sphere["center"];
                const Vector3f point(center[0].as<float>(), center[1].as<float>(),
                                     center[2].as<float>());
                require(!checker.checkCollision(point, point + Vector3f(0.001f, 0, 0),
                            Vector3f(3, 3, 3), Vector3f(3, 3, 4), true, false),
                        model + " must use each configured base sphere");
                ++count;
            }
        }
        require(count > 0, model + " must have chassis geometry");
        require(YAML::Dump(root) == original_yaml,
                model + " collision loading/checking must not mutate shared YAML");
        std::cout << model << ": checked " << count << " base_link spheres\n";
    }
}

// Synthetic obstacle at an FK wrist isolates solver routing from chassis mesh
// coverage. A tiny continuity budget prevents all candidate and hold fallbacks
// from moving the wrist out, while leaving the opposite arm unobstructed.
void checkSolverCannotBypassChassis()
{
    auto root = YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    root["self_collision_check"].remove("chassis_spheres_link");
    WholeBodyKinematic legacy(root);
    Eigen::VectorXf left(7), right(7);
    for (int i = 0; i < 7; ++i) {
        left[i] = root["general_config"]["reset_home_left_qpos"][i].as<float>();
        right[i] = root["general_config"]["reset_home_right_qpos"][i].as<float>();
    }
    // Bend slightly away from the intentionally sphere-clamped reset posture.
    left[3] -= 0.15f;
    right[3] += 0.15f;
    Eigen::Matrix4f left_target, right_target;
    require(legacy.forwardBodyTargetPose(left, true, 0, 0, 0, left_target) &&
                legacy.forwardBodyTargetPose(right, false, 0, 0, 0, right_target),
            "solver fixture FK must succeed");
    ArmCommandContinuity history;
    history.maxJointStep = 0.001f;
    history.reference[0] = left;
    history.reference[1] = right;
    const auto run = [&](WholeBodyKinematic& model) {
        Eigen::VectorXf left_out = left, right_out = right;
        float left_seed = 0.2f, right_seed = 2.0f;
        return model.solveWithThetaSampling(history, left_out, right_out,
            left_target, right_target, true, true, 0, 0, 0,
            left_seed, right_seed, 0.05f, nullptr, false);
    };
    const auto before = run(legacy);
    require(before.first && before.second,
            "legacy solver must admit the FK fixture before chassis protection");
    for (bool block_left : {true, false}) {
        Eigen::Matrix4f offset;
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                offset(row, col) = root[block_left ? "left_arm" : "right_arm"]
                    ["target_pose_link8_T_ee"][row][col].as<float>();
            }
        }
        const Eigen::Matrix4f wrist =
            (block_left ? left_target : right_target) * offset.inverse();
        auto links = singleSphere();
        for (int axis = 0; axis < 3; ++axis) {
            links[0]["collisionSpheres"][0]["center"][axis] = wrist(axis, 3);
        }
        links[0]["collisionSpheres"][0]["radius"] = 0.02f;
        root["links"] = links;
        root["self_collision_check"]["chassis_spheres_link"] = "base_link";
        WholeBodyKinematic protected_model(root);
        const auto after = run(protected_model);
        require(block_left ? (!after.first && after.second) :
                             (after.first && !after.second),
                "chassis must reject blocked arm including hold/numeric fallback and preserve safe arm");
    }
    require((history.reference[0] - left).norm() == 0 &&
                (history.reference[1] - right).norm() == 0,
            "rejected candidate must not mutate publication history");
}

// Seed 1102 FK scan found this production-geometry collision at sample 1279
// for all three models after the perimeter spheres moved 50 mm along -X.
// Keep the actual joint/waist values fixed: no synthetic obstacle, relaxed limit,
// or widened capsule is needed to demonstrate the old protection gap.
void checkRealForearmChassisCollision()
{
    for (const std::string model : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
        const Eigen::VectorXf joint = (Eigen::VectorXf(7) <<
            -0.6801383495f, 0.6122790575f,
            0.9804811478f, -0.7386882305f, -2.153933764f,
            -0.314961493f, 0.7629926205f).finished();
        const auto root = YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) +
            "/config/" + model + "/analytic_ik_service_node.yaml");
        auto old_root = YAML::Clone(root);
        old_root["self_collision_check"].remove("chassis_spheres_link");
        WholeBodyKinematic legacy(old_root), protected_model(root);
        const float fixture_height = 0.1571377814f;
        const float fixture_pitch = 1.523477435f;
        const float fixture_yaw = -0.622564733f;
        float height = fixture_height;
        float pitch = fixture_pitch;
        float yaw = fixture_yaw;
        Eigen::Matrix4f left_shoulder, right_shoulder, waist;
        protected_model.pWaistKine->forward(height, pitch, yaw,
            left_shoulder, right_shoulder, waist);
        require(height == fixture_height && pitch == fixture_pitch &&
                    yaw == fixture_yaw,
                model + " real collision waist fixture must not be clamped");
        Vector3f elbow, wrist;
        require(protected_model.pLeftArmKine->forwardLinkPositions(joint, elbow, wrist),
                model + " real collision joint fixture must produce finite FK");
        elbow = (left_shoulder * Eigen::Vector4f(elbow.x(), elbow.y(), elbow.z(), 1)).head<3>();
        wrist = (left_shoulder * Eigen::Vector4f(wrist.x(), wrist.y(), wrist.z(), 1)).head<3>();
        auto chassis_config = YAML::Clone(root["self_collision_check"]);
        chassis_config.remove("gripper_capsules");
        auto old_chassis_config = YAML::Clone(chassis_config);
        old_chassis_config.remove("chassis_spheres_link");
        CollisionChecker old_capsules(old_chassis_config);
        CollisionChecker chassis_only(chassis_config, root["links"]);
        old_capsules.setBodyCapsuleFromTransforms(
            waist, left_shoulder, right_shoulder);
        chassis_only.setBodyCapsuleFromTransforms(
            waist, left_shoulder, right_shoulder);
        require(old_capsules.checkCollision(elbow, wrist,
                    Vector3f::Zero(), Vector3f::Zero(), true, false),
                model + " original body capsule must admit real FK fixture");
        require(!chassis_only.checkCollision(elbow, wrist,
                    Vector3f::Zero(), Vector3f::Zero(), true, false),
                model + " real production chassis spheres must reject FK forearm");
        Eigen::Matrix4f target;
        require(legacy.forwardBodyTargetPose(joint, true, height, pitch, yaw, target),
                model + " real collision target FK must succeed");
        ArmCommandContinuity history;
        history.maxJointStep = 0.0001f;
        history.reference[0] = joint;
        const auto run = [&](WholeBodyKinematic& solver) {
            Eigen::VectorXf left = joint, right = joint;
            float left_seed = 0.2f, right_seed = 2.0f;
            return solver.solveWithThetaSampling(history, left, right,
                target, Eigen::Matrix4f::Identity(), true, false,
                height, pitch, yaw, left_seed, right_seed, 0.05f, nullptr, false).first;
        };
        require(run(legacy), model + " legacy solver must admit real collision target");
        require(!run(protected_model),
                model + " real collision must reject all nearby candidates and hold");
    }
}

// The previous V1.2 collision fixture lies at the front boundary released by
// the requested -X shift. Restore only the first eleven sphere centers in memory
// to compare before/after geometry without moving the four fixed column spheres.
void checkShiftReleasesFrontBoundary()
{
    auto root = YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    // This boundary regression isolates the shared chassis sphere translation.
    root["self_collision_check"].remove("gripper_capsules");
    auto before = YAML::Clone(root);
    int base_count = 0;
    for (auto link : before["links"]) {
        if (link["linkName"].as<std::string>() != "base_link") {
            continue;
        }
        auto spheres = link["collisionSpheres"];
        require(spheres.size() == 15,
                "front boundary fixture requires 11 perimeter and 4 column spheres");
        for (int i = 0; i < 11; ++i) {
            auto center = spheres[i]["center"];
            center[0] = center[0].as<double>() + 0.05;
        }
        ++base_count;
    }
    require(base_count == 1, "front boundary fixture requires unique base_link");
    WholeBodyKinematic previous(before), current(root);
    const Eigen::VectorXf joint = (Eigen::VectorXf(7) <<
        -1.227021098f, 0.3530285954f, 1.588972330f, -0.6353890896f,
        -1.747551203f, -0.03731012344f, -1.292215466f).finished();
    float height = 0.2300272882f, pitch = 1.496610641f, yaw = -0.6617796421f;
    Eigen::Matrix4f left_shoulder, right_shoulder, waist;
    current.pWaistKine->forward(height, pitch, yaw,
        left_shoulder, right_shoulder, waist);
    Vector3f elbow, wrist;
    require(current.pLeftArmKine->forwardLinkPositions(joint, elbow, wrist),
            "released front boundary fixture FK must succeed");
    elbow = (left_shoulder * Eigen::Vector4f(elbow.x(), elbow.y(), elbow.z(), 1)).head<3>();
    wrist = (left_shoulder * Eigen::Vector4f(wrist.x(), wrist.y(), wrist.z(), 1)).head<3>();
    previous.pCollisionChecker->setBodyCapsuleFromTransforms(
        waist, left_shoulder, right_shoulder);
    current.pCollisionChecker->setBodyCapsuleFromTransforms(
        waist, left_shoulder, right_shoulder);
    require(!previous.pCollisionChecker->checkCollision(elbow, wrist,
                Vector3f::Zero(), Vector3f::Zero(), true, false),
            "original perimeter must reject the former V1.2 front fixture");
    require(current.pCollisionChecker->checkCollision(elbow, wrist,
                Vector3f::Zero(), Vector3f::Zero(), true, false),
            "shifted perimeter must release the former V1.2 front fixture");
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        checkGeometryAndMasks();
        checkInvalidConfiguration();
        if (argc == 1 || std::string(argv[1]) != "--synthetic-only") {
            checkProductionSphereGroups();
        }
        checkSolverCannotBypassChassis();
        checkRealForearmChassisCollision();
        checkShiftReleasesFrontBoundary();
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "chassis_collision_test: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
