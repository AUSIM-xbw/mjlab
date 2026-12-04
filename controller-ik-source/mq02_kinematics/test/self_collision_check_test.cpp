#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

#include "solver/analytic_ik/hotel/core/self_collision_check.h"

#include <cstdlib>
#include <fstream>
#include <string>

namespace {

Eigen::Matrix4f makeTransform(float x, float y, float z)
{
    Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
    transform(0, 3) = x;
    transform(1, 3) = y;
    transform(2, 3) = z;
    return transform;
}

std::string writeConfig(const std::string& file_name, float body_radius, float arm_radius)
{
    const std::string path = std::string("/tmp/") + file_name;
    std::ofstream out(path);
    out << "body_capsule:\n";
    out << "  radius: " << body_radius << "\n";
    out << "arm_capsule:\n";
    out << "  radius: " << arm_radius << "\n";
    return path;
}

bool expect(bool condition, const char* message)
{
    if (!condition) {
        LOG_ERROR("%s", message);
        return false;
    }
    return true;
}

bool yamlConfiguredRadiiAreUsed()
{
    CollisionChecker checker(writeConfig("self_collision_small_radii.yaml", 0.01f, 0.01f));
    checker.setBodyCapsule(
        Eigen::Vector3f(0.0f, 0.0f, 0.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f));

    const bool collision_free = checker.checkCollision(
        Eigen::Vector3f(0.04f, 0.0f, 0.2f),
        Eigen::Vector3f(0.04f, 0.0f, 0.8f),
        Eigen::Vector3f::Zero(),
        Eigen::Vector3f::Zero(),
        true,
        false);

    return expect(
        collision_free,
        "YAML-configured small radii should keep the arm capsule outside the body capsule");
}

bool bodyCapsuleFollowsWaistAndShoulderCenter()
{
    CollisionChecker checker(writeConfig("self_collision_dynamic_body.yaml", 0.05f, 0.05f));

    checker.setBodyCapsuleFromTransforms(
        makeTransform(1.0f, 0.0f, 0.0f),
        makeTransform(1.0f, 0.2f, 1.0f),
        makeTransform(1.0f, -0.2f, 1.0f));

    const bool collision_free = checker.checkCollision(
        Eigen::Vector3f(1.08f, 0.0f, 0.2f),
        Eigen::Vector3f(1.08f, 0.0f, 0.8f),
        Eigen::Vector3f::Zero(),
        Eigen::Vector3f::Zero(),
        true,
        false);

    return expect(
        !collision_free,
        "Body capsule should use bodyTwaist and shoulder center, not the fixed base_link segment");
}

bool bothEnabledChecksBodyAndArmPairs()
{
    CollisionChecker checker(writeConfig("self_collision_both_enabled.yaml", 0.05f, 0.05f));
    checker.setBodyCapsule(
        Eigen::Vector3f(0.0f, 0.0f, 0.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f));

    const bool collision_free = checker.checkCollision(
        Eigen::Vector3f(0.08f, 0.0f, 0.2f),
        Eigen::Vector3f(0.08f, 0.0f, 0.8f),
        Eigen::Vector3f(0.5f, 0.0f, 0.2f),
        Eigen::Vector3f(0.5f, 0.0f, 0.8f),
        true,
        true);

    return expect(
        !collision_free,
        "When both arms are enabled, body collisions must still be checked");
}

}  // namespace

int main()
{
    bool ok = true;
    ok = yamlConfiguredRadiiAreUsed() && ok;
    ok = bodyCapsuleFollowsWaistAndShoulderCenter() && ok;
    ok = bothEnabledChecksBodyAndArmPairs() && ok;
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
