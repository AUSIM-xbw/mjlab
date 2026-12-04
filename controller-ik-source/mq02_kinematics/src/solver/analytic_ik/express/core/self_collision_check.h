// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include <Eigen/Dense>
#include <yaml-cpp/yaml.h>
#include <string>
#include <array>
#include <vector>

namespace ik::express_core {
using Eigen::Vector3f;

struct CollisionCapsule {
    Vector3f p1 = Vector3f::Zero();
    Vector3f p2 = Vector3f::Zero();
    float radius = 0.0f;
};

struct CapsulePairDiagnostic {
    int first = 0, second = 0;
    Vector3f closest_first = Vector3f::Zero(), closest_second = Vector3f::Zero();
    // The production checker's signed clearance, not mesh penetration depth.
    float clearance = 0.0f;
};

struct CollisionCapsuleDiagnostic {
    // Fixed order: upper body, lower body, left forearm/gripper, right forearm/gripper.
    std::array<CollisionCapsule, 6> capsules;
    std::array<bool, 6> enabled{};
    std::vector<CapsulePairDiagnostic> checked_pairs;
    bool collision_free = true;
    static const char* name(int index);
};

struct ArmBodyPushout {
    int arm_capsule = -1;
    int body_capsule = -1;
    // 0 at elbow, 1 at wrist; gripper contacts use the wrist path.
    float wrist_fraction = 1.f;
    bool valid = false;
    Eigen::Vector3f translation = Eigen::Vector3f::Zero();
    float clearance = 0.0f;
};

class CollisionChecker {
public:
    CollisionChecker();
    explicit CollisionChecker(const std::string& yamlFilePath);
    explicit CollisionChecker(const YAML::Node& config);

    void setBodyCapsule(const Vector3f& p1, const Vector3f& p2);

    void setBodyCapsuleFromTransforms(
        const Eigen::Matrix4f& bodyTwaist,
        const Eigen::Matrix4f& leftBodyTshoulder,
        const Eigen::Matrix4f& rightBodyTshoulder);

    void setBodyCapsulesFromTransforms(
        const Vector3f& bodyPbase,
        const Eigen::Matrix4f& bodyTwaist,
        const Eigen::Matrix4f& leftBodyTshoulder,
        const Eigen::Matrix4f& rightBodyTshoulder);

    /**
     * 检查自碰撞，返回 true 表示无碰撞。
     * left BC vs Body
     * right BC vs Body
     * left BC vs right BC
     */
    bool checkCollision(
        const Vector3f& B_left, const Vector3f& C_left,
        const Vector3f& B_right, const Vector3f& C_right,
        bool enable_left, bool enable_right);

    /**
     * 检查前臂、夹爪与身体及另一侧手臂的碰撞，返回 true 表示无碰撞。
     * gripper frame 的原点为 wrist，x 轴指向夹爪末端。
     */
    bool checkCollisionWithGrippers(
        const Eigen::Matrix4f& leftBodyTgripper, const Vector3f& leftBodyPelbow,
        const Eigen::Matrix4f& rightBodyTgripper, const Vector3f& rightBodyPelbow,
        bool enable_left, bool enable_right);

    // Cross-arm pairs only; each arm has already passed its body checks.
    bool checkArmPairCollisionWithGrippers(
        const Eigen::Matrix4f& leftBodyTgripper, const Vector3f& leftBodyPelbow,
        const Eigen::Matrix4f& rightBodyTgripper, const Vector3f& rightBodyPelbow) const;

    // Read-only diagnostics using the exact production geometry and distance routine.
    // No diagnostics/all-pairs allocation is performed by the normal boolean check.
    CollisionCapsuleDiagnostic inspectCollisionWithGrippers(
        const Eigen::Matrix4f& leftBodyTgripper, const Vector3f& leftBodyPelbow,
        const Eigen::Matrix4f& rightBodyTgripper, const Vector3f& rightBodyPelbow,
        bool enable_left, bool enable_right) const;

    // Half of the signed gripper/gripper separation, applied to the left
    // goal; the right goal receives its negative.
    Vector3f gripperRetreat(const Eigen::Matrix4f& left,const Eigen::Matrix4f& right) const;
    bool targetPushoutEnabled() const { return enable_target_pushout_; }
    bool contactAwarePushout() const { return contact_aware_pushout_; }
    float forearmSupportPlane(int bodyCapsule,const Vector3f& outwardNormal) const;
    float collisionMargin() const { return collision_margin_; }
    float armBodyClearance(const Eigen::Matrix4f& gripper, const Vector3f& elbow, bool left) const;
    float translationLimit() const { return translation_limit_; }
    float pairClearance(const Eigen::Matrix4f& gripper, const Vector3f& elbow,
                        const ArmBodyPushout& contact) const;
    ArmBodyPushout armBodyPushout(const Eigen::Matrix4f& gripper,
        const Vector3f& elbow, bool left, bool include_margin = false) const;

private:
    bool enable_target_pushout_ = false;
    bool contact_aware_pushout_ = false;
    float translation_limit_ = 0.05f;
    float collision_margin_ = 0.002f;
    std::array<CollisionCapsule, 6> gripperCapsules(
        const Eigen::Matrix4f& leftBodyTgripper, const Vector3f& leftBodyPelbow,
        const Eigen::Matrix4f& rightBodyTgripper, const Vector3f& rightBodyPelbow) const;
    void loadConfig(const std::string& yamlFilePath);
    void loadConfig(const YAML::Node& config);

    float body_radius;
    Vector3f body_p1;
    Vector3f body_p2;
    float lower_body_radius;
    Vector3f lower_body_p1;
    Vector3f lower_body_p2;
    bool lower_body_enabled;
    float BC_radius;
    float gripper_x_offset;
    float gripper_radius;
};
}  // namespace ik::express_core
