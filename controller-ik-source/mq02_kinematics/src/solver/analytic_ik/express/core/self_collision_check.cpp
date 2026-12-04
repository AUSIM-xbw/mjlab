// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#include "ik_config_sections.h"
#include <morphilog.h>
#include "self_collision_check.h"
#include <algorithm>
#include <tuple>
#include <yaml-cpp/yaml.h>

namespace ik::express_core {
#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif






namespace {

using Capsule = CollisionCapsule;

inline double clip(double value, double min_val, double max_val) {
    return std::max(min_val, std::min(max_val, value));
}

std::tuple<Eigen::Vector3f, Eigen::Vector3f, double> closestPointsBetweenSegments(
    const Eigen::Vector3f& p1,
    const Eigen::Vector3f& q1,
    const Eigen::Vector3f& p2,
    const Eigen::Vector3f& q2
) {
    const Eigen::Vector3f d1 = q1 - p1;
    const Eigen::Vector3f d2 = q2 - p2;
    const Eigen::Vector3f r = p1 - p2;

    const double a = d1.dot(d1);
    const double b = d1.dot(d2);
    const double c = d2.dot(d2);
    const double e = d1.dot(r);
    const double f = d2.dot(r);
    const double denominator = a * c - b * b;

    double s = 0.0;
    double t = 0.0;

    if (denominator < 1e-6) {
        if (a < 1e-6) {
            s = 0.0;
            t = (c < 1e-6) ? 0.0 : clip(f / c, 0.0, 1.0);
        } else {
            s = clip(-e / a, 0.0, 1.0);
            t = (c < 1e-6) ? 0.0 : clip((b * s + f) / c, 0.0, 1.0);
        }
    } else {
        s = (b * f - c * e) / denominator;
        t = (a * f - b * e) / denominator;

        if (s < 0.0) {
            s = 0.0;
            t = (c < 1e-6) ? 0.0 : clip(f / c, 0.0, 1.0);
        } else if (s > 1.0) {
            s = 1.0;
            t = (c < 1e-6) ? 0.0 : clip((b + f) / c, 0.0, 1.0);
        } else if (t < 0.0) {
            t = 0.0;
            s = (a < 1e-6) ? 0.0 : clip(-e / a, 0.0, 1.0);
        } else if (t > 1.0) {
            t = 1.0;
            s = (a < 1e-6) ? 0.0 : clip((b - e) / a, 0.0, 1.0);
        }
    }

    const Eigen::Vector3f point_on_s1 = p1 + static_cast<float>(s) * d1;
    const Eigen::Vector3f point_on_s2 = p2 + static_cast<float>(t) * d2;
    const double distance = (point_on_s1 - point_on_s2).norm();
    return std::make_tuple(point_on_s1, point_on_s2, distance);
}

float capsuleDistance(const Capsule& a, const Capsule& b) {
    const auto result = closestPointsBetweenSegments(a.p1, a.p2, b.p1, b.p2);
    return static_cast<float>(std::get<2>(result)) - a.radius - b.radius;
}

bool capsulesOverlap(const Capsule& a, const Capsule& b) {
    return capsuleDistance(a, b) <= 0.0f;
}

}  // namespace

CollisionChecker::CollisionChecker()
    : body_radius(0.07f),
      body_p1(0.0f, 0.0f, 0.0f),
      body_p2(0.0f, 0.0f, 0.40f),
      lower_body_radius(0.07f),
      lower_body_p1(Vector3f::Zero()),
      lower_body_p2(Vector3f::Zero()),
      lower_body_enabled(false),
      BC_radius(0.05f),
      gripper_x_offset(0.18f),
      gripper_radius(0.05f) {
}

CollisionChecker::CollisionChecker(const std::string& yamlFilePath)
    : CollisionChecker()
{
    loadConfig(yamlFilePath);
}

CollisionChecker::CollisionChecker(const YAML::Node& config) : CollisionChecker() {
    loadConfig(config);
}
void CollisionChecker::loadConfig(const std::string& path) {
    loadConfig(loadIkConfigSection(path));
}
void CollisionChecker::loadConfig(const YAML::Node& config) {
        if (config["enable_target_pushout"])
            enable_target_pushout_ = config["enable_target_pushout"].as<bool>();
        if (config["contact_aware_pushout"])
            contact_aware_pushout_ = config["contact_aware_pushout"].as<bool>();
        if (config["pushout_translation_limit"])
            translation_limit_ = config["pushout_translation_limit"].as<float>();
        if (config["collision_margin"])
            collision_margin_ = config["collision_margin"].as<float>();

        if (config["body_capsule"] && config["body_capsule"]["radius"]) {
            body_radius = config["body_capsule"]["radius"].as<float>();
            lower_body_radius = body_radius;
        }

        if (config["lower_body_capsule"] && config["lower_body_capsule"]["radius"]) {
            lower_body_radius = config["lower_body_capsule"]["radius"].as<float>();
        }

        if (config["arm_capsule"] && config["arm_capsule"]["radius"]) {
            BC_radius = config["arm_capsule"]["radius"].as<float>();
        }

        if (config["bc_capsule"] && config["bc_capsule"]["radius"]) {
            BC_radius = config["bc_capsule"]["radius"].as<float>();
        }

        if (config["gripper_capsule"]) {
            const YAML::Node gripperCapsule = config["gripper_capsule"];
            if (gripperCapsule["x_offset"]) {
                gripper_x_offset = gripperCapsule["x_offset"].as<float>();
            }
            if (gripperCapsule["radius"]) {
                gripper_radius = gripperCapsule["radius"].as<float>();
            }
        }
}

void CollisionChecker::setBodyCapsule(const Vector3f& p1, const Vector3f& p2)
{
    body_p1 = p1;
    body_p2 = p2;
    lower_body_enabled = false;
}

void CollisionChecker::setBodyCapsuleFromTransforms(
    const Eigen::Matrix4f& bodyTwaist,
    const Eigen::Matrix4f& leftBodyTshoulder,
    const Eigen::Matrix4f& rightBodyTshoulder)
{
    const Vector3f waist_position = bodyTwaist.block<3, 1>(0, 3);
    const Vector3f left_shoulder_position = leftBodyTshoulder.block<3, 1>(0, 3);
    const Vector3f right_shoulder_position = rightBodyTshoulder.block<3, 1>(0, 3);
    const Vector3f shoulder_center = 0.5f * (left_shoulder_position + right_shoulder_position);
    setBodyCapsule(waist_position, shoulder_center);
}

void CollisionChecker::setBodyCapsulesFromTransforms(
    const Vector3f& bodyPbase,
    const Eigen::Matrix4f& bodyTwaist,
    const Eigen::Matrix4f& leftBodyTshoulder,
    const Eigen::Matrix4f& rightBodyTshoulder)
{
    const Vector3f waist_position = bodyTwaist.block<3, 1>(0, 3);
    const Vector3f left_shoulder_position = leftBodyTshoulder.block<3, 1>(0, 3);
    const Vector3f right_shoulder_position = rightBodyTshoulder.block<3, 1>(0, 3);

    lower_body_p1 = bodyPbase;
    lower_body_p2 = waist_position;
    lower_body_enabled = true;
    body_p1 = waist_position;
    body_p2 = 0.5f * (left_shoulder_position + right_shoulder_position);
}

bool CollisionChecker::checkCollision(
    const Vector3f& B_left,
    const Vector3f& C_left,
    const Vector3f& B_right,
    const Vector3f& C_right,
    bool enable_left,
    bool enable_right
) {
    const Capsule upper_body{body_p1, body_p2, body_radius};
    const Capsule lower_body{lower_body_p1, lower_body_p2, lower_body_radius};
    const Capsule left{B_left, C_left, BC_radius};
    const Capsule right{B_right, C_right, BC_radius};

    const auto overlapsBody = [&](const Capsule& arm) {
        return capsulesOverlap(arm, upper_body) ||
               (lower_body_enabled && capsulesOverlap(arm, lower_body));
    };

    if (enable_left && !enable_right) {
        return !overlapsBody(left);
    }

    if (!enable_left && enable_right) {
        return !overlapsBody(right);
    }

    if (enable_left && enable_right) {
        return !overlapsBody(left) &&
               !overlapsBody(right) &&
               !capsulesOverlap(left, right);
    }

    return true;
}

bool CollisionChecker::checkCollisionWithGrippers(
    const Eigen::Matrix4f& leftBodyTgripper,
    const Vector3f& leftBodyPelbow,
    const Eigen::Matrix4f& rightBodyTgripper,
    const Vector3f& rightBodyPelbow,
    bool enable_left,
    bool enable_right
) {
    const auto capsules = gripperCapsules(leftBodyTgripper, leftBodyPelbow,
        rightBodyTgripper, rightBodyPelbow);
    const auto& upper_body = capsules[0]; const auto& lower_body = capsules[1];
    const auto& left_forearm = capsules[2]; const auto& left_gripper = capsules[3];
    const auto& right_forearm = capsules[4]; const auto& right_gripper = capsules[5];

    const auto overlapsBody = [&](const Capsule& capsule) {
        return capsulesOverlap(capsule, upper_body) ||
               (lower_body_enabled && capsulesOverlap(capsule, lower_body));
    };
    const auto armOverlapsBody = [&](const Capsule& forearm, const Capsule& gripper) {
        return overlapsBody(forearm) || overlapsBody(gripper);
    };

    if (enable_left && armOverlapsBody(left_forearm, left_gripper)) {
        return false;
    }
    if (enable_right && armOverlapsBody(right_forearm, right_gripper)) {
        return false;
    }

    if (enable_left && enable_right) {
        return !capsulesOverlap(left_forearm, right_forearm) &&
               !capsulesOverlap(left_forearm, right_gripper) &&
               !capsulesOverlap(left_gripper, right_forearm) &&
               !capsulesOverlap(left_gripper, right_gripper);
    }

    return true;
}

const char* CollisionCapsuleDiagnostic::name(int index)
{
    static const char* names[] = {"upper_body", "lower_body", "left_forearm",
        "left_gripper", "right_forearm", "right_gripper"};
    return names[index];
}

std::array<CollisionCapsule, 6> CollisionChecker::gripperCapsules(
    const Eigen::Matrix4f& leftBodyTgripper, const Vector3f& leftBodyPelbow,
    const Eigen::Matrix4f& rightBodyTgripper, const Vector3f& rightBodyPelbow) const
{
    const Capsule upper_body{body_p1, body_p2, body_radius};
    const Capsule lower_body{lower_body_p1, lower_body_p2, lower_body_radius};

    const Vector3f left_wrist = leftBodyTgripper.block<3, 1>(0, 3);
    const Vector3f right_wrist = rightBodyTgripper.block<3, 1>(0, 3);
    const Capsule left_forearm{left_wrist, leftBodyPelbow, BC_radius};
    const Capsule right_forearm{right_wrist, rightBodyPelbow, BC_radius};
    const Capsule left_gripper{
        left_wrist,
        left_wrist + leftBodyTgripper.block<3, 1>(0, 0) * gripper_x_offset,
        gripper_radius};
    const Capsule right_gripper{
        right_wrist,
        right_wrist + rightBodyTgripper.block<3, 1>(0, 0) * gripper_x_offset,
        gripper_radius};

    return {upper_body, lower_body, left_forearm, left_gripper, right_forearm, right_gripper};
}

CollisionCapsuleDiagnostic CollisionChecker::inspectCollisionWithGrippers(
    const Eigen::Matrix4f& leftBodyTgripper, const Vector3f& leftBodyPelbow,
    const Eigen::Matrix4f& rightBodyTgripper, const Vector3f& rightBodyPelbow,
    bool enable_left, bool enable_right) const
{
    CollisionCapsuleDiagnostic result;
    result.capsules = gripperCapsules(leftBodyTgripper, leftBodyPelbow, rightBodyTgripper, rightBodyPelbow);
    result.enabled = {true, lower_body_enabled, enable_left, enable_left, enable_right, enable_right};
    const auto addPair = [&](int first, int second) {
        if (!result.enabled[first] || !result.enabled[second]) return;
        const auto& a = result.capsules[first]; const auto& b = result.capsules[second];
        const auto closest = closestPointsBetweenSegments(a.p1, a.p2, b.p1, b.p2);
        const float clearance = static_cast<float>(std::get<2>(closest)) - a.radius - b.radius;
        result.checked_pairs.push_back({first, second, std::get<0>(closest), std::get<1>(closest), clearance});
        if (clearance <= 0.0f) result.collision_free = false;
    };
    for (int arm : {2, 3, 4, 5}) { addPair(arm, 0); addPair(arm, 1); }
    for (int left : {2, 3}) for (int right : {4, 5}) addPair(left, right);
    return result;
}

bool CollisionChecker::checkArmPairCollisionWithGrippers(
    const Eigen::Matrix4f& leftBodyTgripper, const Vector3f& leftBodyPelbow,
    const Eigen::Matrix4f& rightBodyTgripper, const Vector3f& rightBodyPelbow) const
{
    const auto c=gripperCapsules(leftBodyTgripper,leftBodyPelbow,rightBodyTgripper,rightBodyPelbow);
    return !capsulesOverlap(c[2],c[4]) && !capsulesOverlap(c[2],c[5]) &&
           !capsulesOverlap(c[3],c[4]) && !capsulesOverlap(c[3],c[5]);
}

Vector3f CollisionChecker::gripperRetreat(const Eigen::Matrix4f& left,
    const Eigen::Matrix4f& right) const
{
    if (!targetPushoutEnabled() || !contactAwarePushout() ||
        !left.allFinite() || !right.allFinite()) return Vector3f::Zero();
    const auto caps=gripperCapsules(left,Vector3f::Zero(),right,Vector3f::Zero());
    const auto [leftPoint,rightPoint,distance]=closestPointsBetweenSegments(
        caps[3].p1,caps[3].p2,caps[5].p1,caps[5].p2);
    const float penetration=caps[3].radius+caps[5].radius-static_cast<float>(distance);
    if (penetration<0.f) return Vector3f::Zero();
    const float half=.5f*(penetration+collision_margin_);
    if (half>translation_limit_) return Vector3f::Zero();
    Vector3f normal=leftPoint-rightPoint;
    if (distance<1e-7) {
        // Intersecting axes have no closest-point normal. Separate along a
        // common perpendicular; parallel axes admit a transverse direction.
        normal=left.block<3,1>(0,0).cross(right.block<3,1>(0,0));
        if (normal.squaredNorm()<1e-10f) normal=left.block<3,1>(0,1);
        if (normal.dot(left.block<3,1>(0,3)-right.block<3,1>(0,3))<0.f) normal=-normal;
    }
    return half*normal.normalized();
}

float CollisionChecker::forearmSupportPlane(int bodyCapsule,const Vector3f& outwardNormal) const
{
    const bool upper=bodyCapsule==0;
    const Vector3f& a=upper?body_p1:lower_body_p1;
    const Vector3f& b=upper?body_p2:lower_body_p2;
    return std::max(outwardNormal.dot(a),outwardNormal.dot(b))+
        (upper?body_radius:lower_body_radius)+BC_radius+collision_margin_;
}

float CollisionChecker::armBodyClearance(const Eigen::Matrix4f& gripper,
    const Vector3f& elbow, bool left) const
{
    const auto capsules=gripperCapsules(gripper,elbow,gripper,elbow);
    float gap=std::numeric_limits<float>::infinity();
    const int forearm=left?2:4;
    for (int arm:{forearm,forearm+1}) {
        gap=std::min(gap,capsuleDistance(capsules[arm],capsules[0]));
        if (lower_body_enabled) gap=std::min(gap,capsuleDistance(capsules[arm],capsules[1]));
    }
    return gap;
}

ArmBodyPushout CollisionChecker::armBodyPushout(
    const Eigen::Matrix4f& gripper,const Vector3f& elbow,bool left,bool include_margin) const
{
    const auto scene=inspectCollisionWithGrippers(
        left?gripper:Eigen::Matrix4f::Identity(),left?elbow:Vector3f::Zero(),
        left?Eigen::Matrix4f::Identity():gripper,left?Vector3f::Zero():elbow,left,!left);
    ArmBodyPushout result;
    result.clearance = include_margin ? collision_margin_ : 0.f;
    // first is the arm axis point, second the body axis point. Select the
    // deepest overlap; summing opposing normals can cancel the correction.
    for (const auto& pair:scene.checked_pairs) {
        if (pair.clearance>result.clearance) continue;
        result.clearance=pair.clearance;
        result.arm_capsule=pair.first;
        result.body_capsule=pair.second;
        const Vector3f axis=gripper.block<3,1>(0,3)-elbow;
        result.wrist_fraction=1.f;
        if ((pair.first==2 || pair.first==4) && axis.squaredNorm()>1e-12f)
            result.wrist_fraction=std::clamp((pair.closest_first-elbow).dot(axis)/axis.squaredNorm(),0.f,1.f);
        const Vector3f away=pair.closest_first-pair.closest_second;
        const float length=away.norm();
        result.valid=std::isfinite(length)&&length>1e-7f;
        result.translation=result.valid ? Vector3f(away/length*(-pair.clearance+collision_margin_)) : Vector3f::Zero();
    }
    return result;
}

float CollisionChecker::pairClearance(const Eigen::Matrix4f& gripper,
    const Vector3f& elbow, const ArmBodyPushout& contact) const
{
    const auto caps=gripperCapsules(gripper,elbow,gripper,elbow);
    return capsuleDistance(caps.at(contact.arm_capsule),caps.at(contact.body_capsule));
}
}  // namespace ik::express_core
