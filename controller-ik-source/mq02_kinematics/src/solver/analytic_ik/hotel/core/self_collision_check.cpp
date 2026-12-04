#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

#include "solver/analytic_ik/hotel/core/self_collision_check.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

#include <yaml-cpp/yaml.h>

namespace {

struct Capsule {
    Eigen::Vector3f p1 = Eigen::Vector3f::Zero();
    Eigen::Vector3f p2 = Eigen::Vector3f::Zero();
    float radius = 0.0f;
};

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

// 底盘球固定在 base_link；前臂端点已由本轮腰臂 FK 转到同一坐标系。
// 使用 double 投影避免短线段的长度阈值改变几何，退化线段按点处理。
bool capsuleOverlapsSphere(const Capsule& arm, const Vector3f& center,
                          float radius) {
    const Eigen::Vector3d start = arm.p1.cast<double>();
    const Eigen::Vector3d axis = (arm.p2.cast<double>() - start).eval();
    const Eigen::Vector3d offset = center.cast<double>() - start;
    const double length_squared = axis.squaredNorm();
    const double t = length_squared > 0.0
        ? std::clamp(offset.dot(axis) / length_squared, 0.0, 1.0) : 0.0;
    const double distance_squared = (offset - t * axis).squaredNorm();
    const double combined_radius = static_cast<double>(arm.radius) + radius;
    return distance_squared <= combined_radius * combined_radius;
}

// 新夹爪可能退化为球或与前臂近乎平行。枚举四个端点投影及线段内部
// 驻点，以 double 计算夹爪距离；不改变原有前臂/身体的历史判据。
bool gripperCapsulesOverlap(const Capsule& first, const Capsule& second) {
    const Eigen::Vector3d p = first.p1.cast<double>();
    const Eigen::Vector3d q = second.p1.cast<double>();
    const Eigen::Vector3d u = first.p2.cast<double>() - p;
    const Eigen::Vector3d v = second.p2.cast<double>() - q;
    const auto pointSegmentSquared = [](const Eigen::Vector3d& point,
                                       const Eigen::Vector3d& start,
                                       const Eigen::Vector3d& axis) {
        const double squared_length = axis.squaredNorm();
        const double t = squared_length > 0.0
            ? std::clamp((point - start).dot(axis) / squared_length,
                         0.0, 1.0) : 0.0;
        return (point - start - t * axis).squaredNorm();
    };
    double squared_distance = std::min({
        pointSegmentSquared(p, q, v), pointSegmentSquared(p + u, q, v),
        pointSegmentSquared(q, p, u), pointSegmentSquared(q + v, p, u)});
    const Eigen::Vector3d separation = p - q;
    const double a = u.dot(u), b = u.dot(v), c = v.dot(v);
    const double d = u.dot(separation), e = v.dot(separation);
    const double determinant = a * c - b * b;
    if (determinant > 0.0) {
        const double s = (b * e - c * d) / determinant;
        const double t = (a * e - b * d) / determinant;
        if (s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0) {
            squared_distance = std::min(squared_distance,
                (separation + s * u - t * v).squaredNorm());
        }
    }
    const double radius = static_cast<double>(first.radius) + second.radius;
    return squared_distance <= radius * radius;
}

// 半径不随矩阵缩放，故输入必须是实际 FK 的有限刚体变换。
bool isRigidTransform(const Eigen::Matrix4f* pose) {
    if (pose == nullptr || !pose->allFinite()) {
        return false;
    }
    const Eigen::Matrix3f rotation = pose->block<3, 3>(0, 0);
    return (pose->row(3) - Eigen::RowVector4f(0, 0, 0, 1)).norm() <= 1e-5f &&
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm()
            <= 1e-3f && rotation.determinant() > 0.99f;
}

}  // namespace

CollisionChecker::CollisionChecker()
    : body_radius(0.07f),
      body_p1(0.0f, 0.0f, 0.0f),
      body_p2(0.0f, 0.0f, 0.40f),
      BC_radius(0.05f) {
}

CollisionChecker::CollisionChecker(const std::string& yamlFilePath)
    : CollisionChecker()
{
    loadConfig(yamlFilePath);
}

CollisionChecker::CollisionChecker(const YAML::Node& config)
    : CollisionChecker(config, YAML::Node())
{
}

CollisionChecker::CollisionChecker(
    const YAML::Node& config, const YAML::Node& links)
    : CollisionChecker()
{
    loadConfig(config);
    // 新保护显式启用后必须完整加载；不沿用旧半径配置的宽松回退。
    loadChassisSpheres(config, links);
    loadGripperCapsules(config);
}

void CollisionChecker::loadConfig(const std::string& yamlFilePath)
{
    YAML::Node config;
    try {
        config = YAML::LoadFile(yamlFilePath);
    } catch (const std::exception& e) {
        LOG_WARN("Failed to load self collision configuration yaml file: %s, use defaults. error: %s",
                  yamlFilePath.c_str(), e.what());
        return;
    }
    loadConfig(config);
    loadChassisSpheres(config, YAML::Node());
    loadGripperCapsules(config);
}

void CollisionChecker::loadGripperCapsules(const YAML::Node& config)
{
    // 两侧一起校验/提交；显式配置错误必须向上传播，不能退回无夹爪保护。
    try {
        if (!config || !config["gripper_capsules"]) {
            return;
        }
        const auto grippers = config["gripper_capsules"];
        if (!grippers.IsMap() || grippers.size() != 2 ||
            !std::isfinite(BC_radius) || BC_radius <= 0.0f ||
            !std::isfinite(body_radius) || body_radius <= 0.0f) {
            throw std::invalid_argument(
                "gripper_capsules requires left/right and finite positive "
                "arm/body radii");
        }
        std::array<GripperCapsule, 2> parsed;
        const char* sides[] = {"left", "right"};
        for (std::size_t side = 0; side < parsed.size(); ++side) {
            const auto geometry = grippers[sides[side]];
            const auto p1 = geometry["p1"];
            const auto p2 = geometry["p2"];
            if (!p1.IsSequence() || p1.size() != 3 ||
                !p2.IsSequence() || p2.size() != 3) {
                throw std::invalid_argument(
                    "gripper capsule p1/p2 must each contain three metres "
                    "values in the configured target frame");
            }
            for (int axis = 0; axis < 3; ++axis) {
                parsed[side].p1[axis] = p1[axis].as<float>();
                parsed[side].p2[axis] = p2[axis].as<float>();
            }
            parsed[side].radius = geometry["radius"].as<float>();
            if (!parsed[side].p1.allFinite() ||
                !parsed[side].p2.allFinite() ||
                !std::isfinite(parsed[side].radius) ||
                parsed[side].radius <= 0.0f) {
                throw std::invalid_argument(
                    "gripper capsule requires finite endpoints and a positive "
                    "finite radius");
            }
        }
        gripper_capsules_ = parsed;
        gripper_capsules_enabled_ = true;
    } catch (const YAML::Exception& error) {
        throw std::invalid_argument(
            std::string("invalid gripper capsule configuration: ") + error.what());
    }
}

void CollisionChecker::loadChassisSpheres(
    const YAML::Node& config, const YAML::Node& links)
{
    // 只在解析配置显式引用时读取 links，其他型号及旧配置不受影响。
    // 不支持移动 link，避免把固定底盘球错误解释为随腰运动的几何体。
    try {
        if (!config || !config["chassis_spheres_link"]) {
            return;
        }
        const auto reference = config["chassis_spheres_link"];
        if (!reference.IsScalar() || reference.as<std::string>() != "base_link") {
            throw std::invalid_argument(
                "chassis_spheres_link must be base_link");
        }
        if (!links.IsSequence()) {
            throw std::invalid_argument(
                "chassis collision requires links sequence");
        }
        YAML::Node spheres;
        std::size_t matches = 0;
        for (const auto& link : links) {
            if (link["linkName"] &&
                link["linkName"].as<std::string>() == "base_link") {
                ++matches;
                // reset 只重绑本地句柄；重复 link 的坏配置也不能写回共享 YAML。
                spheres.reset(link["collisionSpheres"]);
            }
        }
        if (matches != 1 || !spheres.IsSequence() || spheres.size() == 0) {
            throw std::invalid_argument(
                "chassis collision requires one base_link with nonempty "
                "collisionSpheres");
        }
        if (!std::isfinite(BC_radius) || BC_radius <= 0.0f) {
            throw std::invalid_argument(
                "chassis collision requires positive finite arm radius");
        }
        std::vector<ChassisSphere> parsed;
        parsed.reserve(spheres.size());
        for (const auto& sphere : spheres) {
            const auto center = sphere["center"];
            if (!center.IsSequence() || center.size() != 3) {
                throw std::invalid_argument(
                    "chassis sphere center must contain three metres values");
            }
            ChassisSphere value;
            for (int axis = 0; axis < 3; ++axis) {
                value.center[axis] = center[axis].as<float>();
            }
            value.radius = sphere["radius"].as<float>();
            if (!value.center.allFinite() || !std::isfinite(value.radius) ||
                value.radius <= 0.0f) {
                throw std::invalid_argument(
                    "chassis sphere requires finite center and positive finite "
                    "radius");
            }
            parsed.push_back(value);
        }
        chassis_spheres_ = std::move(parsed);
    } catch (const YAML::Exception& e) {
        throw std::invalid_argument(
            std::string("invalid chassis collision configuration: ") + e.what());
    }
}

void CollisionChecker::loadConfig(const YAML::Node& config)
{
    try {
        if (!config) {
            LOG_WARN("Self collision configuration section is missing, use defaults.");
            return;
        }

        if (config["body_capsule"] && config["body_capsule"]["radius"]) {
            body_radius = config["body_capsule"]["radius"].as<float>();
        }

        if (config["arm_capsule"] && config["arm_capsule"]["radius"]) {
            BC_radius = config["arm_capsule"]["radius"].as<float>();
        }

        if (config["bc_capsule"] && config["bc_capsule"]["radius"]) {
            BC_radius = config["bc_capsule"]["radius"].as<float>();
        }
    } catch (const std::exception& e) {
        LOG_WARN("Failed to load self collision configuration section, use defaults. error: %s", e.what());
    }
}

void CollisionChecker::setBodyCapsule(const Vector3f& p1, const Vector3f& p2)
{
    body_p1 = p1;
    body_p2 = p2;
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

bool CollisionChecker::checkCollision(
    const Vector3f& B_left,
    const Vector3f& C_left,
    const Vector3f& B_right,
    const Vector3f& C_right,
    bool enable_left,
    bool enable_right,
    const Eigen::Matrix4f* left_body_t_gripper,
    const Eigen::Matrix4f* right_body_t_gripper
) {
    const Capsule body{body_p1, body_p2, body_radius};
    const Capsule left{B_left, C_left, BC_radius};
    const Capsule right{B_right, C_right, BC_radius};

    // 先建立各有效侧的实际夹爪几何。邻接的同侧前臂/上臂按约定豁免，
    // 但另一侧有效时必须检查交叉前臂与双夹爪；disabled 侧不引入占位几何。
    if (gripper_capsules_enabled_) {
        const bool enabled[] = {enable_left, enable_right};
        const Eigen::Matrix4f* poses[] = {
            left_body_t_gripper, right_body_t_gripper};
        const Capsule forearms[] = {left, right};
        std::array<Capsule, 2> grippers;
        for (std::size_t side = 0; side < grippers.size(); ++side) {
            if (!enabled[side]) {
                continue;
            }
            if (!isRigidTransform(poses[side]) ||
                !forearms[side].p1.allFinite() ||
                !forearms[side].p2.allFinite()) {
                return false;
            }
            const auto& local = gripper_capsules_[side];
            auto& gripper = grippers[side];
            gripper.p1 = (*poses[side] * local.p1.homogeneous()).head<3>();
            gripper.p2 = (*poses[side] * local.p2.homogeneous()).head<3>();
            gripper.radius = local.radius;
            if (!gripper.p1.allFinite() || !gripper.p2.allFinite() ||
                gripperCapsulesOverlap(gripper, body)) {
                return false;
            }
            for (const auto& sphere : chassis_spheres_) {
                if (capsuleOverlapsSphere(gripper, sphere.center,
                                         sphere.radius)) {
                    return false;
                }
            }
        }
        if (enable_left && enable_right &&
            (gripperCapsulesOverlap(grippers[0], right) ||
             gripperCapsulesOverlap(grippers[1], left) ||
             gripperCapsulesOverlap(grippers[0], grippers[1]))) {
            return false;
        }
    }

    // 历史保持、解析及数值候选均经过这里；只检查实际启用的手臂。
    // 新底盘检查拒绝非有限端点，不能让 NaN 距离比较静默放行。
    if (!chassis_spheres_.empty()) {
        if ((enable_left && (!B_left.allFinite() || !C_left.allFinite())) ||
            (enable_right && (!B_right.allFinite() || !C_right.allFinite()))) {
            return false;
        }
        for (const auto& sphere : chassis_spheres_) {
            if ((enable_left && capsuleOverlapsSphere(
                    left, sphere.center, sphere.radius)) ||
                (enable_right && capsuleOverlapsSphere(
                    right, sphere.center, sphere.radius))) {
                return false;
            }
        }
    }

    if (enable_left && !enable_right) {
        return !capsulesOverlap(left, body);
    }

    if (!enable_left && enable_right) {
        return !capsulesOverlap(right, body);
    }

    if (enable_left && enable_right) {
        return !capsulesOverlap(left, body) &&
               !capsulesOverlap(right, body) &&
               !capsulesOverlap(left, right);
    }

    return true;
}
