//
// Created by robot on 2025/12/16.
//

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

#include "solver/analytic_ik/hotel/core/kinematic.h"
#include "solver/analytic_ik/hotel/core/kinematic_solver_params.h"

#include "common/constraints/arm67_joint_limit.hpp"
#include "common/robot_model/global_params.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#define CHECK_COLLISION
#define CHECK_LIMIT
#define REMOTE_CONTROL

namespace {

// WaistIkParams / ChassisWaistIkParams 已移到
// src/solver/analytic_ik/hotel/core/kinematic_solver_params.h，与自由求解 TU 共享。
// SolverParams belongs to each model instance.

// 公开入口校验一次；被动腰部的内部试解共享已验证的只读上下文。
void validateContinuityStep(const ArmCommandContinuity& continuity)
{
    if (!std::isfinite(continuity.maxJointStep) || continuity.maxJointStep <= 0.0f ||
        continuity.maxJointStep > static_cast<float>(M_PI)) {
        throw std::invalid_argument("continuity.maxJointStep must be in (0, pi] rad");
    }
}

float loadFloatOrDefault(const YAML::Node& node, const char* key, float defaultValue)
{
    return node[key] ? node[key].as<float>() : defaultValue;
}

bool loadBoolOrDefault(const YAML::Node& node, const char* key, bool defaultValue)
{
    return node[key] ? node[key].as<bool>() : defaultValue;
}

int loadIntOrDefault(const YAML::Node& node, const char* key, int defaultValue)
{
    return node[key] ? node[key].as<int>() : defaultValue;
}

bool computeArmFrames(
    float l1,
    float l2,
    int elbowDirection,
    const Eigen::Vector3f& B,
    float theta,
    Eigen::Matrix4f& shoulderTelbow,
    Eigen::Matrix4f& shoulderTwrist
) {
    const Eigen::Vector3f AB = B;
    const float dAB = AB.norm();
    if (dAB < 1e-6f) {
        return false;
    }

    const float dAC = l1;
    const float dBC = l2;
    const float t = (1.0f + (dAC * dAC - dBC * dBC) / (dAB * dAB)) / 2.0f;
    const Eigen::Vector3f M = t * AB;

    const float hSq = dAC * dAC - (t * dAB) * (t * dAB);
    if (hSq < 0.0f) {
        return false;
    }
    const float h = std::sqrt(hSq);

    const Eigen::Vector3f N = AB / dAB;

    Eigen::Vector3f ref = Eigen::Vector3f::Zero();
    ref(2) = 1.0f;
    Eigen::Vector3f U = ref.cross(N);

    if (U.norm() < 1e-6f) {
        ref << 0.0f, 1.0f, 0.0f;
        U = ref.cross(N);
    }

    if (U.norm() < 1e-6f) {
        return false;
    }

    U.normalize();
    const Eigen::Vector3f V = N.cross(U);
    // Use the same theta parameterization for both arms so the mirrored pose
    // mapping stays explicit: theta_right = pi - theta_left.
    // 右手 theta = M_PI - 左手 theta
    const Eigen::Vector3f C = M + h * (U * std::cos(theta) + V * std::sin(theta));


    const Eigen::Vector3f AC = C;
    Eigen::Vector3f Z = AC.cross(AB);
    if (Z.norm() < 1e-9f) {
        return false;
    }
    Z = Z.normalized() * static_cast<float>(elbowDirection);
    //Z = Z.normalized();


    const Eigen::Vector3f X = AC.normalized();
    const Eigen::Vector3f Y = Z.cross(X);

    shoulderTelbow.setIdentity();
    shoulderTelbow.block<3,1>(0,0) = X;
    shoulderTelbow.block<3,1>(0,1) = Y;
    shoulderTelbow.block<3,1>(0,2) = Z;
    shoulderTelbow.block<3,1>(0,3) = C;

    const Eigen::Vector3f CB = B - C;
    if (CB.norm() < 1e-6f) {
        return false;
    }

    const Eigen::Vector3f X2 = CB.normalized();
    const Eigen::Vector3f Y2 = Z.cross(X2);

    shoulderTwrist.setIdentity();
    shoulderTwrist.block<3,1>(0,0) = X2;
    shoulderTwrist.block<3,1>(0,1) = Y2;
    shoulderTwrist.block<3,1>(0,2) = Z;
    shoulderTwrist.block<3,1>(0,3) = B;

    return true;
}

struct ArmSampleResult {
    bool enabled = false;
    // 以下选解字段供酒店版自由求解（retarget 链路）使用；碰撞变换两条路径共用。
    bool exact = false;
    bool collisionFree = true;
    bool hasApproximate = false;
    float approximateError = std::numeric_limits<float>::infinity();
    IKSolveDiagnostics solveDiagnostics;
    IKApproximationDiagnostics approximateDiagnostics;
    Eigen::VectorXf jointCmd;
    Eigen::VectorXf approximateJointCmd;
    Eigen::Matrix4f bodyTelbow = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwrist = Eigen::Matrix4f::Identity();
    // 必须来自当前候选关节 FK，不能用输入目标代替未到达目标的实际末端。
    Eigen::Matrix4f bodyTgripper = Eigen::Matrix4f::Constant(
        std::numeric_limits<float>::quiet_NaN());
};

struct ApproximateArmCandidate {
    bool valid = false;
    float jointDistance = std::numeric_limits<float>::infinity();
    float error = std::numeric_limits<float>::infinity();
    float positionError = 0.0f;
    float orientationError = 0.0f;
    float theta = 0.0f;
    Eigen::VectorXf jointCmd;
};

struct ExactArmCandidate {
    bool valid = false;
    // 自由求解（retarget）用：候选的关节距离与关节命令。重构版不填这两个字段。
    float jointDistance = std::numeric_limits<float>::infinity();
    float theta = 0.0f;
    Eigen::VectorXf jointCmd;
    // 该解的目标位置是否被可达裁剪过（REMOTE_CONTROL 下超出臂长的目标会被静默拉回
    // 可达球面，随后只要关节限位满足就报精确解）。被动腰部 IK 必须能区分这种「假精确」，
    // 否则「手够不到」永远触发不了腰部采样。裁剪与 theta 无关，同一腰部姿态下所有
    // theta 样本取值相同。
    bool reachClamped = false;
};

using TrackingResidual = Eigen::Matrix<float, 6, 1>;
using TrackingResidualFunction =
    std::function<bool(const Eigen::VectorXf&, TrackingResidual&)>;
using TrackingProjection =
    std::function<bool(const Eigen::VectorXf&, Eigen::VectorXf&)>;

// 在上一发布指令的固定邻域内改进一个已验证候选。有限差分只用于计算
// FK 导数，不发布探测点；每次接受都重新投影并检查真实误差和碰撞。
// 12 次迭代和每方向 8 次回溯约束工作量，不承诺全局最优或无局部停滞。
Eigen::VectorXf refineTrackingCandidate(
    const Eigen::VectorXf& start, const TrackingResidualFunction& residual,
    const TrackingProjection& project,
    const std::function<bool(const Eigen::VectorXf&)>& safe)
{
    Eigen::VectorXf current = start;
    constexpr float DIFFERENCE_STEP = 1e-3f;  // rad，避免 float FK 差分消减。
    constexpr float DAMPING = 1e-4f;  // 奇异/冗余方向的阻尼，不增加姿态偏好。
    for (int iteration = 0; iteration < 12; ++iteration) {
        TrackingResidual error;
        if (!residual(current, error) || error.squaredNorm() < 1e-14f) {
            break;
        }
        Eigen::Matrix<float, 6, 7> jacobian;
        bool valid = true;
        for (int joint = 0; joint < 7; ++joint) {
            Eigen::VectorXf plus = current, minus = current;
            plus(joint) += DIFFERENCE_STEP;
            minus(joint) -= DIFFERENCE_STEP;
            TrackingResidual ep, em;
            if (!residual(plus, ep) || !residual(minus, em)) {
                valid = false;
                break;
            }
            jacobian.col(joint) = (ep - em) / (2.0f * DIFFERENCE_STEP);
        }
        if (!valid || !jacobian.allFinite()) {
            break;
        }
        const Eigen::Matrix<float, 7, 1> gradient = jacobian.transpose() * error;
        Eigen::Matrix<float, 7, 7> normal = jacobian.transpose() * jacobian;
        normal.diagonal().array() += DAMPING;
        const Eigen::VectorXf newton = normal.ldlt().solve(-gradient);
        const float cost = error.squaredNorm();
        const float improvement = std::max(1e-11f, cost * 1e-7f);
        bool advanced = false;
        // 投影可能截掉 Newton 方向的主要分量；再试梯度方向，避免把约束
        // 边界处的一次失败当成整个邻域无进展。
        for (int direction = 0; direction < 2 && !advanced; ++direction) {
            Eigen::VectorXf delta = newton;
            if (direction == 1) {
                delta = -gradient;
            }
            if (!delta.allFinite() || delta.cwiseAbs().maxCoeff() < 1e-9f) {
                continue;
            }
            const float max_delta = delta.cwiseAbs().maxCoeff();
            if (direction == 1 || max_delta > 0.1f) {
                delta *= (direction == 1 ? 0.05f : 0.1f) / max_delta;
            }
            float fraction = 1.0f;
            for (int trial = 0; trial < 8; ++trial, fraction *= 0.5f) {
                Eigen::VectorXf candidate;
                TrackingResidual next_error;
                if (project(current + fraction * delta, candidate) &&
                    residual(candidate, next_error) &&
                    next_error.squaredNorm() < cost - improvement && safe(candidate)) {
                    current = candidate;
                    advanced = true;
                    break;
                }
            }
        }
        if (!advanced) {
            // Newton/梯度是耦合方向，碰撞边界可能挡住两者，却仍允许其他
            // 关节减小任务残差。只在两者均失败时搜索有界坐标方向；所有
            // 候选仍经同一个发布参考的投影、真实残差与安全检查。
            // 每轮最多 7*2*8 个候选，仍受外层 12 次迭代预算约束。
            float best_cost = cost;
            Eigen::VectorXf best = current;
            constexpr std::array<float, 8> coordinate_steps = {
                0.05f, 0.025f, 0.0125f, 0.00625f,
                0.003125f, 0.0015625f, 0.00078125f, 0.000390625f
            };
            for (int joint = 0; joint < 7; ++joint) {
                for (float sign : {-1.0f, 1.0f}) {
                    for (float step : coordinate_steps) {
                        Eigen::VectorXf raw = current;
                        raw(joint) += sign * step;
                        Eigen::VectorXf candidate;
                        TrackingResidual next_error;
                        if (!project(raw, candidate) ||
                            !residual(candidate, next_error)) {
                            continue;
                        }
                        const float next_cost = next_error.squaredNorm();
                        if (next_cost < best_cost - improvement && safe(candidate)) {
                            best_cost = next_cost;
                            best = candidate;
                        }
                    }
                }
            }
            if (best_cost < cost - improvement) {
                current = best;
                advanced = true;
            }
        }
        if (!advanced) {
            break;
        }
    }
    return current;
}

float computeJointDistance(
    const SolverParams& params,
    const Eigen::VectorXf& candidateJointCmd,
    const Eigen::VectorXf& referenceJointCmd
) {
    if (candidateJointCmd.size() != referenceJointCmd.size()) {
        return std::numeric_limits<float>::infinity();
    }

    float squaredDistance = 0.0f;
    for (Eigen::Index i = 0; i < candidateJointCmd.size(); ++i) {
        const float jointDelta = minAngleDiff(candidateJointCmd(i), referenceJointCmd(i));
        const float weight = (i == 0 || i == 1 || i == 2) ?
            params.shoulderJointWeight : 1.0f;
        squaredDistance += weight * jointDelta * jointDelta;
    }

    return std::sqrt(squaredDistance);
}

bool isDistanceBetter(const SolverParams& params, float candidateDistance, float referenceDistance) {
    return candidateDistance + params.jointDistanceTieBreakEpsilon < referenceDistance;
}

bool isDistanceTied(const SolverParams& params, float lhs, float rhs) {
    return std::fabs(lhs - rhs) <= params.jointDistanceTieBreakEpsilon;
}

bool shouldLogDiagnostic(
    std::chrono::steady_clock::time_point& lastLog,
    std::string& lastKey,
    const std::string& key,
    std::chrono::milliseconds interval
) {
    const auto now = std::chrono::steady_clock::now();
    if (lastLog.time_since_epoch().count() == 0 || lastKey != key || now - lastLog >= interval) {
        lastLog = now;
        lastKey = key;
        return true;
    }
    return false;
}

template <typename T>
std::string eigenToString(const T& value) {
    std::ostringstream stream;
    stream << value;
    return stream.str();
}

Eigen::Vector3f getAlternateEulerZYX(const Eigen::Vector3f& euler) {
    return Eigen::Vector3f(
        euler(0) + static_cast<float>(M_PI),
        static_cast<float>(M_PI) - euler(1),
        euler(2) + static_cast<float>(M_PI)
    );
}

Eigen::Vector3f getAlternateEulerXYZ(const Eigen::Vector3f& euler) {
    return Eigen::Vector3f(
        euler(0) + static_cast<float>(M_PI),
        static_cast<float>(M_PI) - euler(1),
        euler(2) + static_cast<float>(M_PI)
    );
}

float unwrapAngleNearReference(float angle, float reference) {
    const float twoPi = 2.0f * static_cast<float>(M_PI);
    return angle + twoPi * std::round((reference - angle) / twoPi);
}

// 从同一候选关节重建碰撞几何；失败时不得沿用旧候选的末端位姿。
// gripper 局部坐标是 target_pose 控制末端，需在解析腕点 FK 后恢复固定标定。
// 未配置 gripper 时不增加末端 FK，也不要求旧配置具有该标定。
bool populateCollisionSample(
    const SingleArmKinematic& arm,
    const Eigen::Matrix4f& bodyTshoulder,
    const Eigen::VectorXf& command,
    const Eigen::Matrix4f& analyticToTargetPose,
    bool targetTransformValid,
    const CollisionChecker& collisionChecker,
    ArmSampleResult& sample) {
    Eigen::Vector3f elbow, wrist;
    if (!command.allFinite() ||
        !arm.forwardLinkPositions(command, elbow, wrist)) {
        return false;
    }
    sample.bodyTelbow.block<3, 1>(0, 3) =
        (bodyTshoulder * elbow.homogeneous()).head<3>();
    sample.bodyTwrist.block<3, 1>(0, 3) =
        (bodyTshoulder * wrist.homogeneous()).head<3>();
    if (!sample.bodyTelbow.allFinite() || !sample.bodyTwrist.allFinite()) {
        return false;
    }
    if (collisionChecker.gripperCapsulesEnabled()) {
        if (!targetTransformValid) {
            return false;
        }
        Eigen::Matrix4f shoulderTanalytic;
        sample.bodyTgripper.setConstant(
            std::numeric_limits<float>::quiet_NaN());
        if (!arm.forwardTargetPose(command, shoulderTanalytic)) {
            return false;
        }
        sample.bodyTgripper =
            bodyTshoulder * shoulderTanalytic * analyticToTargetPose;
        if (!sample.bodyTgripper.allFinite()) {
            return false;
        }
    }
    return true;
}

// 只检查启用侧；末端 FK 无效时交由 checker 拒绝，绝不回退输入目标。
bool singleArmCollisionFree(
    CollisionChecker* collisionChecker,
    const ArmSampleResult& armSample,
    bool isLeftArm
) {
#ifdef CHECK_COLLISION
    if (!armSample.enabled) {
        return true;
    }

    if (isLeftArm) {
        return collisionChecker->checkCollision(
            armSample.bodyTwrist.block<3, 1>(0, 3),
            armSample.bodyTelbow.block<3, 1>(0, 3),
            Eigen::Vector3f::Zero(),
            Eigen::Vector3f::Zero(),
            true,
            false,
            &armSample.bodyTgripper,
            nullptr
        );
    }

    return collisionChecker->checkCollision(
        Eigen::Vector3f::Zero(),
        Eigen::Vector3f::Zero(),
        armSample.bodyTwrist.block<3, 1>(0, 3),
        armSample.bodyTelbow.block<3, 1>(0, 3),
        false,
        true,
        nullptr,
        &armSample.bodyTgripper
    );
#else
    (void) collisionChecker;
    (void) armSample;
    (void) isLeftArm;
    return true;
#endif
}

// 双侧样本可能来自不同 theta；组合检查必须使用各自候选的实际末端。
[[maybe_unused]] bool pairCollisionFree(
    CollisionChecker* collisionChecker,
    const ArmSampleResult& leftSample,
    const ArmSampleResult& rightSample
) {
#ifdef CHECK_COLLISION
    if (!leftSample.enabled || !rightSample.enabled) {
        return true;
    }

    return collisionChecker->checkCollision(
        leftSample.bodyTwrist.block<3, 1>(0, 3),
        leftSample.bodyTelbow.block<3, 1>(0, 3),
        rightSample.bodyTwrist.block<3, 1>(0, 3),
        rightSample.bodyTelbow.block<3, 1>(0, 3),
        true,
        true,
        &leftSample.bodyTgripper,
        &rightSample.bodyTgripper
    );
#else
    (void) collisionChecker;
    (void) leftSample;
    (void) rightSample;
    return true;
#endif
}

}  // namespace


void ArmCommandContinuity::reset()
{
    reference = {};
}

void ArmCommandContinuity::beginTarget(
    const std::array<bool, 2>& enabled,
    const Eigen::VectorXf& leftFeedback,
    const Eigen::VectorXf& rightFeedback)
{
    const std::array<const Eigen::VectorXf*, 2> feedback = {
        &leftFeedback, &rightFeedback};
    for (std::size_t side = 0; side < reference.size(); ++side) {
        if (!enabled[side]) {
            reference[side].resize(0);
        } else if (reference[side].size() == 0 &&
                   feedback[side]->size() == 7 && feedback[side]->allFinite()) {
            reference[side] = *feedback[side];
        }
    }
}

void ArmCommandContinuity::recordPublished(
    const std::array<bool, 2>& enabled,
    const std::array<bool, 2>& success,
    const Eigen::VectorXf& leftCommand,
    const Eigen::VectorXf& rightCommand)
{
    const std::array<const Eigen::VectorXf*, 2> command = {
        &leftCommand, &rightCommand};
    for (std::size_t side = 0; side < reference.size(); ++side) {
        if (enabled[side] && success[side] && command[side]->size() == 7 &&
            command[side]->allFinite()) {
            reference[side] = *command[side];
        }
    }
}

void WaistKinematic::init(const std::string& yamlFilePath) {
    try {
        LOG_INFO("Waist Kinematics file path: %s", yamlFilePath.c_str());
        init(YAML::LoadFile(yamlFilePath));
    } catch (const std::exception& e) {
        LOG_ERROR("Waist Kinematic Yaml Path Error: %s", e.what());
    }
}

void WaistKinematic::init(const YAML::Node& config) {
    try {
        if (!config || !config.IsMap()) {
            throw std::runtime_error("waist_shoulder section is missing or invalid");
        }

        // left shoulder
        std::vector<float> _leftWaistTshoulderX = config["left_waist_T_shoulder"]["x"].as<std::vector<float>>();
        std::vector<float> _leftWaistTshoulderY = config["left_waist_T_shoulder"]["y"].as<std::vector<float>>();
        std::vector<float> _leftWaistTshoulderZ = config["left_waist_T_shoulder"]["z"].as<std::vector<float>>();
        std::vector<float> _leftWaistTshoulderP = config["left_waist_T_shoulder"]["p"].as<std::vector<float>>();

        rawLeftWaistTshoulder = Eigen::Matrix4f::Identity();
        rawLeftWaistTshoulder.block<3,1>(0, 0) << Eigen::Map<const Eigen::VectorXf>(_leftWaistTshoulderX.data(), _leftWaistTshoulderX.size());
        rawLeftWaistTshoulder.block<3,1>(0, 1) << Eigen::Map<const Eigen::VectorXf>(_leftWaistTshoulderY.data(), _leftWaistTshoulderY.size());
        rawLeftWaistTshoulder.block<3,1>(0, 2) << Eigen::Map<const Eigen::VectorXf>(_leftWaistTshoulderZ.data(), _leftWaistTshoulderZ.size());
        rawLeftWaistTshoulder.block<3,1>(0, 3) << Eigen::Map<const Eigen::VectorXf>(_leftWaistTshoulderP.data(), _leftWaistTshoulderP.size());
        leftWaistTshoulder = rawLeftWaistTshoulder;

        LOG_INFO("leftWaistTshoulder:\n%s", eigenToString(leftWaistTshoulder).c_str());

        // right shoulder
        std::vector<float> _rightWaistTshoulderX = config["right_waist_T_shoulder"]["x"].as<std::vector<float>>();
        std::vector<float> _rightWaistTshoulderY = config["right_waist_T_shoulder"]["y"].as<std::vector<float>>();
        std::vector<float> _rightWaistTshoulderZ = config["right_waist_T_shoulder"]["z"].as<std::vector<float>>();
        std::vector<float> _rightWaistTshoulderP = config["right_waist_T_shoulder"]["p"].as<std::vector<float>>();

        rawRightWaistTshoulder = Eigen::Matrix4f::Identity();
        rawRightWaistTshoulder.block<3,1>(0, 0) << Eigen::Map<const Eigen::VectorXf>(_rightWaistTshoulderX.data(), _rightWaistTshoulderX.size());
        rawRightWaistTshoulder.block<3,1>(0, 1) << Eigen::Map<const Eigen::VectorXf>(_rightWaistTshoulderY.data(), _rightWaistTshoulderY.size());
        rawRightWaistTshoulder.block<3,1>(0, 2) << Eigen::Map<const Eigen::VectorXf>(_rightWaistTshoulderZ.data(), _rightWaistTshoulderZ.size());
        rawRightWaistTshoulder.block<3,1>(0, 3) << Eigen::Map<const Eigen::VectorXf>(_rightWaistTshoulderP.data(), _rightWaistTshoulderP.size());
        rightWaistTshoulder = rawRightWaistTshoulder;

        LOG_INFO("rightWaistTshoulder:\n%s", eigenToString(rightWaistTshoulder).c_str());
        // waist range

        // 解析 waist_type：酒店版 "lift"(默认)，物流版 "rotation"
        if (config["waist_type"]) {
            std::string type_str = config["waist_type"].as<std::string>();
            waistType = (type_str == "rotation") ? WaistType::kRotation : WaistType::kLift;
        }
        LOG_INFO("Waist type: %s", (waistType == WaistType::kRotation) ? "rotation" : "lift");

        // YAML 与 reset/吸引目标同属最终关节空间。内部 FK/采样使用 q/direction；
        // 负方向会交换两个端点，必须先验证原始区间，再对换算结果取 min/max。
        waistJointDirection = config["waist_joint_direction"].as<std::vector<int>>();
        if (waistJointDirection.size() != SIZE_WAIST ||
            std::any_of(waistJointDirection.begin(), waistJointDirection.end(),
                        [](int direction) { return direction == 0; })) {
            throw std::invalid_argument("waist_joint_direction must have three nonzero entries");
        }
        // rotation 槽位是 yaw/pitch/roll，lift 是 height/pitch/yaw；不能按变量字面映射。
        const std::array<const char*, SIZE_WAIST> limit_names =
            waistType == WaistType::kRotation
                ? std::array<const char*, SIZE_WAIST>{"yaw", "pitch", "roll"}
                : std::array<const char*, SIZE_WAIST>{"height", "pitch", "yaw"};
        std::array<float, SIZE_WAIST> lower{}, upper{};
        for (std::size_t i = 0; i < limit_names.size(); ++i) {
            const float command_lower = config[limit_names[i]]["lower_bound"].as<float>();
            const float command_upper = config[limit_names[i]]["upper_bound"].as<float>();
            if (!std::isfinite(command_lower) || !std::isfinite(command_upper) ||
                command_lower > command_upper) {
                throw std::invalid_argument(std::string("waist_shoulder.") + limit_names[i] +
                    " limits must be finite and lower_bound <= upper_bound");
            }
            joint_command_lower_bounds_[i] = command_lower;
            joint_command_upper_bounds_[i] = command_upper;
            const float endpoint1 = command_lower / static_cast<float>(waistJointDirection[i]);
            const float endpoint2 = command_upper / static_cast<float>(waistJointDirection[i]);
            lower[i] = std::min(endpoint1, endpoint2);
            upper[i] = std::max(endpoint1, endpoint2);
        }
        heightLowerBound = lower[0];
        heightUpperBound = upper[0];
        pitchLowerBound = lower[1];
        pitchUpperBound = upper[1];
        yawLowerBound = lower[2];
        yawUpperBound = upper[2];

        if (config["base_link_Z_waist"]) {
            baseLinkZWaist = config["base_link_Z_waist"].as<float>();
        }

        // 缺省为零以兼容旧配置；仅 rotation 使用这些几何量，酒店 lift 不变。
        baseLinkXWaist = config["base_link_X_waist"] ?
            config["base_link_X_waist"].as<float>() : 0.0f;
        pitchRollAxisDistance = config["pitch_roll_axis_distance"] ?
            config["pitch_roll_axis_distance"].as<float>() : 0.0f;
        if (!std::isfinite(baseLinkXWaist) || !std::isfinite(pitchRollAxisDistance)) {
            throw std::runtime_error("waist axis translations must be finite");
        }

        // 发布边界的输出符号修正。缺省全 +1，即不做修正。
        // 存在的唯一原因见 waistJointOutputSign 的声明处注释：补偿硬件
        // Waist 关节「指令方向」与「反馈方向」不一致，不参与任何运动学换算。
        waistJointOutputSign.assign(SIZE_WAIST, 1);
        if (config["waist_joint_output_sign"]) {
            waistJointOutputSign = config["waist_joint_output_sign"].as<std::vector<int>>();
            if (waistJointOutputSign.size() != static_cast<std::size_t>(SIZE_WAIST)) {
                LOG_ERROR("waist_joint_output_sign must have %d entries, got %zu",
                          SIZE_WAIST, waistJointOutputSign.size());
                throw std::runtime_error("invalid waist_joint_output_sign size");
            }
        }
        if (std::any_of(waistJointOutputSign.begin(), waistJointOutputSign.end(),
                        [](int sign) { return sign == 0; })) {
            throw std::invalid_argument("waist_joint_output_sign entries must be nonzero");
        }
        // waist joint name
        waistJointName = config["joint_names"].as<std::vector<std::string>>();


        LOG_INFO("Waist Kinematic Yaml File Load Finish!");
    } catch (const YAML::Exception& e) {
        LOG_ERROR("Waist Kinematic configuration error: %s", e.what());
        throw std::runtime_error(std::string("invalid waist_shoulder section: ") + e.what());
    }
}

void WaistKinematic::clampPublishInput(
    float& slot1, float& slot2, float& slot3) const
{
    // 最终 q = publish_input * direction * output_sign，所以 q/direction 等于
    // publish_input * output_sign。只改变超限值，区间内保留历史主动控制方向。
    std::array<float, SIZE_WAIST> kinematic = {
        slot1 * waistJointOutputSign[0], slot2 * waistJointOutputSign[1],
        slot3 * waistJointOutputSign[2]};
    clampJoints(kinematic[0], kinematic[1], kinematic[2]);
    slot1 = kinematic[0] / static_cast<float>(waistJointOutputSign[0]);
    slot2 = kinematic[1] / static_cast<float>(waistJointOutputSign[1]);
    slot3 = kinematic[2] / static_cast<float>(waistJointOutputSign[2]);
}

void WaistKinematic::validateCommandPosition(
    const std::array<float, 3>& command, const std::string& parameter_name) const
{
    // 用原始命令边界检查 home，避免符号换算或裁剪把配置错误掩盖成另一个位置。
    for (std::size_t i = 0; i < command.size(); ++i) {
        if (!std::isfinite(command[i]) || command[i] < joint_command_lower_bounds_[i] ||
            command[i] > joint_command_upper_bounds_[i]) {
            throw std::invalid_argument(parameter_name + "[" + std::to_string(i) +
                "] (Waist" + std::to_string(i + 1) + ")=" + std::to_string(command[i]) +
                " must be finite and within [" + std::to_string(joint_command_lower_bounds_[i]) +
                ", " + std::to_string(joint_command_upper_bounds_[i]) + "]");
        }
    }
}

void WholeBodyKinematic::validateWaistAttractionTarget(
    const std::array<float, 3>& target) const
{
    // 两款腰型均按 Waist1/2/3 校验。显式目标不能静默裁剪，否则配置者无法
    // 知道真正吸引的位置；旧物理 roll/pitch/yaw 配置须先迁移为槽位参数。
    if (!solverParams_.waistIk.useSlotConfig) {
        throw std::invalid_argument("attraction_target_waist1/2/3 require slot configuration");
    }
    auto clamped = target;
    pWaistKine->clampJoints(clamped[0], clamped[1], clamped[2]);
    for (std::size_t i = 0; i < target.size(); ++i) {
        if (!std::isfinite(target[i]) || clamped[i] != target[i]) {
            throw std::invalid_argument("attraction_target_waist" + std::to_string(i + 1) +
                " must be finite and within waist joint limits");
        }
    }
}

void WaistKinematic::setShoulderOffsets(float leftOffset, float rightOffset)
{
    leftShoulderOffset = leftOffset;
    rightShoulderOffset = rightOffset;
    leftWaistTshoulder = rawLeftWaistTshoulder * Roty(leftOffset, 0, 0, 0);
    rightWaistTshoulder = rawRightWaistTshoulder * Roty(rightOffset, 0, 0, 0);
}

ik::WaistFeedbackGeometry WaistKinematic::feedbackGeometry() const {
    ik::WaistFeedbackGeometry g;
    g.lift=waistType == WaistType::kLift; g.base_x=g.lift ? 0.0 : baseLinkXWaist; g.base_z=baseLinkZWaist;
    g.pitch_roll_distance=pitchRollAxisDistance;
    g.shoulders={leftWaistTshoulder.cast<double>(),rightWaistTshoulder.cast<double>()};
    for (int i=0;i<3;++i) g.direction[i]=waistJointDirection.at(i);
    return g;
}

void WaistKinematic::forward(float& height, float& pitch, float& yaw,
                                    Eigen::Matrix4f& leftBodyTshoulder,
                                    Eigen::Matrix4f& rightBodyTshoulder,
                                    Eigen::Matrix4f& bodyTwaist) {

    if (height > heightUpperBound) {
        LOG_INFO("height over upperbound: %.6f", height);
        height = heightUpperBound;
    }

    if (height < heightLowerBound) {
        LOG_INFO("height over lowerbound: %.6f", height);
        height = heightLowerBound;
    }

    if (pitch > pitchUpperBound) {
        LOG_INFO("pitch over upperbound: %.6f", pitch);
        pitch = pitchUpperBound;
    }

    if (pitch < pitchLowerBound) {
        LOG_INFO("pitch over lowerbound: %.6f", pitch);
        pitch = pitchLowerBound;
    }

    if (yaw > yawUpperBound) {
        LOG_INFO("yaw over upperbound: %.6f", yaw);
        yaw = yawUpperBound;
    }

    if (yaw < yawLowerBound) {
        LOG_INFO("yaw over lowerbound: %.6f", yaw);
        yaw = yawLowerBound;
    }

    // return value
    if (waistType == WaistType::kRotation) {
        // 物流版：pitch→roll 的轴间距随 yaw/pitch 旋转，不能并入固定高度。
        // Waist1/Waist2/Waist3 的物理定义是 yaw/pitch/roll：
        // 本函数第一个形参（height，Waist1 槽位）此时承载 yaw，按 Rotz 施加，
        // 第三个形参（yaw，Waist3 槽位）此时承载 roll，按 Rotx 施加。
        if (baseLinkXWaist == 0.0f && pitchRollAxisDistance == 0.0f) {
            // 旧配置保持原运算顺序，避免无几何改动的机型出现浮点行为变化。
            bodyTwaist = Translation(0, 0, baseLinkZWaist) * Rotz(height, 0, 0, 0) * Roty(pitch, 0, 0, 0) * Rotx(yaw, 0, 0, 0);
        } else {
            // baseLinkZWaist 是零腰位总高度，先扣除轴间距再在 pitch 后加回。
            bodyTwaist =
                Translation(baseLinkXWaist, 0, baseLinkZWaist - pitchRollAxisDistance) *
                Rotz(height, 0, 0, 0) * Roty(pitch, 0, 0, 0) *
                Translation(0, 0, pitchRollAxisDistance) * Rotx(yaw, 0, 0, 0);
        }
    } else {
        // 酒店版：Translation(0, 0, height + baseLinkZWaist) * Roty(pitch) * Rotz(yaw)
        bodyTwaist = Translation(0, 0, height + baseLinkZWaist) * Roty(pitch, 0, 0, 0) * Rotz(yaw, 0, 0, 0);
    }
    leftBodyTshoulder = bodyTwaist * leftWaistTshoulder;
    rightBodyTshoulder = bodyTwaist * rightWaistTshoulder;
}

Eigen::Matrix4f WholeBodyKinematic::armBaseLinkToShoulderTransform(bool isLeftArm)
{
    Eigen::Matrix4f analyticWaistTwaist03 = Eigen::Matrix4f::Identity();
    analyticWaistTwaist03.block<3, 3>(0, 0) <<
        0.0f, -1.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f;
    analyticWaistTwaist03.block<3, 1>(0, 3) << 0.0f, 0.0f, 0.0765f;

    Eigen::Matrix4f waist03TarmBase = Eigen::Matrix4f::Identity();
    if (isLeftArm) {
        waist03TarmBase.block<3, 3>(0, 0) <<
            0.0f, 0.0f, 1.0f,
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f;
        waist03TarmBase.block<3, 1>(0, 3) << 0.0641f, 0.0f, 0.286f;
    } else {
        waist03TarmBase.block<3, 3>(0, 0) <<
            0.0f, 0.0f, -1.0f,
            1.0f, 0.0f, 0.0f,
            0.0f, -1.0f, 0.0f;
        waist03TarmBase.block<3, 1>(0, 3) << -0.0641f, 0.0f, 0.286f;
    }

    Eigen::Matrix4f analyticWaistTshoulder = Eigen::Matrix4f::Identity();
    if (isLeftArm) {
        analyticWaistTshoulder.block<3, 3>(0, 0) <<
            0.0f, -1.0f, 0.0f,
            0.0f, 0.0f, 1.0f,
            -1.0f, 0.0f, 0.0f;
        analyticWaistTshoulder.block<3, 1>(0, 3) << 0.0f, 0.2125f, 0.3675f;
    } else {
        analyticWaistTshoulder.block<3, 3>(0, 0) <<
            0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, -1.0f,
            -1.0f, 0.0f, 0.0f;
        analyticWaistTshoulder.block<3, 1>(0, 3) << 0.0f, -0.2125f, 0.3675f;
    }

    return analyticWaistTshoulder.inverse() * analyticWaistTwaist03 * waist03TarmBase;
}

Eigen::Matrix4f WholeBodyKinematic::armBaseTargetToShoulderTarget(
    const Eigen::Matrix4f& armBaseTtarget,
    bool isLeftArm)
{
    return armBaseLinkToShoulderTransform(isLeftArm) * armBaseTtarget;
}

void SingleArmKinematic::init(const std::string &yamlFilePath) {
    try {
        LOG_INFO("Arm Kinematics file path: %s", yamlFilePath.c_str());
        init(YAML::LoadFile(yamlFilePath));
    } catch (const std::exception& e) {
        LOG_ERROR("Arm Kinematic Yaml Path Error: %s", e.what());
    }
}

void SingleArmKinematic::init(const YAML::Node& config) {
    try {
        if (!config || !config.IsMap()) {
            throw std::runtime_error("arm configuration section is missing or invalid");
        }

        // limb
        numJoints = config["num_joints"].as<int>();
        l1 = config["l1"].as<float>();
        l2 = config["l2"].as<float>();
        // wrapper 已在目标上乘过该变换；评分时对目标和 FK 都乘逆变换，
        // 才能比较同一个 target_pose 控制点（物流为 link9）。旧路径不依赖它。
        trackingTransformValid_ = false;
        try {
            const auto transform = config["target_pose_link8_T_ee"];
            if (transform && transform.IsSequence() && transform.size() == 4) {
                Eigen::Matrix4f matrix;
                bool valid = true;
                for (int row = 0; row < 4; ++row) {
                    if (!transform[row].IsSequence() || transform[row].size() != 4) {
                        valid = false;
                        break;
                    }
                    for (int col = 0; col < 4; ++col) {
                        matrix(row, col) = transform[row][col].as<float>();
                    }
                }
                if (valid && matrix.allFinite() &&
                    (matrix.row(3) - Eigen::RowVector4f(0, 0, 0, 1)).norm() < 1e-5f &&
                    (matrix.block<3, 3>(0, 0).transpose() * matrix.block<3, 3>(0, 0) -
                        Eigen::Matrix3f::Identity()).norm() < 1e-3f &&
                    matrix.block<3, 3>(0, 0).determinant() > 0.99f) {
                    analyticToTargetPose_ = matrix.inverse();
                    trackingTransformValid_ = true;
                }
            }
        } catch (const YAML::Exception&) {
            // 旧调用不依赖此字段；连续跟随及显式 gripper 碰撞拒绝无效控制点配置。
            trackingTransformValid_ = false;
        }
        elbowDirection = config["elbow_direction"].as<int>();
        jointZeroOffset = Eigen::VectorXf::Zero(numJoints);
        if (config["joint_zero_offset"]) {
            const std::vector<float> offsets =
                config["joint_zero_offset"].as<std::vector<float>>();
            if (static_cast<int>(offsets.size()) != numJoints ||
                !std::all_of(offsets.begin(), offsets.end(), [](float value) {
                    return std::isfinite(value);
                })) {
                throw std::runtime_error(
                    "joint_zero_offset must contain one finite value per joint");
            }
            jointZeroOffset = Eigen::Map<const Eigen::VectorXf>(
                offsets.data(), numJoints);
        }
        if (config["shoulder_inter_axis_translation"]) {
            const std::vector<float> translation =
                config["shoulder_inter_axis_translation"].as<std::vector<float>>();
            if (translation.size() != 3 ||
                !std::all_of(translation.begin(), translation.end(), [](float value) {
                    return std::isfinite(value);
                })) {
                throw std::runtime_error(
                    "shoulder_inter_axis_translation must contain three finite values");
            }
            shoulderInterAxisTranslation = Eigen::Map<const Eigen::Vector3f>(translation.data());
        }
        if (config["length_upper"]) {
            lengthUpper = config["length_upper"].as<float>();
        } else {
            lengthUpper = l1 + l2 - 0.01f;
        }
        if (config["length_lower"]) {
            lengthLower = config["length_lower"].as<float>();
        }
        if (config["coupled_joint6_with_joint7"]) {
            coupledJoint6WithJoint7 = config["coupled_joint6_with_joint7"].as<bool>();
        }

        // joint limit
        std::vector<float> _jointLowerBound = config["joint_lower_bound"].as<std::vector<float>>();
        std::vector<float> _jointUpperBound = config["joint_upper_bound"].as<std::vector<float>>();
        // degree to radius
        jointLowerBound = Eigen::Map<const Eigen::VectorXf>(_jointLowerBound.data(), numJoints) * 3.141592 / 180.0;
        jointUpperBound = Eigen::Map<const Eigen::VectorXf>(_jointUpperBound.data(), numJoints) * 3.141592 / 180.0;

        LOG_INFO("jointLowerBound: %s", eigenToString(jointLowerBound.transpose()).c_str());
        LOG_INFO("jointUpperBound: %s", eigenToString(jointUpperBound.transpose()).c_str());

        // joint direction
        std::vector<int> _jointDirection = config["joint_direction"].as<std::vector<int>>();
        jointDirection = Eigen::Map<const Eigen::VectorXi>(_jointDirection.data(), numJoints);

        if (config["approximate_ik"]) {
            const YAML::Node approximateIK = config["approximate_ik"];
            approximatePositionWeight =
                approximateIK["position_weight"] ?
                approximateIK["position_weight"].as<float>() :
                approximatePositionWeight;
            approximateOrientationWeight =
                approximateIK["orientation_weight"] ?
                approximateIK["orientation_weight"].as<float>() :
                approximateOrientationWeight;
        }

        // shoulder
        std::vector<int> _shoulderSequence = config["shoulder_sequence"].as<std::vector<int>>();
        std::vector<int> _shoulderJointID = config["shoulder_joint_id"].as<std::vector<int>>();
        shoulderSequence = Eigen::Map<const Eigen::Vector3i>(_shoulderSequence.data(), 3);
        shoulderJointID = Eigen::Map<const Eigen::Vector3i>(_shoulderJointID.data(), 3);
        // 限位配置属于物理关节空间；解析求解器必须使用同一零位换算后的边界。
        canonicalJointLowerBound = jointLowerBound - jointZeroOffset;
        canonicalJointUpperBound = jointUpperBound - jointZeroOffset;
        canonicalJointLowerBound(shoulderJointID(1)) -= joint2Offset;
        canonicalJointUpperBound(shoulderJointID(1)) -= joint2Offset;

        // elbow
        elbowJointID = config["elbow_joint_id"].as<int>();

        // wrist
        std::vector<int> _wristSequence = config["wrist_sequence"].as<std::vector<int>>();
        std::vector<int> _wristJointID = config["wrist_joint_id"].as<std::vector<int>>();
        wristSequence = Eigen::Map<const Eigen::Vector3i>(_wristSequence.data(), 3);
        wristJointID = Eigen::Map<const Eigen::Vector3i>(_wristJointID.data(), 3);

        // joint names
        jointName = config["joint_names"].as<std::vector<std::string>>();

        LOG_INFO("approximatePositionWeight: %.6f", approximatePositionWeight);
        LOG_INFO("approximateOrientationWeight: %.6f", approximateOrientationWeight);
        LOG_INFO("Arm Kinematic Yaml File Load Finish!");

    } catch (const YAML::Exception& e) {
        LOG_ERROR("Arm Kinematic configuration error: %s", e.what());
        throw std::runtime_error(std::string("invalid arm configuration section: ") + e.what());
    }

}

Eigen::VectorXf SingleArmKinematic::physicalToCanonical(const Eigen::VectorXf& physical) const
{
    Eigen::VectorXf canonical = physical;
    if (canonical.size() == jointZeroOffset.size()) {
        canonical -= jointZeroOffset;
    }
    if (canonical.size() > shoulderJointID(1)) {
        canonical(shoulderJointID(1)) -= joint2Offset;
    }
    return canonical;
}

Eigen::VectorXf SingleArmKinematic::canonicalToPhysical(const Eigen::VectorXf& canonical) const
{
    Eigen::VectorXf physical = canonical;
    if (physical.size() > shoulderJointID(1)) {
        physical(shoulderJointID(1)) += joint2Offset;
    }
    if (physical.size() == jointZeroOffset.size()) {
        physical += jointZeroOffset;
    }
    return physical;
}

bool SingleArmKinematic::calTriangle(Eigen::Matrix4f &shoulderTelbow, Eigen::Matrix4f &shoulderTwrist,
    const Eigen::Vector3f &B, float theta) {
    if (!computeArmFrames(l1, l2, elbowDirection, B, theta, shoulderTelbow, shoulderTwrist)) {
        shoulderTelbow.setIdentity();
        shoulderTwrist.setIdentity();
        return false;
    }
    return true;
}

// 辅助函数：从旋转矩阵提取ZYX欧拉角（匹配scipy的as_euler('ZYX')）
Eigen::Vector3f getEulerZYX(const Eigen::Matrix3f& R) {
    float j1, j2, j3;

    // ZYX欧拉角提取
    // R = Rz(j1) * Ry(j2) * Rx(j3)
    j2 = std::asin(-R(2, 0));  // -sin(j2)

    if (std::abs(std::cos(j2)) > 1e-6) {
        // 非奇异情况
        j1 = std::atan2(R(1, 0), R(0, 0));
        j3 = std::atan2(R(2, 1), R(2, 2));
    } else {
        // 奇异情况（万向锁）
        j1 = 0.0;
        j3 = std::atan2(-R(0, 1), R(1, 1));
    }

    return Eigen::Vector3f(j1, j2, j3);
}

// 辅助函数：从旋转矩阵提取XYZ欧拉角（匹配scipy的as_euler('XYZ')）
Eigen::Vector3f getEulerXYZ(const Eigen::Matrix3f& R) {
    float j5, j6, j7;

    // XYZ欧拉角提取
    // R = Rx(j5) * Ry(j6) * Rz(j7)
    j6 = std::asin(R(0, 2));  // sin(j6)

    if (std::abs(std::cos(j6)) > 1e-6) {
        // 非奇异情况
        j5 = std::atan2(-R(1, 2), R(2, 2));
        j7 = std::atan2(-R(0, 1), R(0, 0));
    } else {
        // 奇异情况（万向锁）
        j5 = std::atan2(R(2, 1), R(1, 1));
        j7 = 0.0;
    }

    return Eigen::Vector3f(j5, j6, j7);
}

bool SingleArmKinematic::checkJointLimit(Eigen::VectorXf &jointCmd) {
    if (jointCmd.size() < numJoints) {
        return false;
    }

    bool success = true;
    for (int i = 0; i < numJoints; i++) {
        float lowerBound = 0.0f;
        float upperBound = 0.0f;
        const Eigen::VectorXf canonical = physicalToCanonical(jointCmd);
        getJointBoundsForLimitCheck(canonical, i, lowerBound, upperBound);

        if (canonical(i) > upperBound) {
            success = false;
            LOG_INFO("joint: %d *** %.6f upper bound violate %.6f", i, jointCmd(i), upperBound);
        }
        if (canonical(i) < lowerBound) {
            success = false;
            LOG_INFO("joint: %d *** %.6f lower bound violate %.6f", i, jointCmd(i), lowerBound);
        }
    }
    return success;
}

void SingleArmKinematic::getJointBoundsForLimitCheck(
    const Eigen::VectorXf& jointCmd,
    int jointId,
    float& lowerBound,
    float& upperBound
) const {
    lowerBound = canonicalJointLowerBound(jointId);
    upperBound = canonicalJointUpperBound(jointId);

    // 变成 yaml 中如果设置 coupled_joint6_with_joint7: true，则用下面这种限位方式
    if (coupledJoint6WithJoint7 && jointId == wristJointID(2)) {
        const int arm6JointID = wristJointID(1);
        const mq03::JointLimitRangeRad arm7Limit = mq03::GetArm7BoundsFromArm6Rad(jointCmd(arm6JointID));
        lowerBound = static_cast<float>(arm7Limit.lower_rad);
        upperBound = static_cast<float>(arm7Limit.upper_rad);
    }
}

bool SingleArmKinematic::jointWithinLimit(const Eigen::VectorXf& jointCmd) const {
    if (jointCmd.size() < numJoints) {
        return false;
    }

    for (int i = 0; i < numJoints; ++i) {
        float lowerBound = 0.0f;
        float upperBound = 0.0f;
        const Eigen::VectorXf canonical = physicalToCanonical(jointCmd);
        getJointBoundsForLimitCheck(canonical, i, lowerBound, upperBound);
        if (canonical(i) > upperBound || canonical(i) < lowerBound) {
            return false;
        }
    }

    return true;
}

bool SingleArmKinematic::forwardLinkPositions(
    const Eigen::VectorXf& jointCmd,
    Eigen::Vector3f& shoulderPelbow,
    Eigen::Vector3f& shoulderPwrist
) const {
    if (jointCmd.size() < numJoints) {
        return false;
    }

    Eigen::VectorXf internalJoint = physicalToCanonical(jointCmd);
    for (int i = 0; i < numJoints; ++i) {
        internalJoint(i) *= jointDirection(i);
    }

    const float j1 = internalJoint(shoulderJointID(0));
    const float j2 = internalJoint(shoulderJointID(1));
    const float j3 = internalJoint(shoulderJointID(2));
    const float elbow = internalJoint(elbowJointID);

    const Eigen::Matrix3f joint1Rot = Rotz(j1, 0, 0, 0).block<3, 3>(0, 0);

    const Eigen::Matrix3f shoulderRot =
        joint1Rot *
        Roty(j2, 0, 0, 0).block<3, 3>(0, 0) *
        Rotx(j3, 0, 0, 0).block<3, 3>(0, 0);

    const Eigen::Vector3f shoulderPjoint2 =
        joint1Rot * shoulderInterAxisTranslation;
    shoulderPelbow = shoulderPjoint2 + shoulderRot.col(0) * l1;

    const Eigen::Matrix3f elbowRot =
        Rotz(static_cast<float>(elbowDirection) * elbow, 0, 0, 0).block<3, 3>(0, 0);
    shoulderPwrist = shoulderPelbow + shoulderRot * elbowRot.col(0) * l2;
    return true;
}

ik::ArmFeedbackGeometry SingleArmKinematic::feedbackGeometry() const {
    ik::ArmFeedbackGeometry g;
    g.upper_length=l1; g.forearm_length=l2; g.inter_axis=shoulderInterAxisTranslation.cast<double>();
    g.canonical_offset=physicalToCanonical(Eigen::VectorXf::Zero(7)).cast<double>();
    g.direction=jointDirection.cast<double>(); g.elbow_direction=elbowDirection;
    g.order={{shoulderJointID[0],shoulderJointID[1],shoulderJointID[2],elbowJointID,
              wristJointID[0],wristJointID[1],wristJointID[2]}};
    return g;
}

bool SingleArmKinematic::forwardTargetPose(
    const Eigen::VectorXf& jointCmd,
    Eigen::Matrix4f& shoulderTtarget
) const {
    if (jointCmd.size() < numJoints) {
        return false;
    }

    Eigen::VectorXf internalJoint = physicalToCanonical(jointCmd);
    for (int i = 0; i < numJoints; ++i) {
        internalJoint(i) *= jointDirection(i);
    }

    const float j1 = internalJoint(shoulderJointID(0));
    const float j2 = internalJoint(shoulderJointID(1));
    const float j3 = internalJoint(shoulderJointID(2));
    const float elbow = internalJoint(elbowJointID);
    const float j5 = internalJoint(wristJointID(0));
    const float j6 = internalJoint(wristJointID(1));
    const float j7 = internalJoint(wristJointID(2));

    const Eigen::Matrix3f joint1Rot = Rotz(j1, 0, 0, 0).block<3, 3>(0, 0);

    const Eigen::Matrix3f shoulderRot =
        joint1Rot *
        Roty(j2, 0, 0, 0).block<3, 3>(0, 0) *
        Rotx(j3, 0, 0, 0).block<3, 3>(0, 0);
    const Eigen::Matrix3f elbowRot =
        Rotz(static_cast<float>(elbowDirection) * elbow, 0, 0, 0).block<3, 3>(0, 0);
    const Eigen::Matrix3f wristRtarget =
        Rotx(j5, 0, 0, 0).block<3, 3>(0, 0) *
        Roty(j6, 0, 0, 0).block<3, 3>(0, 0) *
        Rotz(j7, 0, 0, 0).block<3, 3>(0, 0);
    const Eigen::Vector3f shoulderPjoint2 =
        joint1Rot * shoulderInterAxisTranslation;
    const Eigen::Vector3f shoulderPelbow =
        shoulderPjoint2 + shoulderRot.col(0) * l1;
    const Eigen::Vector3f shoulderPwrist =
        shoulderPelbow + shoulderRot * elbowRot.col(0) * l2;

    shoulderTtarget.setIdentity();
    shoulderTtarget.block<3, 3>(0, 0) = shoulderRot * elbowRot * wristRtarget;
    shoulderTtarget.block<3, 1>(0, 3) = shoulderPwrist;
    return true;
}

bool SingleArmKinematic::estimateThetaFromJoint(
    const Eigen::Matrix4f& shoulderTtarget,
    const Eigen::VectorXf& jointCmd,
    float& theta
) const {
    if (jointCmd.size() < numJoints || !jointCmd.allFinite() ||
        !shoulderTtarget.allFinite() || !std::isfinite(l1) ||
        !std::isfinite(l2) || l1 <= 0.0f || l2 <= 0.0f) {
        return false;
    }

    Eigen::VectorXf internalJoint = physicalToCanonical(jointCmd);
    for (int i = 0; i < numJoints; ++i) {
        internalJoint(i) *= jointDirection(i);
    }

    const float j1 = internalJoint(shoulderJointID(0));
    const float j2 = internalJoint(shoulderJointID(1));
    const float j3 = internalJoint(shoulderJointID(2));

    const Eigen::Matrix3f joint1Rot = Rotz(j1, 0, 0, 0).block<3, 3>(0, 0);

    const Eigen::Matrix3f shoulderRot =
        joint1Rot *
        Roty(j2, 0, 0, 0).block<3, 3>(0, 0) *
        Rotx(j3, 0, 0, 0).block<3, 3>(0, 0);

    // 三角形的原点是 J2 轴；J2 轴在肩坐标系中的位置随 canonical J1 旋转。
    const Eigen::Vector3f shoulderPjoint2 =
        joint1Rot * shoulderInterAxisTranslation;
    const Eigen::Vector3f shoulderPtarget =
        shoulderTtarget.block<3, 1>(0, 3) - shoulderPjoint2;
    const float dAB = shoulderPtarget.norm();
    if (!std::isfinite(dAB) || dAB < 1e-6f) {
        return false;
    }

    const float t = (1.0f + (l1 * l1 - l2 * l2) / (dAB * dAB)) / 2.0f;
    const Eigen::Vector3f N = shoulderPtarget / dAB;
    const Eigen::Vector3f M = t * shoulderPtarget;
    const Eigen::Vector3f shoulderPelbow = shoulderRot.col(0) * l1;
    const Eigen::Vector3f elbowOffset = shoulderPelbow - M;
    if (!elbowOffset.allFinite() || elbowOffset.norm() < 1e-6f) {
        return false;
    }

    Eigen::Vector3f U = Eigen::Vector3f(0.0f, 0.0f, 1.0f).cross(N);
    if (U.norm() < 1e-6f) {
        U = Eigen::Vector3f(0.0f, 1.0f, 0.0f).cross(N);
    }
    if (U.norm() < 1e-6f) {
        return false;
    }
    U.normalize();
    const Eigen::Vector3f V = N.cross(U);

    const float estimated = std::atan2(elbowOffset.dot(V), elbowOffset.dot(U));
    if (!std::isfinite(estimated)) {
        return false;
    }
    theta = normalizeAngleTo2PI(estimated);
    return true;
}

ThetaSeedRecoveryResult SingleArmKinematic::recoverThetaSeedFromJoint(
    const Eigen::VectorXf& jointCmd) const {
    // First retain ordinary reconstruction. Only a finite FK at the extended
    // endpoint may use the one-sided limit of our analytic elbow branch. The
    // probe is never passed to solve(), whose reach clamp would change it.
    ThetaSeedRecoveryResult result;
    if (jointCmd.size() != numJoints || !jointCmd.allFinite() ||
        !std::isfinite(l1) || !std::isfinite(l2) || l1 <= 0.0f || l2 <= 0.0f ||
        !std::isfinite(joint2Offset) || !jointZeroOffset.allFinite() ||
        !shoulderInterAxisTranslation.allFinite() ||
        !canonicalJointLowerBound.allFinite() ||
        !canonicalJointUpperBound.allFinite()) {
        return result;
    }
    Eigen::Matrix4f target;
    if (!forwardTargetPose(jointCmd, target) || !target.allFinite()) {
        return result;
    }
    if (estimateThetaFromJoint(target, jointCmd, result.theta)) {
        result.status = ThetaSeedRecoveryStatus::Resolved;
        return result;
    }
    result.status = ThetaSeedRecoveryStatus::DegenerateGeometry;

    const Eigen::VectorXf canonical = physicalToCanonical(jointCmd);
    const float direction = static_cast<float>(jointDirection(elbowJointID));
    const float internal_elbow = canonical(elbowJointID) * direction;
    if (std::abs(direction) != 1.0f ||
        std::abs(internal_elbow) > 1e-3f) {
        return result;  // Folded or other non-straight singularities stay blocked.
    }
    const float j1 = canonical(shoulderJointID(0)) *
        static_cast<float>(jointDirection(shoulderJointID(0)));
    const Eigen::Vector3f joint2_position =
        Rotz(j1, 0, 0, 0).block<3, 3>(0, 0) * shoulderInterAxisTranslation;
    Eigen::Vector3f elbow, wrist;
    if (!forwardLinkPositions(jointCmd, elbow, wrist) ||
        !elbow.allFinite() || !wrist.allFinite()) {
        result.status = ThetaSeedRecoveryStatus::InvalidInput;
        return result;
    }
    const Eigen::Vector3f effective_wrist = wrist - joint2_position;
    const float distance = effective_wrist.norm();
    // 10 um only absorbs float FK rounding at full extension; the perpendicular
    // elbow radius must still meet the existing 1 um degeneracy threshold.
    if (!std::isfinite(distance) || distance < 1e-6f ||
        std::abs(distance - (l1 + l2)) > 1e-5f ||
        (elbow - joint2_position).cross(effective_wrist).norm() /
            distance >= 1e-6f) {
        return result;
    }

    const float bound_a = canonicalJointLowerBound(elbowJointID) * direction;
    const float bound_b = canonicalJointUpperBound(elbowJointID) * direction;
    const float lower = std::min(bound_a, bound_b);
    const float upper = std::max(bound_a, bound_b);
    // Analytic IK always generates a nonnegative internal elbow angle. A 1 mrad
    // probe yields about 147 um elbow radius on MZ2603. Keep a half-bound margin
    // for narrow limits; never introduce the opposite analytic branch.
    const float virtual_elbow = std::min(1e-3f, upper * 0.5f);
    if (lower > 0.0f || upper <= 0.0f || virtual_elbow <= 0.0f) {
        return result;
    }
    Eigen::VectorXf probe = canonical;
    probe(elbowJointID) = direction * virtual_elbow;
    probe = canonicalToPhysical(probe);
    if (!forwardTargetPose(probe, target) || !target.allFinite() ||
        !forwardLinkPositions(probe, elbow, wrist) ||
        !elbow.allFinite() || !wrist.allFinite()) {
        return result;
    }
    const Eigen::Vector3f probe_wrist = wrist - joint2_position;
    // Ten times the degeneracy threshold prevents a limit-constrained probe
    // from merely scraping past the float-sensitive singularity check.
    const float probe_distance = probe_wrist.norm();
    if (probe_distance < 1e-6f ||
        (elbow - joint2_position).cross(probe_wrist).norm() /
            probe_distance < 1e-5f ||
        !estimateThetaFromJoint(target, probe, result.theta)) {
        return result;
    }
    result.status = ThetaSeedRecoveryStatus::StraightRecovered;
    result.virtualElbow = virtual_elbow;
    return result;
}

bool SingleArmKinematic::solveWithInterAxisTranslation(
    const Eigen::Matrix4f& shoulderTtarget,
    Eigen::VectorXf& jointCmd,
    float theta,
    Eigen::Matrix4f& shoulderTelbow,
    Eigen::Matrix4f& shoulderTwrist,
    const Eigen::VectorXf* referenceJointCmd,
    IKSolveDiagnostics* diagnostics,
    float maxJointDelta,
    std::vector<IKBranchCandidate>* branches
) {
    // 求解分为三阶段：对两个 ZYX 欧拉分支迭代 J1 固定点；由收敛几何生成腕部
    // 欧拉候选；最后用含轴间平移的完整 FK 校验位置与姿态，再做限位和邻近性排序。
    struct ShoulderSolution {
        Eigen::Vector3f euler = Eigen::Vector3f::Zero();
        Eigen::Matrix4f elbowFrame = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f wristFrame = Eigen::Matrix4f::Identity();
        float targetNormBeforeClamp = 0.0f;
        float targetNormAfterClamp = 0.0f;
        bool reachClamped = false;
    };

    jointCmd.resize(numJoints);
    jointCmd.setZero();
    shoulderTelbow.setIdentity();
    shoulderTwrist.setIdentity();

    const Eigen::Vector3f targetPosition = shoulderTtarget.block<3, 1>(0, 3);
    const Eigen::Matrix3f targetRotation = shoulderTtarget.block<3, 3>(0, 0);
    const bool hasReference =
        referenceJointCmd != nullptr && referenceJointCmd->size() == numJoints;
    const Eigen::VectorXf canonicalReference = hasReference ?
        physicalToCanonical(*referenceJointCmd) : Eigen::VectorXf();

    auto applyJointDirection = [this](const Eigen::VectorXf& internalJointCmd) {
        Eigen::VectorXf externalJointCmd = internalJointCmd;
        for (int i = 0; i < numJoints; ++i) {
            externalJointCmd(i) *= jointDirection(i);
        }
        return externalJointCmd;
    };

    auto unwrapOuterAnglesToReference =
        [this](Eigen::VectorXf& candidateJointCmd, const Eigen::VectorXf& reference) {
            candidateJointCmd(shoulderJointID(0)) = unwrapAngleNearReference(
                candidateJointCmd(shoulderJointID(0)), reference(shoulderJointID(0)));
            candidateJointCmd(shoulderJointID(2)) = unwrapAngleNearReference(
                candidateJointCmd(shoulderJointID(2)), reference(shoulderJointID(2)));
            candidateJointCmd(wristJointID(0)) = unwrapAngleNearReference(
                candidateJointCmd(wristJointID(0)), reference(wristJointID(0)));
            candidateJointCmd(wristJointID(2)) = unwrapAngleNearReference(
                candidateJointCmd(wristJointID(2)), reference(wristJointID(2)));
        };

    auto buildFramesForJoint1 = [&](float joint1, ShoulderSolution& solution) {
        // d12 定义在 canonical J1 之后、J2 之前；所以三角形必须以旋转后的 J2 轴为原点。
        const Eigen::Matrix3f joint1Rot = Rotz(joint1, 0, 0, 0).block<3, 3>(0, 0);
        const Eigen::Vector3f shoulderPjoint2 =
            joint1Rot * shoulderInterAxisTranslation;
        Eigen::Vector3f effectiveTarget = targetPosition - shoulderPjoint2;
        float targetNorm = effectiveTarget.norm();
        if (!std::isfinite(targetNorm) || targetNorm < 1e-6f) {
            return false;
        }

        solution.targetNormBeforeClamp = targetNorm;
        if (targetNorm > lengthUpper) {
            effectiveTarget *= lengthUpper / targetNorm;
            targetNorm = lengthUpper;
            solution.reachClamped = true;
#ifndef REMOTE_CONTROL
            return false;
#endif
        } else if (targetNorm < lengthLower) {
            effectiveTarget *= lengthLower / targetNorm;
            targetNorm = lengthLower;
            solution.reachClamped = true;
#ifndef REMOTE_CONTROL
            return false;
#endif
        }
        solution.targetNormAfterClamp = targetNorm;

        if (!computeArmFrames(
                l1, l2, elbowDirection, effectiveTarget, theta,
                solution.elbowFrame, solution.wristFrame)) {
            return false;
        }
        solution.elbowFrame.block<3, 1>(0, 3) += shoulderPjoint2;
        solution.wristFrame.block<3, 1>(0, 3) += shoulderPjoint2;
        return true;
    };

    std::vector<float> initialJoint1Values = {
        std::atan2(targetPosition.y(), targetPosition.x()),
        0.0f,
        static_cast<float>(M_PI_2),
        -static_cast<float>(M_PI_2),
        static_cast<float>(M_PI)
    };
    if (hasReference) {
        initialJoint1Values.insert(
            initialJoint1Values.begin(),
            canonicalReference(shoulderJointID(0)) * jointDirection(shoulderJointID(0)));
    }

    std::vector<ShoulderSolution> shoulderSolutions;
    constexpr int kMaxJoint1Iterations = 32;
    constexpr float kJoint1ConvergenceTolerance = 2e-6f;
    for (int eulerBranch = 0; eulerBranch < 2; ++eulerBranch) {
        for (float joint1Seed : initialJoint1Values) {
            float joint1 = joint1Seed;
            bool converged = false;
            ShoulderSolution solution;
            for (int iteration = 0; iteration < kMaxJoint1Iterations; ++iteration) {
                solution = ShoulderSolution{};
                if (!buildFramesForJoint1(joint1, solution)) {
                    break;
                }
                const Eigen::Vector3f primary =
                    getEulerZYX(solution.elbowFrame.block<3, 3>(0, 0));
                const Eigen::Vector3f candidate =
                    (eulerBranch == 0) ? primary : getAlternateEulerZYX(primary);
                const float nextJoint1 = unwrapAngleNearReference(candidate(0), joint1);
                if (std::fabs(nextJoint1 - joint1) <= kJoint1ConvergenceTolerance) {
                    joint1 = nextJoint1;
                    converged = true;
                    break;
                }
                joint1 = nextJoint1;
            }
            if (!converged) {
                continue;
            }

            solution = ShoulderSolution{};
            if (!buildFramesForJoint1(joint1, solution)) {
                continue;
            }
            const Eigen::Vector3f primary =
                getEulerZYX(solution.elbowFrame.block<3, 3>(0, 0));
            solution.euler =
                (eulerBranch == 0) ? primary : getAlternateEulerZYX(primary);
            solution.euler(0) = unwrapAngleNearReference(solution.euler(0), joint1);
            if (std::fabs(solution.euler(0) - joint1) > 5e-5f) {
                continue;
            }

            const bool duplicate = std::any_of(
                shoulderSolutions.begin(), shoulderSolutions.end(),
                [&](const ShoulderSolution& existing) {
                    return std::fabs(minAngleDiff(existing.euler(0), solution.euler(0))) < 1e-4f;
                });
            if (!duplicate) {
                shoulderSolutions.push_back(solution);
            }
        }
    }

    if (diagnostics != nullptr) {
        diagnostics->triangleValid = !shoulderSolutions.empty();
    }

    Eigen::VectorXf bestValidCandidate = Eigen::VectorXf::Zero(numJoints);
    Eigen::VectorXf bestOverallCandidate = Eigen::VectorXf::Zero(numJoints);
    Eigen::Matrix4f bestValidElbow = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bestValidWrist = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bestOverallElbow = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bestOverallWrist = Eigen::Matrix4f::Identity();
    float bestValidDistance = std::numeric_limits<float>::infinity();
    float bestOverallDistance = std::numeric_limits<float>::infinity();
    float bestValidNormBefore = 0.0f;
    float bestValidNormAfter = 0.0f;
    float bestOverallNormBefore = 0.0f;
    float bestOverallNormAfter = 0.0f;
    bool bestValidReachClamped = true;
    bool bestOverallReachClamped = true;
    bool hasValidCandidate = false;
    bool hasOverallCandidate = false;

    constexpr float kPositionResidualTolerance = 5e-4f;
    constexpr float kRotationMatrixResidualTolerance = 5e-4f;
    for (const ShoulderSolution& shoulderSolution : shoulderSolutions) {
        const float targetNorm = shoulderSolution.targetNormAfterClamp;
        const float cosElbow = std::clamp(
            (l1 * l1 + l2 * l2 - targetNorm * targetNorm) / (2.0f * l1 * l2),
            -1.0f, 1.0f);
        const float elbow = static_cast<float>(M_PI) - std::acos(cosElbow);
        const Eigen::Matrix3f wristRtarget =
            shoulderSolution.wristFrame.block<3, 3>(0, 0).transpose() * targetRotation;
        const Eigen::Vector3f wristPrimary = getEulerXYZ(wristRtarget);
        const std::array<Eigen::Vector3f, 2> wristCandidates = {
            wristPrimary, getAlternateEulerXYZ(wristPrimary)};

        for (const Eigen::Vector3f& wristCandidate : wristCandidates) {
            Eigen::VectorXf internalJointCmd = Eigen::VectorXf::Zero(numJoints);
            internalJointCmd(elbowJointID) = elbow;
            internalJointCmd(shoulderJointID(0)) = shoulderSolution.euler(0);
            internalJointCmd(shoulderJointID(1)) = shoulderSolution.euler(1);
            internalJointCmd(shoulderJointID(2)) = shoulderSolution.euler(2);
            internalJointCmd(wristJointID(0)) = wristCandidate(0);
            internalJointCmd(wristJointID(1)) = wristCandidate(1);
            internalJointCmd(wristJointID(2)) = wristCandidate(2);

            Eigen::VectorXf candidateJointCmd = applyJointDirection(internalJointCmd);
            if (hasReference) {
                unwrapOuterAnglesToReference(candidateJointCmd, canonicalReference);
            }
            if (!candidateJointCmd.allFinite()) {
                continue;
            }

            // 迭代只保证 J1 固定点；最终必须由同一条完整 FK 同时验证位置和姿态。
            Eigen::Matrix4f forwardPose = Eigen::Matrix4f::Identity();
            if (!forwardTargetPose(canonicalToPhysical(candidateJointCmd), forwardPose)) {
                continue;
            }
            const float positionResidual =
                (forwardPose.block<3, 1>(0, 3) -
                 shoulderSolution.wristFrame.block<3, 1>(0, 3)).norm();
            // 直接比较矩阵元素，避免 trace->acos 在零角附近把 float 舍入放大成伪误差。
            const float rotationResidual =
                (forwardPose.block<3, 3>(0, 0) - targetRotation)
                    .cwiseAbs()
                    .maxCoeff();
            if (!std::isfinite(positionResidual) || !std::isfinite(rotationResidual) ||
                positionResidual > kPositionResidualTolerance ||
                rotationResidual > kRotationMatrixResidualTolerance) {
                continue;
            }

            if (branches != nullptr) {
                branches->push_back({canonicalToPhysical(candidateJointCmd), theta,
                                     shoulderSolution.reachClamped});
                continue;  // 限位、步长和排序由整身连续选择器统一处理。
            }

            if (diagnostics != nullptr) {
                ++diagnostics->candidateCount;
            }
            const float jointDistance = hasReference ?
                computeJointDistance(solverParams_, candidateJointCmd, canonicalReference) : 0.0f;
            const bool overallBetter =
                !hasOverallCandidate ||
                (bestOverallReachClamped && !shoulderSolution.reachClamped) ||
                (bestOverallReachClamped == shoulderSolution.reachClamped &&
                 jointDistance < bestOverallDistance);
            if (overallBetter) {
                bestOverallCandidate = candidateJointCmd;
                bestOverallDistance = jointDistance;
                bestOverallReachClamped = shoulderSolution.reachClamped;
                bestOverallNormBefore = shoulderSolution.targetNormBeforeClamp;
                bestOverallNormAfter = shoulderSolution.targetNormAfterClamp;
                bestOverallElbow = shoulderSolution.elbowFrame;
                bestOverallWrist = shoulderSolution.wristFrame;
                hasOverallCandidate = true;
            }

            if (!jointWithinLimit(canonicalToPhysical(candidateJointCmd))) {
                if (diagnostics != nullptr) {
                    ++diagnostics->limitRejectedCandidateCount;
                    if (diagnostics->firstLimitViolationJoint < 0) {
                        for (int jointId = 0; jointId < numJoints; ++jointId) {
                            float lowerBound = 0.0f;
                            float upperBound = 0.0f;
                            getJointBoundsForLimitCheck(
                                candidateJointCmd, jointId, lowerBound, upperBound);
                            if (candidateJointCmd(jointId) < lowerBound ||
                                candidateJointCmd(jointId) > upperBound) {
                                diagnostics->firstLimitViolationJoint = jointId;
                                diagnostics->firstLimitJointValue = candidateJointCmd(jointId);
                                diagnostics->firstLimitLowerBound = lowerBound;
                                diagnostics->firstLimitUpperBound = upperBound;
                                diagnostics->firstLimitViolation =
                                    candidateJointCmd(jointId) < lowerBound ?
                                    lowerBound - candidateJointCmd(jointId) :
                                    candidateJointCmd(jointId) - upperBound;
                                break;
                            }
                        }
                    }
                }
                continue;
            }

            if (hasReference &&
                (candidateJointCmd - canonicalReference).cwiseAbs().maxCoeff()
                    > maxJointDelta) {
                continue;
            }

            const bool validBetter =
                !hasValidCandidate ||
                (bestValidReachClamped && !shoulderSolution.reachClamped) ||
                (bestValidReachClamped == shoulderSolution.reachClamped &&
                 jointDistance < bestValidDistance);
            if (validBetter) {
                bestValidCandidate = candidateJointCmd;
                bestValidDistance = jointDistance;
                bestValidReachClamped = shoulderSolution.reachClamped;
                bestValidNormBefore = shoulderSolution.targetNormBeforeClamp;
                bestValidNormAfter = shoulderSolution.targetNormAfterClamp;
                bestValidElbow = shoulderSolution.elbowFrame;
                bestValidWrist = shoulderSolution.wristFrame;
                hasValidCandidate = true;
            }
        }
    }

    if (hasValidCandidate) {
        jointCmd = canonicalToPhysical(bestValidCandidate);
        shoulderTelbow = bestValidElbow;
        shoulderTwrist = bestValidWrist;
    } else if (hasOverallCandidate) {
        jointCmd = canonicalToPhysical(bestOverallCandidate);
        shoulderTelbow = bestOverallElbow;
        shoulderTwrist = bestOverallWrist;
    }

    if (diagnostics != nullptr) {
        diagnostics->hasOverallCandidate = hasOverallCandidate;
        diagnostics->hasValidCandidate = hasValidCandidate;
        if (hasValidCandidate) {
            diagnostics->targetNormBeforeClamp = bestValidNormBefore;
            diagnostics->targetNormAfterClamp = bestValidNormAfter;
            diagnostics->targetWasReachClamped = bestValidReachClamped;
        } else if (hasOverallCandidate) {
            diagnostics->targetNormBeforeClamp = bestOverallNormBefore;
            diagnostics->targetNormAfterClamp = bestOverallNormAfter;
            diagnostics->targetWasReachClamped = bestOverallReachClamped;
        }
    }

#ifdef CHECK_LIMIT
    return hasValidCandidate;
#else
    return hasOverallCandidate;
#endif
}

bool SingleArmKinematic::solve(const Eigen::Matrix4f &shoulderTtarget, Eigen::VectorXf &jointCmd, const float& theta,
                                    Eigen::Matrix4f& shoulderTelbow, Eigen::Matrix4f& shoulderTwrist,
                                    const Eigen::VectorXf* referenceJointCmd,
                                    IKSolveDiagnostics* diagnostics,
                                    float maxJointDelta,
                                    std::vector<IKBranchCandidate>* branches) {
    // 零轴间距保持原几何公式；两个路径共用裁剪后准入与可选连续性门槛。
    if (!shoulderInterAxisTranslation.isZero(0.0f)) {
        if (diagnostics != nullptr) {
            *diagnostics = IKSolveDiagnostics{};
        }
        return solveWithInterAxisTranslation(
            shoulderTtarget, jointCmd, theta, shoulderTelbow, shoulderTwrist,
            referenceJointCmd, diagnostics, maxJointDelta, branches);
    }
    if (diagnostics != nullptr) {
        *diagnostics = IKSolveDiagnostics{};
    }
    // 关节角度
    jointCmd.resize(numJoints);
    jointCmd.setZero();

    Eigen::Vector3f targetPosition = shoulderTtarget.block<3,1>(0,3);
    float targetNorm = targetPosition.norm();
    if (diagnostics != nullptr) {
        diagnostics->targetNormBeforeClamp = targetNorm;
    }

    // lengthUpper 从 yaml 中读取
    if (targetNorm > (lengthUpper)) {
        targetPosition = targetPosition / targetNorm * lengthUpper;
        targetNorm = lengthUpper;
#ifndef REMOTE_CONTROL
        return false;
#endif
    }

    // lengthLower 从 yaml 中读取
    if (targetNorm < lengthLower) {
        targetPosition = targetPosition / targetNorm * lengthLower;
        targetNorm = lengthLower;
#ifndef REMOTE_CONTROL
        return false;
#endif
    }
    if (diagnostics != nullptr) {
        diagnostics->targetNormAfterClamp = targetNorm;
        diagnostics->targetWasReachClamped =
            std::fabs(diagnostics->targetNormBeforeClamp - targetNorm) > 1e-6f;
    }

    // elbow joint
    float cosElbow = (l1 * l1 + l2 * l2 - targetNorm * targetNorm) / (2.0 * l1 * l2);
    jointCmd(elbowJointID) = M_PI - std::acos(cosElbow);

    const bool triangleValid = calTriangle(shoulderTelbow, shoulderTwrist, targetPosition, theta);
    if (diagnostics != nullptr) {
        diagnostics->triangleValid = triangleValid;
    }

    // shoulder joint - 使用自定义函数匹配Python scipy的as_euler('ZYX')
    const Eigen::Matrix3f shoulderRot = shoulderTelbow.block<3,3>(0,0);
    const Eigen::Vector3f eulerShoulderPrimary = getEulerZYX(shoulderRot);
    const Eigen::Vector3f eulerShoulderAlternate = getAlternateEulerZYX(eulerShoulderPrimary);

    // wrist joint - 使用自定义函数匹配Python scipy的as_euler('XYZ')
    const Eigen::Matrix3f shoulderRtarget = shoulderTtarget.block<3,3>(0,0);
    const Eigen::Matrix3f wristRtarget = shoulderTwrist.block<3,3>(0,0).inverse() * shoulderRtarget;
    const Eigen::Vector3f eulerWristPrimary = getEulerXYZ(wristRtarget);
    const Eigen::Vector3f eulerWristAlternate = getAlternateEulerXYZ(eulerWristPrimary);

    const std::array<Eigen::Vector3f, 2> shoulderCandidates = {
        eulerShoulderPrimary,
        eulerShoulderAlternate
    };
    const std::array<Eigen::Vector3f, 2> wristCandidates = {
        eulerWristPrimary,
        eulerWristAlternate
    };

    auto applyJointDirection = [this](const Eigen::VectorXf& internalJointCmd) {
        Eigen::VectorXf externalJointCmd = internalJointCmd;
        for (int i = 0; i < numJoints; ++i) {
            externalJointCmd(i) *= jointDirection(i);
        }
        return externalJointCmd;
    };

    auto unwrapOuterAnglesToReference =
        [this](Eigen::VectorXf& candidateJointCmd, const Eigen::VectorXf& referenceJointCmdValue) {
            candidateJointCmd(shoulderJointID(0)) = unwrapAngleNearReference(
                candidateJointCmd(shoulderJointID(0)),
                referenceJointCmdValue(shoulderJointID(0))
            );
            candidateJointCmd(shoulderJointID(2)) = unwrapAngleNearReference(
                candidateJointCmd(shoulderJointID(2)),
                referenceJointCmdValue(shoulderJointID(2))
            );
            candidateJointCmd(wristJointID(0)) = unwrapAngleNearReference(
                candidateJointCmd(wristJointID(0)),
                referenceJointCmdValue(wristJointID(0))
            );
            candidateJointCmd(wristJointID(2)) = unwrapAngleNearReference(
                candidateJointCmd(wristJointID(2)),
                referenceJointCmdValue(wristJointID(2))
            );
        };

    Eigen::VectorXf bestValidCandidate = Eigen::VectorXf::Zero(numJoints);
    Eigen::VectorXf bestOverallCandidate = Eigen::VectorXf::Zero(numJoints);
    float bestValidDistance = std::numeric_limits<float>::infinity();
    float bestOverallDistance = std::numeric_limits<float>::infinity();
    bool hasValidCandidate = false;
    bool hasOverallCandidate = false;

    const bool hasReference =
        referenceJointCmd != nullptr && referenceJointCmd->size() == numJoints;

    for (const Eigen::Vector3f& shoulderCandidate : shoulderCandidates) {
        for (const Eigen::Vector3f& wristCandidate : wristCandidates) {
            Eigen::VectorXf internalJointCmd = Eigen::VectorXf::Zero(numJoints);
            internalJointCmd(elbowJointID) = jointCmd(elbowJointID);
            internalJointCmd(shoulderJointID(0)) = shoulderCandidate(0);
            internalJointCmd(shoulderJointID(1)) = shoulderCandidate(1);
            internalJointCmd(shoulderJointID(2)) = shoulderCandidate(2);
            internalJointCmd(wristJointID(0)) = wristCandidate(0);
            internalJointCmd(wristJointID(1)) = wristCandidate(1);
            internalJointCmd(wristJointID(2)) = wristCandidate(2);

            Eigen::VectorXf candidateJointCmd = applyJointDirection(internalJointCmd);
            const Eigen::VectorXf canonicalReference = hasReference ?
                physicalToCanonical(*referenceJointCmd) : Eigen::VectorXf();
            if (hasReference) {
                unwrapOuterAnglesToReference(candidateJointCmd, canonicalReference);
            }
            if (!candidateJointCmd.allFinite()) {
                continue;
            }

            const Eigen::VectorXf canonicalCandidate = candidateJointCmd;
            if (branches != nullptr) {
                branches->push_back({canonicalToPhysical(candidateJointCmd), theta,
                    diagnostics != nullptr && diagnostics->targetWasReachClamped});
                continue;  // 收集全部几何分支，不在此处重复选解。
            }
            const float jointDistance = hasReference ?
                computeJointDistance(solverParams_, canonicalCandidate, canonicalReference) :
                0.0f;

            if (!hasOverallCandidate || jointDistance < bestOverallDistance) {
                bestOverallCandidate = canonicalCandidate;
                bestOverallDistance = jointDistance;
                hasOverallCandidate = true;
            }

            if (diagnostics != nullptr) {
                ++diagnostics->candidateCount;
            }

            if (!jointWithinLimit(canonicalToPhysical(candidateJointCmd))) {
                if (diagnostics != nullptr) {
                    ++diagnostics->limitRejectedCandidateCount;
                    if (diagnostics->firstLimitViolationJoint < 0) {
                        for (int jointId = 0; jointId < numJoints; ++jointId) {
                            float lowerBound = 0.0f;
                            float upperBound = 0.0f;
                            getJointBoundsForLimitCheck(canonicalCandidate, jointId, lowerBound, upperBound);
                            if (canonicalCandidate(jointId) < lowerBound || canonicalCandidate(jointId) > upperBound) {
                                diagnostics->firstLimitViolationJoint = jointId;
                                diagnostics->firstLimitJointValue = canonicalCandidate(jointId);
                                diagnostics->firstLimitLowerBound = lowerBound;
                                diagnostics->firstLimitUpperBound = upperBound;
                                diagnostics->firstLimitViolation = canonicalCandidate(jointId) < lowerBound
                                    ? lowerBound - canonicalCandidate(jointId)
                                    : canonicalCandidate(jointId) - upperBound;
                                break;
                            }
                        }
                    }
                }
                continue;
            }

            if (hasReference &&
                (candidateJointCmd - canonicalReference).cwiseAbs().maxCoeff()
                    > maxJointDelta) {
                continue;
            }

            if (!hasValidCandidate || jointDistance < bestValidDistance) {
                bestValidCandidate = canonicalCandidate;
                bestValidDistance = jointDistance;
                hasValidCandidate = true;
            }

            if (!hasReference) {
                bestValidCandidate = canonicalCandidate;
                hasValidCandidate = true;
                break;
            }
        }

        if (hasValidCandidate && !hasReference) {
            break;
        }
    }

    if (hasValidCandidate) {
        jointCmd = canonicalToPhysical(bestValidCandidate);

    } else if (hasOverallCandidate) {
        jointCmd = canonicalToPhysical(bestOverallCandidate);
    }

    if (diagnostics != nullptr) {
        diagnostics->hasOverallCandidate = hasOverallCandidate;
        diagnostics->hasValidCandidate = hasValidCandidate;
    }

#ifdef CHECK_LIMIT
    return hasValidCandidate;
#else
    return hasOverallCandidate;
#endif
}

void WholeBodyKinematic::set(float _height, float _pitch, float _yaw, float _leftTheta, float _rightTheta) {
    height = _height;
    pitch = _pitch;
    yaw = _yaw;
    leftTheta = _leftTheta;
    rightTheta = _rightTheta;
}

bool WholeBodyKinematic::forwardBodyTargetPose(
    const Eigen::VectorXf& armJointState,
    bool isLeftArm,
    float waist1,
    float waist2,
    float waist3,
    Eigen::Matrix4f& bodyTtarget)
{
    // held arm 必须与正式 IK 使用完全相同的解析腰肩链和末端控制点。若改用 URDF link8
    // 或原始 /target_pose 再做一次末端偏置，会在切换首帧引入模型空间不一致。
    Eigen::Matrix4f leftBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rightBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
    pWaistKine->forward(
        waist1, waist2, waist3,
        leftBodyTshoulder, rightBodyTshoulder, bodyTwaist);

    Eigen::Matrix4f shoulderTtarget = Eigen::Matrix4f::Identity();
    const SingleArmKinematic& arm =
        isLeftArm ? *pLeftArmKine : *pRightArmKine;
    if (!arm.forwardTargetPose(armJointState, shoulderTtarget)) {
        return false;
    }

    bodyTtarget = (isLeftArm ? leftBodyTshoulder : rightBodyTshoulder)
        * shoulderTtarget;
    return bodyTtarget.allFinite();
}

void WholeBodyKinematic::loadSolverParams(const std::string& solverParamsYamlPath) {
    if (solverParamsYamlPath.empty()) {
        throw std::invalid_argument("solver params path is required");
    }
    std::ifstream fin(solverParamsYamlPath);
    if (!fin.is_open()) {
        throw std::invalid_argument("cannot open solver params: " + solverParamsYamlPath);
    }
    // 配置错误必须传播到启动入口，不能静默使用缺少连续性保护的默认值。
    loadSolverParams(YAML::Load(fin));
    LOG_INFO("Solver params file path: %s", solverParamsYamlPath.c_str());
}

void WholeBodyKinematic::loadSolverParams(const YAML::Node& config) {
    solverParams_ = SolverParams{};
    // 必填保护参数在通用 YAML 容错之外校验，缺失或零值均拒绝启动。
    const YAML::Node params = config && config["solver_params"]
        ? config["solver_params"] : config;
    if (!params || !params["arm_continuity_max_joint_step"]) {
        throw std::invalid_argument("arm_continuity_max_joint_step is required");
    }
    try {
        armContinuityMaxJointStep_ = params["arm_continuity_max_joint_step"].as<float>();
    } catch (const YAML::Exception&) {
        throw std::invalid_argument("arm_continuity_max_joint_step must be a number");
    }
    if (!std::isfinite(armContinuityMaxJointStep_) ||
        armContinuityMaxJointStep_ <= 0.0f ||
        armContinuityMaxJointStep_ > static_cast<float>(M_PI)) {
        throw std::invalid_argument("arm_continuity_max_joint_step must be in (0, pi] rad");
    }
    try {
        solverParams_.recommendedLeftThetaMin = loadFloatOrDefault(
            params, "recommended_left_theta_min", solverParams_.recommendedLeftThetaMin);
        solverParams_.recommendedLeftThetaMax = loadFloatOrDefault(
            params, "recommended_left_theta_max", solverParams_.recommendedLeftThetaMax);
        solverParams_.recommendedRightThetaMin = loadFloatOrDefault(
            params, "recommended_right_theta_min", solverParams_.recommendedRightThetaMin);
        solverParams_.recommendedRightThetaMax = loadFloatOrDefault(
            params, "recommended_right_theta_max", solverParams_.recommendedRightThetaMax);
        solverParams_.approximateErrorThreshold = loadFloatOrDefault(
            params, "approximate_error_threshold", solverParams_.approximateErrorThreshold);
        solverParams_.jointDistanceTieBreakEpsilon = loadFloatOrDefault(
            params, "joint_distance_tie_break_epsilon", solverParams_.jointDistanceTieBreakEpsilon);
        solverParams_.shoulderJointWeight = loadFloatOrDefault(
            params, "shoulder_joint_weight", solverParams_.shoulderJointWeight);

        // 被动腰部 IK 采样（可选子 map，缺失时整套功能保持关闭）。
        if (params["waist_ik"]) {
            const YAML::Node waistIk = params["waist_ik"];
            WaistIkParams& w = solverParams_.waistIk;
            w.enable = loadBoolOrDefault(waistIk, "enable", w.enable);
            w.sampleRange = loadFloatOrDefault(waistIk, "sample_range", w.sampleRange);
            w.sampleStep = loadFloatOrDefault(waistIk, "sample_step", w.sampleStep);
            w.maxSamplesPerCycle = loadIntOrDefault(
                waistIk, "max_samples_per_cycle", w.maxSamplesPerCycle);
            w.zeroTolerance = loadFloatOrDefault(waistIk, "zero_tolerance", w.zeroTolerance);
            w.zeroImproveEpsilon = loadFloatOrDefault(
                waistIk, "zero_improve_epsilon", w.zeroImproveEpsilon);

            // 槽位顺序：lift 为 height/pitch/yaw，rotation 为 yaw/pitch/roll。
            // 采样范围/步长是槽位配置的结构标志，不再靠第二组逐关节开关
            // 识别模式。旧开关若仍留在外部 YAML 中必须显式拒绝，避免原本关闭的
            // 关节在升级后被悄悄打开。
            const bool legacySampleSwitch = waistIk["sample_waist1"] ||
                waistIk["sample_waist2"] || waistIk["sample_waist3"];
            for (int i = 0; i < SIZE_WAIST; ++i) {
                const std::string suffix = std::to_string(i + 1);
                w.useSlotConfig = w.useSlotConfig ||
                    waistIk["sample_range_waist" + suffix] ||
                    waistIk["sample_step_waist" + suffix];
            }
            if (w.useSlotConfig) {
                // 新槽位配置由 general_config.waist_control_mode 选择是否运行，避免再放一个
                // 含义重叠的 enable。显式 enable 仍作为兼容/紧急禁用项保留。
                if (!waistIk["enable"]) {
                    w.enable = true;
                }
                for (int i = 0; i < SIZE_WAIST; ++i) {
                    const std::string suffix = std::to_string(i + 1);
                    w.sampleRangeWaist[i] = loadFloatOrDefault(
                        waistIk, ("sample_range_waist" + suffix).c_str(), w.sampleRange);
                    w.sampleStepWaist[i] = loadFloatOrDefault(
                        waistIk, ("sample_step_waist" + suffix).c_str(), w.sampleStep);
                    w.motionWeightWaist[i] = loadFloatOrDefault(
                        waistIk, ("motion_weight_waist" + suffix).c_str(),
                        w.motionWeightWaist[i]);
                    w.zeroWeightWaist[i] = loadFloatOrDefault(
                        waistIk, ("zero_weight_waist" + suffix).c_str(),
                        w.zeroWeightWaist[i]);
                }
                // 唯一联合平滑策略仍要求显式完整参数；缺失或类型错误必须失败关闭。
                try {
                    w.zeroReturnConfirmSec = waistIk["zero_return_confirm_sec"].as<double>();
                    w.smoothMeanWeight = waistIk["smooth_mean_weight"].as<float>();
                    w.smoothDeltaWeight = waistIk["smooth_delta_weight"].as<float>();
                    w.smoothReturnReward = waistIk["smooth_return_reward"].as<float>();
                    w.smoothReturnHysteresis = waistIk["smooth_return_hysteresis"].as<float>();
                    w.smoothRefineSamples = waistIk["smooth_refine_samples"].as<int>();
                    if (!std::isfinite(w.zeroReturnConfirmSec) || w.zeroReturnConfirmSec < 0.0 ||
                        !std::isfinite(w.smoothMeanWeight) || w.smoothMeanWeight < 0.0f ||
                        !std::isfinite(w.smoothDeltaWeight) || w.smoothDeltaWeight < 0.0f ||
                        !std::isfinite(w.smoothReturnReward) || w.smoothReturnReward <= 0.0f ||
                        !std::isfinite(w.smoothReturnHysteresis) || w.smoothReturnHysteresis < 0.0f ||
                        w.smoothReturnHysteresis >= w.smoothReturnReward ||
                        w.smoothRefineSamples < 0 || w.smoothRefineSamples > 3 ||
                        !std::isfinite(w.zeroImproveEpsilon) || w.zeroImproveEpsilon <= 0.0f) {
                        throw std::invalid_argument("invalid joint smoothing parameters");
                    }
                } catch (const std::exception& e) {
                    LOG_ERROR("waist_ik disabled: joint smoothing: %s", e.what());
                    w.enable = false;
                }
                w.reachDeficitEquivalence = loadFloatOrDefault(
                    waistIk, "reach_deficit_equivalence", w.reachDeficitEquivalence);
                w.zeroReturnConfirmFrames = loadIntOrDefault(
                    waistIk, "zero_return_confirm_frames", w.zeroReturnConfirmFrames);
                w.directionHistoryTimeoutSec = loadFloatOrDefault(
                    waistIk, "direction_history_timeout_sec", w.directionHistoryTimeoutSec);
                // 参数非法关闭求解器，由显式 passive 模式的启动检查拒绝运行。
                if (!waistIk["reach_deficit_equivalence"] ||
                    !waistIk["zero_return_confirm_frames"] || !waistIk["direction_history_timeout_sec"] ||
                    !std::isfinite(w.reachDeficitEquivalence) || w.reachDeficitEquivalence < 0.0f ||
                    !std::isfinite(w.directionHistoryTimeoutSec) || w.directionHistoryTimeoutSec <= 0.0 ||
                    w.zeroReturnConfirmFrames < 1) {
                    LOG_ERROR("waist_ik disabled: invalid joint smoothing history parameters");
                    w.enable = false;
                }
                for (int i = 0; i < SIZE_WAIST; ++i) {
                    // NaN 不满足普通大小比较；必须在生成网格和计算代价前拒绝，
                    // 否则非有限步长会进入整数转换，权重则会破坏排序的严格弱序。
                    if (!std::isfinite(w.sampleStepWaist[i]) ||
                        !std::isfinite(w.sampleRangeWaist[i]) ||
                        !std::isfinite(w.motionWeightWaist[i]) ||
                        !std::isfinite(w.zeroWeightWaist[i]) ||
                        w.sampleStepWaist[i] <= 0.0f || w.sampleRangeWaist[i] < 0.0f ||
                        w.motionWeightWaist[i] <= 0.0f || w.zeroWeightWaist[i] < 0.0f) {
                        LOG_ERROR("waist_ik disabled: invalid Waist%d sampling parameters", i + 1);
                        w.enable = false;
                    }
                }
            }
            // Missing section is backward compatible. An enabled gate must be
            // complete and finite; never run with a partially parsed threshold.
            if (const auto gate = waistIk["return_gate"]) {
                try {
                    w.returnGateEnabled = gate["enabled"].as<bool>();
                    if (w.returnGateEnabled) {
                        w.retractWindowFrames = gate["retract_window_frames"].as<int>();
                        w.retractNoiseTolerance = gate["retract_noise_tolerance_m"].as<float>();
                        w.retractMinDistance = gate["retract_min_distance_m"].as<float>();
                        w.retractMaxWaitFrames = gate["retract_max_wait_frames"].as<int>();
                        if (w.retractWindowFrames < 2 ||
                            w.retractMaxWaitFrames < w.retractWindowFrames ||
                            !std::isfinite(w.retractNoiseTolerance) ||
                            !std::isfinite(w.retractMinDistance) ||
                            w.retractNoiseTolerance < 0.0f ||
                            w.retractMinDistance <= w.retractNoiseTolerance) {
                            throw std::invalid_argument("invalid return gate thresholds");
                        }
                    }
                } catch (const std::exception& e) {
                    LOG_ERROR("waist_ik disabled: return_gate: %s", e.what());
                    w.enable = false;
                }
            }
            if (!w.useSlotConfig) {
                LOG_ERROR("waist_ik disabled: legacy non-slot sampling is unsupported; "
                          "migrate to sample_range_waist1/2/3 and sample_step_waist1/2/3 "
                          "with explicit joint smoothing parameters");
                w.enable = false;
            }
            if (waistIk["sample_roll"] || waistIk["zero_weight_roll"] ||
                waistIk["zero_weight_pitch"] || waistIk["zero_weight_yaw"]) {
                LOG_ERROR("waist_ik disabled: legacy roll/pitch/yaw sampling keys are obsolete; "
                          "use general_config joint gates and zero_weight_waist1/2/3");
                w.enable = false;
            }
            if (waistIk["passive_preference"] || waistIk["zero_cost_equivalence"] ||
                waistIk["motion_tie_epsilon"]) {
                LOG_ERROR("waist_ik disabled: passive_preference, zero_cost_equivalence and "
                          "motion_tie_epsilon are obsolete; remove these keys and provide "
                          "the joint smoothing parameters (no legacy strategy mapping)");
                w.enable = false;
            }
            if (legacySampleSwitch) {
                LOG_ERROR("waist_ik disabled: sample_waist1/2/3 are obsolete; "
                          "use general_config.waist1_mode, waist2_enabled, "
                          "waist3_enabled instead");
                w.enable = false;
            }

            // 步长与范围非法会让候选生成退化成空集或死循环，直接拒绝并关闭功能。
            if (w.enable && (w.sampleStep <= 0.0f || w.sampleRange < 0.0f)) {
                LOG_ERROR("waist_ik disabled: sample_step must be > 0 and sample_range >= 0 "
                          "(got step=%.6f range=%.6f)", w.sampleStep, w.sampleRange);
                w.enable = false;
            }
            if (w.enable && w.maxSamplesPerCycle < 0) {
                LOG_ERROR("waist_ik disabled: max_samples_per_cycle must be >= 0 (got %d)",
                          w.maxSamplesPerCycle);
                w.enable = false;
            }
        }

        if (params["chassis_waist_ik"]) {
            const YAML::Node chassisWaist = params["chassis_waist_ik"];
            ChassisWaistIkParams& c = solverParams_.chassisWaistIk;
            // Every load starts in the preferred relative mode. This prevents an earlier legacy
            // absolute configuration from leaking into a later input-centered configuration.
            c.waistPitchUsesAbsoluteRange = false;
            c.baseXRange = loadFloatOrDefault(chassisWaist, "base_x_range_m", c.baseXRange);
            c.baseXStep = loadFloatOrDefault(chassisWaist, "base_x_step_m", c.baseXStep);
            c.baseYRange = loadFloatOrDefault(chassisWaist, "base_y_range_m", c.baseYRange);
            c.baseYStep = loadFloatOrDefault(chassisWaist, "base_y_step_m", c.baseYStep);
            c.baseYawRange = loadFloatOrDefault(chassisWaist, "base_yaw_range_rad", c.baseYawRange);
            c.baseYawStep = loadFloatOrDefault(chassisWaist, "base_yaw_step_rad", c.baseYawStep);
            c.waistHeightRange = loadFloatOrDefault(
                chassisWaist, "waist_height_range_m", c.waistHeightRange);
            c.waistHeightStep = loadFloatOrDefault(
                chassisWaist, "waist_height_step_m", c.waistHeightStep);
            // range_rad is the preferred symmetric, input-centered form. Explicit min/max offsets
            // remain available for asymmetric relative search. The absolute min/max pair is kept
            // only for compatibility with older configurations.
            if (chassisWaist["waist_pitch_range_rad"]) {
                const float range = chassisWaist["waist_pitch_range_rad"].as<float>();
                c.waistPitchMinOffset = -range;
                c.waistPitchMaxOffset = range;
            }
            c.waistPitchMinOffset = loadFloatOrDefault(
                chassisWaist, "waist_pitch_min_offset_rad", c.waistPitchMinOffset);
            c.waistPitchMaxOffset = loadFloatOrDefault(
                chassisWaist, "waist_pitch_max_offset_rad", c.waistPitchMaxOffset);
            const bool hasAbsolutePitchMin = static_cast<bool>(chassisWaist["waist_pitch_min_rad"]);
            const bool hasAbsolutePitchMax = static_cast<bool>(chassisWaist["waist_pitch_max_rad"]);
            if (hasAbsolutePitchMin != hasAbsolutePitchMax) {
                throw std::runtime_error(
                    "waist_pitch_min_rad and waist_pitch_max_rad must be configured together");
            }
            if (hasAbsolutePitchMin) {
                c.waistPitchUsesAbsoluteRange = true;
                c.waistPitchMin = chassisWaist["waist_pitch_min_rad"].as<float>();
                c.waistPitchMax = chassisWaist["waist_pitch_max_rad"].as<float>();
            }
            c.waistPitchStep = loadFloatOrDefault(
                chassisWaist, "waist_pitch_step_rad", c.waistPitchStep);
            c.waistYawRange = loadFloatOrDefault(
                chassisWaist, "waist_yaw_range_rad", c.waistYawRange);
            c.waistYawStep = loadFloatOrDefault(
                chassisWaist, "waist_yaw_step_rad", c.waistYawStep);
            c.maxGeometryCandidates = loadIntOrDefault(
                chassisWaist, "max_geometry_candidates", c.maxGeometryCandidates);
            c.maxIkCandidates = loadIntOrDefault(
                chassisWaist, "max_ik_candidates", c.maxIkCandidates);
            c.baseTranslationWeight = loadFloatOrDefault(
                chassisWaist, "base_translation_weight", c.baseTranslationWeight);
            c.baseYawWeight = loadFloatOrDefault(
                chassisWaist, "base_yaw_weight", c.baseYawWeight);
            c.waistHeightWeight = loadFloatOrDefault(
                chassisWaist, "waist_height_weight", c.waistHeightWeight);
            c.waistPitchWeight = loadFloatOrDefault(
                chassisWaist, "waist_pitch_weight", c.waistPitchWeight);
            c.waistYawWeight = loadFloatOrDefault(
                chassisWaist, "waist_yaw_weight", c.waistYawWeight);
            c.temporalSmoothingAlpha = loadFloatOrDefault(
                chassisWaist, "temporal_smoothing_alpha", c.temporalSmoothingAlpha);

            const bool invalidRange = c.baseXRange < 0.0f || c.baseYRange < 0.0f ||
                c.baseYawRange < 0.0f || c.waistHeightRange < 0.0f ||
                c.waistYawRange < 0.0f ||
                (c.waistPitchUsesAbsoluteRange
                    ? c.waistPitchMin > c.waistPitchMax
                    : (c.waistPitchMinOffset > 0.0f ||
                       c.waistPitchMaxOffset < 0.0f ||
                       c.waistPitchMinOffset > c.waistPitchMaxOffset));
            const bool invalidStep = c.baseXStep <= 0.0f || c.baseYStep <= 0.0f ||
                c.baseYawStep <= 0.0f || c.waistHeightStep <= 0.0f ||
                c.waistPitchStep <= 0.0f || c.waistYawStep <= 0.0f;
            const bool invalidBudget = c.maxGeometryCandidates <= 0 || c.maxIkCandidates <= 0;
            const bool invalidWeight = c.baseTranslationWeight <= 0.0f ||
                c.baseYawWeight <= 0.0f || c.waistHeightWeight <= 0.0f ||
                c.waistPitchWeight <= 0.0f || c.waistYawWeight <= 0.0f;
            const bool invalidSmoothing = c.temporalSmoothingAlpha <= 0.0f ||
                c.temporalSmoothingAlpha > 1.0f;
            if (invalidRange || invalidStep || invalidBudget || invalidWeight || invalidSmoothing) {
                throw std::runtime_error(
                    "invalid solver_params.chassis_waist_ik range, step, budget, weight, or smoothing");
            }
        }

        LOG_INFO("recommendedLeftThetaMin: %.6f", solverParams_.recommendedLeftThetaMin);
        LOG_INFO("recommendedLeftThetaMax: %.6f", solverParams_.recommendedLeftThetaMax);
        LOG_INFO("recommendedRightThetaMin: %.6f", solverParams_.recommendedRightThetaMin);
        LOG_INFO("recommendedRightThetaMax: %.6f", solverParams_.recommendedRightThetaMax);
        LOG_INFO("jointDistanceTieBreakEpsilon: %.6f", solverParams_.jointDistanceTieBreakEpsilon);
        LOG_INFO("shoulderJointWeight: %.6f", solverParams_.shoulderJointWeight);
        LOG_INFO("waistIk.enable: %d", solverParams_.waistIk.enable ? 1 : 0);
        LOG_INFO("waistIk.sampleRange: %.6f", solverParams_.waistIk.sampleRange);
        LOG_INFO("waistIk.sampleStep: %.6f", solverParams_.waistIk.sampleStep);
        LOG_INFO("waistIk.maxSamplesPerCycle: %d", solverParams_.waistIk.maxSamplesPerCycle);
        LOG_INFO("waistIk.zeroTolerance: %.6f", solverParams_.waistIk.zeroTolerance);
        LOG_INFO("waistIk.zeroImproveEpsilon: %.6f", solverParams_.waistIk.zeroImproveEpsilon);
        if (solverParams_.waistIk.useSlotConfig) {
            const auto& w = solverParams_.waistIk;
            LOG_INFO("waistIk joint smoothing: deficit_equivalence_m=%.6f "
                     "zero_confirm_frames=%d history_timeout_sec=%.3f",
                     w.reachDeficitEquivalence,
                     w.zeroReturnConfirmFrames, w.directionHistoryTimeoutSec);
        }
        LOG_INFO("chassisWaistIk.maxGeometryCandidates: %d",
                 solverParams_.chassisWaistIk.maxGeometryCandidates);
        LOG_INFO("chassisWaistIk.maxIkCandidates: %d",
                 solverParams_.chassisWaistIk.maxIkCandidates);
        if (solverParams_.chassisWaistIk.waistPitchUsesAbsoluteRange) {
            LOG_INFO("chassisWaistIk.waistPitch: [%.6f, %.6f]",
                     solverParams_.chassisWaistIk.waistPitchMin,
                     solverParams_.chassisWaistIk.waistPitchMax);
        } else {
            LOG_INFO("chassisWaistIk.waistPitchOffset: [%.6f, %.6f]",
                     solverParams_.chassisWaistIk.waistPitchMinOffset,
                     solverParams_.chassisWaistIk.waistPitchMaxOffset);
        }
        LOG_INFO("chassisWaistIk.temporalSmoothingAlpha: %.6f",
                 solverParams_.chassisWaistIk.temporalSmoothingAlpha);
        LOG_INFO("Solver Params Yaml File Load Finish!");
    } catch (const YAML::Exception& e) {
        // 类型错误不能保留半套可运行配置；不再通过策略名字判断是否需要失败关闭。
        solverParams_.waistIk.enable = false;
        LOG_ERROR("Solver params load failed; waist IK disabled. error: %s", e.what());
    }
    if (pLeftArmKine) pLeftArmKine->solverParams_ = solverParams_;
    if (pRightArmKine) pRightArmKine->solverParams_ = solverParams_;
}


std::pair<bool, bool> WholeBodyKinematic::solveWithThetaSampling(
    const ArmCommandContinuity& continuity,
    Eigen::VectorXf& left, Eigen::VectorXf& right,
    const Eigen::Matrix4f& leftTarget, const Eigen::Matrix4f& rightTarget,
    bool enableLeft, bool enableRight, float height, float pitch, float yaw,
    float& leftSeed, float& rightSeed, float thetaStep,
    WholeBodySolveResult* detail, bool targetsInArmBaseLink)
{
    validateContinuityStep(continuity);
    return solveWithThetaSamplingImpl(continuity, left, right, leftTarget, rightTarget,
        enableLeft, enableRight, height, pitch, yaw, leftSeed, rightSeed, thetaStep,
        detail, targetsInArmBaseLink);
}

std::pair<bool, bool> WholeBodyKinematic::solveWithThetaSamplingImpl(
    const ArmCommandContinuity& continuity,
    Eigen::VectorXf& left_jointCmd,
    Eigen::VectorXf& right_jointCmd,
    const Eigen::Matrix4f& left_BodyTtarget,
    const Eigen::Matrix4f& right_BodyTtarget,
    bool enableLeft,
    bool enableRight,
    float _height,
    float _pitch,
    float _yaw,
    float& leftThetaSeed,
    float& rightThetaSeed,
    float thetaStep,
    WholeBodySolveResult* detail,
    bool targetsInArmBaseLink,
    bool emitDiagnostics
) {
    if (detail != nullptr) {
        *detail = WholeBodySolveResult{};
    }
    const auto validReference = [](const Eigen::VectorXf& reference) {
        return reference.size() == 7 && reference.allFinite();
    };
    // 不可靠输入只拒绝该侧，不能把另一侧的有效目标一并置为失败。
    const bool rejectLeftInput = enableLeft &&
        (!validReference(continuity.reference[0]) || !left_BodyTtarget.allFinite());
    const bool rejectRightInput = enableRight &&
        (!validReference(continuity.reference[1]) || !right_BodyTtarget.allFinite());
    enableLeft = enableLeft && !rejectLeftInput;
    enableRight = enableRight && !rejectRightInput;
    for (const auto& entry : {
             std::make_pair(enableLeft, pLeftArmKine.get()),
             std::make_pair(enableRight, pRightArmKine.get())}) {
        if (entry.first && (!entry.second->trackingTransformValid_ ||
            !std::isfinite(entry.second->approximatePositionWeight) ||
            !std::isfinite(entry.second->approximateOrientationWeight) ||
            entry.second->approximatePositionWeight < 0.0f ||
            entry.second->approximateOrientationWeight < 0.0f ||
            (entry.second->approximatePositionWeight == 0.0f &&
             entry.second->approximateOrientationWeight == 0.0f))) {
            throw std::invalid_argument(
                "continuous tracking requires a valid target transform and finite nonnegative weights");
        }
    }

    const float leftThetaSeedInput = leftThetaSeed;
    const float rightThetaSeedInput = rightThetaSeed;
    set(_height, _pitch, _yaw, leftThetaSeed, rightThetaSeed);

    const Eigen::VectorXf leftJointReference = enableLeft
        ? continuity.reference[0] : left_jointCmd;
    const Eigen::VectorXf rightJointReference = enableRight
        ? continuity.reference[1] : right_jointCmd;
    const float maxJointStep = continuity.maxJointStep;
    // 受限关节的发布值不能靠 2*pi 等价绕过门槛；必须比较实际数值差。
    const auto continuous = [maxJointStep](const Eigen::VectorXf& command,
                                                       const Eigen::VectorXf& reference) {
        return command.size() == reference.size() && command.allFinite() &&
            (command - reference).cwiseAbs().maxCoeff() <= maxJointStep;
    };

    Eigen::Matrix4f left_BodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_BodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
    pWaistKine->forward(_height, _pitch, _yaw, left_BodyTshoulder, right_BodyTshoulder, bodyTwaist);
    pCollisionChecker->setBodyCapsuleFromTransforms(
        bodyTwaist,
        left_BodyTshoulder,
        right_BodyTshoulder);

    const Eigen::Matrix4f left_ShoulderTtarget = targetsInArmBaseLink ?
        armBaseTargetToShoulderTarget(left_BodyTtarget, true) :
        left_BodyTshoulder.inverse() * left_BodyTtarget;
    const Eigen::Matrix4f right_ShoulderTtarget = targetsInArmBaseLink ?
        armBaseTargetToShoulderTarget(right_BodyTtarget, false) :
        right_BodyTshoulder.inverse() * right_BodyTtarget;

    // 复用同一实际到达判据做候选分层和被动回零确认，避免裁剪解被当成
    // 原目标精确解。容差只吸收 FK 数值误差，所有目标使用相同到达判据。
    const auto reached = [](SingleArmKinematic* arm,
                            const Eigen::VectorXf& joint,
                            const Eigen::Matrix4f& goal) {
        Eigen::Matrix4f actual;
        if (!arm->forwardTargetPose(joint, actual)) return false;
        const float elbow = arm->physicalToCanonical(joint)(arm->elbowJointID);
        const float length = std::sqrt(arm->l1 * arm->l1 + arm->l2 * arm->l2 +
            2.0f * arm->l1 * arm->l2 * std::cos(elbow));
        if (length < arm->lengthLower || length > arm->lengthUpper) return false;
        actual = (actual * arm->analyticToTargetPose_).eval();
        const Eigen::Matrix4f target = goal * arm->analyticToTargetPose_;
        return (actual.block<3, 1>(0, 3) - target.block<3, 1>(0, 3)).norm() <= 1e-5f &&
            Eigen::Quaternionf(actual.block<3, 3>(0, 0)).angularDistance(
                Eigen::Quaternionf(target.block<3, 3>(0, 0))) <= 1e-4f;
    };

    std::array<std::vector<IKBranchCandidate>, 2> trackingBranches;
    // 每个 theta 只生成解析分支。限位投影、真实误差、碰撞和距离排序
    // 在下方统一执行，避免先选一个旧近似解再把结果全部覆盖。
    const auto collectBranches = [&](bool enabled, SingleArmKinematic* arm,
                                     const Eigen::Matrix4f& target,
                                     const Eigen::VectorXf& reference, float seed,
                                     std::vector<IKBranchCandidate>& branches) {
        if (!enabled) return;
        CenterExpandGenerator<float> samples(seed - M_PI / 12.0 + 0.01f,
                                            seed + M_PI / 12.0 - 0.01f);
        samples.setStart(seed, thetaStep);
        float theta;
        while (samples.next(theta)) {
            Eigen::VectorXf unused;
            Eigen::Matrix4f elbow, wrist;
            IKSolveDiagnostics diagnostics;
            arm->solve(target, unused, theta, elbow, wrist, &reference,
                       &diagnostics, maxJointStep, &branches);
        }
    };
    collectBranches(enableLeft, pLeftArmKine.get(), left_ShoulderTtarget,
                    leftJointReference, leftThetaSeed, trackingBranches[0]);
    collectBranches(enableRight, pRightArmKine.get(), right_ShoulderTtarget,
                    rightJointReference, rightThetaSeed, trackingBranches[1]);

    bool left_success = !enableLeft;
    bool right_success = !enableRight;
    ExactArmCandidate bestLeftExact;
    ExactArmCandidate bestRightExact;
    bool leftHeld = false;
    bool rightHeld = false;
    bool leftTargetLimited = false;
    bool rightTargetLimited = false;
    // 最终左右组合可能来自不同 theta，逐样本检查不能代表最终指令安全。
    // 保持也必须在本轮腰姿下重新做有限性、限位与胶囊检查，不能默认历史命令安全。
    auto makeSafeSample = [&](SingleArmKinematic* arm,
                              const Eigen::Matrix4f& bodyTshoulder,
                              const Eigen::VectorXf& command,
                              bool enabled, bool isLeft, ArmSampleResult& sample) {
        sample.enabled = enabled;
        if (!enabled) {
            return true;
        }
        if (!validReference(command) || !arm->jointWithinLimit(command) ||
            !populateCollisionSample(*arm, bodyTshoulder, command,
                arm->analyticToTargetPose_, arm->trackingTransformValid_,
                *pCollisionChecker, sample)) {
            return false;
        }
        return singleArmCollisionFree(pCollisionChecker.get(), sample, isLeft);
    };
    ArmSampleResult leftFinal, rightFinal;
    // 每个关节的邻域固定在上一发布值上，优化内部迭代不能累加放宽步长。
    // 全部分支及邻域解先以原控制点误差确认到达/进展，再按加权关节距离
    // 选取；解析和数值候选共享同一套准入约束。
    auto finishArm = [&](bool enabled, bool isLeft, bool& success, bool& held,
                         Eigen::VectorXf& command, const Eigen::VectorXf& real_reference,
                         SingleArmKinematic* arm, const Eigen::Matrix4f& shoulder,
                         ArmSampleResult& sample) {
        if (!enabled) {
            return;
        }
        auto& exact = isLeft ? bestLeftExact : bestRightExact;
        float& seed = isLeft ? leftThetaSeed : rightThetaSeed;
        bool& limited = isLeft ? leftTargetLimited : rightTargetLimited;
        seed = isLeft ? leftThetaSeedInput : rightThetaSeedInput;
        exact.valid = false;
        success = false;
        command = real_reference;
        Eigen::VectorXf reference = real_reference;
        if (!arm->jointWithinLimit(reference)) {
            // Small feedback overshoot may seed a reference outside the command limits.
            // Repair only a local copy, towards the nearest boundary. The original
            // reference remains the step-budget anchor; no multi-frame recovery here.
            Eigen::VectorXf q = arm->physicalToCanonical(reference);
            const int coupled = arm->coupledJoint6WithJoint7 ? arm->wristJointID(2) : -1;
            const auto repair = [&](int joint) {
                float lower, upper;
                arm->getJointBoundsForLimitCheck(q, joint, lower, upper);
                if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper) {
                    return false;
                }
                const float inset = std::min(1e-5f, (upper - lower) * 0.5f);
                if (q(joint) < lower) q(joint) = lower + inset;
                else if (q(joint) > upper) q(joint) = upper - inset;
                return true;
            };
            for (int joint = 0; joint < q.size(); ++joint) {
                if (joint != coupled && !repair(joint)) return;
            }
            // J7 uses the bounds induced by the repaired J6, including zero offsets.
            if (coupled >= 0 && !repair(coupled)) return;
            reference = arm->canonicalToPhysical(q);
            if (!continuous(reference, real_reference) || !arm->jointWithinLimit(reference)) {
                return;
            }
        }
        const Eigen::Matrix4f goal =
            (isLeft ? left_ShoulderTtarget : right_ShoulderTtarget) *
            arm->analyticToTargetPose_;
        const float position_scale = std::sqrt(arm->approximatePositionWeight);
        const float orientation_scale = std::sqrt(arm->approximateOrientationWeight);
        const Eigen::VectorXf canonical_reference = arm->physicalToCanonical(reference);
        // REMOTE_CONTROL 的肩腕球壳含避开完全伸直的裕度。数值跟随不得
        // 绕过它：由二连杆余弦定理将长度范围转为 J4 的弯曲幅度范围。
        // 已有历史（例如 reset home）可能略越界，只允许保持或向内恢复，
        // 不把原本合法的历史指令直接判为无解。轴间平移不属于二连杆长度。
        const float two_pi = 2.0f * static_cast<float>(M_PI);
        const auto bend = [two_pi](float elbow) {
            return std::abs(std::remainder(elbow, two_pi));
        };
        const auto bendFromLength = [arm](float length) {
            const double cosine =
                (static_cast<double>(length) * length -
                 static_cast<double>(arm->l1) * arm->l1 -
                 static_cast<double>(arm->l2) * arm->l2) /
                (2.0 * arm->l1 * arm->l2);
            return static_cast<float>(std::acos(std::clamp(cosine, -1.0, 1.0)));
        };
        const int elbow_joint = arm->elbowJointID;
        const float reference_bend = bend(arm->physicalToCanonical(real_reference)(elbow_joint));
        const float min_bend = std::min(bendFromLength(arm->lengthUpper), reference_bend);
        const float max_bend = std::max(bendFromLength(arm->lengthLower), reference_bend);
        const TrackingResidualFunction residual =
            [&](const Eigen::VectorXf& joint, TrackingResidual& error) {
                Eigen::Matrix4f pose;
                if (!arm->forwardTargetPose(joint, pose) || !pose.allFinite()) {
                    return false;
                }
                pose = (pose * arm->analyticToTargetPose_).eval();
                error.head<3>() = position_scale *
                    (pose.block<3, 1>(0, 3) - goal.block<3, 1>(0, 3));
                const Eigen::AngleAxisf rotation(
                    goal.block<3, 3>(0, 0).transpose() * pose.block<3, 3>(0, 0));
                error.tail<3>() = orientation_scale * rotation.angle() * rotation.axis();
                return error.allFinite();
            };
        const auto safe = [&](const Eigen::VectorXf& joint) {
            ArmSampleResult candidate;
            if (!validReference(joint)) {
                return false;
            }
            const float elbow = bend(arm->physicalToCanonical(joint)(elbow_joint));
            return continuous(joint, reference) && continuous(joint, real_reference) &&
                elbow >= min_bend && elbow <= max_bend &&
                makeSafeSample(arm, shoulder, joint, true, isLeft, candidate);
        };
        // 物理角转 canonical 后再求限位交集，避免重复加安装/零位偏置。
        // 耦合 J7 的边界取决于投影后的 J6，延续现有动态边界替代 YAML 的语义。
        // 留数个 float ULP，避免 q_ref + step 再相减时被舍入到门槛外。
        const float projection_step = maxJointStep * (1.0f - 2e-6f);
        const Eigen::VectorXf real_canonical_reference = arm->physicalToCanonical(real_reference);
        const Eigen::VectorXf step_lower =
            (canonical_reference.array() - projection_step).matrix().cwiseMax(
                (real_canonical_reference.array() - projection_step).matrix());
        const Eigen::VectorXf step_upper =
            (canonical_reference.array() + projection_step).matrix().cwiseMin(
                (real_canonical_reference.array() + projection_step).matrix());
        const TrackingProjection project =
            [&](const Eigen::VectorXf& raw, Eigen::VectorXf& projected) {
                if (!validReference(raw)) {
                    return false;
                }
                Eigen::VectorXf q = arm->physicalToCanonical(raw);
                const int coupled = arm->coupledJoint6WithJoint7 ? arm->wristJointID(2) : -1;
                for (int joint = 0; joint < q.size(); ++joint) {
                    if (joint == coupled) {
                        continue;
                    }
                    const float lower = std::max(arm->canonicalJointLowerBound(joint),
                        step_lower(joint));
                    const float upper = std::min(arm->canonicalJointUpperBound(joint),
                        step_upper(joint));
                    if (lower > upper) {
                        return false;
                    }
                    q(joint) = std::clamp(q(joint), lower, upper);
                }
                // 球壳在 J4 上对应 +/- 两个弯曲区间；保留等价周期表示，
                // 取与提议值最近且仍位于物理限位/发布邻域的区间。
                const float elbow_lower = std::max(arm->canonicalJointLowerBound(elbow_joint),
                    step_lower(elbow_joint));
                const float elbow_upper = std::min(arm->canonicalJointUpperBound(elbow_joint),
                    step_upper(elbow_joint));
                float best_elbow = canonical_reference(elbow_joint);
                float elbow_distance = std::numeric_limits<float>::infinity();
                const int reference_turn = static_cast<int>(
                    std::round(canonical_reference(elbow_joint) / two_pi));
                for (int turn = reference_turn - 1; turn <= reference_turn + 1; ++turn) {
                    for (float sign : {-1.0f, 1.0f}) {
                        const float a = sign * min_bend + turn * two_pi;
                        const float b = sign * max_bend + turn * two_pi;
                        const float lower = std::max(elbow_lower, std::min(a, b));
                        const float upper = std::min(elbow_upper, std::max(a, b));
                        if (lower <= upper) {
                            const float value = std::clamp(q(elbow_joint), lower, upper);
                            const float distance = std::abs(value - q(elbow_joint));
                            if (distance < elbow_distance) {
                                elbow_distance = distance;
                                best_elbow = value;
                            }
                        }
                    }
                }
                if (!std::isfinite(elbow_distance)) {
                    return false;
                }
                q(elbow_joint) = best_elbow;
                if (coupled >= 0) {
                    const int wrist6 = arm->wristJointID(1);
                    const float proposed6 = q(wrist6);
                    bool feasible = false;
                    // J6 变化过大可能令 J7 的两个区间无交集；缩回到参考
                    // J6（最后一次明确取参考）后重算，不能误判整个邻域为空。
                    for (int trial = 0; trial <= 8; ++trial) {
                        const float fraction = trial == 8 ? 0.0f : std::ldexp(1.0f, -trial);
                        q(wrist6) = canonical_reference(wrist6) +
                            fraction * (proposed6 - canonical_reference(wrist6));
                        float lower, upper;
                        arm->getJointBoundsForLimitCheck(q, coupled, lower, upper);
                        lower = std::max(lower, step_lower(coupled));
                        upper = std::min(upper, step_upper(coupled));
                        if (lower <= upper) {
                            q(coupled) = std::clamp(q(coupled), lower, upper);
                            feasible = true;
                            break;
                        }
                    }
                    if (!feasible) {
                        return false;
                    }
                }
                projected = arm->canonicalToPhysical(q);
                // 转换的 float 舍入不能越过发布步长；随后再验耦合限位。
                projected = projected.cwiseMax((reference.array() - projection_step).matrix())
                    .cwiseMin((reference.array() + projection_step).matrix());
                return continuous(projected, reference) && continuous(projected, real_reference) &&
                    arm->jointWithinLimit(projected);
            };
        // 先生成本阶段完整候选集合，再按最小加权关节距离锚定容差带。
        // 未到达的保持不能参与距离竞争，否则零距离会压过全部有用的推进。
        struct TrackingCandidate {
            Eigen::VectorXf joint;
            float cost = 0.0f;
            float distance = 0.0f;
            bool targetReached = false;
            const IKBranchCandidate* exactBranch = nullptr;
        };
        std::vector<TrackingCandidate> candidates;
        TrackingResidual reference_error;
        const float reference_cost = residual(reference, reference_error)
            ? reference_error.squaredNorm() : std::numeric_limits<float>::infinity();
        const bool reference_safe = safe(reference);
        const float improvement = std::max(1e-11f, reference_cost * 1e-7f);
        Eigen::VectorXf analytic_start = reference;
        float start_cost = reference_safe ? reference_cost
            : std::numeric_limits<float>::infinity();
        const auto consider = [&](const Eigen::VectorXf& candidate,
                                  const IKBranchCandidate* branch) {
            TrackingResidual error;
            if (!residual(candidate, error)) {
                return;
            }
            const float cost = error.squaredNorm();
            const bool target_reached = reached(arm, candidate,
                isLeft ? left_ShoulderTtarget : right_ShoulderTtarget);
            // 已到达的原始解析解无需继续严格改善；否则静止目标也会误入
            // 数值兜底。投影/数值及未到达目标的候选仍须提供实际进展。
            if (!(branch != nullptr && target_reached) &&
                (!(cost < reference_cost - improvement) ||
                 (candidate.array() == reference.array()).all())) {
                return;
            }
            if (!safe(candidate)) return;
            const float distance = computeJointDistance(solverParams_, candidate, reference);
            if (!std::isfinite(distance)) return;
            candidates.push_back({candidate, cost, distance, target_reached, branch});
            // 兜底阶段的第二个起点取误差最低的投影解；不能让距离
            // 排序提前删掉一个有价值的搜索方向。
            if (cost < start_cost) {
                analytic_start = candidate;
                start_cost = cost;
            }
        };
        // 解析优先按每条手臂执行：完整收集原始解析分支后，只有没有
        // 可用解析解才投影和优化；投影结果不能冒充原始解析候选。
        for (const auto& branch : trackingBranches[isLeft ? 0 : 1]) {
            consider(branch.jointCmd, &branch);
        }
        if (candidates.empty()) {
            for (const auto& branch : trackingBranches[isLeft ? 0 : 1]) {
                Eigen::VectorXf projected;
                if (project(branch.jointCmd, projected)) {
                    consider(projected, nullptr);
                }
            }
            // 两个起点保留上一指令与解析邻域的不同改善方向；必须在
            // 第一次优化前保存第二起点，避免优化结果反过来改变它。
            const Eigen::VectorXf second_start = analytic_start;
            consider(refineTrackingCandidate(reference, residual, project, safe), nullptr);
            if ((second_start - reference).cwiseAbs().maxCoeff() > 1e-6f) {
                consider(refineTrackingCandidate(second_start, residual, project, safe), nullptr);
            }
        }
        // 保留原 IK 的到达优先层级；近似小步不能挤掉已经可到达的解。
        // 同层级的容差带必须锚定全体最小距离，不能逐对比较累积放宽。
        const bool has_reached = std::any_of(candidates.begin(), candidates.end(),
            [](const TrackingCandidate& candidate) { return candidate.targetReached; });
        float minimum_distance = std::numeric_limits<float>::infinity();
        for (const auto& candidate : candidates) {
            if (!has_reached || candidate.targetReached) {
                minimum_distance = std::min(minimum_distance, candidate.distance);
            }
        }
        const TrackingCandidate* selected = nullptr;
        for (const auto& candidate : candidates) {
            if ((has_reached && !candidate.targetReached) ||
                candidate.distance > minimum_distance + solverParams_.jointDistanceTieBreakEpsilon) {
                continue;
            }
            const float epsilon = std::max(1e-11f, candidate.cost * 1e-7f);
            if (selected == nullptr || candidate.cost < selected->cost - epsilon ||
                (std::abs(candidate.cost - selected->cost) <= epsilon &&
                 candidate.distance < selected->distance)) {
                selected = &candidate;
            }
        }
        command = selected != nullptr ? selected->joint : reference;
        const IKBranchCandidate* selected_exact = selected != nullptr
            ? selected->exactBranch : nullptr;
        success = (selected != nullptr ||
            (reference_safe && std::isfinite(reference_cost))) &&
            continuous(command, real_reference) &&
            makeSafeSample(arm, shoulder, command, true, isLeft, sample);
        held = success && selected_exact == nullptr &&
            (command.array() == real_reference.array()).all();
        limited = success && !held && selected_exact == nullptr;
        if (success && !held && selected_exact != nullptr) {
            exact.valid = true;
            exact.theta = selected_exact->theta;
            exact.reachClamped = selected_exact->reachClamped;
            seed = exact.theta;
        }
    };
    finishArm(enableLeft, true, left_success, leftHeld, left_jointCmd,
              leftJointReference, pLeftArmKine.get(), left_BodyTshoulder, leftFinal);
    finishArm(enableRight, false, right_success, rightHeld, right_jointCmd,
              rightJointReference, pRightArmKine.get(), right_BodyTshoulder, rightFinal);
    if (enableLeft && enableRight && left_success && right_success &&
        !pairCollisionFree(pCollisionChecker.get(), leftFinal, rightFinal)) {
        // 两侧各自最好不保证组合可行。先比较安全的单侧推进组合，
        // 避免一侧冲突就过早停住双臂；预算内不穷举全部分支的笛卡尔积。
        ArmSampleResult leftPrevious, rightPrevious;
        const bool left_safe = makeSafeSample(pLeftArmKine.get(), left_BodyTshoulder,
            leftJointReference, true, true, leftPrevious);
        const bool right_safe = makeSafeSample(pRightArmKine.get(), right_BodyTshoulder,
            rightJointReference, true, false, rightPrevious);
        const bool left_only = right_safe &&
            pairCollisionFree(pCollisionChecker.get(), leftFinal, rightPrevious);
        const bool right_only = left_safe &&
            pairCollisionFree(pCollisionChecker.get(), leftPrevious, rightFinal);
        const auto gain = [](SingleArmKinematic* arm,
                             const Eigen::VectorXf& before,
                             const Eigen::VectorXf& after,
                             const Eigen::Matrix4f& analytic_goal) {
            const Eigen::Matrix4f goal = analytic_goal * arm->analyticToTargetPose_;
            const auto cost = [&](const Eigen::VectorXf& q) {
                Eigen::Matrix4f pose;
                if (!arm->forwardTargetPose(q, pose)) {
                    return std::numeric_limits<float>::infinity();
                }
                pose = (pose * arm->analyticToTargetPose_).eval();
                const float angle = Eigen::AngleAxisf(
                    goal.block<3, 3>(0, 0).transpose() * pose.block<3, 3>(0, 0)).angle();
                return arm->approximatePositionWeight *
                    (pose.block<3, 1>(0, 3) - goal.block<3, 1>(0, 3)).squaredNorm() +
                    arm->approximateOrientationWeight * angle * angle;
            };
            return cost(before) - cost(after);
        };
        // 两个单侧推进组合也遵循相同距离偏好；只有距离在容差内，
        // 才按总任务误差的改善量决胜，避免碰撞回退绕过肩部权重。
        const float left_distance = computeJointDistance(solverParams_, left_jointCmd, leftJointReference);
        const float right_distance = computeJointDistance(solverParams_, right_jointCmd, rightJointReference);
        if (left_only && (!right_only || isDistanceBetter(solverParams_, left_distance, right_distance) ||
            (isDistanceTied(solverParams_, left_distance, right_distance) &&
             gain(pLeftArmKine.get(), leftJointReference, left_jointCmd, left_ShoulderTtarget) >=
             gain(pRightArmKine.get(), rightJointReference, right_jointCmd, right_ShoulderTtarget)))) {
            right_jointCmd = rightJointReference;
            rightFinal = rightPrevious;
            rightHeld = true;
            rightTargetLimited = false;
        } else if (right_only) {
            left_jointCmd = leftJointReference;
            leftFinal = leftPrevious;
            leftHeld = true;
            leftTargetLimited = false;
        } else {
            const bool canHold = left_safe && right_safe &&
                pairCollisionFree(pCollisionChecker.get(), leftPrevious, rightPrevious);
            left_jointCmd = leftJointReference;
            right_jointCmd = rightJointReference;
            left_success = right_success = canHold;
            leftHeld = rightHeld = canHold;
            leftTargetLimited = rightTargetLimited = false;
        }
    }
    // 被拒绝或保持的候选不得推进下一轮窗口，也不能标成精确到达。
    if (enableLeft && (leftHeld || !left_success)) {
        bestLeftExact.valid = false;
        leftThetaSeed = leftThetaSeedInput;
    }
    if (enableRight && (rightHeld || !right_success)) {
        bestRightExact.valid = false;
        rightThetaSeed = rightThetaSeedInput;
    }
    if (leftTargetLimited) {
        bestLeftExact.valid = false;
    }
    if (rightTargetLimited) {
        bestRightExact.valid = false;
    }


    if (rejectLeftInput) {
        left_success = false;
    }
    if (rejectRightInput) {
        right_success = false;
    }

    // 回传最终组合的状态；未启用侧不报告精确或到达。
    if (detail != nullptr) {
        detail->leftSuccess = left_success;
        detail->rightSuccess = right_success;
        detail->leftHeld = leftHeld;
        detail->rightHeld = rightHeld;
        detail->leftTargetLimited = leftTargetLimited;
        detail->rightTargetLimited = rightTargetLimited;
        detail->leftExact = enableLeft && bestLeftExact.valid;
        detail->rightExact = enableRight && bestRightExact.valid;
        detail->leftReachClamped = enableLeft && bestLeftExact.valid && bestLeftExact.reachClamped;
        detail->rightReachClamped = enableRight && bestRightExact.valid && bestRightExact.reachClamped;
        detail->leftTargetReached = enableLeft && left_success &&
            reached(pLeftArmKine.get(), left_jointCmd, left_ShoulderTtarget);
        detail->rightTargetReached = enableRight && right_success &&
            reached(pRightArmKine.get(), right_jointCmd, right_ShoulderTtarget);
    }

    // Keep direct topic-driven tracking inside the preferred mirrored branch.
    // Theta is periodic: project equivalent values such as 2*pi-epsilon back to
    // the near-zero side before clamping, otherwise the next seed may jump to
    // the far end of the preferred branch.
    leftThetaSeed = projectEquivalentAngleToRange(
        leftThetaSeed,
        solverParams_.recommendedLeftThetaMin,
        solverParams_.recommendedLeftThetaMax);
    rightThetaSeed = projectEquivalentAngleToRange(
        rightThetaSeed,
        solverParams_.recommendedRightThetaMin,
        solverParams_.recommendedRightThetaMax);

    // 试解只关闭日志，不改变候选生成、判断或排序。
    if (emitDiagnostics) {
        static thread_local std::chrono::steady_clock::time_point lastLog;
        static thread_local std::string lastKey;
        if (shouldLogDiagnostic(lastLog, lastKey, "continuous", std::chrono::milliseconds(500))) {
            LOG_INFO("[IK_DIAG] left_success=%d right_success=%d left_exact=%d right_exact=%d "
                     "left_held=%d right_held=%d left_limited=%d right_limited=%d "
                     "left_branches=%zu right_branches=%zu left_seed=%.6f right_seed=%.6f",
                     left_success, right_success, bestLeftExact.valid, bestRightExact.valid,
                     leftHeld, rightHeld, leftTargetLimited, rightTargetLimited,
                     trackingBranches[0].size(), trackingBranches[1].size(), leftThetaSeed, rightThetaSeed);
        }
    }

    set(_height, _pitch, _yaw, leftThetaSeed, rightThetaSeed);
    return {left_success, right_success};
}

namespace {

// 候选始终按 Waist1/2/3 槽位保存，与物理轴名解耦。
// cost 是相对吸引目标的加权 L2 距离，deficit 是可达欠缺量（米）。
struct WaistCandidate {
    float waist1 = 0.0f;
    float waist2 = 0.0f;
    float waist3 = 0.0f;
    float cost = 0.0f;
    float deficit = 0.0f;
    float movement = 0.0f;
    int reverseAxes = 0;
    float smoothCost = std::numeric_limits<float>::infinity();
};

// 用于粗搜索和联合评分同分时的确定性裁决：少反向、少运动、少吸引代价。
// 回零时关闭反向惩罚；返回 a 是否优于 b，不修改候选或发布历史。
// epsilon 只用于集合筛选，不能写进 sort 比较器，否则会破坏严格弱序。
bool preferWaistMotionCandidate(
    const WaistCandidate& a, const WaistCandidate& b,
    bool penalizeReversal = true)
{
    if (penalizeReversal && a.reverseAxes != b.reverseAxes) {
        return a.reverseAxes < b.reverseAxes;
    }
    if (a.movement != b.movement) {
        return a.movement < b.movement;
    }
    if (a.cost != b.cost) {
        return a.cost < b.cost;
    }
    // 固定槽位序用于完全平局时的确定性，不依赖 std::sort 对等价元素的排列。
    if (a.waist1 != b.waist1) {
        return a.waist1 < b.waist1;
    }
    if (a.waist2 != b.waist2) {
        return a.waist2 < b.waist2;
    }
    return a.waist3 < b.waist3;
}

// 参数是相对各轴吸引目标的误差，允许角轴非零目标及独立升降目标。
// 1e-6 rad（角轴）或 m（升降）只吸收 float 残差，不是速度限制。
bool isMonotonicWaistReturn(float center, float candidate)
{
    constexpr float ZERO_ROUNDOFF = 1e-6f;
    return candidate >= std::min(0.0f, center) - ZERO_ROUNDOFF &&
        candidate <= std::max(0.0f, center) + ZERO_ROUNDOFF;
}

// 固定步长可能跨过零（例如 0.015 配 0.02 rad），故在原窗口内补一个零点。
// center 是相对吸引目标的误差，升降单位 m、角轴单位 rad。
// 仅给已使能且参与吸引的关节调用，限位仍由统一候选筛选负责。
void appendWaistZeroOffset(
    std::vector<float>& offsets, float center, float range)
{
    const float offset = -center;
    if (std::fabs(offset) <= range &&
        std::find(offsets.begin(), offsets.end(), offset) == offsets.end()) {
        offsets.push_back(offset);
    }
}

// 单臂可达欠缺量（米）：目标离 J2 轴距离超出 [lengthLower, lengthUpper] 的部分。
//
// 共点肩轴时这是 SingleArmKinematic::solve() 可达裁剪判据的逐位复刻。非共点肩轴
// 时 J2 原点为 Rz(q1)*d12，本函数解析计算 q1 绕 Z 轴一周形成的距离区间；返回 0 表示
// 至少存在一个不会触发径向裁剪的 J1，正式 solve 再施加 theta、限位与碰撞约束。
//
// 为什么单独算：判断一个腰部采样点行不行，原本只能跑完整 IK（最多 22 次 solve），
// 且答案是二值的。本函数只需 1 次求逆 + 1 次取模，便宜两三个数量级，而且给出的是
// 连续量——腰部因此有了可下降的梯度，而非只能在「行/不行」之间瞎试。
//
// 约束：与 solve() 的判据必须保持一致，两处漂移会让整套搜索建立在错误前提上。
// 由测试 checkAnalyticDeficitMatchesSolverFlag 锁定。
//
// lengthLower/lengthUpper 由调用方从对应手臂读取——它们是 SingleArmKinematic 的
// private 成员，friend 关系授予的是 WholeBodyKinematic 这个类，不含本自由函数。
// radialMargin 非空时额外写入有符号径向余量，仅供日志，不能替代返回的欠缺判据。
float armReachDeficit(
    float lengthLower,
    float lengthUpper,
    const Eigen::Vector3f& shoulderInterAxisTranslation,
    const Eigen::Matrix4f& bodyTshoulder,
    const Eigen::Matrix4f& bodyTtarget,
    float* radialMargin = nullptr)
{
    const Eigen::Matrix4f shoulderTtarget = bodyTshoulder.inverse() * bodyTtarget;
    const Eigen::Vector3f target = shoulderTtarget.block<3, 1>(0, 3);
    if (shoulderInterAxisTranslation.isZero(0.0f)) {
        const float targetNorm = target.norm();
        if (radialMargin != nullptr) {
            *radialMargin = std::min(lengthUpper - targetNorm, targetNorm - lengthLower);
        }
        if (targetNorm > lengthUpper) {
            return targetNorm - lengthUpper;
        }
        if (targetNorm < lengthLower) {
            return lengthLower - targetNorm;
        }
        return 0.0f;
    }

    // J1 可绕 Z 轴旋转，因此目标到 J2 轴的距离是一个连续区间。Phase A 只判断是否
    // 存在不触发径向裁剪的 J1；正式 solve 仍负责 theta、限位和碰撞约束。
    const float targetRadius = target.head<2>().norm();
    const float offsetRadius = shoulderInterAxisTranslation.head<2>().norm();
    const float zDelta = target.z() - shoulderInterAxisTranslation.z();
    const float minNorm = std::hypot(targetRadius - offsetRadius, zDelta);
    const float maxNorm = std::hypot(targetRadius + offsetRadius, zDelta);
    // 非共点肩轴这里只给乐观的径向余量，不代表限位/碰撞后的真实可行余量。
    if (radialMargin != nullptr) {
        *radialMargin = std::min(lengthUpper - minNorm, maxNorm - lengthLower);
    }
    if (minNorm > lengthUpper) {
        return minNorm - lengthUpper;
    }
    if (maxNorm < lengthLower) {
        return lengthLower - maxNorm;
    }
    return 0.0f;
}

// 生成一维偏移序列 {0, ±step, ±2step, ...}，绝对值不超过 range。
// 用整数倍累乘而非浮点累加，避免步长累积误差导致边界样本时有时无。
std::vector<float> waistOffsetList(float range, float step)
{
    std::vector<float> offsets;
    offsets.push_back(0.0f);
    if (step <= 0.0f || range <= 0.0f) {
        return offsets;
    }
    const int count = static_cast<int>(range / step + 1e-6f);
    for (int i = 1; i <= count; ++i) {
        const float value = static_cast<float>(i) * step;
        offsets.push_back(value);
        offsets.push_back(-value);
    }
    return offsets;
}

// 生成包含中心 0 的单向/非对称偏移序列。minOffset <= 0 <= maxOffset；正方向先加入，
// 最终候选仍会按运动代价排序，因此这里的插入顺序不影响选择结果。
std::vector<float> boundedOffsetList(float minOffset, float maxOffset, float step)
{
    std::vector<float> offsets{0.0f};
    if (step <= 0.0f) {
        return offsets;
    }
    const int positiveCount = static_cast<int>(maxOffset / step + 1e-6f);
    for (int i = 1; i <= positiveCount; ++i) {
        offsets.push_back(static_cast<float>(i) * step);
    }
    const int negativeCount = static_cast<int>(-minOffset / step + 1e-6f);
    for (int i = 1; i <= negativeCount; ++i) {
        offsets.push_back(-static_cast<float>(i) * step);
    }
    return offsets;
}

// 被动腰部 IK 诊断。每次 solveWithWaistSampling 调用只汇总输出一次，绝不在候选
// 循环内打日志（AGENTS.md：诊断只能观察，且不得按样本刷屏）。
// 限流沿用 shouldLogDiagnostic：key 变化时立即输出，否则按间隔节流。
void logWaistIkDiagnostics(const WaistIkResult& result)
{
    static thread_local std::chrono::steady_clock::time_point lastSuccess;
    static thread_local std::chrono::steady_clock::time_point lastFailure;
    static thread_local std::string lastSuccessKey;
    static thread_local std::string lastFailureKey;

    if (result.solved) {
        lastFailure = {};
        lastFailureKey.clear();
        // reach_limited 与 approx_fallback 都是「没解出精确解」，但根因完全不同：
        // 前者是手几何上够不到（腰部正在朝够得到的方向倾，deficit 应逐周期下降），
        // 后者是够得到但关节限位/碰撞挡住。分开报，否则排查时无从判断腰部在干什么。
        const std::string key = result.exact
            ? (result.zeroReturnPending ? "zero_return_pending" :
                (result.waistMoved ?
                    (result.smoothSelection ?
                        (result.centerExact ? "zero_return" : "reach_recovery") :
                        "exact_moved") : "exact_center"))
            : (result.reachDeficit > 0.0f ? "reach_limited" : "approx_fallback");
        if (shouldLogDiagnostic(
                lastSuccess, lastSuccessKey, key, std::chrono::milliseconds(500))) {
            LOG_INFO("[WAIST_IK][%s] waist1=%.6f waist2=%.6f waist3=%.6f "
                     "zero_cost=%.6f movement_cost=%.6f "
                     "reach_deficit=%.6f center_deficit=%.6f "
                     "probed=%d candidates=%d budget_exhausted=%d approx_error=%.6f "
                     "recovery_orientation_error=%.6f "
                     "center_exact=%d reverse_axes=%d best_exact_zero=%.6f "
                     "verified_exact=%d verified_nonreversing=%d radial_margin=%.6f "
                     "joint_smooth=%d smooth_cost=%.6f center_smooth_cost=%.6f refined=%d "
                     "return_gate=%d gate_allowed=%d gate_retract=%d gate_geometry=%d "
                     "retract_frames=%d/%d",
                     key.c_str(), result.waist1, result.waist2, result.waist3,
                     result.zeroCost, result.movementCost,
                     result.reachDeficit, result.centerReachDeficit,
                     result.evaluatedSamples, result.totalCandidates,
                     result.budgetExhausted ? 1 : 0, result.combinedApproximateError,
                     result.recoveryOrientationError,
                     result.centerExact ? 1 : 0,
                     result.reverseAxes, result.bestExactZeroCost,
                     result.exactCandidateCount, result.nonReversingExactCandidateCount,
                     result.radialMargin, result.smoothSelection, result.smoothCost,
                     result.centerSmoothCost, result.refinementSamples,
                     result.returnGateEnabled, result.returnGateAllowed,
                     result.returnGateRetracting, result.returnGateGeometry,
                     result.retractFrames[0], result.retractFrames[1]);
        }
        return;
    }

    lastSuccess = {};
    lastSuccessKey.clear();
    const std::string failureKey = "no_exact_no_approx";
    if (shouldLogDiagnostic(
            lastFailure, lastFailureKey, failureKey, std::chrono::seconds(1))) {
        LOG_WARN("[WAIST_IK][%s] hold waist1=%.6f waist2=%.6f waist3=%.6f "
                 "zero_cost=%.6f movement_cost=%.6f "
                 "reach_deficit=%.6f probed=%d candidates=%d budget_exhausted=%d",
                 failureKey.c_str(), result.waist1, result.waist2, result.waist3,
                 result.zeroCost, result.movementCost,
                 result.reachDeficit, result.evaluatedSamples, result.totalCandidates,
                 result.budgetExhausted ? 1 : 0);
    }
}

}  // namespace

bool WholeBodyKinematic::waistIkEnabled() const
{
    return solverParams_.waistIk.enable;
}

bool WholeBodyKinematic::waistReturnGateEnabled() const
{
    return solverParams_.waistIk.returnGateEnabled;
}

void WaistReturnGateHistory::reset()
{
    wrists_ = {};
    continuous_frames_ = {};
    has_target_ = false;
    pending_evaluation_ = false;
    retracting_ = false;
}

void WaistReturnGateHistory::beginTarget(
    const std::array<bool, 2>& operator_arms,
    const std::array<bool, 2>& interrupted,
    std::chrono::steady_clock::time_point received_at,
    const std::array<Eigen::Vector3f, 2>& wrists, double timeout_sec)
{
    const auto& w = params_;
    if (!w.returnGateEnabled) return;
    if (has_target_ && (received_at < received_at_ ||
        std::chrono::duration<double>(received_at - received_at_).count() > timeout_sec)) {
        reset();
    }
    for (int side = 0; side < 2; ++side) {
        if (interrupted[side] || !operator_arms[side] || !wrists[side].allFinite()) {
            wrists_[side].clear();
            continuous_frames_[side] = 0;
        }
        if (operator_arms[side] && wrists[side].allFinite()) {
            wrists_[side].push_back(wrists[side]);
            while (wrists_[side].size() > static_cast<std::size_t>(w.retractWindowFrames)) {
                wrists_[side].pop_front();
            }
        }
    }
    received_at_ = received_at;
    has_target_ = true;
    pending_evaluation_ = true;
}

bool WaistReturnGateHistory::evaluate(
    const std::array<Eigen::Vector3f, 2>& shoulders)
{
    const auto& w = params_;
    if (!w.returnGateEnabled) return false;
    if (!pending_evaluation_) return retracting_;
    pending_evaluation_ = false;
    retracting_ = false;
    for (int side = 0; side < 2; ++side) {
        const auto& points = wrists_[side];
        bool trend = points.size() == static_cast<std::size_t>(w.retractWindowFrames) &&
            shoulders[side].allFinite();
        float net = 0.0f;
        if (trend) {
            const float first = (points.front() - shoulders[side]).norm();
            float previous = first;
            for (const auto& point : points) {
                const float distance = (point - shoulders[side]).norm();
                trend = trend && distance - previous <= w.retractNoiseTolerance;
                previous = distance;
            }
            net = first - previous;
            // Static/noise-only windows cannot earn the slow-withdrawal credit.
            trend = trend && net > w.retractNoiseTolerance;
        }
        if (!trend) {
            continuous_frames_[side] = 0;
        } else {
            if (continuous_frames_[side] == 0) {
                continuous_frames_[side] = w.retractWindowFrames;
            } else if (continuous_frames_[side] < w.retractMaxWaitFrames) {
                ++continuous_frames_[side];
            }
            retracting_ = retracting_ || net >= w.retractMinDistance ||
                continuous_frames_[side] >= w.retractMaxWaitFrames;
        }
    }
    return retracting_;
}

double WholeBodyKinematic::waistSelectionHistoryTimeoutSec() const
{
    return solverParams_.waistIk.directionHistoryTimeoutSec;
}

void WaistSelectionHistory::reset()
{
    direction = {};
    exactCenterFrames = 0;
    operator_arms_ = {};
    last_target_time_ = {};
    has_target_ = false;
    has_stable_since_ = false;
    stable_since_ = {};
    published_time_ = {};
    has_published_time_ = false;
    published_interval_ = 0.0;
    delta_ = {};
    delta_mask_ = {};
}

double WaistSelectionHistory::stableDuration() const
{
    return has_target_ && has_stable_since_
        ? std::chrono::duration<double>(last_target_time_ - stable_since_).count() : 0.0;
}

std::array<float, 17> WaistSelectionHistory::predictedDelta() const
{
    std::array<float, 17> predicted{};
    if (has_target_ && has_published_time_ && published_interval_ > 0.0) {
        const double dt = std::chrono::duration<double>(last_target_time_ - published_time_).count();
        if (dt > 0.0) {
            for (std::size_t i = 0; i < predicted.size(); ++i) {
                predicted[i] = delta_[i] * static_cast<float>(dt / published_interval_);
            }
        }
    }
    return predicted;
}

void WaistSelectionHistory::beginTarget(
    const std::array<bool, 2>& operator_arms,
    std::chrono::steady_clock::time_point now, double timeout_sec)
{
    // 一帧没有运动不等于操作会话结束。仅使能变化或真正的消息间断失效历史。
    if (has_target_ && (operator_arms != operator_arms_ ||
        now < last_target_time_ ||
        std::chrono::duration<double>(now - last_target_time_).count() >
            timeout_sec)) {
        reset();
    }
    operator_arms_ = operator_arms;
    last_target_time_ = now;
    has_target_ = true;
}

void WaistSelectionHistory::recordPublished(
    const std::array<float, 3>& previous,
    const std::array<float, 3>& published,
    const WaistIkResult& result, bool frozen)
{
    // 仅提交真正发布的状态。冻结丢弃全部试解记忆；正常保持则保留最近非零方向。
    if (frozen || !result.smoothSelection) {
        reset();
        return;
    }
    // 比现有升降/角度网格小三个数量级以上，只屏蔽 float 运算残差。
    constexpr std::array<float, 3> DIRECTION_EPSILON = {1e-7f, 1e-6f, 1e-6f};
    for (std::size_t i = 0; i < direction.size(); ++i) {
        const float delta = published[i] - previous[i];
        if (std::fabs(delta) > DIRECTION_EPSILON[i]) {
            direction[i] = delta > 0.0f ? 1 : -1;
        }
    }
    if (result.smoothSelection && has_target_) {
        published_interval_ = has_published_time_
            ? std::chrono::duration<double>(last_target_time_ - published_time_).count() : 0.0;
        delta_ = result.smoothDelta;
        delta_mask_ = result.smoothMask;
        if (published_interval_ <= 0.0) {
            delta_mask_ = {};
        }
        published_time_ = last_target_time_;
        has_published_time_ = true;
    }
    if (!result.centerExact || !result.exact) {
        exactCenterFrames = 0;
        has_stable_since_ = false;
    } else if (exactCenterFrames < std::numeric_limits<int>::max()) {
        ++exactCenterFrames;
        if (!has_stable_since_ && has_target_) {
            stable_since_ = last_target_time_;
            has_stable_since_ = true;
        }
    }
}

std::pair<bool, bool> WholeBodyKinematic::solveWithWaistSampling(
    const ArmCommandContinuity& continuity,
    Eigen::VectorXf& left_jointCmd,
    Eigen::VectorXf& right_jointCmd,
    const Eigen::Matrix4f& left_BodyTtarget,
    const Eigen::Matrix4f& right_BodyTtarget,
    bool enableLeft,
    bool enableRight,
    float centerRoll,
    float centerPitch,
    float centerYaw,
    float& leftThetaSeed,
    float& rightThetaSeed,
    float thetaStep,
    WaistIkResult& waistResult,
    const std::array<bool, SIZE_WAIST>* jointEnabled,
    const WaistSelectionHistory* selectionHistory,
    float resetHeight,
    const std::array<float, SIZE_WAIST>* attractionTarget,
    WaistReturnGateHistory* returnGateHistory
) {
    validateContinuityStep(continuity);
    const WaistIkParams& w = solverParams_.waistIk;
    // 非槽位配置没有完整的逐轴语义，不能暗中回退到旧策略。
    if (!w.useSlotConfig) {
        throw std::invalid_argument("passive waist IK requires slot sampling configuration");
    }
    if (selectionHistory == nullptr) {
        throw std::invalid_argument(
            "joint smoothing requires caller-owned WaistSelectionHistory");
    }
    const bool rotationWaist = pWaistKine->waistType == WaistType::kRotation;
    // 调用方根据逐轴模式构造采样许可；未传入时三轴均可采样。
    const std::array<bool, SIZE_WAIST> sampleEnabled = jointEnabled != nullptr
        ? *jointEnabled : std::array<bool, SIZE_WAIST>{true, true, true};
    // 关闭的升降轴不应给回归评分留下不可消除的常量，否则角轴容差也会失效。
    // 零权重完全忽略 resetHeight，保持已有槽位配置的吸引语义。
    const bool attractHeight = !rotationWaist &&
        sampleEnabled[0] && w.zeroWeightWaist[0] > 0.0f;
    if (attractionTarget != nullptr) {
        validateWaistAttractionTarget(*attractionTarget);
    } else if (attractHeight && !std::isfinite(resetHeight)) {
        throw std::invalid_argument("lift height attraction requires finite kinematic resetHeight");
    }
    const std::array<float, SIZE_WAIST> target = attractionTarget != nullptr
        ? *attractionTarget : std::array<float, SIZE_WAIST>{
            rotationWaist ? 0.0f : resetHeight, 0.0f, 0.0f};
    // 显式配置将三轴统一处理；旧接口保留角轴的既有评分与约束，避免改变旧机型
    // 在禁用角轴或零角权重下的候选顺序。兼容参数 resetHeight 不影响显式目标。
    std::array<bool, SIZE_WAIST> attractAxis{attractHeight, true, true};
    if (attractionTarget != nullptr || rotationWaist) {
        for (int i = 0; i < SIZE_WAIST; ++i) {
            attractAxis[i] = sampleEnabled[i] && w.zeroWeightWaist[i] > 0.0f;
        }
    }
    waistResult = WaistIkResult{};
    waistResult.smoothSelection = true;

    // 诊断在函数退出时统一输出一次。本函数有多个 return 分支，用 RAII 保证每次调用
    // 恰好输出一条，且不在候选循环内产生日志。
    struct DiagnosticScope {
        const WaistIkResult& result;
        ~DiagnosticScope() { logWaistIkDiagnostics(result); }
    } diagnosticScope{waistResult};

    // 所有试解都基于同一份输入快照，绝不让试解污染真实关节指令与 theta seed。
    const Eigen::VectorXf leftReference = left_jointCmd;
    const Eigen::VectorXf rightReference = right_jointCmd;
    const float leftSeedInput = leftThetaSeed;
    const float rightSeedInput = rightThetaSeed;

    // 旧公开接口的 rotation 输入仍是物理 roll/pitch/yaw，仅在入口交换。
    // 此后中心、候选、限位、历史始终是 Waist1/2/3。
    float center[3] = {
        rotationWaist ? centerYaw : centerRoll,
        centerPitch,
        rotationWaist ? centerRoll : centerYaw};
    pWaistKine->clampJoints(center[0], center[1], center[2]);

    auto zeroCost = [&](float value1, float value2, float value3) {
        const float axis1Error = attractAxis[0] ? value1 - target[0] : 0.0f;
        const float axis2Error = attractAxis[1] ? value2 - target[1] : 0.0f;
        const float axis3Error = attractAxis[2] ? value3 - target[2] : 0.0f;
        return std::sqrt(
            w.zeroWeightWaist[0] * axis1Error * axis1Error +
            w.zeroWeightWaist[1] * axis2Error * axis2Error +
            w.zeroWeightWaist[2] * axis3Error * axis3Error);
    };
    auto movementCost = [&](float value1, float value2, float value3) {
        const float delta[3] = {
            value1 - center[0], value2 - center[1], value3 - center[2]};
        return std::sqrt(
            w.motionWeightWaist[0] * delta[0] * delta[0] +
            w.motionWeightWaist[1] * delta[1] * delta[1] +
            w.motionWeightWaist[2] * delta[2] * delta[2]);
    };
    auto reverseAxes = [&](float value1, float value2, float value3) {
        const std::array<float, 3> delta = {
            value1 - center[0], value2 - center[1], value3 - center[2]};
        int count = 0;
        for (std::size_t i = 0; i < delta.size(); ++i) {
            if (delta[i] * static_cast<float>(selectionHistory->direction[i]) < 0.0f) {
                ++count;
            }
        }
        return count;
    };

    // 「真正可达」必须同时满足：求解器给出精确解，且目标位置没有被可达裁剪。
    // 只有 exact 是不够的——REMOTE_CONTROL 下超出臂长的目标会被静默拉回可达球面，
    // 之后只要关节限位满足同样报精确解，而手实际停在离目标若干厘米处。放过这种「假精确」，
    // 腰部就永远不会为「手够不到」而动，也就失去了它存在的意义。
    // 未启用的臂视为满足，与 solveWithThetaSampling 中 success = !enable 的语义一致。
    auto isExact = [&](const WholeBodySolveResult& r) {
        return (!enableLeft || r.leftTargetReached) &&
            (!enableRight || r.rightTargetReached);
    };

    // Phase A 的核心：不跑任何 IK，只用几何算出该腰部姿态下双臂的可达欠缺量。
    //
    // 取双臂较大者而非求和：可行性要求两臂同时够得到，约束由更差的那只手决定。
    // 求和会接受「牺牲一臂换取另一臂」的无效取舍——yaw 转体可能一肩前移一肩后退，
    // 求和下可能判为改善，实际却从「一只手够不到」变成「两只手都够不到」。
    // 取最大值等价于到双臂同时可行区域的距离（∞ 范数），最小化它就是朝可行域下降；
    // 候选是否有帮助取决于当前双手目标，不能只按某个轴的方向预先判定。
    auto candidateDeficit = [&](float waist1, float waist2, float waist3,
                                float* radialMargin = nullptr) {
        // forward 原地裁剪传值副本，不改变候选和探测快照。
        Eigen::Matrix4f leftBodyTshoulder = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f rightBodyTshoulder = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
        pWaistKine->forward(waist1, waist2, waist3, leftBodyTshoulder, rightBodyTshoulder, bodyTwaist);

        float deficit = 0.0f;
        float margin = std::numeric_limits<float>::infinity();
        float armMargin = margin;
        if (enableLeft) {
            deficit = std::max(deficit, armReachDeficit(
                pLeftArmKine->lengthLower,
                pLeftArmKine->lengthUpper,
                pLeftArmKine->shoulderInterAxisTranslation,
                leftBodyTshoulder,
                left_BodyTtarget, radialMargin != nullptr ? &armMargin : nullptr));
            margin = std::min(margin, armMargin);
        }
        if (enableRight) {
            deficit = std::max(deficit, armReachDeficit(
                pRightArmKine->lengthLower,
                pRightArmKine->lengthUpper,
                pRightArmKine->shoulderInterAxisTranslation,
                rightBodyTshoulder,
                right_BodyTtarget, radialMargin != nullptr ? &armMargin : nullptr));
            margin = std::min(margin, armMargin);
        }
        if (radialMargin != nullptr) {
            *radialMargin = margin;
        }
        return deficit;
    };

    if (w.returnGateEnabled) {
        // Only attracted sampled axes use the zero reference. Active lift stays
        // at this frame's measured center, so lift motion never becomes intent.
        std::array<float, 3> reference{center[0], center[1], center[2]};
        for (int axis = 0; axis < 3; ++axis) {
            if (sampleEnabled[axis] && w.zeroWeightWaist[axis] > 0.0f && attractAxis[axis]) {
                reference[axis] = target[axis];
            }
        }
        waistResult.returnGateEnabled = true;
        waistResult.returnGateGeometry = (enableLeft || enableRight) &&
            candidateDeficit(reference[0], reference[1], reference[2]) <= 0.0f;
        if (returnGateHistory != nullptr) {
            Eigen::Matrix4f shoulders[2], waist;
            pWaistKine->forward(reference[0], reference[1], reference[2],
                shoulders[0], shoulders[1], waist);
            waistResult.returnGateRetracting = returnGateHistory->evaluate(
                {shoulders[0].block<3, 1>(0, 3), shoulders[1].block<3, 1>(0, 3)});
            waistResult.retractFrames = returnGateHistory->continuousFrames();
        }
        waistResult.returnGateAllowed = waistResult.returnGateRetracting ||
            waistResult.returnGateGeometry;
    }

    // 比较最终关节相对未裁剪原目标的实际位姿残差。精确臂为零，
    // 两臂分别取最大位置/姿态误差，不混合 m/rad，也不受手臂任务权重影响。
    // 所有腰部策略共用实际 FK 误差；失败或 FK 非有限则拒绝候选。
    using RecoveryError = std::array<float, 2>;  // position(m), orientation(rad)
    const RecoveryError invalidError{
        std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
    auto recoveryError = [&](const WholeBodySolveResult& detail,
                             const Eigen::VectorXf& left,
                             const Eigen::VectorXf& right,
                             float waist1, float waist2, float waist3) {
        RecoveryError worst{};
        for (int side = 0; side < 2; ++side) {
            if (!(side == 0 ? enableLeft : enableRight)) {
                continue;
            }
            if (!(side == 0 ? detail.leftSuccess : detail.rightSuccess)) {
                return invalidError;
            }
            const bool exact = side == 0 ? detail.leftExact : detail.rightExact;
            const bool clamped = side == 0
                ? detail.leftReachClamped : detail.rightReachClamped;
            if (exact && !clamped) {
                continue;
            }
            Eigen::Matrix4f actual;
            if (!forwardBodyTargetPose(side == 0 ? left : right, side == 0,
                    waist1, waist2, waist3, actual)) {
                return invalidError;
            }
            // 输入已经是 body 系解析控制点，不能再次应用 link8/link9 偏置。
            const Eigen::Matrix4f& requested = side == 0
                ? left_BodyTtarget : right_BodyTtarget;
            const float positionError = (actual.block<3, 1>(0, 3) -
                                         requested.block<3, 1>(0, 3)).norm();
            // Quaternion angularDistance 避免 trace->acos 在零角附近放大舍入误差。
            const float orientationError = Eigen::Quaternionf(
                actual.block<3, 3>(0, 0)).angularDistance(
                    Eigen::Quaternionf(requested.block<3, 3>(0, 0)));
            if (!std::isfinite(positionError) || !std::isfinite(orientationError)) {
                return invalidError;
            }
            worst[0] = std::max(worst[0], positionError);
            worst[1] = std::max(worst[1], orientationError);
        }
        return worst;
    };
    // 仅屏蔽 float/FK 舍入，不是实机精度；位置优先，位置不退化时才靠姿态前进。
    constexpr float RECOVERY_POSITION_EPSILON = 1e-6f;  // m
    constexpr float RECOVERY_ORIENTATION_EPSILON = 1e-6f;  // rad
    auto improvesRecovery = [&](const RecoveryError& error, const RecoveryError& baseline) {
        return error[0] + RECOVERY_POSITION_EPSILON < baseline[0] ||
            (error[0] <= baseline[0] + RECOVERY_POSITION_EPSILON &&
             error[1] + RECOVERY_ORIENTATION_EPSILON < baseline[1]);
    };

    const auto predictedDelta = selectionHistory->predictedDelta();
    const auto previousMask = selectionHistory->deltaMask();
    auto smoothScore = [&](float waist1, float waist2, float waist3,
                           const Eigen::VectorXf& left, const Eigen::VectorXf& right,
                           std::array<float, 17>* savedDelta = nullptr,
                           std::array<bool, 17>* savedMask = nullptr) {
        const std::array<float, 3> slots{waist1, waist2, waist3};
        float peak = 0.0f, means = 0.0f, changes = 0.0f;
        int groups = 0;
        for (int group = 0; group < 3; ++group) {
            float motion = 0.0f, change = 0.0f, weights = 0.0f;
            for (int j = 0; j < (group == 0 ? 3 : 7); ++j) {
                const int index = group == 0 ? j : 3 + (group - 1) * 7 + j;
                const bool enabled = group == 0 ? sampleEnabled[j]
                    : (group == 1 ? enableLeft : enableRight);
                if (!enabled) {
                    continue;
                }
                const auto& arm = group == 1 ? left : right;
                const auto& reference = continuity.reference[group == 2 ? 1 : 0];
                if (group != 0 && (arm.size() != 7 || reference.size() != 7 ||
                    !arm.allFinite() || !reference.allFinite())) {
                    return std::numeric_limits<float>::infinity();
                }
                // Fixed normalization units, not limits. Passive waist deltas are converted
                // to final command space; output_sign is deliberately not a kinematic factor.
                const float delta = group == 0
                    ? (slots[j] - center[j]) * pWaistKine->waistJointDirection[j]
                    : arm[j] - reference[j];
                const float scale = group == 0
                    ? ((!rotationWaist && j == 0) ? 0.0005f : 0.02f) : 0.1f;
                const float weight = group != 0 && j < 3 ? solverParams_.shoulderJointWeight : 1.0f;
                const float u = delta / scale;
                const float d = previousMask[index] ? (delta - predictedDelta[index]) / scale : 0.0f;
                peak = std::max(peak, u * u);
                motion += weight * u * u;
                change += weight * d * d;
                weights += weight;
                if (savedDelta != nullptr) (*savedDelta)[index] = delta;
                if (savedMask != nullptr) (*savedMask)[index] = true;
            }
            if (weights > 0.0f) {
                means += motion / weights;
                changes += change / weights;
                ++groups;
            }
        }
        return peak + (groups > 0 ?
            (w.smoothMeanWeight * means + w.smoothDeltaWeight * changes) / groups : 0.0f);
    };
    float lastProbeSmoothCost = 0.0f;

    // 试解：只读该腰部假设下的可行性，不改动任何真实状态。
    auto probe = [&](float waist1, float waist2, float waist3, WholeBodySolveResult& out) {
        Eigen::VectorXf leftTrial = leftReference;
        Eigen::VectorXf rightTrial = rightReference;
        float leftSeedTrial = leftSeedInput;
        float rightSeedTrial = rightSeedInput;
        out = WholeBodySolveResult{};
        // 正式臂解算与几何筛选共用同一槽位假设。
        const std::array<float, SIZE_WAIST> slots{waist1, waist2, waist3};
        // 试解与正式阶段使用完全相同的搜索，仅独立关闭诊断日志。
        solveWithThetaSamplingImpl(
            continuity, leftTrial, rightTrial,
            left_BodyTtarget, right_BodyTtarget,
            enableLeft, enableRight,
            slots[0], slots[1], slots[2],
            leftSeedTrial, rightSeedTrial,
            thetaStep,
            &out,
            false, false);
        ++waistResult.evaluatedSamples;
        lastProbeSmoothCost = smoothScore(waist1, waist2, waist3, leftTrial, rightTrial);
        return recoveryError(out, leftTrial, rightTrial, waist1, waist2, waist3);
    };

    // 正式求解：用真实变量与正式 theta 步长产出发布值，诊断照常输出。
    // 可达判定与恢复误差均取自实际输出，搜索参数与试解一致。
    RecoveryError committedError = invalidError;
    auto commit = [&](float waist1, float waist2, float waist3) {
        // 拒绝候选后仍从同一快照重试，避免关节值或 seed 污染回退。
        left_jointCmd = leftReference;
        right_jointCmd = rightReference;
        leftThetaSeed = leftSeedInput;
        rightThetaSeed = rightSeedInput;
        WholeBodySolveResult detail;
        // 槽位值直传臂解算，出口单独填充旧物理角字段。
        const std::array<float, SIZE_WAIST> slots{waist1, waist2, waist3};
        const auto result = solveWithThetaSamplingImpl(
            continuity, left_jointCmd, right_jointCmd,
            left_BodyTtarget, right_BodyTtarget,
            enableLeft, enableRight,
            slots[0], slots[1], slots[2],
            leftThetaSeed, rightThetaSeed,
            thetaStep,
            &detail,
            false);
        waistResult.smoothDelta = {};
        waistResult.smoothMask = {};
        waistResult.smoothCost = smoothScore(waist1, waist2, waist3, left_jointCmd, right_jointCmd,
            &waistResult.smoothDelta, &waistResult.smoothMask);
        waistResult.armDetail = detail;
        waistResult.roll = rotationWaist ? waist3 : waist1;
        waistResult.pitch = waist2;
        waistResult.yaw = rotationWaist ? waist1 : waist3;
        waistResult.zeroCost = zeroCost(waist1, waist2, waist3);
        waistResult.movementCost = movementCost(waist1, waist2, waist3);
        waistResult.reverseAxes = reverseAxes(waist1, waist2, waist3);
        waistResult.waist1 = slots[0];
        waistResult.waist2 = slots[1];
        waistResult.waist3 = slots[2];
        waistResult.reachDeficit = candidateDeficit(
            waist1, waist2, waist3, &waistResult.radialMargin);
        waistResult.exact = isExact(detail);
        committedError = recoveryError(
            detail, left_jointCmd, right_jointCmd, waist1, waist2, waist3);
        waistResult.combinedApproximateError = committedError[0];
        waistResult.recoveryOrientationError = committedError[1];
        waistResult.solved = result.first && result.second;
        waistResult.waistMoved =
            waist1 != center[0] || waist2 != center[1] || waist3 != center[2];
        return result;
    };

    // 1. 中心点。deficit>0 时不可能精确，先跳过 IK；若后续需要比较恢复候选
    // 的实际残差，再补中心探测。全部几何不可达仍保留免 IK 的 deficit 路径。
    const float centerDeficit = candidateDeficit(center[0], center[1], center[2]);
    const float centerCost = zeroCost(center[0], center[1], center[2]);
    waistResult.centerReachDeficit = centerDeficit;

    WholeBodySolveResult centerProbe;
    RecoveryError centerError = invalidError;
    bool centerExact = false;
    if (centerDeficit <= 0.0f) {
        centerError = probe(center[0], center[1], center[2], centerProbe);
        centerExact = isExact(centerProbe);
        waistResult.centerSmoothCost = lastProbeSmoothCost;
    }
    waistResult.centerExact = centerExact;
    if (centerExact) {
        waistResult.bestExactZeroCost = centerCost;
    }

    // 2. 已进入吸引目标容差时停止采样，避免零位附近的无必要运动。
    if (centerExact && centerCost <= w.zeroTolerance) {
        return commit(center[0], center[1], center[2]);
    }

    // A closed permission gate is a normal exact-center publication: retain
    // the existing confirmation/direction history and never block recovery.
    if (centerExact && !waistResult.returnGateAllowed) {
        return commit(center[0], center[1], center[2]);
    }

    // 回零是可选动作，恢复可达性则不能等待。计数只由调用方在真正发布后提交；
    // 新目标连续三帧证明当前腰位可行才回零，避免在工作空间边界立即收回余量。
    if (centerExact &&
        ((selectionHistory->exactCenterFrames < w.zeroReturnConfirmFrames - 1 &&
          w.zeroReturnConfirmFrames > 1) ||
         selectionHistory->stableDuration() < w.zeroReturnConfirmSec)) {
        waistResult.zeroReturnPending = true;
        return commit(center[0], center[1], center[2]);
    }

    // 3. 回归是独立于恢复可达的可选动作，只约束参与吸引的轴趋近自己的目标。
    const bool monotonicZeroReturn = centerExact;
    // 逐槽位采样许可来自调用方，不再叠加历史 rotation 开关。
    std::array<std::vector<float>, SIZE_WAIST> offsets;
    for (int axis = 0; axis < SIZE_WAIST; ++axis) {
        const bool enabled = sampleEnabled[axis];
        offsets[axis] = enabled
            ? waistOffsetList(w.sampleRangeWaist[axis], w.sampleStepWaist[axis])
            : std::vector<float>{0.0f};
    }
    auto& waist1Offsets = offsets[0];
    auto& waist2Offsets = offsets[1];
    auto& waist3Offsets = offsets[2];

    if (monotonicZeroReturn) {
        if (attractAxis[0]) {
            appendWaistZeroOffset(waist1Offsets, center[0] - target[0], w.sampleRangeWaist[0]);
        }
        if (sampleEnabled[1] && attractAxis[1]) {
            appendWaistZeroOffset(waist2Offsets, center[1] - target[1], w.sampleRangeWaist[1]);
        }
        if (sampleEnabled[2] && attractAxis[2]) {
            appendWaistZeroOffset(waist3Offsets, center[2] - target[2], w.sampleRangeWaist[2]);
        }
    }

    std::vector<WaistCandidate> candidates;
    candidates.reserve(waist1Offsets.size() * waist2Offsets.size() * waist3Offsets.size());
    for (const float delta1 : waist1Offsets) {
        for (const float delta2 : waist2Offsets) {
            for (const float delta3 : waist3Offsets) {
                if (delta1 == 0.0f && delta2 == 0.0f && delta3 == 0.0f) {
                    continue;  // 中心点已单独处理
                }
                const float waist1 = center[0] + delta1;
                const float waist2 = center[1] + delta2;
                const float waist3 = center[2] + delta3;
                if (monotonicZeroReturn &&
                    ((attractAxis[0] && !isMonotonicWaistReturn(
                         center[0] - target[0], waist1 - target[0])) ||
                     (attractAxis[1] && !isMonotonicWaistReturn(
                         center[1] - target[1], waist2 - target[1])) ||
                     (attractAxis[2] && !isMonotonicWaistReturn(
                         center[2] - target[2], waist3 - target[2])))) {
                    continue;
                }

                // 限位筛选只用既有公开 API：被 clampJoints 改动即视为越界并丢弃。
                // 先筛再求解，同时避免 forward() 对越界值逐次 LOG_INFO 刷屏。
                const std::array<float, SIZE_WAIST> candidateSlots{waist1, waist2, waist3};
                float clamped[3] = {candidateSlots[0], candidateSlots[1], candidateSlots[2]};
                pWaistKine->clampJoints(clamped[0], clamped[1], clamped[2]);
                if (clamped[0] != candidateSlots[0] || clamped[1] != candidateSlots[1]
                    || clamped[2] != candidateSlots[2]) {
                    continue;
                }

                const float cost = zeroCost(waist1, waist2, waist3);
                // 中心已有精确解时，回零只考虑有明确改善的采样点。
                // 减去 epsilon 提供迟滞，避免两个近似等价解之间逐帧来回跳。
                if (centerExact &&
                    cost >= centerCost - w.zeroImproveEpsilon) {
                    continue;
                }
                WaistCandidate candidate{waist1, waist2, waist3, cost};
                candidate.movement = movementCost(waist1, waist2, waist3);
                candidate.reverseAxes = reverseAxes(waist1, waist2, waist3);
                candidates.push_back(candidate);
            }
        }
    }
    waistResult.totalCandidates = static_cast<int>(candidates.size());

    // 粗搜索交替探测吸引目标优先和少反向/少运动的候选；
    // 这里仅确定探测次序，已验证精确解最终按联合平滑成本裁决。
    std::sort(candidates.begin(), candidates.end(), [&](const WaistCandidate& a,
                                                        const WaistCandidate& b) {
        if (a.cost != b.cost) {
            return a.cost < b.cost;
        }
        if (a.movement == b.movement) {
            return preferWaistMotionCandidate(a, b, !monotonicZeroReturn);
        }
        return a.movement < b.movement;
    });

    // 4. Phase A（免 IK）：算出每个候选的 deficit，分成「几何上够得到」与「够不到」两堆。
    //    够不到的候选无论关节怎么摆都不可能有精确解，对它们跑 IK 是纯浪费；
    //    但它们的 deficit 值本身有用——那是腰部该往哪倾的唯一依据。
    std::vector<WaistCandidate> reachable;
    WaistCandidate bestDeficitCandidate{center[0], center[1], center[2], centerCost, centerDeficit};
    for (WaistCandidate& candidate : candidates) {
        candidate.deficit = candidateDeficit(candidate.waist1, candidate.waist2, candidate.waist3);
        if (candidate.deficit <= 0.0f) {
            reachable.push_back(candidate);
            continue;
        }
        // 严格小于 + 已排序 ⇒ deficit 相同时保留机型偏好更高的候选。
        if (candidate.deficit < bestDeficitCandidate.deficit) {
            bestDeficitCandidate = candidate;
        }
    }
    const bool anyReachable = (centerDeficit <= 0.0f) || !reachable.empty();

    // 非共点肩轴的 deficit=0 只是几何可能性，并不保证真实 IK 可达。
    // 即便中心 deficit>0，也要在有候选进入 IK 时取得中心的实际残差，
    // 防止以 infinity 为基线接受一个更差的“可能可达”候选。中心不占候选预算。
    if (anyReachable && centerDeficit > 0.0f &&
        w.maxSamplesPerCycle > 0) {
        centerError = probe(center[0], center[1], center[2], centerProbe);
    }

    if (!anyReachable &&
        bestDeficitCandidate.deficit < centerDeficit) {
        // 先确定本帧真正最小欠缺，再从改善中心的近优候选中选稳定者。
        // 中心不能进入集合，否则宽等价带 + 最小运动会让腰部永久停止推进。
        const float bestDeficit = bestDeficitCandidate.deficit;
        for (const WaistCandidate& candidate : candidates) {
            if (candidate.deficit < centerDeficit &&
                candidate.deficit <= bestDeficit + w.reachDeficitEquivalence &&
                preferWaistMotionCandidate(candidate, bestDeficitCandidate)) {
                bestDeficitCandidate = candidate;
            }
        }
    }

    // 5. Phase B（贵）：只对几何够得到的候选做 IK，精确候选始终优先于近似解。
    bool hasBestApprox = false;
    WaistCandidate bestApprox{};
    float bestApproxError = std::numeric_limits<float>::infinity();
    std::vector<std::pair<WaistCandidate, RecoveryError>> recoveryCandidates;
    if (!centerExact) {
        const float centerApprox = centerError[0];
        if (std::isfinite(centerApprox)) {
            hasBestApprox = true;
            bestApprox = {center[0], center[1], center[2], centerCost, centerDeficit};
            bestApproxError = centerApprox;
            recoveryCandidates.emplace_back(bestApprox, centerError);
        }
    }

    // 交替验证吸引目标优先与运动优先候选，不用零位等价带排除探测方向。
    // 回零不惩罚反转外伸方向；只有已探测结果才进入最终精确集合。
    std::vector<std::size_t> stableOrder;
    std::vector<bool> visited(reachable.size(), false);
    std::vector<WaistCandidate> exactCandidates;
    for (std::size_t i = 0; i < reachable.size(); ++i) {
        stableOrder.push_back(i);
    }
    std::sort(stableOrder.begin(), stableOrder.end(), [&](std::size_t a, std::size_t b) {
        return preferWaistMotionCandidate(
            reachable[a], reachable[b], !monotonicZeroReturn);
    });
    int probedCount = 0;
    std::vector<WaistCandidate> probedCandidates;
    for (std::size_t next = 0; next < reachable.size();) {
        while (next < reachable.size() && visited[next]) {
            ++next;
        }
        if (next == reachable.size()) {
            break;
        }
        if ((centerExact || !exactCandidates.empty()) &&
            probedCount >= std::max(1, w.maxSamplesPerCycle - w.smoothRefineSamples)) {
            break;
        }
        if (probedCount >= w.maxSamplesPerCycle) {
            waistResult.budgetExhausted = true;
            break;
        }
        std::size_t selected = next;
        if (probedCount % 2 == 1) {
            for (const std::size_t index : stableOrder) {
                if (!visited[index]) {
                    selected = index;
                    break;
                }
            }
        }
        visited[selected] = true;
        WaistCandidate candidate = reachable[selected];
        WholeBodySolveResult sampleProbe;
        const RecoveryError error = probe(
            candidate.waist1, candidate.waist2, candidate.waist3, sampleProbe);
        ++probedCount;
        candidate.smoothCost = lastProbeSmoothCost;
        probedCandidates.push_back(candidate);

        if (isExact(sampleProbe)) {
            exactCandidates.push_back(candidate);
            ++waistResult.exactCandidateCount;
            if (candidate.reverseAxes == 0) {
                ++waistResult.nonReversingExactCandidateCount;
            }
            waistResult.bestExactZeroCost = std::min(
                waistResult.bestExactZeroCost, candidate.cost);
            continue;
        }

        if (std::isfinite(error[0]) && std::isfinite(error[1])) {
            recoveryCandidates.emplace_back(candidate, error);
        }
        if (error[0] < bestApproxError) {
            hasBestApprox = true;
            bestApprox = candidate;
            bestApproxError = error[0];
        }
    }

    if (!exactCandidates.empty() || (centerExact && !candidates.empty())) {
        auto objective = [&](const WaistCandidate& candidate) {
            const float reward = monotonicZeroReturn ? w.smoothReturnReward *
                std::min((centerCost - candidate.cost) / w.zeroImproveEpsilon, 2.0f) : 0.0f;
            return candidate.smoothCost - reward;
        };
        auto better = [&](const WaistCandidate& a, const WaistCandidate& b) {
            if (objective(a) != objective(b)) return objective(a) < objective(b);
            return preferWaistMotionCandidate(a, b, !monotonicZeroReturn);
        };
        bool hasBest = !exactCandidates.empty();
        waistResult.refinedFromCenter = !hasBest;
        WaistCandidate best = hasBest
            ? *std::min_element(exactCandidates.begin(), exactCandidates.end(), better)
            : candidates.front();
        const WaistCandidate coarse = best;
        // A coarse winner does not predict the best fine direction: its arm motion
        // and the fixed return-progress gate can both change the ordering. For return,
        // build a cheap geometric shortlist across all directions (including coarse
        // points whose geometry failed). Recovery keeps its verified coarse fallback.
        // The estimate only schedules probes; acceptance always uses the full IK score.
        std::vector<WaistCandidate> fineCandidates;
        auto samePoint = [](const WaistCandidate& a, const WaistCandidate& b) {
            return std::abs(a.waist1 - b.waist1) <= 1e-7f &&
                std::abs(a.waist2 - b.waist2) <= 1e-7f &&
                std::abs(a.waist3 - b.waist3) <= 1e-7f;
        };
        const std::vector<WaistCandidate> directions = centerExact
            ? candidates : std::vector<WaistCandidate>{coarse};
        for (const auto& direction : directions) {
            for (int level = 1; level <= w.smoothRefineSamples; ++level) {
                const float alpha = std::ldexp(1.0f, -level);
                WaistCandidate fine;
                fine.waist1 = center[0] + alpha * (direction.waist1 - center[0]);
                fine.waist2 = center[1] + alpha * (direction.waist2 - center[1]);
                fine.waist3 = center[2] + alpha * (direction.waist3 - center[2]);
                fine.cost = zeroCost(fine.waist1, fine.waist2, fine.waist3);
                if (monotonicZeroReturn && fine.cost >= centerCost - w.zeroImproveEpsilon) continue;
                fine.deficit = candidateDeficit(fine.waist1, fine.waist2, fine.waist3);
                if (fine.deficit > 0.0f) continue;
                if (std::any_of(probedCandidates.begin(), probedCandidates.end(),
                        [&](const auto& prior) { return samePoint(fine, prior); }) ||
                    std::any_of(fineCandidates.begin(), fineCandidates.end(),
                        [&](const auto& prior) { return samePoint(fine, prior); })) continue;
                fine.movement = movementCost(fine.waist1, fine.waist2, fine.waist3);
                fine.reverseAxes = reverseAxes(fine.waist1, fine.waist2, fine.waist3);
                fine.smoothCost = smoothScore(fine.waist1, fine.waist2, fine.waist3,
                    continuity.reference[0], continuity.reference[1]);
                fineCandidates.push_back(fine);
            }
        }
        if (centerExact) std::sort(fineCandidates.begin(), fineCandidates.end(), better);
        auto axisMask = [&](const WaistCandidate& candidate) {
            return (std::abs(candidate.waist1 - center[0]) > 1e-7f ? 1 : 0) |
                (std::abs(candidate.waist2 - center[1]) > 1e-7f ? 2 : 0) |
                (std::abs(candidate.waist3 - center[2]) > 1e-7f ? 4 : 0);
        };
        auto verify = [&](WaistCandidate candidate, bool refinement) {
            WholeBodySolveResult detail;
            probe(candidate.waist1, candidate.waist2, candidate.waist3, detail);
            ++probedCount;
            if (refinement) ++waistResult.refinementSamples;
            probedCandidates.push_back(candidate);
            candidate.smoothCost = lastProbeSmoothCost;
            if (isExact(detail)) {
                ++waistResult.exactCandidateCount;
                if (candidate.reverseAxes == 0) ++waistResult.nonReversingExactCandidateCount;
                waistResult.bestExactZeroCost = std::min(waistResult.bestExactZeroCost, candidate.cost);
                if (!hasBest || better(candidate, best)) best = candidate;
                hasBest = true;
            }
        };
        // Retain productive refinement of the coarse winner. When it cannot beat
        // holding, cover other moving-axis sets before repeating a direction family.
        // Cheap rejects and duplicate points never consume IK budget.
        unsigned triedMasks = 0;
        bool preferCoarseDirection = true;
        auto primaryLevel = [&](const WaistCandidate& candidate) {
            for (int level = 1; level <= w.smoothRefineSamples; ++level) {
                const float alpha = std::ldexp(1.0f, -level);
                WaistCandidate primary;
                primary.waist1 = center[0] + alpha * (coarse.waist1 - center[0]);
                primary.waist2 = center[1] + alpha * (coarse.waist2 - center[1]);
                primary.waist3 = center[2] + alpha * (coarse.waist3 - center[2]);
                if (samePoint(candidate, primary)) return level;
            }
            return w.smoothRefineSamples + 1;
        };
        while (!fineCandidates.empty() && probedCount < w.maxSamplesPerCycle &&
               waistResult.refinementSamples < w.smoothRefineSamples) {
            auto selected = fineCandidates.begin();
            if (centerExact) {
                auto primary = fineCandidates.end();
                if (preferCoarseDirection) {
                    primary = std::min_element(fineCandidates.begin(), fineCandidates.end(),
                        [&](const auto& a, const auto& b) { return primaryLevel(a) < primaryLevel(b); });
                    if (primaryLevel(*primary) > w.smoothRefineSamples) primary = fineCandidates.end();
                }
                if (primary != fineCandidates.end()) {
                    selected = primary;
                } else {
                    const auto different = std::find_if(fineCandidates.begin(), fineCandidates.end(),
                        [&](const auto& candidate) { return !(triedMasks & (1u << axisMask(candidate))); });
                    if (different != fineCandidates.end()) selected = different;
                }
            }
            const WaistCandidate candidate = *selected;
            triedMasks |= 1u << axisMask(candidate);
            fineCandidates.erase(selected);
            verify(candidate, true);
            // Preserve useful refinement of the coarse winner, but a rejected first
            // fine point must not monopolize the remaining direction coverage.
            preferCoarseDirection = hasBest && (!monotonicZeroReturn ||
                objective(best) <= waistResult.centerSmoothCost - w.smoothReturnHysteresis);
        }
        // If the return gate/geometric precheck left fewer fine points than reserved
        // slots, resume the coarse queue. Preserve the same total non-center cap.
        for (std::size_t i = 0; i < reachable.size() && probedCount < w.maxSamplesPerCycle; ++i) {
            if (visited[i] || std::any_of(probedCandidates.begin(), probedCandidates.end(),
                    [&](const auto& prior) { return samePoint(reachable[i], prior); })) continue;
            verify(reachable[i], false);
        }
        waistResult.budgetExhausted = probedCount >= w.maxSamplesPerCycle;
        if (!hasBest || (monotonicZeroReturn &&
            objective(best) > waistResult.centerSmoothCost - w.smoothReturnHysteresis)) {
            return commit(center[0], center[1], center[2]);
        }
        // Re-solve from the identical snapshot. If final verification ever disagrees with
        // a probe, return the center rather than publish an unverified waist/arm combination.
        const auto result = commit(best.waist1, best.waist2, best.waist3);
        // 每次 commit 都会重写 exact；分别保存本次结果，不能复用上次判定。
        const bool selected_waist_exact = waistResult.exact;
        if (selected_waist_exact) return result;
        if (!exactCandidates.empty() &&
            (best.waist1 != coarse.waist1 || best.waist2 != coarse.waist2 || best.waist3 != coarse.waist3)) {
            const auto coarseResult = commit(coarse.waist1, coarse.waist2, coarse.waist3);
            const bool coarse_waist_exact = waistResult.exact;
            if (coarse_waist_exact) return coarseResult;
        }
        return commit(center[0], center[1], center[2]);
    }

    // 6. 收尾。
    if (centerExact) {
        // 规则 2：没找到更靠近零位的精确解，维持当前解。
        return commit(center[0], center[1], center[2]);
    }

    // 所有已验证候选以同一个最小位置残差为锚，再在微米数值等价带内选姿态
    // 误差最小者。不能逐对 epsilon 排序，否则等价带会累积漂移。保留中心以免
    // 无改善时无谓移动；最终还要用正式 theta 解相对正式中心检查进展。
    if (hasBestApprox) {
        const RecoveryError* bestError = nullptr;
        for (const auto& entry : recoveryCandidates) {
            const RecoveryError& error = entry.second;
            if (error[0] <= bestApproxError + RECOVERY_POSITION_EPSILON &&
                (bestError == nullptr || error[1] < (*bestError)[1] ||
                 (error[1] == (*bestError)[1] && error[0] < (*bestError)[0]))) {
                bestApprox = entry.first;
                bestError = &error;
            }
        }
    }

    // Tier 2：没有精确候选时选择恢复步骤。
    //  - 有几何上可能够到的姿态：稳定策略先比较最大位置残差，再比较姿态，
    //    包括仍被裁剪的解，评分始终来自实际输出的 FK 残差。
    //  - 没有任何姿态够得到 → deficit 是主键，取最小者让腰部朝够得到的方向倾。
    //    稳定策略允许选近优但仍改善中心的候选。该进展只相对本帧相同目标而言，
    //    动态目标下不能推导出跨周期欠缺单调收敛。
    bool haveChoice = false;
    WaistCandidate chosen{};
    if (anyReachable) {
        if (hasBestApprox) {
            chosen = bestApprox;
            haveChoice = true;
        }
    } else {
        chosen = bestDeficitCandidate;
        haveChoice = true;
    }

    const bool chosenIsCenter = haveChoice &&
        chosen.waist1 == center[0] && chosen.waist2 == center[1] && chosen.waist3 == center[2];

    // 试解与正式求解已统一参考及步长，直接复用中心试解残差，不再重复解中心。
    // 全部几何不可达仍走 deficit 策略，精确回零路径不变。
    const bool verifyRecovery = anyReachable &&
        haveChoice && !chosenIsCenter;

    if (haveChoice) {
        const auto result = commit(chosen.waist1, chosen.waist2, chosen.waist3);
        if (waistResult.solved && (!verifyRecovery ||
            improvesRecovery(committedError, centerError))) {
            return result;
        }
    }

    // 非回归保护：选中的姿态连近似解都构造不出（或压根没有可选姿态）时，退回采样中心
    // 提交一次。中心就是上一帧发布的腰部指令，这一步精确复现本次修复前的行为，
    // 保证修 bug 不会把原来的「静默少伸一截」变成「双臂发 NaN」。
    if (!chosenIsCenter) {
        const auto centerResult = commit(center[0], center[1], center[2]);
        if (waistResult.solved) {
            return centerResult;
        }
    }

    // 连采样中心都构造不出近似解。腰部维持中心，双臂由调用方按 IK 失败发布 NaN。
    waistResult.roll = rotationWaist ? center[2] : center[0];
    waistResult.pitch = center[1];
    waistResult.yaw = rotationWaist ? center[0] : center[2];
    waistResult.zeroCost = centerCost;
    waistResult.movementCost = 0.0f;
    const std::array<float, SIZE_WAIST> centerSlots{center[0], center[1], center[2]};
    waistResult.waist1 = centerSlots[0];
    waistResult.waist2 = centerSlots[1];
    waistResult.waist3 = centerSlots[2];
    waistResult.reachDeficit = centerDeficit;
    waistResult.solved = false;
    left_jointCmd = leftReference;
    right_jointCmd = rightReference;
    leftThetaSeed = leftSeedInput;
    rightThetaSeed = rightSeedInput;
    waistResult.armDetail = WholeBodySolveResult{};
    return {!enableLeft, !enableRight};
}

std::pair<bool, bool> WholeBodyKinematic::solveWithChassisWaistSampling(
    Eigen::VectorXf& left_jointCmd,
    Eigen::VectorXf& right_jointCmd,
    const ChassisWaistIkInput& input,
    bool enableLeft,
    bool enableRight,
    ChassisWaistIkResult& result
) {
    const ChassisWaistIkParams& params = solverParams_.chassisWaistIk;
    result = ChassisWaistIkResult{};
    result.chassis = input.chassis;
    result.waistHeight = input.waistHeight;
    result.waistPitch = input.waistPitch;
    result.waistYaw = input.waistYaw;

    // 该接口的字段使用 lift 腰部物理语义。rotation 腰部的 Waist1/Waist3 分别承载
    // yaw/roll，若在这里复用会静默改变搜索维度，因此当前明确拒绝。
    if (pWaistKine->waistType != WaistType::kLift) {
        LOG_ERROR("solveWithChassisWaistSampling only supports lift waist");
        return {!enableLeft, !enableRight};
    }

    const Eigen::VectorXf leftReference = left_jointCmd;
    const Eigen::VectorXf rightReference = right_jointCmd;

    float centerHeight = input.waistHeight;
    float centerPitch = input.waistPitch;
    float centerYaw = input.waistYaw;
    pWaistKine->clampJoints(centerHeight, centerPitch, centerYaw);
    if (params.waistPitchUsesAbsoluteRange) {
        centerPitch = std::clamp(centerPitch, params.waistPitchMin, params.waistPitchMax);
    }
    result.waistHeight = centerHeight;
    result.waistPitch = centerPitch;
    result.waistYaw = centerYaw;

    struct Candidate {
        PlanarChassisPose chassis;
        float height = 0.0f;
        float pitch = 0.0f;
        float yaw = 0.0f;
        float cost = 0.0f;
        float deficit = std::numeric_limits<float>::infinity();
    };

    auto worldTbase = [](const PlanarChassisPose& chassis) -> Eigen::Matrix4f {
        // 显式返回求值后的 Matrix4f；auto 会推导为引用两个临时矩阵的 Eigen Product，
        // 离开 lambda 后表达式悬空，平移项会被后续栈内容覆盖。
        return (Translation(chassis.x, chassis.y, 0.0f) *
                Rotz(chassis.yaw, 0.0f, 0.0f, 0.0f)).eval();
    };
    auto bodyTargets = [&](const Candidate& candidate,
                           Eigen::Matrix4f& leftBodyTarget,
                           Eigen::Matrix4f& rightBodyTarget) {
        // Eigen 的 inverse() 是惰性表达式，不能让它引用函数返回的临时矩阵。
        // 先保存 worldTbase，再求逆，避免临时对象析构后得到损坏的平移项。
        const Eigen::Matrix4f worldBase = worldTbase(candidate.chassis);
        const Eigen::Matrix4f bodyTworld = worldBase.inverse();
        leftBodyTarget = bodyTworld * input.worldTLeftTarget;
        rightBodyTarget = bodyTworld * input.worldTRightTarget;
    };
    auto motionCost = [&](const Candidate& candidate) {
        const float dx = candidate.chassis.x - input.chassis.x;
        const float dy = candidate.chassis.y - input.chassis.y;
        const float dBaseYaw = minAngleDiff(candidate.chassis.yaw, input.chassis.yaw);
        const float dHeight = candidate.height - centerHeight;
        const float dPitch = minAngleDiff(candidate.pitch, centerPitch);
        const float dWaistYaw = minAngleDiff(candidate.yaw, centerYaw);
        return std::sqrt(
            params.baseTranslationWeight * (dx * dx + dy * dy) +
            params.baseYawWeight * dBaseYaw * dBaseYaw +
            params.waistHeightWeight * dHeight * dHeight +
            params.waistPitchWeight * dPitch * dPitch +
            params.waistYawWeight * dWaistYaw * dWaistYaw);
    };
    auto candidateDeficit = [&](const Candidate& candidate) {
        Eigen::Matrix4f leftBodyTarget = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f rightBodyTarget = Eigen::Matrix4f::Identity();
        bodyTargets(candidate, leftBodyTarget, rightBodyTarget);

        float height = candidate.height;
        float pitch = candidate.pitch;
        float yaw = candidate.yaw;
        Eigen::Matrix4f leftBodyTshoulder = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f rightBodyTshoulder = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
        pWaistKine->forward(
            height, pitch, yaw, leftBodyTshoulder, rightBodyTshoulder, bodyTwaist);

        float deficit = 0.0f;
        if (enableLeft) {
            deficit = std::max(deficit, armReachDeficit(
                pLeftArmKine->lengthLower,
                pLeftArmKine->lengthUpper,
                pLeftArmKine->shoulderInterAxisTranslation,
                leftBodyTshoulder,
                leftBodyTarget));
        }
        if (enableRight) {
            deficit = std::max(deficit, armReachDeficit(
                pRightArmKine->lengthLower,
                pRightArmKine->lengthUpper,
                pRightArmKine->shoulderInterAxisTranslation,
                rightBodyTshoulder,
                rightBodyTarget));
        }
        return deficit;
    };
    auto strictExact = [&](const WholeBodySolveResult& detail) {
        return (!enableLeft || (detail.leftExact && !detail.leftReachClamped)) &&
            (!enableRight || (detail.rightExact && !detail.rightReachClamped));
    };
    auto approximateError = [&](const WholeBodySolveResult& detail) {
        float error = 0.0f;
        if (enableLeft) {
            if (detail.leftExact && !detail.leftReachClamped) {
                // Exact side contributes no approximation error.
            } else if (std::isfinite(detail.leftApproximateError)) {
                error += detail.leftApproximateError;
            } else {
                return std::numeric_limits<float>::infinity();
            }
        }
        if (enableRight) {
            if (detail.rightExact && !detail.rightReachClamped) {
                // Exact side contributes no approximation error.
            } else if (std::isfinite(detail.rightApproximateError)) {
                error += detail.rightApproximateError;
            } else {
                return std::numeric_limits<float>::infinity();
            }
        }
        return error;
    };

    // thetaStep 大于完整搜索区间；CenterExpandGenerator 因此只产生 seed 本身。
    // 输入 seed 是局部副本，保证本接口不进行 theta search。
    constexpr float fixedThetaStep = static_cast<float>(2.0 * M_PI);
    auto solveCandidate = [&](const Candidate& candidate,
                              bool probeOnly,
                              Eigen::VectorXf& leftOut,
                              Eigen::VectorXf& rightOut,
                              WholeBodySolveResult& detail) {
        Eigen::Matrix4f leftBodyTarget = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f rightBodyTarget = Eigen::Matrix4f::Identity();
        bodyTargets(candidate, leftBodyTarget, rightBodyTarget);
        float leftTheta = input.leftTheta;
        float rightTheta = input.rightTheta;
        detail = WholeBodySolveResult{};
        const auto success = solveWithThetaSamplingFree(
            leftOut, rightOut,
            leftBodyTarget, rightBodyTarget,
            enableLeft, enableRight,
            candidate.height, candidate.pitch, candidate.yaw,
            leftTheta, rightTheta,
            fixedThetaStep,
            &detail,
            probeOnly,
            false);
        ++result.evaluatedIkCandidates;
        // solveWithThetaSampling always projects its output seeds into the online recommended
        // ranges. The only evaluated sample above is still the input theta; restore that value in
        // whole-body state so an equivalent angle outside the online range is not mistaken for a
        // changed Human2Robot constraint.
        set(candidate.height, candidate.pitch, candidate.yaw,
            input.leftTheta, input.rightTheta);
        return success;
    };

    const std::vector<float> baseXOffsets =
        waistOffsetList(params.baseXRange, params.baseXStep);
    const std::vector<float> baseYOffsets =
        waistOffsetList(params.baseYRange, params.baseYStep);
    const std::vector<float> baseYawOffsets =
        waistOffsetList(params.baseYawRange, params.baseYawStep);
    const std::vector<float> heightOffsets =
        waistOffsetList(params.waistHeightRange, params.waistHeightStep);
    const float pitchMinOffset = params.waistPitchUsesAbsoluteRange
        ? params.waistPitchMin - centerPitch
        : params.waistPitchMinOffset;
    const float pitchMaxOffset = params.waistPitchUsesAbsoluteRange
        ? params.waistPitchMax - centerPitch
        : params.waistPitchMaxOffset;
    const std::vector<float> pitchOffsets = boundedOffsetList(
        pitchMinOffset,
        pitchMaxOffset,
        params.waistPitchStep);
    const std::vector<float> waistYawOffsets =
        waistOffsetList(params.waistYawRange, params.waistYawStep);

    std::vector<Candidate> candidates;
    for (const float dx : baseXOffsets) {
        for (const float dy : baseYOffsets) {
            for (const float dBaseYaw : baseYawOffsets) {
                for (const float dHeight : heightOffsets) {
                    for (const float dPitch : pitchOffsets) {
                        for (const float dWaistYaw : waistYawOffsets) {
                            Candidate candidate;
                            candidate.chassis.x = input.chassis.x + dx;
                            candidate.chassis.y = input.chassis.y + dy;
                            candidate.chassis.yaw = input.chassis.yaw + dBaseYaw;
                            candidate.height = centerHeight + dHeight;
                            candidate.pitch = centerPitch + dPitch;
                            candidate.yaw = centerYaw + dWaistYaw;

                            float clampedHeight = candidate.height;
                            float clampedPitch = candidate.pitch;
                            float clampedYaw = candidate.yaw;
                            pWaistKine->clampJoints(clampedHeight, clampedPitch, clampedYaw);
                            if (std::fabs(clampedHeight - candidate.height) > 1e-6f ||
                                std::fabs(clampedPitch - candidate.pitch) > 1e-6f ||
                                std::fabs(clampedYaw - candidate.yaw) > 1e-6f) {
                                continue;
                            }
                            candidate.cost = motionCost(candidate);
                            candidates.push_back(candidate);
                        }
                    }
                }
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& lhs, const Candidate& rhs) {
        return lhs.cost < rhs.cost;
    });
    if (static_cast<int>(candidates.size()) > params.maxGeometryCandidates) {
        candidates.resize(static_cast<std::size_t>(params.maxGeometryCandidates));
        result.budgetExhausted = true;
    }
    result.geometryCandidates = static_cast<int>(candidates.size());
    if (candidates.empty()) {
        set(centerHeight, centerPitch, centerYaw, input.leftTheta, input.rightTheta);
        return {!enableLeft, !enableRight};
    }

    Candidate* bestDeficit = nullptr;
    std::vector<Candidate*> reachable;
    for (Candidate& candidate : candidates) {
        candidate.deficit = candidateDeficit(candidate);
        if (bestDeficit == nullptr || candidate.deficit < bestDeficit->deficit - 1e-7f ||
            (std::fabs(candidate.deficit - bestDeficit->deficit) <= 1e-7f &&
             candidate.cost < bestDeficit->cost)) {
            bestDeficit = &candidate;
        }
        if (candidate.deficit <= 1e-6f) {
            reachable.push_back(&candidate);
        }
    }
    result.centerReachDeficit = candidates.front().deficit;

    Candidate* exactCandidate = nullptr;
    Candidate* bestApproximate = nullptr;
    float bestApproximateError = std::numeric_limits<float>::infinity();
    int probed = 0;
    for (Candidate* candidate : reachable) {
        if (probed >= params.maxIkCandidates) {
            result.budgetExhausted = true;
            break;
        }
        Eigen::VectorXf leftTrial = leftReference;
        Eigen::VectorXf rightTrial = rightReference;
        WholeBodySolveResult detail;
        const auto success = solveCandidate(
            *candidate, true, leftTrial, rightTrial, detail);
        ++probed;
        if (success.first && success.second && strictExact(detail)) {
            exactCandidate = candidate;
            break;  // cost 已升序，第一个严格精确解就是最小运动候选。
        }
        if (success.first && success.second) {
            const float error = approximateError(detail);
            if (error < bestApproximateError) {
                bestApproximate = candidate;
                bestApproximateError = error;
            }
        }
    }

    Candidate* selected = exactCandidate != nullptr ? exactCandidate : bestApproximate;
    if (selected == nullptr) {
        selected = bestDeficit;
    }

    // 离线序列的时间连续性：先按本帧约束选出离散最优候选，再沿上一帧已提交身体状态
    // 到该候选的最短角度路径逐步探测。对严格精确候选，只接受仍为严格精确的中间点；
    // 对近似/可达欠缺回退候选，接受第一个仍有可发布解的中间点。这样精确性层级不降，
    // 同时把一次网格切换摊到多帧，避免 base/yaw/waist 在相邻网格点之间快速跳变。
    Candidate temporalCandidate;
    auto signedAngleDelta = [](float target, float source) {
        return std::atan2(std::sin(target - source), std::cos(target - source));
    };
    auto withinCurrentSearchBounds = [&](const Candidate& candidate) {
        constexpr float epsilon = 1e-6f;
        const float dx = candidate.chassis.x - input.chassis.x;
        const float dy = candidate.chassis.y - input.chassis.y;
        const float dBaseYaw = signedAngleDelta(candidate.chassis.yaw, input.chassis.yaw);
        const float dHeight = candidate.height - centerHeight;
        const float dPitch = signedAngleDelta(candidate.pitch, centerPitch);
        const float dWaistYaw = signedAngleDelta(candidate.yaw, centerYaw);
        if (std::fabs(dx) > params.baseXRange + epsilon ||
            std::fabs(dy) > params.baseYRange + epsilon ||
            std::fabs(dBaseYaw) > params.baseYawRange + epsilon ||
            std::fabs(dHeight) > params.waistHeightRange + epsilon ||
            (params.waistPitchUsesAbsoluteRange
                ? (candidate.pitch < params.waistPitchMin - epsilon ||
                   candidate.pitch > params.waistPitchMax + epsilon)
                : (dPitch < params.waistPitchMinOffset - epsilon ||
                   dPitch > params.waistPitchMaxOffset + epsilon)) ||
            std::fabs(dWaistYaw) > params.waistYawRange + epsilon) {
            return false;
        }
        float height = candidate.height;
        float pitch = candidate.pitch;
        float yaw = candidate.yaw;
        pWaistKine->clampJoints(height, pitch, yaw);
        return std::fabs(height - candidate.height) <= epsilon &&
            std::fabs(pitch - candidate.pitch) <= epsilon &&
            std::fabs(yaw - candidate.yaw) <= epsilon;
    };
    auto interpolateFromPrevious = [&](const Candidate& target, float alpha) {
        Candidate candidate;
        candidate.chassis.x = input.previousChassis.x +
            alpha * (target.chassis.x - input.previousChassis.x);
        candidate.chassis.y = input.previousChassis.y +
            alpha * (target.chassis.y - input.previousChassis.y);
        candidate.chassis.yaw = input.previousChassis.yaw +
            alpha * signedAngleDelta(target.chassis.yaw, input.previousChassis.yaw);
        candidate.height = input.previousWaistHeight +
            alpha * (target.height - input.previousWaistHeight);
        candidate.pitch = input.previousWaistPitch +
            alpha * signedAngleDelta(target.pitch, input.previousWaistPitch);
        candidate.yaw = input.previousWaistYaw +
            alpha * signedAngleDelta(target.yaw, input.previousWaistYaw);
        candidate.cost = motionCost(candidate);
        return candidate;
    };

    if (input.hasPreviousBodyState && selected != nullptr) {
        const bool requireStrictExact = exactCandidate != nullptr;
        const int smoothingSteps = static_cast<int>(
            std::ceil(1.0f / params.temporalSmoothingAlpha));
        for (int step = 1; step <= smoothingSteps; ++step) {
            const float alpha = std::min(
                1.0f, static_cast<float>(step) * params.temporalSmoothingAlpha);
            Candidate candidate = interpolateFromPrevious(*selected, alpha);
            if (!withinCurrentSearchBounds(candidate)) {
                continue;
            }
            candidate.deficit = candidateDeficit(candidate);
            if (requireStrictExact && candidate.deficit > 1e-6f) {
                continue;
            }

            Eigen::VectorXf leftTrial = leftReference;
            Eigen::VectorXf rightTrial = rightReference;
            WholeBodySolveResult detail;
            const auto success = solveCandidate(
                candidate, true, leftTrial, rightTrial, detail);
            if (!(success.first && success.second)) {
                continue;
            }
            if (requireStrictExact && !strictExact(detail)) {
                continue;
            }
            temporalCandidate = candidate;
            selected = &temporalCandidate;
            result.smoothingAlphaUsed = alpha;
            result.temporallySmoothed = alpha < 1.0f - 1e-6f;
            break;
        }
    }

    auto commit = [&](Candidate& candidate) {
        Eigen::VectorXf leftTrial = leftReference;
        Eigen::VectorXf rightTrial = rightReference;
        WholeBodySolveResult detail;
        const auto success = solveCandidate(
            candidate, false, leftTrial, rightTrial, detail);
        if (!(success.first && success.second)) {
            return success;
        }
        left_jointCmd = leftTrial;
        right_jointCmd = rightTrial;
        result.solved = true;
        result.exact = strictExact(detail);
        result.chassis = candidate.chassis;
        result.waistHeight = candidate.height;
        result.waistPitch = candidate.pitch;
        result.waistYaw = candidate.yaw;
        result.selectedReachDeficit = candidate.deficit;
        result.selectionCost = candidate.cost;
        result.combinedApproximateError = result.exact ? 0.0f : approximateError(detail);
        result.chassisMoved = candidate.chassis.x != input.chassis.x ||
            candidate.chassis.y != input.chassis.y ||
            candidate.chassis.yaw != input.chassis.yaw;
        result.waistMoved = candidate.height != centerHeight ||
            candidate.pitch != centerPitch || candidate.yaw != centerYaw;
        result.armDetail = detail;
        return success;
    };

    if (selected != nullptr) {
        const auto selectedResult = commit(*selected);
        if (result.solved) {
            return selectedResult;
        }
    }

    // 被选候选连近似解都没有时仅尝试输入中心；两次都失败则保持调用方原关节值。
    Candidate& center = candidates.front();
    if (selected != &center) {
        result.temporallySmoothed = false;
        result.smoothingAlphaUsed = 1.0f;
        const auto centerResult = commit(center);
        if (result.solved) {
            return centerResult;
        }
    }
    set(centerHeight, centerPitch, centerYaw, input.leftTheta, input.rightTheta);
    result.chassis = input.chassis;
    result.waistHeight = centerHeight;
    result.waistPitch = centerPitch;
    result.waistYaw = centerYaw;
    result.selectedReachDeficit = result.centerReachDeficit;
    return {!enableLeft, !enableRight};
}

// ============ 酒店版自由求解（retarget 链路专用，不经连续 IK 重构）============

bool SingleArmKinematic::buildApproximateSolution(
    const Eigen::Matrix4f& shoulderTtarget,
    const Eigen::VectorXf& rawJointCmd,
    Eigen::VectorXf& approximateJointCmd,
    float& error,
    IKApproximationDiagnostics* diagnostics
) const {
    if (diagnostics != nullptr) {
        *diagnostics = IKApproximationDiagnostics{};
        diagnostics->attempted = true;
    }
    if (rawJointCmd.size() != numJoints) {
        return false;
    }

    approximateJointCmd = physicalToCanonical(rawJointCmd);

    float errorPos = 0.0f;
    float errorOrient = 0.0f;
    bool shoulderViolated = false;
    bool wristViolated = false;

    auto isShoulderJoint = [this](int jointId) {
        return jointId == shoulderJointID(0) ||
               jointId == shoulderJointID(1) ||
               jointId == shoulderJointID(2);
    };

    auto isWristJoint = [this](int jointId) {
        return jointId == wristJointID(0) ||
               jointId == wristJointID(1) ||
               jointId == wristJointID(2);
    };

    for (int i = 0; i < numJoints; ++i) {
        float lowerBound = 0.0f;
        float upperBound = 0.0f;
        lowerBound = canonicalJointLowerBound(i);
        upperBound = canonicalJointUpperBound(i);
        if (coupledJoint6WithJoint7 && i == wristJointID(2)) {
            const mq03::JointLimitRangeRad arm7Limit = mq03::GetArm7BoundsFromArm6Rad(approximateJointCmd(wristJointID(1)));
            lowerBound = static_cast<float>(arm7Limit.lower_rad);
            upperBound = static_cast<float>(arm7Limit.upper_rad);
        }

        if (approximateJointCmd(i) > upperBound) {
            const float violation = std::abs(approximateJointCmd(i) - upperBound);
            if (isShoulderJoint(i)) {
                shoulderViolated = true;
            } else if (i == elbowJointID) {
                shoulderViolated = true;
            } else if (isWristJoint(i)) {
                wristViolated = true;
                errorOrient += violation;
            }
            if (diagnostics != nullptr) {
                ++diagnostics->violatingJointCount;
            }
            approximateJointCmd(i) = upperBound;
        } else if (approximateJointCmd(i) < lowerBound) {
            const float violation = std::abs(approximateJointCmd(i) - lowerBound);
            if (isShoulderJoint(i)) {
                shoulderViolated = true;
            } else if (i == elbowJointID) {
                shoulderViolated = true;
            } else if (isWristJoint(i)) {
                wristViolated = true;
                errorOrient += violation;
            }
            if (diagnostics != nullptr) {
                ++diagnostics->violatingJointCount;
            }
            approximateJointCmd(i) = lowerBound;
        }
    }

    if (!shoulderViolated && !wristViolated) {
        error = 0.0f;
        if (diagnostics != nullptr) {
            diagnostics->built = true;
            diagnostics->weightedError = 0.0f;
        }
        approximateJointCmd = canonicalToPhysical(approximateJointCmd);
        return true;
    }

    if (shoulderViolated) {
        Eigen::Vector3f shoulderPelbow = Eigen::Vector3f::Zero();
        Eigen::Vector3f shoulderPwrist = Eigen::Vector3f::Zero();
        if (!forwardLinkPositions(canonicalToPhysical(approximateJointCmd), shoulderPelbow, shoulderPwrist)) {
            return false;
        }
        const Eigen::Vector3f targetPosition = shoulderTtarget.block<3, 1>(0, 3);
        errorPos = (shoulderPwrist - targetPosition).norm();
    }

    error = approximatePositionWeight * errorPos + approximateOrientationWeight * errorOrient;
    if (diagnostics != nullptr) {
        diagnostics->built = true;
        diagnostics->positionError = errorPos;
        diagnostics->orientationError = errorOrient;
        diagnostics->weightedError = error;
    }
    approximateJointCmd = canonicalToPhysical(approximateJointCmd);
    return true;
}

std::pair<bool, bool> WholeBodyKinematic::solveWithThetaSamplingFree(
    Eigen::VectorXf& left_jointCmd,
    Eigen::VectorXf& right_jointCmd,
    const Eigen::Matrix4f& left_BodyTtarget,
    const Eigen::Matrix4f& right_BodyTtarget,
    bool enableLeft,
    bool enableRight,
    float _height,
    float _pitch,
    float _yaw,
    float& leftThetaSeed,
    float& rightThetaSeed,
    float thetaStep,
    WholeBodySolveResult* detail,
    bool feasibilityProbeOnly,
    bool targetsInArmBaseLink
) {
    const float leftThetaSeedInput = leftThetaSeed;
    const float rightThetaSeedInput = rightThetaSeed;
    set(_height, _pitch, _yaw, leftThetaSeed, rightThetaSeed);

    const Eigen::VectorXf leftJointReference = left_jointCmd;
    const Eigen::VectorXf rightJointReference = right_jointCmd;

    Eigen::Matrix4f left_BodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_BodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
    pWaistKine->forward(_height, _pitch, _yaw, left_BodyTshoulder, right_BodyTshoulder, bodyTwaist);
    pCollisionChecker->setBodyCapsuleFromTransforms(
        bodyTwaist,
        left_BodyTshoulder,
        right_BodyTshoulder);

    const Eigen::Matrix4f left_ShoulderTtarget = targetsInArmBaseLink ?
        armBaseTargetToShoulderTarget(left_BodyTtarget, true) :
        left_BodyTshoulder.inverse() * left_BodyTtarget;
    const Eigen::Matrix4f right_ShoulderTtarget = targetsInArmBaseLink ?
        armBaseTargetToShoulderTarget(right_BodyTtarget, false) :
        right_BodyTshoulder.inverse() * right_BodyTtarget;

    auto evaluateArmSample =
        [this](
            SingleArmKinematic* armKine,
            const Eigen::Matrix4f& shoulderTtarget,
            const Eigen::Matrix4f& bodyTshoulder,
            const Eigen::VectorXf& referenceJointCmd,
            float theta,
            bool isLeftArm
        ) {
            ArmSampleResult result;
            result.enabled = true;

            Eigen::Matrix4f shoulderTelbow = Eigen::Matrix4f::Identity();
            Eigen::Matrix4f shoulderTwrist = Eigen::Matrix4f::Identity();
            result.exact = armKine->solve(
                shoulderTtarget,
                result.jointCmd,
                theta,
                shoulderTelbow,
                shoulderTwrist,
                &referenceJointCmd,
                &result.solveDiagnostics
            );

            if (pCollisionChecker->gripperCapsulesEnabled()) {
                // 限位投影会改变腕部朝向；先生成最终可发布关节，再统一做实际 FK。
                // 保留缺段时的旧 free 行为，显式启用后不能让近似候选绕过碰撞。
                if (!result.exact) {
                    result.hasApproximate = armKine->buildApproximateSolution(
                        shoulderTtarget, result.jointCmd,
                        result.approximateJointCmd, result.approximateError,
                        &result.approximateDiagnostics);
                }
                const Eigen::VectorXf& candidate = result.exact ?
                    result.jointCmd : result.approximateJointCmd;
                result.collisionFree =
                    (result.exact || result.hasApproximate) &&
                    populateCollisionSample(*armKine, bodyTshoulder, candidate,
                        armKine->analyticToTargetPose_,
                        armKine->trackingTransformValid_, *pCollisionChecker,
                        result) &&
                    singleArmCollisionFree(
                        pCollisionChecker.get(), result, isLeftArm);
                if (!result.collisionFree) {
                    result.exact = false;
                    result.hasApproximate = false;
                }
                return result;
            }

            result.bodyTelbow = bodyTshoulder * shoulderTelbow;
            result.bodyTwrist = bodyTshoulder * shoulderTwrist;

            // 非共点肩轴下，限位裁剪后的近似解已经改变了 J1，因此碰撞点也必须由该
            // 近似关节重新正解；继续沿用解析候选的肘/腕点会漏检或误报碰撞。
            const bool hasInterAxisTranslation =
                !armKine->shoulderInterAxisTranslation.isZero(0.0f);
            if (hasInterAxisTranslation && !result.exact) {
                result.hasApproximate = armKine->buildApproximateSolution(
                    shoulderTtarget,
                    result.jointCmd,
                    result.approximateJointCmd,
                    result.approximateError,
                    &result.approximateDiagnostics
                );
                if (result.hasApproximate) {
                    Eigen::Vector3f shoulderPelbow = Eigen::Vector3f::Zero();
                    Eigen::Vector3f shoulderPwrist = Eigen::Vector3f::Zero();
                    if (!armKine->forwardLinkPositions(
                            result.approximateJointCmd, shoulderPelbow, shoulderPwrist)) {
                        result.hasApproximate = false;
                    } else {
                        result.bodyTelbow.block<3, 1>(0, 3) =
                            (bodyTshoulder * shoulderPelbow.homogeneous()).head<3>();
                        result.bodyTwrist.block<3, 1>(0, 3) =
                            (bodyTshoulder * shoulderPwrist.homogeneous()).head<3>();
                    }
                }
            }

            result.collisionFree = singleArmCollisionFree(pCollisionChecker.get(), result, isLeftArm);
            if (!result.collisionFree) {
                result.exact = false;
                return result;
            }

            if (!result.exact && !hasInterAxisTranslation) {
                result.hasApproximate = armKine->buildApproximateSolution(
                    shoulderTtarget,
                    result.jointCmd,
                    result.approximateJointCmd,
                    result.approximateError,
                    &result.approximateDiagnostics
                );
            }
            return result;
        };

    auto updateExactCandidate =
        [this](ExactArmCandidate& bestCandidate,
           const ArmSampleResult& sampleResult,
           const Eigen::VectorXf& referenceJointCmd,
           float theta) {
            const float jointDistance = computeJointDistance(solverParams_, sampleResult.jointCmd, referenceJointCmd);
            if (!bestCandidate.valid || isDistanceBetter(solverParams_, jointDistance, bestCandidate.jointDistance)) {
                bestCandidate.valid = true;
                bestCandidate.jointDistance = jointDistance;
                bestCandidate.theta = theta;
                bestCandidate.jointCmd = sampleResult.jointCmd;
                bestCandidate.reachClamped = sampleResult.solveDiagnostics.targetWasReachClamped;
            }
        };

    auto updateApproximateCandidate =
        [this](ApproximateArmCandidate& bestCandidate,
           const ArmSampleResult& sampleResult,
           const Eigen::VectorXf& referenceJointCmd,
           float theta) {
            if (!sampleResult.hasApproximate) {
                return;
            }
            if (sampleResult.approximateError > solverParams_.approximateErrorThreshold) {
                return;
            }

            const float jointDistance =
                computeJointDistance(solverParams_, sampleResult.approximateJointCmd, referenceJointCmd);
            if (!bestCandidate.valid || isDistanceBetter(solverParams_, jointDistance, bestCandidate.jointDistance)) {
                bestCandidate.valid = true;
                bestCandidate.jointDistance = jointDistance;
                bestCandidate.error = sampleResult.approximateError;
                bestCandidate.positionError = sampleResult.approximateDiagnostics.positionError;
                bestCandidate.orientationError = sampleResult.approximateDiagnostics.orientationError;
                bestCandidate.theta = theta;
                bestCandidate.jointCmd = sampleResult.approximateJointCmd;
                return;
            }

            if (isDistanceTied(solverParams_, jointDistance, bestCandidate.jointDistance) &&
                sampleResult.approximateError < bestCandidate.error) {
                bestCandidate.valid = true;
                bestCandidate.jointDistance = jointDistance;
                bestCandidate.error = sampleResult.approximateError;
                bestCandidate.positionError = sampleResult.approximateDiagnostics.positionError;
                bestCandidate.orientationError = sampleResult.approximateDiagnostics.orientationError;
                bestCandidate.theta = theta;
                bestCandidate.jointCmd = sampleResult.approximateJointCmd;
            }
        };

    bool left_success = !enableLeft;
    bool right_success = !enableRight;

    ExactArmCandidate bestLeftExact;
    ExactArmCandidate bestRightExact;
    ApproximateArmCandidate bestLeftApproximate;
    ApproximateArmCandidate bestRightApproximate;

    struct SampleStats {
        int samples = 0;
        int exact = 0;
        int analyticCandidates = 0;
        int limitRejected = 0;
        int limitRejectedCandidates = 0;
        int noOverallCandidate = 0;
        int noValidCandidate = 0;
        int triangleInvalid = 0;
        int collision = 0;
        int pairCollision = 0;
        int approximateBuildFailed = 0;
        int approximateOverThreshold = 0;
        int approximateBuilt = 0;
        int reachClamped = 0;
        int firstLimitJoint = -1;
        float firstLimitViolation = 0.0f;
        float firstLimitValue = 0.0f;
        float firstLimitLower = 0.0f;
        float firstLimitUpper = 0.0f;
        float bestApproximateError = std::numeric_limits<float>::infinity();
        float bestApproximatePositionError = 0.0f;
        float bestApproximateOrientationError = 0.0f;
        float bestApproximateTheta = 0.0f;
    } leftStats, rightStats;

    auto recordSampleStats = [this](SampleStats& stats, const ArmSampleResult& result, float theta) {
        ++stats.samples;
        stats.analyticCandidates += result.solveDiagnostics.candidateCount;
        stats.limitRejected += result.solveDiagnostics.limitRejectedCandidateCount > 0;
        stats.limitRejectedCandidates += result.solveDiagnostics.limitRejectedCandidateCount;
        stats.noOverallCandidate += !result.solveDiagnostics.hasOverallCandidate;
        stats.noValidCandidate += !result.solveDiagnostics.hasValidCandidate;
        stats.triangleInvalid += !result.solveDiagnostics.triangleValid;
        stats.collision += !result.collisionFree;
        stats.reachClamped += result.solveDiagnostics.targetWasReachClamped;
        if (stats.firstLimitJoint < 0 && result.solveDiagnostics.firstLimitViolationJoint >= 0) {
            stats.firstLimitJoint = result.solveDiagnostics.firstLimitViolationJoint;
            stats.firstLimitViolation = result.solveDiagnostics.firstLimitViolation;
            stats.firstLimitValue = result.solveDiagnostics.firstLimitJointValue;
            stats.firstLimitLower = result.solveDiagnostics.firstLimitLowerBound;
            stats.firstLimitUpper = result.solveDiagnostics.firstLimitUpperBound;
        }

        if (result.exact || !result.collisionFree) {
            return;
        }
        if (!result.hasApproximate) {
            ++stats.approximateBuildFailed;
            return;
        }

        ++stats.approximateBuilt;
        if (result.approximateError > solverParams_.approximateErrorThreshold) {
            ++stats.approximateOverThreshold;
        }
        if (result.approximateError < stats.bestApproximateError) {
            stats.bestApproximateError = result.approximateError;
            stats.bestApproximatePositionError = result.approximateDiagnostics.positionError;
            stats.bestApproximateOrientationError = result.approximateDiagnostics.orientationError;
            stats.bestApproximateTheta = theta;
        }
    };

    CenterExpandGenerator<float> leftThetaExpand(leftThetaSeed - M_PI/12.0 + 0.01f, leftThetaSeed + M_PI/12.0 - 0.01f);
    //CenterExpandGenerator<float> leftThetaExpand(leftThetaSeed, leftThetaSeed);
    CenterExpandGenerator<float> rightThetaExpand(rightThetaSeed - M_PI/12.0 + 0.01f, rightThetaSeed + M_PI/12.0 - 0.01f);
    //CenterExpandGenerator<float> rightThetaExpand(rightThetaSeed, rightThetaSeed);

    float leftThetaCurrent = leftThetaSeed;
    float rightThetaCurrent = rightThetaSeed;
    bool leftThetaAvailable = !enableLeft;
    bool rightThetaAvailable = !enableRight;

    if (enableLeft) {
        leftThetaExpand.setStart(leftThetaSeed, thetaStep);
        leftThetaAvailable = leftThetaExpand.next(leftThetaCurrent);
    }
    if (enableRight) {
        rightThetaExpand.setStart(rightThetaSeed, thetaStep);
        rightThetaAvailable = rightThetaExpand.next(rightThetaCurrent);
    }

    while ((!left_success || !right_success) && (leftThetaAvailable || rightThetaAvailable)) {
        ArmSampleResult leftResult;
        ArmSampleResult rightResult;

        if (enableLeft && !left_success && leftThetaAvailable) {
            leftResult = evaluateArmSample(
                pLeftArmKine.get(),
                left_ShoulderTtarget,
                left_BodyTshoulder,
                leftJointReference,
                leftThetaCurrent,
                true
            );
            leftStats.exact += leftResult.exact;
            recordSampleStats(leftStats, leftResult, leftThetaCurrent);
        }

        if (enableRight && !right_success && rightThetaAvailable) {
            rightResult = evaluateArmSample(
                pRightArmKine.get(),
                right_ShoulderTtarget,
                right_BodyTshoulder,
                rightJointReference,
                rightThetaCurrent,
                false
            );
            rightStats.exact += rightResult.exact;
            recordSampleStats(rightStats, rightResult, rightThetaCurrent);
        }

#ifdef CHECK_COLLISION
        if (leftResult.enabled && rightResult.enabled && leftResult.exact && rightResult.exact) {
            if (!pairCollisionFree(pCollisionChecker.get(), leftResult, rightResult)) {
                ++leftStats.pairCollision;
                ++rightStats.pairCollision;
                leftResult.exact = false;
                rightResult.exact = false;
            }
        }
#endif

        if (enableLeft && leftThetaAvailable) {
            if (leftResult.exact) {
                updateExactCandidate(
                    bestLeftExact,
                    leftResult,
                    leftJointReference,
                    leftThetaCurrent
                );
            } else {
                updateApproximateCandidate(
                    bestLeftApproximate,
                    leftResult,
                    leftJointReference,
                    leftThetaCurrent
                );
            }
        }

        if (enableRight && rightThetaAvailable) {
            if (rightResult.exact) {
                updateExactCandidate(
                    bestRightExact,
                    rightResult,
                    rightJointReference,
                    rightThetaCurrent
                );
            } else {
                updateApproximateCandidate(
                    bestRightApproximate,
                    rightResult,
                    rightJointReference,
                    rightThetaCurrent
                );
            }
        }

        // 探测模式：所有启用臂都已拿到精确解就停止采样。
        // 正常模式不受影响，仍然跑满全部样本以挑出关节距离最优的候选。
        if (feasibilityProbeOnly &&
            (!enableLeft || bestLeftExact.valid) &&
            (!enableRight || bestRightExact.valid)) {
            break;
        }

        if (enableLeft) {
            leftThetaAvailable = leftThetaExpand.next(leftThetaCurrent);
        } else {
            leftThetaAvailable = false;
        }

        if (enableRight) {
            rightThetaAvailable = rightThetaExpand.next(rightThetaCurrent);
        } else {
            rightThetaAvailable = false;
        }
    }

    if (enableLeft && bestLeftExact.valid) {
        left_jointCmd = bestLeftExact.jointCmd;
        leftThetaSeed = bestLeftExact.theta;
        left_success = true;
    } else if (enableLeft && bestLeftApproximate.valid) {
        left_jointCmd = bestLeftApproximate.jointCmd;
        leftThetaSeed = leftThetaSeedInput;
        left_success = true;
    }

    if (enableRight && bestRightExact.valid) {
        right_jointCmd = bestRightExact.jointCmd;
        rightThetaSeed = bestRightExact.theta;
        right_success = true;
    } else if (enableRight && bestRightApproximate.valid) {
        right_jointCmd = bestRightApproximate.jointCmd;
        rightThetaSeed = rightThetaSeedInput;
        right_success = true;
    }

    if (pCollisionChecker->gripperCapsulesEnabled()) {
        // 左右最优解可能来自不同 theta，近似解也可能替换原始解析候选。
        // 最终按实际选中关节重新检查，冲突不发布；缺段不改变历史 free 选解。
        ArmSampleResult leftFinal, rightFinal;
        leftFinal.enabled = enableLeft && left_success;
        rightFinal.enabled = enableRight && right_success;
        if (leftFinal.enabled &&
            (!populateCollisionSample(*pLeftArmKine, left_BodyTshoulder,
                left_jointCmd, pLeftArmKine->analyticToTargetPose_,
                pLeftArmKine->trackingTransformValid_,
                *pCollisionChecker, leftFinal) ||
             !singleArmCollisionFree(pCollisionChecker.get(), leftFinal, true))) {
            left_success = false;
            leftFinal.enabled = false;
        }
        if (rightFinal.enabled &&
            (!populateCollisionSample(*pRightArmKine, right_BodyTshoulder,
                right_jointCmd, pRightArmKine->analyticToTargetPose_,
                pRightArmKine->trackingTransformValid_,
                *pCollisionChecker, rightFinal) ||
             !singleArmCollisionFree(pCollisionChecker.get(), rightFinal, false))) {
            right_success = false;
            rightFinal.enabled = false;
        }
        if (!pairCollisionFree(pCollisionChecker.get(), leftFinal, rightFinal)) {
            left_success = false;
            right_success = false;
        }
        if (enableLeft && !left_success) {
            bestLeftExact.valid = false;
            bestLeftApproximate.valid = false;
            leftThetaSeed = leftThetaSeedInput;
        }
        if (enableRight && !right_success) {
            bestRightExact.valid = false;
            bestRightApproximate.valid = false;
            rightThetaSeed = rightThetaSeedInput;
        }
    }

    // 回传精确性与近似误差。未启用侧保持 exact=false、误差 infinity，
    // 由调用方按「未启用即视为满足」的语义自行处理。
    if (detail != nullptr) {
        detail->leftSuccess = left_success;
        detail->rightSuccess = right_success;
        detail->leftExact = enableLeft && bestLeftExact.valid;
        detail->rightExact = enableRight && bestRightExact.valid;
        detail->leftReachClamped = enableLeft && bestLeftExact.valid && bestLeftExact.reachClamped;
        detail->rightReachClamped = enableRight && bestRightExact.valid && bestRightExact.reachClamped;
        if (enableLeft && bestLeftApproximate.valid) {
            detail->leftApproximateError = bestLeftApproximate.error;
        }
        if (enableRight && bestRightApproximate.valid) {
            detail->rightApproximateError = bestRightApproximate.error;
        }
    }

    auto logArmDiagnostics = [this](
        const char* name,
        bool enabled,
        bool success,
        float seedInput,
        float seedOutput,
        const SampleStats& stats,
        const ExactArmCandidate& exactCandidate,
        const ApproximateArmCandidate& approximateCandidate
    ) {
        if (!enabled) {
            return;
        }
        (void) seedOutput;

        static thread_local std::chrono::steady_clock::time_point lastSuccessLeft;
        static thread_local std::chrono::steady_clock::time_point lastSuccessRight;
        static thread_local std::chrono::steady_clock::time_point lastFailureLeft;
        static thread_local std::chrono::steady_clock::time_point lastFailureRight;
        static thread_local std::chrono::steady_clock::time_point lastJumpLeft;
        static thread_local std::chrono::steady_clock::time_point lastJumpRight;
        static thread_local std::string lastSuccessKeyLeft;
        static thread_local std::string lastSuccessKeyRight;
        static thread_local std::string lastFailureKeyLeft;
        static thread_local std::string lastFailureKeyRight;
        static thread_local std::string lastJumpKeyLeft;
        static thread_local std::string lastJumpKeyRight;
        static thread_local float previousThetaLeft = 0.0f;
        static thread_local float previousThetaRight = 0.0f;
        static thread_local bool hasPreviousThetaLeft = false;
        static thread_local bool hasPreviousThetaRight = false;

        const bool isLeft = std::string(name) == "left";
        auto& lastSuccess = isLeft ? lastSuccessLeft : lastSuccessRight;
        auto& lastFailure = isLeft ? lastFailureLeft : lastFailureRight;
        auto& lastJump = isLeft ? lastJumpLeft : lastJumpRight;
        auto& lastSuccessKey = isLeft ? lastSuccessKeyLeft : lastSuccessKeyRight;
        auto& lastFailureKey = isLeft ? lastFailureKeyLeft : lastFailureKeyRight;
        auto& lastJumpKey = isLeft ? lastJumpKeyLeft : lastJumpKeyRight;
        auto& previousTheta = isLeft ? previousThetaLeft : previousThetaRight;
        auto& hasPreviousTheta = isLeft ? hasPreviousThetaLeft : hasPreviousThetaRight;

        const float selectedTheta = exactCandidate.valid ? exactCandidate.theta :
            (approximateCandidate.valid ? approximateCandidate.theta : seedInput);
        const float thetaDelta = hasPreviousTheta ? minAngleDiff(selectedTheta, previousTheta) : 0.0f;
        if (hasPreviousTheta && thetaDelta > 0.15f &&
            shouldLogDiagnostic(lastJump, lastJumpKey, "theta_jump", std::chrono::milliseconds(500))) {
            LOG_WARN(
                "[IK_DIAG][%s] theta jump=%.6f rad previous=%.6f selected=%.6f seed_in=%.6f seed_out=%.6f",
                name, thetaDelta, previousTheta, selectedTheta, seedInput, seedOutput);
        }

        if (success) {
            lastFailure = std::chrono::steady_clock::time_point{};
            lastFailureKey.clear();
            if (shouldLogDiagnostic(lastSuccess, lastSuccessKey, "success", std::chrono::milliseconds(500))) {
                if (exactCandidate.valid) {
                    LOG_INFO(
                        "[IK_DIAG][%s] success=exact theta=%.6f seed_in=%.6f seed_out=%.6f samples=%d exact_samples=%d limit_reject_samples=%d collision_samples=%d joint_distance=%.6f",
                        name, exactCandidate.theta, seedInput, seedOutput, stats.samples, stats.exact,
                        stats.limitRejected, stats.collision, exactCandidate.jointDistance);
                } else {
                    LOG_INFO(
                        "[IK_DIAG][%s] success=approximate theta=%.6f seed_in=%.6f seed_out=%.6f samples=%d weighted_error=%.6f position_error=%.6f orientation_error_proxy=%.6f threshold=%.6f",
                        name, approximateCandidate.theta, seedInput, seedOutput, stats.samples,
                        approximateCandidate.error, approximateCandidate.positionError,
                        approximateCandidate.orientationError, solverParams_.approximateErrorThreshold);
                }
            }
        } else {
            lastSuccess = std::chrono::steady_clock::time_point{};
            lastSuccessKey.clear();
            const std::string failureKey =
                (stats.pairCollision > 0) ? "pair_collision" :
                (stats.collision > 0) ? "collision" :
                (stats.approximateOverThreshold > 0) ? "approx_over_threshold" :
                (stats.approximateBuildFailed > 0) ? "approx_build_failed" :
                (stats.triangleInvalid > 0) ? "triangle_invalid" :
                (stats.limitRejected > 0) ? "joint_limit" : "no_exact_candidate";
            if (shouldLogDiagnostic(lastFailure, lastFailureKey, failureKey, std::chrono::seconds(1))) {
                LOG_WARN(
                    "[IK_DIAG][%s] success=0 seed_in=%.6f seed_out=%.6f samples=%d analytic_candidates=%d exact_samples=%d no_overall=%d no_valid=%d limit_reject_samples=%d limit_reject_candidates=%d first_limit_joint=%d first_limit_value=%.6f first_limit_range=[%.6f,%.6f] first_limit_violation=%.6f triangle_invalid=%d reach_clamped=%d collision_samples=%d pair_collision_samples=%d approx_built=%d approx_build_failed=%d approx_over_threshold=%d best_approx_theta=%.6f best_approx_error=%.6f position_error=%.6f orientation_error_proxy=%.6f threshold=%.6f",
                    name, seedInput, seedOutput, stats.samples, stats.analyticCandidates, stats.exact,
                    stats.noOverallCandidate, stats.noValidCandidate, stats.limitRejected,
                    stats.limitRejectedCandidates, stats.firstLimitJoint, stats.firstLimitValue, stats.firstLimitLower,
                    stats.firstLimitUpper, stats.firstLimitViolation, stats.triangleInvalid,
                    stats.reachClamped, stats.collision, stats.pairCollision, stats.approximateBuilt,
                    stats.approximateBuildFailed, stats.approximateOverThreshold, stats.bestApproximateTheta,
                    std::isfinite(stats.bestApproximateError) ? stats.bestApproximateError : std::numeric_limits<float>::quiet_NaN(),
                    std::isfinite(stats.bestApproximateError) ? stats.bestApproximatePositionError : std::numeric_limits<float>::quiet_NaN(),
                    std::isfinite(stats.bestApproximateError) ? stats.bestApproximateOrientationError : std::numeric_limits<float>::quiet_NaN(),
                    solverParams_.approximateErrorThreshold);
            }
        }

        previousTheta = selectedTheta;
        hasPreviousTheta = true;
    };

    // Keep direct topic-driven tracking inside the preferred mirrored branch.
    // Theta is periodic: project equivalent values such as 2*pi-epsilon back to
    // the near-zero side before clamping, otherwise the next seed may jump to
    // the far end of the preferred branch.
    // 显式夹爪检查失败必须原样保留输入 seed，包括推荐区间外的周期等价值。
    if (!pCollisionChecker->gripperCapsulesEnabled() || !enableLeft ||
        left_success) {
        leftThetaSeed = projectEquivalentAngleToRange(
            leftThetaSeed,
            solverParams_.recommendedLeftThetaMin,
            solverParams_.recommendedLeftThetaMax);
    }
    if (!pCollisionChecker->gripperCapsulesEnabled() || !enableRight ||
        right_success) {
        rightThetaSeed = projectEquivalentAngleToRange(
            rightThetaSeed,
            solverParams_.recommendedRightThetaMin,
            solverParams_.recommendedRightThetaMax);
    }

    // 探测模式跳过诊断：试解会污染 logArmDiagnostics 的函数局部 static
    // （previousTheta 的跳变告警与限流 key），产生虚假告警并干扰正式求解的限流。
    if (!feasibilityProbeOnly) {
        logArmDiagnostics(
            "left", enableLeft, left_success, leftThetaSeedInput, leftThetaSeed,
            leftStats, bestLeftExact, bestLeftApproximate);
        logArmDiagnostics(
            "right", enableRight, right_success, rightThetaSeedInput, rightThetaSeed,
            rightStats, bestRightExact, bestRightApproximate);
    }

    set(_height, _pitch, _yaw, leftThetaSeed, rightThetaSeed);
    return {left_success, right_success};
}
