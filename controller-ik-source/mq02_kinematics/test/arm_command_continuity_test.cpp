#include "hotel_fixture.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"
#include "common/constraints/arm67_joint_limit.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

// 求解器输入是解析腕点；与话题控制点比较时，目标和 FK 必须同时撤销末端偏置。
Eigen::Matrix4f targetOffset(const YAML::Node& config, bool left = true)
{
    Eigen::Matrix4f offset;
    const auto matrix = config[left ? "left_arm" : "right_arm"]
        ["target_pose_link8_T_ee"];
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            offset(row, col) = matrix[row][col].as<float>();
        }
    }
    return offset;
}

// 测试评分直接由完整位姿构造，避免复用旧的关节越限误差作为 oracle。
float trackingCost(const YAML::Node& config, const Eigen::Matrix4f& actual,
                   const Eigen::Matrix4f& goal, bool left = true)
{
    const Eigen::Matrix4f inverse_offset = targetOffset(config, left).inverse();
    const Eigen::Matrix4f actual_link = actual * inverse_offset;
    const Eigen::Matrix4f goal_link = goal * inverse_offset;
    const float position_squared =
        (actual_link.block<3, 1>(0, 3) - goal_link.block<3, 1>(0, 3)).squaredNorm();
    const float angle = Eigen::AngleAxisf(
        goal_link.block<3, 3>(0, 0).transpose() *
        actual_link.block<3, 3>(0, 0)).angle();
    const auto weights = config[left ? "left_arm" : "right_arm"]["approximate_ik"];
    return weights["position_weight"].as<float>() * position_squared +
        weights["orientation_weight"].as<float>() * angle * angle;
}

// 0928/b，12:28:15.375 的 link9 目标和 15.356 已发布指令。
// 目标只变化约 4.5 mm/6.3 deg，旧求解器的 J7 却变化 1.513 rad。
Eigen::Matrix4f recordedTarget(const YAML::Node& config)
{
    Eigen::Matrix4f target = Eigen::Matrix4f::Identity();
    target.block<3, 1>(0, 3) << -0.0516805928f, 0.759226798f, 0.0410915796f;
    target.block<3, 3>(0, 0) = Eigen::Quaternionf(
        0.193525123f, 0.698219747f, 0.615287221f, -0.310578248f)
        .normalized().toRotationMatrix();
    return target * targetOffset(config);
}

Eigen::VectorXf recordedReference()
{
    return (Eigen::VectorXf(7) << 0.0362153351f, 1.34061027f,
        1.47933972f, -0.370546579f, 0.500251353f, 0.733038187f,
        -1.51843619f).finished();
}

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct SolveOutcome {
    std::pair<bool, bool> success;
    Eigen::VectorXf left;
    Eigen::VectorXf right;
    float left_seed = 1.25f;
    float right_seed = 2.0f;
    WholeBodySolveResult detail;
};

// 测试直接传入发布历史，隔离反馈时序和 ROS 包装层；禁用侧保留原值供掩码验证。
SolveOutcome solve(WholeBodyKinematic& model,
                   const ArmCommandContinuity& history,
                   const Eigen::Matrix4f& left_target,
                   const Eigen::Matrix4f& right_target,
                   bool left_enabled, bool right_enabled,
                   float left_seed = 1.25f, float right_seed = 2.0f)
{
    SolveOutcome out;
    out.left = recordedReference();
    out.right = recordedReference();
    out.left_seed = left_seed;
    out.right_seed = right_seed;
    out.success = model.solveWithThetaSampling(
        history, out.left, out.right, left_target, right_target,
        left_enabled, right_enabled, 0.0f, 0.0f, 0.0f,
        out.left_seed, out.right_seed, 0.05f, &out.detail, false);
    return out;
}

// FK 只用来制造附近可达目标，不充当几何一致性 oracle。
Eigen::Matrix4f targetFromJoint(WholeBodyKinematic& model,
                               const Eigen::VectorXf& joint, bool left)
{
    Eigen::Matrix4f target;
    require(model.forwardBodyTargetPose(joint, left, 0.0f, 0.0f, 0.0f, target),
            "FK fixture must be finite");
    return target;
}

float thetaFromJoint(WholeBodyKinematic& model,
                     const Eigen::VectorXf& joint, bool left)
{
    auto* arm = left ? model.pLeftArmKine.get() : model.pRightArmKine.get();
    Eigen::Matrix4f target;
    float theta = 0.0f;
    require(arm->forwardTargetPose(joint, target) &&
                arm->estimateThetaFromJoint(target, joint, theta),
            "theta fixture must be recoverable");
    return theta;
}

void checkRecordedLimitedAdvance(const YAML::Node& config)
{
    WholeBodyKinematic model(config);
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference[0] = recordedReference();
    const Eigen::VectorXf history_before = history.reference[0];
    const auto goal = recordedTarget(config);
    const auto out = solve(model, history, goal, Eigen::Matrix4f::Identity(), true, false);
    const float delta = (out.left - history.reference[0]).cwiseAbs().maxCoeff();
    std::cout << "recorded frame max joint step: " << delta << " rad\n";
    require(out.success.first && out.left.allFinite() && delta > 1e-5f &&
                delta <= 0.100001f,
            "recorded frame must produce a continuous finite command");
    require(out.detail.leftTargetLimited && !out.detail.leftHeld &&
                !out.detail.leftExact,
            "local tracking must not claim exact original-target success");
    const float before = trackingCost(config,
        targetFromJoint(model, history_before, true), goal);
    const float after = trackingCost(config,
        targetFromJoint(model, out.left, true), goal);
    require(std::isfinite(after) && after < before - 1e-7f,
            "local tracking must reduce weighted true link9 pose error");
    require(out.left_seed == 1.25f,
            "limited tracking must preserve the input theta seed");
    require((history.reference[0].array() == history_before.array()).all() &&
                history.reference[1].size() == 0,
            "local search must not commit publication history");
    require(!out.detail.rightHeld && !out.detail.rightExact &&
                !out.detail.rightTargetLimited && out.right_seed == 2.0f &&
                (out.right.array() == recordedReference().array()).all(),
            "single-arm probes must not change the disabled arm command or seed");
}

void checkTrueHoldAndRecovery(const YAML::Node& config)
{
    WholeBodyKinematic model(config);
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference[0] = recordedReference();
    // 目标已经位于历史 FK，错误的 theta 搜索窗口找不到连续解；邻域搜索
    // 也不能改善零残差，因此必须保持而非伪造推进或污染 seed。
    const auto held = solve(model, history,
                            targetFromJoint(model, history.reference[0], true),
                            Eigen::Matrix4f::Identity(), true, false, 0.0f);
    require(held.success.first && held.detail.leftHeld &&
                !held.detail.leftTargetLimited && !held.detail.leftExact &&
                held.left.allFinite(),
            "zero-residual target with unavailable theta branch must hold");
    require(held.left_seed == 0.0f &&
                (held.left.array() == history.reference[0].array()).all(),
            "true hold must preserve command and theta seed");
    history.recordPublished({true, false}, {true, false}, held.left, held.right);
    Eigen::VectorXf nearby = held.left;
    nearby(4) += 0.02f;
    nearby(6) += 0.02f;
    const auto recovered = solve(model, history, targetFromJoint(model, nearby, true),
                                 Eigen::Matrix4f::Identity(), true, false,
                                 thetaFromJoint(model, held.left, true));
    require(recovered.success.first && !recovered.detail.leftHeld &&
                recovered.left.allFinite(),
            "nearby reachable target must resume following after hold");
    const float recovery_delta = (recovered.left - held.left).cwiseAbs().maxCoeff();
    require(recovery_delta > 1e-4f && recovery_delta <= 0.100001f,
            "recovery must move without exceeding continuity bound");
}

// 旧中间目标路径始终沿用同一 theta 窗口；窗口不含当前臂型时，即使
// 腕关节附近存在精确可达目标也会保持。邻域跟随不应依赖该窗口才能迈步。
void checkProgressOutsideThetaWindow(const YAML::Node& config)
{
    WholeBodyKinematic model(config);
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference[0] = recordedReference();
    Eigen::VectorXf desired = history.reference[0];
    desired(4) += 0.02f;
    desired(6) += 0.02f;
    const auto goal = targetFromJoint(model, desired, true);
    const auto before = targetFromJoint(model, history.reference[0], true);
    const auto out = solve(model, history, goal, Eigen::Matrix4f::Identity(),
                           true, false, 0.0f);
    const auto after = targetFromJoint(model, out.left, true);
    const float before_angle = Eigen::AngleAxisf(
        before.block<3, 3>(0, 0).transpose() * goal.block<3, 3>(0, 0)).angle();
    const float after_angle = Eigen::AngleAxisf(
        after.block<3, 3>(0, 0).transpose() * goal.block<3, 3>(0, 0)).angle();
    require(out.success.first && !out.detail.leftHeld &&
                after_angle < before_angle * 0.5f &&
                (out.left - history.reference[0]).cwiseAbs().maxCoeff() <= 0.100001f,
            "nearby wrist target must advance even outside the theta window");
    require(out.left_seed == 0.0f,
            "local approximate tracking must preserve the input theta seed");
}

// 旧闭环回放第 178 帧开始连续保持 15 帧；固定当时发布历史与目标，
// 验证实际停顿场景存在可执行的下降方向，而非仅用合成目标证明会运动。
void checkRecordedHoldFrame(const YAML::Node& config)
{
    WholeBodyKinematic model(config);
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference[0] = (Eigen::VectorXf(7) <<
        0.228917718f, 0.978739977f, 0.016198935f, -0.487287760f,
        -1.307846785f, 0.732928693f, -0.898822784f).finished();
    Eigen::Matrix4f target = Eigen::Matrix4f::Identity();
    target.block<3, 1>(0, 3) << 0.210250055f, 0.839284151f, 0.217183935f;
    target.block<3, 3>(0, 0) = Eigen::Quaternionf(
        0.640512693f, 0.249949625f, 0.681622666f, 0.250318231f)
        .normalized().toRotationMatrix();
    const Eigen::Matrix4f goal = target * targetOffset(config);
    const float before = trackingCost(config,
        targetFromJoint(model, history.reference[0], true), goal);
    const auto out = solve(model, history, goal, Eigen::Matrix4f::Identity(),
                           true, false, 0.200000003f);
    const float after = trackingCost(config,
        targetFromJoint(model, out.left, true), goal);
    require(out.success.first && out.left.allFinite() && !out.detail.leftHeld &&
                (out.left - history.reference[0]).cwiseAbs().maxCoeff() <= 0.100001f &&
                after < before - 1e-7f,
            "recorded hold frame must find a continuous link9-error descent step");
    if (out.detail.leftTargetLimited) {
        require(out.left_seed == 0.200000003f,
                "recorded local tracking must preserve the original seed");
    }
}

// 单项零权重合法：位置与姿态分别可以独立控制。两项均零没有优化目标，
// 非有限/负权重也无法定义有效代价，必须在连续求解入口明确拒绝。
void checkTrackingWeights(const YAML::Node& config)
{
    for (bool position_only : {true, false}) {
        YAML::Node weighted = YAML::Clone(config);
        weighted["left_arm"]["approximate_ik"]["position_weight"] =
            position_only ? 1.0f : 0.0f;
        weighted["left_arm"]["approximate_ik"]["orientation_weight"] =
            position_only ? 0.0f : 0.2f;
        WholeBodyKinematic model(weighted);
        ArmCommandContinuity history;
        history.maxJointStep = 0.1f;
        history.reference[0] = recordedReference();
        Eigen::VectorXf desired = history.reference[0];
        desired(4) -= 0.15f;
        desired(6) += 0.1f;
        const auto goal = targetFromJoint(model, desired, true);
        const float before = trackingCost(weighted,
            targetFromJoint(model, history.reference[0], true), goal);
        const auto out = solve(model, history, goal, Eigen::Matrix4f::Identity(),
                               true, false, 0.0f);
        const float after = trackingCost(weighted,
            targetFromJoint(model, out.left, true), goal);
        require(before > 1e-6f && out.success.first && out.left.allFinite() &&
                    after < before - 1e-7f &&
                    (out.left - history.reference[0]).cwiseAbs().maxCoeff() <= 0.100001f,
                "one zero task weight must allow progress in the weighted component");
    }
    for (const char* key : {"position_weight", "orientation_weight"}) {
        for (const char* value : {"-.1", ".nan", ".inf"}) {
            YAML::Node bad = YAML::Clone(config);
            bad["left_arm"]["approximate_ik"][key] = YAML::Load(value);
            WholeBodyKinematic model(bad);
            ArmCommandContinuity history;
            history.maxJointStep = 0.1f;
            history.reference[0] = recordedReference();
            bool rejected = false;
            try {
                solve(model, history, recordedTarget(config),
                      Eigen::Matrix4f::Identity(), true, false);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "invalid task weight must reject continuous solving");
        }
    }
    YAML::Node zero = YAML::Clone(config);
    zero["left_arm"]["approximate_ik"]["position_weight"] = 0.0f;
    zero["left_arm"]["approximate_ik"]["orientation_weight"] = 0.0f;
    WholeBodyKinematic model(zero);
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference[0] = recordedReference();
    bool rejected = false;
    try {
        solve(model, history, recordedTarget(config),
              Eigen::Matrix4f::Identity(), true, false);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "two zero task weights must reject continuous solving");
}

// 腕点平移完全相同，旋转却会通过非零 TCP 杠杆改变 link9 的位置。
// 位置单项评分若错用腕点，将误认为已经到达并保持。
void checkControlPointOffset(const YAML::Node& config)
{
    YAML::Node position_only = YAML::Clone(config);
    position_only["left_arm"]["approximate_ik"]["orientation_weight"] = 0.0f;
    WholeBodyKinematic model(position_only);
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference[0] = recordedReference();
    Eigen::VectorXf desired = history.reference[0];
    desired(4) -= 0.2f;
    const auto before_pose = targetFromJoint(model, history.reference[0], true);
    const auto goal = targetFromJoint(model, desired, true);
    require((before_pose.block<3, 1>(0, 3) - goal.block<3, 1>(0, 3)).norm() < 1e-7f,
            "control-point fixture must keep the analytic wrist position fixed");
    const float before = trackingCost(position_only, before_pose, goal);
    require(before > 1e-5f,
            "fixed-wrist orientation change must move the topic control point");
    const auto out = solve(model, history, goal, Eigen::Matrix4f::Identity(),
                           true, false, 0.0f);
    const float after = trackingCost(position_only,
        targetFromJoint(model, out.left, true), goal);
    require(out.success.first && !out.detail.leftHeld && after < before - 1e-7f,
            "position-only tracking must optimize link9 rather than the analytic wrist");

    YAML::Node bad = YAML::Clone(config);
    bad["left_arm"]["target_pose_link8_T_ee"][3][3] = 0.0f;
    WholeBodyKinematic invalid_model(bad);
    bool rejected = false;
    try {
        solve(invalid_model, history, goal, Eigen::Matrix4f::Identity(), true, false);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "non-rigid topic-control-point offset must reject continuous solving");
}

// SO(3) 对数接近 pi 时轴符号敏感；应得到有限、有界的下降步，不能
// 因有限差分跨越分支而发布 NaN 或超过整帧关节步长预算。
void checkNearPiRotation(const YAML::Node& config)
{
    WholeBodyKinematic model(config);
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference[0] = recordedReference();
    const auto before_pose = targetFromJoint(model, history.reference[0], true);
    for (float angle : {static_cast<float>(M_PI) - 1e-4f,
                        -static_cast<float>(M_PI) + 1e-4f}) {
        Eigen::Matrix4f goal = before_pose;
        goal.block<3, 3>(0, 0) = before_pose.block<3, 3>(0, 0) *
            Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitX()).toRotationMatrix();
        const auto out = solve(model, history, goal, Eigen::Matrix4f::Identity(),
                               true, false, 0.0f);
        require(out.success.first && out.left.allFinite() &&
                    (out.left - history.reference[0]).cwiseAbs().maxCoeff() <= 0.100001f,
                "near-pi task error must produce a finite bounded command");
        require(trackingCost(config, targetFromJoint(model, out.left, true), goal) <
                    trackingCost(config, before_pose, goal) - 1e-6f,
                "near-pi task error must find a descent step on either log branch");
    }
}

// 一帧中的多次优化不能累计越过 q_prev±step；跨帧则必须允许发布历史
// 推进，避免把启动参考永久固定而停在第一帧的盒子边界。
void checkRepeatedTrackingBudget(const YAML::Node& config)
{
    WholeBodyKinematic model(config);
    ArmCommandContinuity history;
    history.maxJointStep = 0.03f;
    history.reference[0] = recordedReference();
    const Eigen::VectorXf initial = history.reference[0];
    Eigen::VectorXf desired = initial;
    desired(4) -= 0.6f;
    desired(6) += 0.3f;
    const auto goal = targetFromJoint(model, desired, true);
    float seed = 0.0f;
    const float initial_cost = trackingCost(config,
        targetFromJoint(model, initial, true), goal);
    for (int frame = 0; frame < 16; ++frame) {
        const Eigen::VectorXf previous = history.reference[0];
        const float before = trackingCost(config,
            targetFromJoint(model, previous, true), goal);
        const auto out = solve(model, history, goal, Eigen::Matrix4f::Identity(),
                               true, false, seed);
        const float after = trackingCost(config,
            targetFromJoint(model, out.left, true), goal);
        require(out.success.first && out.left.allFinite() &&
                    (out.left - previous).cwiseAbs().maxCoeff() <= 0.030001f &&
                    after <= before + 1e-7f,
                "all local iterations must share the same per-publication step budget");
        require((history.reference[0].array() == previous.array()).all(),
                "solver must not advance publication history itself");
        if (out.detail.leftTargetLimited || out.detail.leftHeld) {
            require(out.left_seed == seed,
                    "limited or held tracking must not advance theta seed");
        }
        seed = out.left_seed;
        history.recordPublished({true, false},
            {out.success.first, out.success.second}, out.left, out.right);
    }
    require((history.reference[0] - initial).cwiseAbs().maxCoeff() > 0.06f &&
                trackingCost(config, targetFromJoint(model, history.reference[0], true),
                             goal) < initial_cost * 0.5f,
            "published history must allow cumulative progress beyond the first step box");
}

// MZ2603 生产配置关闭耦合，因此显式打开并附加腕部零位，锁定投影
// 使用 canonical 动态边界、发布步长使用 physical 数值差的两个约束。
void checkCoupledLimitWithOffsets(const YAML::Node& config)
{
    YAML::Node coupled = YAML::Clone(config);
    coupled["left_arm"]["coupled_joint6_with_joint7"] = true;
    coupled["left_arm"]["joint_zero_offset"] =
        std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.02f, -0.04f};
    WholeBodyKinematic model(coupled);
    auto* arm = model.pLeftArmKine.get();
    Eigen::VectorXf canonical = arm->physicalToCanonical(recordedReference());
    canonical(5) = 0.4f;
    canonical(6) = static_cast<float>(
        mq03::GetArm7BoundsFromArm6Rad(canonical(5)).upper_rad) - 1e-3f;
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference[0] = arm->canonicalToPhysical(canonical);
    Eigen::VectorXf desired = canonical;
    desired(5) += 0.2f;
    desired(6) += 0.1f;
    const auto goal = targetFromJoint(model, arm->canonicalToPhysical(desired), true);
    const float before = trackingCost(coupled,
        targetFromJoint(model, history.reference[0], true), goal);
    const auto out = solve(model, history, goal, Eigen::Matrix4f::Identity(),
                           true, false, 0.0f);
    require(out.success.first && out.left.allFinite() &&
                (out.left - history.reference[0]).cwiseAbs().maxCoeff() <= 0.100001f,
            "coupled-limit projection must retain the physical publication step bound");
    const Eigen::VectorXf actual = arm->physicalToCanonical(out.left);
    const auto limit = mq03::GetArm7BoundsFromArm6Rad(actual(5));
    require(actual(6) >= limit.lower_rad - 1e-6 &&
                actual(6) <= limit.upper_rad + 1e-6 &&
                trackingCost(coupled, targetFromJoint(model, out.left, true), goal) <
                    before - 1e-7f,
            "tracking must improve while honoring the offset-corrected J6/J7 boundary");
    if (out.detail.leftTargetLimited) {
        require(out.left_seed == 0.0f,
                "coupled-limit local tracking must preserve theta seed");
    }
    history.reference[0](6) += 0.015f;
    const Eigen::VectorXf real = history.reference[0];
    const auto repaired = solve(model, history, goal, Eigen::Matrix4f::Identity(),
                                true, false, 0.0f);
    require(repaired.success.first &&
                (repaired.left - real).cwiseAbs().maxCoeff() <= 0.1f,
            "coupled J7 overshoot must recover within the real physical step budget");
    const auto repaired_canonical = arm->physicalToCanonical(repaired.left);
    const auto repaired_limit = mq03::GetArm7BoundsFromArm6Rad(repaired_canonical(5));
    require(repaired_canonical(6) >= repaired_limit.lower_rad - 1e-6 &&
                repaired_canonical(6) <= repaired_limit.upper_rad + 1e-6,
            "repaired J7 must honor the final J6-dependent limit with offsets");
}

// 径向配置约束的是移除肩轴间平移后的二连杆有效长度。余弦定理在
// 这里仅作为关节空间保护区间的 oracle，不替代独立 URDF 几何回归。
float effectiveArmRadius(SingleArmKinematic& arm,
                         const Eigen::VectorXf& physical)
{
    const float elbow = arm.physicalToCanonical(physical)(3);
    return std::sqrt(arm.l1 * arm.l1 + arm.l2 * arm.l2 +
                     2.0f * arm.l1 * arm.l2 * std::cos(elbow));
}

// 正常参考不得越过配置伸展裕度；历史参考已经越界时允许保持和回归，
// 但不允许进一步伸直。左右两侧均加 J4 零位，防止把物理角当弯曲幅度。
void checkReachMarginDuringTracking(const YAML::Node& config)
{
    YAML::Node calibrated = YAML::Clone(config);
    for (const char* side : {"left_arm", "right_arm"}) {
        calibrated[side]["joint_zero_offset"] =
            std::vector<float>{0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f};
    }
    WholeBodyKinematic model(calibrated);
    for (bool left : {true, false}) {
        auto& arm = *(left ? model.pLeftArmKine : model.pRightArmKine);
        const int index = left ? 0 : 1;
        const float sign = left ? -1.0f : 1.0f;
        Eigen::VectorXf physical = recordedReference();
        if (!left) {
            for (int joint : {1, 3, 5, 6}) {
                physical(joint) *= -1.0f;
            }
        }
        Eigen::VectorXf canonical = arm.physicalToCanonical(physical);
        const float upper = calibrated[left ? "left_arm" : "right_arm"]
            ["length_upper"].as<float>();
        Eigen::Matrix4f left_shoulder, right_shoulder, waist;
        float waist1 = 0.0f, waist2 = 0.0f, waist3 = 0.0f;
        model.pWaistKine->forward(waist1, waist2, waist3,
                                 left_shoulder, right_shoulder, waist);
        const Eigen::Matrix4f shoulder = left ? left_shoulder : right_shoulder;
        const auto outwardTarget = [&](const Eigen::VectorXf& reference) {
            Eigen::Matrix4f target;
            require(arm.forwardTargetPose(reference, target),
                    "radial-limit fixture FK must succeed");
            target.block<3, 1>(0, 3) *= 1.8f;
            return (shoulder * target).eval();
        };
        const auto run = [&](ArmCommandContinuity& history,
                             const Eigen::Matrix4f& target) {
            const auto out = solve(model, history, target, target, left, !left,
                                   0.0f, 2.0f);
            const auto& command = left ? out.left : out.right;
            require((left ? out.success.first : out.success.second) &&
                        command.allFinite() &&
                        (command - history.reference[index]).cwiseAbs().maxCoeff()
                            <= 0.100001f,
                    "radial protection must retain a finite continuous publication");
            history.recordPublished({left, !left},
                {out.success.first, out.success.second}, out.left, out.right);
            return out;
        };

        ArmCommandContinuity history;
        history.maxJointStep = 0.1f;
        canonical(3) = sign * 0.55f;
        history.reference[index] = arm.canonicalToPhysical(canonical);
        const auto far_goal = outwardTarget(history.reference[index]);
        for (int frame = 0; frame < 8; ++frame) {
            run(history, far_goal);
            require(effectiveArmRadius(arm, history.reference[index]) <= upper + 2e-6f,
                    "repeated far-target tracking must preserve the extension margin");
        }

        canonical(3) = sign * 0.2f;
        history.reference[index] = arm.canonicalToPhysical(canonical);
        const Eigen::VectorXf outside = history.reference[index];
        const float original_radius = effectiveArmRadius(arm, outside);
        require(original_radius > upper + 1e-3f,
                "legacy-reference fixture must lie beyond the radial soft boundary");
        const auto own_goal = targetFromJoint(model, outside, left);
        const auto held = run(history, own_goal);
        require((left ? held.detail.leftHeld : held.detail.rightHeld) &&
                    (history.reference[index].array() == outside.array()).all(),
                "existing out-of-margin reference must remain a valid zero-error hold");
        const auto farther_goal = outwardTarget(outside);
        for (int frame = 0; frame < 4; ++frame) {
            run(history, farther_goal);
            require(effectiveArmRadius(arm, history.reference[index]) <=
                        original_radius + 2e-6f,
                    "existing out-of-margin reference must not extend farther");
        }
        canonical(3) = sign * 0.55f;
        const auto inward_goal = targetFromJoint(
            model, arm.canonicalToPhysical(canonical), left);
        for (int frame = 0; frame < 8; ++frame) {
            run(history, inward_goal);
            require(effectiveArmRadius(arm, history.reference[index]) <=
                        original_radius + 2e-6f,
                    "return from an out-of-margin reference must retain the guard");
        }
        require(effectiveArmRadius(arm, history.reference[index]) <
                    original_radius - 1e-3f,
                "out-of-margin history must be able to return toward a bent-arm target");
    }
}

void checkBothSides(const YAML::Node& config)
{
    WholeBodyKinematic model(config);
    for (bool left_side : {true, false}) {
        ArmCommandContinuity history;
        history.maxJointStep = 0.1f;
        Eigen::VectorXf reference = recordedReference();
        if (!left_side) {
            reference(1) *= -1.0f;
            reference(3) *= -1.0f;
            reference(5) *= -1.0f;
            reference(6) *= -1.0f;
        }
        history.reference[left_side ? 0 : 1] = reference;
        Eigen::VectorXf target_joint = reference;
        target_joint(4) -= 1.0f;
        const auto target = targetFromJoint(model, target_joint, left_side);
        const float seed = thetaFromJoint(model, reference, left_side);
        const auto out = solve(model, history, target, target, left_side, !left_side,
                               seed, seed);
        const auto& command = left_side ? out.left : out.right;
        require((left_side ? out.success.first : out.success.second) &&
                    command.allFinite() &&
                    (command - reference).cwiseAbs().maxCoeff() <= 0.100001f,
                "both arms must enforce the same finite command step bound");
    }
}

void checkInvalidReferences(const YAML::Node& config)
{
    WholeBodyKinematic model(config);
    std::vector<Eigen::VectorXf> invalid(4, recordedReference());
    invalid[0](0) = std::numeric_limits<float>::quiet_NaN();
    invalid[1].resize(6);
    invalid[2](0) = 10.0f;
    // 与正常关节姿态旋转等价，但实际发布差为 2*pi，且超出了物理限位。
    invalid[3](4) += 2.0f * static_cast<float>(M_PI);
    for (const auto& reference : invalid) {
        ArmCommandContinuity history;
        history.maxJointStep = 0.1f;
        history.reference[0] = reference;
        const auto out = solve(model, history, recordedTarget(config),
                               Eigen::Matrix4f::Identity(), true, false);
        require(!out.success.first && !out.detail.leftHeld && !out.detail.leftExact,
                "invalid or 2*pi-shifted reference must not become a safe hold");
    }

    Eigen::VectorXf right_reference = recordedReference();
    for (int joint : {1, 3, 5, 6}) {
        right_reference(joint) *= -1.0f;
    }
    const auto left_target = targetFromJoint(model, recordedReference(), true);
    const auto right_target = targetFromJoint(model, right_reference, false);
    const float left_seed = thetaFromJoint(model, recordedReference(), true);
    const float right_seed = thetaFromJoint(model, right_reference, false);
    for (bool invalid_left : {true, false}) {
        ArmCommandContinuity history;
        history.maxJointStep = 0.1f;
        history.reference = {recordedReference(), right_reference};
        history.reference[invalid_left ? 0 : 1](0) =
            std::numeric_limits<float>::quiet_NaN();
        const auto out = solve(model, history, left_target, right_target,
                               true, true, left_seed, right_seed);
        require(!(invalid_left ? out.success.first : out.success.second) &&
                    !(invalid_left ? out.detail.leftHeld : out.detail.rightHeld),
                "invalid arm reference must fail its own side");
        const auto& healthy_command = invalid_left ? out.right : out.left;
        const auto& healthy_reference = history.reference[invalid_left ? 1 : 0];
        require((invalid_left ? out.success.second : out.success.first) &&
                    healthy_command.allFinite() &&
                    (healthy_command - healthy_reference).cwiseAbs().maxCoeff() <= 0.100001f,
                "invalid reference on one arm must not suppress the healthy arm");
    }
}

void checkHistoryLifecycle()
{
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    Eigen::VectorXf first = recordedReference();
    Eigen::VectorXf second = first;
    second(4) += 0.01f;
    history.beginTarget({true, true}, first, second);
    require((history.reference[0].array() == first.array()).all() &&
                (history.reference[1].array() == second.array()).all(),
            "first enabled frame must anchor finite feedback");
    history.beginTarget({true, true}, second, first);
    require((history.reference[0].array() == first.array()).all(),
            "later feedback must not overwrite publication history");
    history.recordPublished({true, true}, {true, false}, second, first);
    require((history.reference[0].array() == second.array()).all() &&
                (history.reference[1].array() == second.array()).all(),
            "only successful enabled publications may advance history");
    history.beginTarget({false, true}, first, first);
    require(history.reference[0].size() == 0,
            "disabled arm must clear history");
    history.beginTarget({true, true}, first, first);
    require((history.reference[0].array() == first.array()).all(),
            "re-enabled arm must re-anchor current feedback");
    history.reset();
    require(history.reference[0].size() == 0 && history.reference[1].size() == 0 &&
                history.maxJointStep == 0.1f,
            "reset must clear both histories and retain configuration");
    Eigen::VectorXf nan_feedback = first;
    nan_feedback(0) = std::numeric_limits<float>::quiet_NaN();
    history.beginTarget({true, true}, nan_feedback, Eigen::VectorXf::Zero(6));
    require(history.reference[0].size() == 0 && history.reference[1].size() == 0,
            "invalid feedback must not initialize history");
}

void checkConfiguration(const YAML::Node& config)
{
    for (float value : {0.025f, 0.1f, 1.0f}) {
        YAML::Node configured = YAML::Clone(config);
        configured["solver_params"]["solver_params"]["arm_continuity_max_joint_step"] = value;
        WholeBodyKinematic model(configured);
        require(model.armContinuityMaxJointStep() == value,
                "configured joint step must be exposed unchanged");
    }
    for (const char* value : {"0", "-.1", "3.2", ".nan", ".inf", "invalid"}) {
        YAML::Node bad = YAML::Clone(config);
        bad["solver_params"]["solver_params"]["arm_continuity_max_joint_step"] =
            YAML::Load(value);
        bool rejected = false;
        try {
            WholeBodyKinematic model(bad);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "invalid continuity configuration must reject startup");
    }
    // All missing-key forms must fail before generic YAML fallback can apply.
    for (int missing_level = 0; missing_level < 3; ++missing_level) {
        YAML::Node missing = YAML::Clone(config);
        if (missing_level == 0) {
            missing["solver_params"]["solver_params"].remove(
                "arm_continuity_max_joint_step");
        } else if (missing_level == 1) {
            missing["solver_params"].remove("solver_params");
        } else {
            missing.remove("solver_params");
        }
        bool rejected = false;
        try {
            WholeBodyKinematic model(missing);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "missing continuity configuration must reject startup");
    }
    WholeBodyKinematic model(config);
    for (float step : {0.0f, -0.1f, 3.2f,
                       std::numeric_limits<float>::quiet_NaN(),
                       std::numeric_limits<float>::infinity()}) {
        ArmCommandContinuity history;
        history.maxJointStep = step;
        history.reference = {recordedReference(), recordedReference()};
        bool rejected = false;
        try {
            solve(model, history, recordedTarget(config),
                  Eigen::Matrix4f::Identity(), true, false);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "invalid public continuity context must be rejected");
    }
}

// 重合的两条前臂各自远离躯干，但彼此相撞。先证明各侧单独可用，
// 再验证组合检查连历史保持也拒绝，避免双侧最终候选绕过碰撞检查。
void checkPairCollision(const YAML::Node& config)
{
    YAML::Node paired = YAML::Clone(config);
    paired["right_arm"] = YAML::Clone(paired["left_arm"]);
    paired["shoulder_offset"]["right_joint2_offset"] =
        paired["shoulder_offset"]["left_joint2_offset"].as<float>();
    paired["waist_shoulder"]["right_waist_T_shoulder"] =
        YAML::Clone(paired["waist_shoulder"]["left_waist_T_shoulder"]);
    WholeBodyKinematic model(paired);
    ArmCommandContinuity history;
    history.maxJointStep = 0.1f;
    history.reference = {recordedReference(), recordedReference()};
    const auto target = targetFromJoint(model, recordedReference(), true);
    const float seed = thetaFromJoint(model, recordedReference(), true);
    const auto left = solve(model, history, target, target, true, false, seed, seed);
    const auto right = solve(model, history, target, target, false, true, seed, seed);
    require(left.success.first && right.success.second,
            "pair-collision fixture must be safe for each arm alone");
    const auto pair = solve(model, history, target, target, true, true, seed, seed);
    require(!pair.success.first && !pair.success.second &&
                !pair.detail.leftHeld && !pair.detail.rightHeld &&
                !pair.detail.leftExact && !pair.detail.rightExact,
            "colliding final pair and colliding history must both be rejected");
}

}  // namespace

// Test the real command-producing API: repair must not silently expand the
// budget by measuring only from the corrected reference.
void checkSmallReferenceOvershoot(const YAML::Node& config)
{
    WholeBodyKinematic model(config);
    for (bool left : {true, false}) {
        const auto arm = config[left ? "left_arm" : "right_arm"];
        const auto home = config["general_config"][left ?
            "reset_home_left_qpos" : "reset_home_right_qpos"];
        for (float sign : {-1.0f, 1.0f}) {
            const float boundary = arm[sign < 0 ? "joint_lower_bound" :
                "joint_upper_bound"][5].as<float>() * static_cast<float>(M_PI) / 180.0f;
            for (float overshoot : {0.014f, 0.095f, 0.11f}) {
                Eigen::VectorXf real = Eigen::VectorXf::Zero(7);
                for (int i = 0; i < 7; ++i) real[i] = home[i].as<float>();
                real[5] = boundary + sign * overshoot;
                Eigen::VectorXf goal = real;
                goal[5] = boundary - sign * 0.15f;
                ArmCommandContinuity history;
                history.maxJointStep = 0.1f;
                history.reference[left ? 0 : 1] = real;
                const auto target = targetFromJoint(model, goal, left);
                const auto out = solve(model, history, target, target, left, !left);
                const bool success = left ? out.success.first : out.success.second;
                require((history.reference[left ? 0 : 1].array() == real.array()).all(),
                        "repair must not mutate real publication history");
                if (overshoot > history.maxJointStep) {
                    require(!success, "large overshoot must remain rejected");
                    continue;
                }
                require(success, "small J6 overshoot must recover on either side");
                const auto& command = left ? out.left : out.right;
                require((command - real).cwiseAbs().maxCoeff() <= 0.1f,
                        "repair plus tracking must fit the original real-reference budget");
                require(sign * (command[5] - boundary) <= 0.0f,
                        "recovery must return inside the nearest boundary");
                require(std::abs(command[5] - boundary) < 0.1f,
                        "recovery must not jump to the opposite boundary");
                require(!(left ? out.detail.leftHeld : out.detail.rightHeld),
                        "moving a repaired reference is not a hold");
            }
        }
    }
}

int main()
{
    try {
        YAML::Node config = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
            "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
        // 固定录包时的算法权重，避免用户后续调 YAML 让回归悄悄失去触发条件。
        config["left_arm"]["approximate_ik"]["orientation_weight"] = 0.2f;
        checkSmallReferenceOvershoot(config);
        checkRecordedLimitedAdvance(config);
        checkRecordedHoldFrame(config);
        checkProgressOutsideThetaWindow(config);
        checkTrueHoldAndRecovery(config);
        checkTrackingWeights(config);
        checkControlPointOffset(config);
        checkNearPiRotation(config);
        checkRepeatedTrackingBudget(config);
        checkCoupledLimitWithOffsets(config);
        checkReachMarginDuringTracking(config);
        checkBothSides(config);
        checkInvalidReferences(config);
        checkHistoryLifecycle();
        checkConfiguration(config);
        checkPairCollision(config);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
