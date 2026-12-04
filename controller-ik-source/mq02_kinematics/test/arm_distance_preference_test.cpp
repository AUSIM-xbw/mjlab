#include "hotel_fixture.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// 来自 0928/b 的上一发布指令；腕部限位使下一目标不能在一个连续步内到达。
Eigen::VectorXf recordedReference()
{
    return (Eigen::VectorXf(7) << 0.0362153351f, 1.34061027f,
        1.47933972f, -0.370546579f, 0.500251353f, 0.733038187f,
        -1.51843619f).finished();
}

// 求解接口使用解析腕点，评分使用原话题控制点；两者需撤销同一末端偏置。
Eigen::Matrix4f targetOffset(const YAML::Node& config)
{
    Eigen::Matrix4f offset;
    const auto matrix = config["left_arm"]["target_pose_link8_T_ee"];
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            offset(row, col) = matrix[row][col].as<float>();
        }
    }
    return offset;
}

Eigen::Matrix4f recordedTarget(const YAML::Node& config)
{
    Eigen::Matrix4f target = Eigen::Matrix4f::Identity();
    target.block<3, 1>(0, 3) << -0.0516805928f, 0.759226798f,
        0.0410915796f;
    target.block<3, 3>(0, 0) = Eigen::Quaternionf(
        0.193525123f, 0.698219747f, 0.615287221f, -0.310578248f)
        .normalized().toRotationMatrix();
    return target * targetOffset(config);
}

float weightedDistance(const Eigen::VectorXf& q,
                       const Eigen::VectorXf& reference, float weight)
{
    const Eigen::VectorXf delta = q - reference;
    return std::sqrt(weight * delta.head(3).squaredNorm() +
                     delta.tail(4).squaredNorm());
}

// FK 只用来比较同模型的控制目标残差，不作为独立几何正确性 oracle。
float trackingCost(WholeBodyKinematic& model, const YAML::Node& config,
                   const Eigen::VectorXf& q, const Eigen::Matrix4f& goal)
{
    Eigen::Matrix4f actual;
    require(model.forwardBodyTargetPose(q, true, 0.0f, 0.0f, 0.0f, actual),
            "tracking fixture FK must succeed");
    const Eigen::Matrix4f inverse = targetOffset(config).inverse();
    actual = (actual * inverse).eval();
    const Eigen::Matrix4f target = goal * inverse;
    const float angle = Eigen::AngleAxisf(
        target.block<3, 3>(0, 0).transpose() *
        actual.block<3, 3>(0, 0)).angle();
    const auto weights = config["left_arm"]["approximate_ik"];
    return weights["position_weight"].as<float>() *
        (actual.block<3, 1>(0, 3) - target.block<3, 1>(0, 3)).squaredNorm() +
        weights["orientation_weight"].as<float>() * angle * angle;
}

struct Outcome {
    Eigen::VectorXf joint;
    float error_before = 0.0f;
    float error_after = 0.0f;
};

// 每次重新构造模型以真正经过 YAML 加载，而非直接调用排序 helper。
Outcome solve(const YAML::Node& base, const Eigen::VectorXf& reference,
              const Eigen::Matrix4f& target, float weight, float tolerance,
              float step = 0.1f)
{
    YAML::Node config = YAML::Clone(base);
    auto params = config["solver_params"]["solver_params"];
    params["shoulder_joint_weight"] = weight;
    params["joint_distance_tie_break_epsilon"] = tolerance;
    params["arm_continuity_max_joint_step"] = step;
    WholeBodyKinematic model(config);
    ArmCommandContinuity history;
    history.maxJointStep = model.armContinuityMaxJointStep();
    history.reference[0] = reference;
    Outcome out;
    out.joint = reference;
    Eigen::VectorXf right = reference;
    float left_seed = 1.25f;
    float right_seed = 2.0f;
    WholeBodySolveResult detail;
    const auto success = model.solveWithThetaSampling(
        history, out.joint, right, target, Eigen::Matrix4f::Identity(), true, false,
        0.0f, 0.0f, 0.0f, left_seed, right_seed, 0.05f, &detail,
        false);
    require(success.first && out.joint.allFinite(),
            "distance preference must keep a finite tracking command");
    const float delta = (out.joint - reference).cwiseAbs().maxCoeff();
    require(delta <= step + 1e-6f, "preference must obey configured hard step");
    require((history.reference[0].array() == reference.array()).all(),
            "solver must not update the supplied publication history");
    out.error_before = trackingCost(model, config, reference, target);
    out.error_after = trackingCost(model, config, out.joint, target);
    require(delta > 1e-5f && !detail.leftHeld &&
                out.error_after < out.error_before - 1e-7f,
            "zero-distance reference must not defeat useful progress");
    return out;
}

// 容差为零时找到最小距离，增大到 0.03 只允许在这个固定带内换取误差改善。
// 10 仅用于测试构造误差优先对照组，不是生产配置。
void checkDistanceBand(const YAML::Node& config)
{
    const auto reference = recordedReference();
    const auto target = recordedTarget(config);
    const auto nearest = solve(config, reference, target, 8.0f, 0.0f);
    const auto preferred = solve(config, reference, target, 8.0f, 0.03f);
    const auto error_first = solve(config, reference, target, 8.0f, 10.0f);
    const float minimum = weightedDistance(nearest.joint, reference, 8.0f);
    const float selected = weightedDistance(preferred.joint, reference, 8.0f);
    const float error_distance = weightedDistance(error_first.joint, reference, 8.0f);
    std::cout << "distance tolerance fixture: minimum=" << minimum
              << " default=" << selected << " error-first=" << error_distance
              << " E=" << preferred.error_after << '\n';
    require(selected <= minimum + 0.030002f,
            "default preference must stay in global minimum distance band");
    require(selected + 1e-4f < error_distance,
            "distance preference must reject a farther lower-error candidate");
    require(error_first.error_after <= preferred.error_after + 1e-6f,
            "relaxed distance band must permit the lower-error alternative");
    // 第二帧模拟发布成功，确保距离偏好不会变成第一帧之后永久保持。
    const auto next = solve(config, preferred.joint, target, 8.0f, 0.03f);
    require(next.error_after < preferred.error_after - 1e-7f,
            "distance preference must continue improving on the next frame");
    solve(config, reference, target, 8.0f, 0.03f, 0.025f);
}

// 同一个可达 FK 目标在当前步长内只能部分跟随；肩部加权应改变真实输出，
// 而不只是让一个独立距离 helper 给出不同数字。
void checkShoulderWeight(const YAML::Node& config)
{
    const auto reference = recordedReference();
    const Eigen::VectorXf goal_joint = (Eigen::VectorXf(7) <<
        0.0780096f, 1.51902f, 1.34809f, -0.513466f,
        0.390781f, 0.453329f, -1.70134f).finished();
    WholeBodyKinematic model(config);
    Eigen::Matrix4f target;
    require(model.forwardBodyTargetPose(goal_joint, true, 0.0f, 0.0f, 0.0f,
                                       target), "weight fixture FK must succeed");
    const auto equal = solve(config, reference, target, 1.0f, 0.03f);
    const auto shoulder = solve(config, reference, target, 8.0f, 0.03f);
    const float equal_distance = weightedDistance(equal.joint, reference, 8.0f);
    const float shoulder_distance = weightedDistance(shoulder.joint, reference, 8.0f);
    std::cout << "shoulder weight fixture: D8(weight=1)=" << equal_distance
              << " D8(weight=8)=" << shoulder_distance << '\n';
    require(shoulder_distance + 0.01f < equal_distance,
            "weight 8 must favor a smaller shoulder-weighted movement");
    require((shoulder.joint - reference).head(3).norm() + 0.01f <
                (equal.joint - reference).head(3).norm(),
            "weight 8 must reduce actual J1/J2/J3 movement in this fixture");
}

// 这一目标存在距离相近、误差不同的安全候选：0.03 容差应允许略多运动。
void checkToleranceChangesSelection(const YAML::Node& config)
{
    const auto reference = recordedReference();
    const Eigen::VectorXf goal_joint = (Eigen::VectorXf(7) <<
        0.408710f, 1.58903f, 1.31600f, -0.711825f,
        0.129213f, 0.976809f, -1.43880f).finished();
    WholeBodyKinematic model(config);
    Eigen::Matrix4f target;
    require(model.forwardBodyTargetPose(goal_joint, true, 0.0f, 0.0f, 0.0f,
                                       target), "tolerance fixture FK must succeed");
    const auto nearest = solve(config, reference, target, 8.0f, 0.0f);
    const auto tolerant = solve(config, reference, target, 8.0f, 0.03f);
    const float minimum = weightedDistance(nearest.joint, reference, 8.0f);
    const float selected = weightedDistance(tolerant.joint, reference, 8.0f);
    std::cout << "nonzero tolerance fixture: D0=" << minimum
              << " D0.03=" << selected << " E0=" << nearest.error_after
              << " E0.03=" << tolerant.error_after << '\n';
    require(selected > minimum + 1e-4f && selected <= minimum + 0.030002f,
            "0.03 tolerance must allow a different candidate inside its band");
    require(tolerant.error_after < nearest.error_after - 1e-7f,
            "distance tolerance must trade a little movement for less error");
}

}  // namespace

int main()
{
    try {
        YAML::Node config = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
            "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
        config["left_arm"]["approximate_ik"]["orientation_weight"] = 0.2f;
        checkDistanceBand(config);
        checkShoulderWeight(config);
        checkToleranceChangesSelection(config);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
