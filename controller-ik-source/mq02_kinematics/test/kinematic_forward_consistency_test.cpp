#include "hotel_fixture.h"
#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

#include "common/robot_model/global_params.h"
#include "common/config/analytic_ik_config.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"
#include "common/robot_model/transform_utils.h"

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Coordinate-conversion tests start at a geometrically valid nearby state; the
// command-producing API must never bypass its configured per-frame bound merely
// to construct a fixture. Raw analytic IK is used only for this initial state.
Eigen::VectorXf referenceForTarget(SingleArmKinematic& arm,
                                 const Eigen::Matrix4f& target, float& seed)
{
    Eigen::VectorXf joint = Eigen::VectorXf::Zero(7);
    Eigen::Matrix4f elbow;
    Eigen::Matrix4f wrist;
    for (float theta = 0.0f; theta < 2.0f * static_cast<float>(M_PI);
         theta += 0.05f) {
        if (arm.solve(target, joint, theta, elbow, wrist)) {
            seed = theta;
            return joint;
        }
    }
    throw std::runtime_error("coordinate fixture has no exact analytic reference");
}

double rotationDistanceRad(const Eigen::Matrix4f& from, const Eigen::Matrix4f& to)
{
    const Eigen::Matrix3f delta =
        from.block<3, 3>(0, 0).transpose() * to.block<3, 3>(0, 0);
    const double cos_angle = std::clamp(
        (static_cast<double>(delta.trace()) - 1.0) * 0.5,
        -1.0,
        1.0);
    return std::acos(cos_angle);
}

Eigen::Matrix3f rotationX(float angle)
{
    return Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitX()).toRotationMatrix();
}

Eigen::Matrix3f rotationY(float angle)
{
    return Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitY()).toRotationMatrix();
}

Eigen::Matrix3f rotationZ(float angle)
{
    return Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitZ()).toRotationMatrix();
}

struct Mz2603ArmSample {
    const char* name = "";
    Eigen::Matrix<float, 7, 1> canonical_joint;
};

Eigen::VectorXf mz2603PhysicalJoint(
    const Eigen::Matrix<float, 7, 1>& canonical_joint,
    bool is_left)
{
    // oracle 的 canonical_joint 是解析链内部角度。物理 J2 还包含左右相反的
    // 15 度安装偏置，其余关节只需按 YAML 的 joint_direction 反变换。
    static const Eigen::Matrix<float, 7, 1> kLeftDirection =
        (Eigen::Matrix<float, 7, 1>() << 1.0f, -1.0f, 1.0f, -1.0f,
         1.0f, 1.0f, 1.0f).finished();
    static const Eigen::Matrix<float, 7, 1> kRightDirection =
        (Eigen::Matrix<float, 7, 1>() << 1.0f, 1.0f, 1.0f, 1.0f,
         1.0f, -1.0f, -1.0f).finished();
    constexpr float kJoint2Offset = static_cast<float>(M_PI / 12.0);

    Eigen::VectorXf physical = canonical_joint.cwiseProduct(
        is_left ? kLeftDirection : kRightDirection);
    physical[1] += is_left ? kJoint2Offset : -kJoint2Offset;
    return physical;
}

Eigen::Matrix4f mz2603SimplifiedArmReference(
    const Eigen::Matrix<float, 7, 1>& q,
    bool is_left,
    const Eigen::Vector3f& shoulder_inter_axis_translation,
    float upper_arm_length = 0.330f,
    float lower_arm_length = 0.264f)
{
    // MZ2603 的 J1/J2 转轴不共点：URDF 中的 15 mm 平移随 J1 旋转，但不随
    // J2/J3 旋转，所以必须放在 Rz(q1) 之后、Ry(q2) 之前。旧球肩模型遗漏
    // 这一项后，位置误差会随 q1 和臂展增长；姿态链则始终不受影响。
    const float elbow_direction = is_left ? -1.0f : 1.0f;
    const Eigen::Matrix3f joint1_rotation = rotationZ(q[0]);
    const Eigen::Matrix3f shoulder_rotation =
        joint1_rotation * rotationY(q[1]) * rotationX(q[2]);
    const Eigen::Matrix3f elbow_rotation =
        rotationZ(elbow_direction * q[3]);
    const Eigen::Matrix3f wrist_rotation =
        rotationX(q[4]) * rotationY(q[5]) * rotationZ(q[6]);

    Eigen::Matrix4f oracle = Eigen::Matrix4f::Identity();
    oracle.block<3, 3>(0, 0) =
        shoulder_rotation * elbow_rotation * wrist_rotation;
    oracle.block<3, 1>(0, 3) =
        joint1_rotation * shoulder_inter_axis_translation +
        shoulder_rotation.col(0) * upper_arm_length +
        shoulder_rotation * elbow_rotation.col(0) * lower_arm_length;
    return oracle;
}

Eigen::Matrix4f mz2603SimplifiedBodyShoulderReference(
    bool is_left,
    float waist1_yaw,
    float waist2_pitch,
    float waist3_roll)
{
    // 这是非共点肩部算法的简化链参考，不是完整 URDF 的独立真值。
    // 完整逐关节链（含腰部轴间平移和固定腕部偏置）由
    // mz2603_urdf_consistency_test 单独验证。
    constexpr float kBaseLinkZWaist = 0.1411f;
    constexpr float kShoulderJoint2MountOffset =
        static_cast<float>(-M_PI / 12.0);
    constexpr float kShoulderY = 0.217177714f;
    constexpr float kShoulderZ = 0.361008887f;

    Eigen::Matrix4f body_t_waist = Eigen::Matrix4f::Identity();
    body_t_waist.block<3, 3>(0, 0) =
        rotationZ(waist1_yaw) * rotationY(waist2_pitch) * rotationX(waist3_roll);
    body_t_waist(2, 3) = kBaseLinkZWaist;

    Eigen::Matrix4f waist_t_raw_shoulder = Eigen::Matrix4f::Identity();
    if (is_left) {
        waist_t_raw_shoulder.block<3, 3>(0, 0) <<
            0.0f, -1.0f, 0.0f,
            0.0f, 0.0f, 1.0f,
            -1.0f, 0.0f, 0.0f;
        waist_t_raw_shoulder.block<3, 1>(0, 3) <<
            0.0f, kShoulderY, kShoulderZ;
    } else {
        waist_t_raw_shoulder.block<3, 3>(0, 0) <<
            0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, -1.0f,
            -1.0f, 0.0f, 0.0f;
        waist_t_raw_shoulder.block<3, 1>(0, 3) <<
            0.0f, -kShoulderY, kShoulderZ;
    }

    Eigen::Matrix4f joint2_mount_rotation = Eigen::Matrix4f::Identity();
    joint2_mount_rotation.block<3, 3>(0, 0) =
        rotationY(kShoulderJoint2MountOffset);
    return body_t_waist * waist_t_raw_shoulder * joint2_mount_rotation;
}

bool poseMatches(
    const char* name,
    const Eigen::Matrix4f& actual,
    const Eigen::Matrix4f& expected,
    double position_tolerance = 1e-5,
    double rotation_tolerance = 1e-5)
{
    const double position_error =
        (actual.block<3, 1>(0, 3) - expected.block<3, 1>(0, 3)).norm();
    // 两个 float 旋转矩阵相同到 1e-7 时，trace->acos 会因 1 附近的条件数
    // 报出约 1e-3 rad 的伪角误差；oracle 回归直接比较矩阵元素更稳定。
    const double rotation_error =
        (actual.block<3, 3>(0, 0) - expected.block<3, 3>(0, 0))
            .cwiseAbs()
            .maxCoeff();
    if (position_error > position_tolerance || rotation_error > rotation_tolerance) {
        // CTest 不启动 morphilog，失败信息同时写 stderr，避免仅有 exit 1。
        std::fprintf(stderr, "%s mismatch: position=%g rotation_matrix=%g\n",
                     name, position_error, rotation_error);
        LOG_ERROR(
            "%s mismatch: position_error=%f rotation_matrix_error=%f",
            name,
            position_error,
            rotation_error);
        return false;
    }
    return true;
}

bool checkArmForwardConsistency(
    const std::string& name,
    const YAML::Node& config,
    const Eigen::Matrix4f& shoulder_t_target,
    float theta)
{
    SingleArmKinematic arm(config);

    Eigen::VectorXf joint_cmd;
    Eigen::Matrix4f shoulder_t_elbow = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f shoulder_t_wrist = Eigen::Matrix4f::Identity();
    const bool solved = arm.solve(
        shoulder_t_target,
        joint_cmd,
        theta,
        shoulder_t_elbow,
        shoulder_t_wrist);
    if (!solved) {
        LOG_ERROR("%s IK setup target did not solve", name.c_str());
        return false;
    }

    Eigen::Matrix4f shoulder_t_fk = Eigen::Matrix4f::Identity();
    if (!arm.forwardTargetPose(joint_cmd, shoulder_t_fk)) {
        LOG_ERROR("%s forwardTargetPose returned false", name.c_str());
        return false;
    }

    const double pos_error =
        (shoulder_t_fk.block<3, 1>(0, 3) -
         shoulder_t_target.block<3, 1>(0, 3)).norm();
    const double rot_error = rotationDistanceRad(shoulder_t_fk, shoulder_t_target);
    if (pos_error > 1e-4 || rot_error > 1e-4) {
        LOG_ERROR("%s forward mismatch, pos_error=%f, rot_error=%f",
                  name.c_str(), pos_error, rot_error);
        return false;
    }

    return true;
}

bool checkBodyTargetStaysFixedWhenWaistHeightChanges()
{
    const YAML::Node config = loadHotelConfig(
        std::string(PROJECT_SOURCE_DIR) + "/config/MZ2501_V1.0/analytic_ik_service_node.yaml");
    WholeBodyKinematic whole_body(config);

    float initial_height = 0.10f;
    float changed_height = 0.20f;
    float pitch = 0.05f;
    float yaw = -0.04f;
    Eigen::Matrix4f left_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f body_t_waist = Eigen::Matrix4f::Identity();
    whole_body.pWaistKine->forward(
        initial_height,
        pitch,
        yaw,
        left_body_t_shoulder,
        right_body_t_shoulder,
        body_t_waist);

    Eigen::Matrix4f left_shoulder_t_target = Eigen::Matrix4f::Identity();
    left_shoulder_t_target.block<3, 3>(0, 0) =
        (Eigen::AngleAxisf(0.10f, Eigen::Vector3f::UnitZ()) *
         Eigen::AngleAxisf(-0.12f, Eigen::Vector3f::UnitY()) *
         Eigen::AngleAxisf(0.08f, Eigen::Vector3f::UnitX()))
            .toRotationMatrix();
    left_shoulder_t_target.block<3, 1>(0, 3) = Eigen::Vector3f(0.34f, -0.03f, 0.08f);

    const Eigen::Matrix4f left_body_t_target = left_body_t_shoulder * left_shoulder_t_target;
    Eigen::VectorXf left_joint_cmd = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
    Eigen::VectorXf right_joint_cmd = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
    float left_theta_seed = 0.7f;
    float right_theta_seed = 2.4f;

    Eigen::Matrix4f changed_shoulder, unused_shoulder, unused_waist;
    whole_body.pWaistKine->forward(changed_height, pitch, yaw,
        changed_shoulder, unused_shoulder, unused_waist);
    left_joint_cmd = referenceForTarget(*whole_body.pLeftArmKine,
        changed_shoulder.inverse() * left_body_t_target, left_theta_seed);
    ArmCommandContinuity history;
    history.maxJointStep = whole_body.armContinuityMaxJointStep();
    history.reference = {left_joint_cmd, right_joint_cmd};

    const auto result = whole_body.solveWithThetaSampling(
        history,
        left_joint_cmd,
        right_joint_cmd,
        left_body_t_target,
        Eigen::Matrix4f::Identity(),
        true,
        false,
        changed_height,
        pitch,
        yaw,
        left_theta_seed,
        right_theta_seed,
        0.05f);

    if (!result.first) {
        LOG_ERROR("left IK did not solve after waist height changed");
        return false;
    }

    Eigen::Matrix4f changed_left_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f changed_right_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f changed_body_t_waist = Eigen::Matrix4f::Identity();
    whole_body.pWaistKine->forward(
        changed_height,
        pitch,
        yaw,
        changed_left_body_t_shoulder,
        changed_right_body_t_shoulder,
        changed_body_t_waist);

    Eigen::Matrix4f solved_left_shoulder_t_target = Eigen::Matrix4f::Identity();
    if (!whole_body.pLeftArmKine->forwardTargetPose(
            left_joint_cmd,
            solved_left_shoulder_t_target)) {
        LOG_ERROR("left forwardTargetPose failed after waist height changed");
        return false;
    }

    const Eigen::Matrix4f solved_left_body_t_target =
        changed_left_body_t_shoulder * solved_left_shoulder_t_target;
    const double pos_error =
        (solved_left_body_t_target.block<3, 1>(0, 3) -
         left_body_t_target.block<3, 1>(0, 3)).norm();
    const double rot_error = rotationDistanceRad(solved_left_body_t_target, left_body_t_target);
    if (pos_error > 1e-4 || rot_error > 1e-4) {
        LOG_ERROR("body target changed after waist height update, pos_error=%f, rot_error=%f",
                  pos_error, rot_error);
        return false;
    }

    return true;
}

std::array<Mz2603ArmSample, 3> mz2603ShoulderRegressionSamples()
{
    // q1=0 锁定零位；正、负 q1 防止把 d12 错放到 Rz(q1) 之前。
    // 大肘角是近姿态，小肘角是远姿态，覆盖用户报告的距离放大区间。
    return {{
        {"q1_zero_near",
         (Eigen::Matrix<float, 7, 1>() <<
              0.0f, 0.15f, -0.10f, 1.35f, 0.20f, -0.12f, 0.08f)
             .finished()},
        {"q1_positive_far",
         (Eigen::Matrix<float, 7, 1>() <<
              0.75f, 0.20f, 0.15f, 0.45f, -0.18f, 0.16f, -0.11f)
             .finished()},
        {"q1_negative_mid",
         (Eigen::Matrix<float, 7, 1>() <<
              -0.65f, -0.18f, -0.12f, 0.85f, 0.14f, -0.10f, 0.13f)
             .finished()},
    }};
}

bool checkMz2603NonIntersectingShoulderAgainstReference()
{
    YAML::Node config = YAML::Clone(loadHotelConfig(
        std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2603_V1.0/analytic_ik_service_node.yaml"));

    // 这些数值是本测试的输入，不依赖工作区 YAML 是否已同步修改。
    // l1/l2/length_upper 继续保持原值；新增项只描述 J1->J2 的非共点轴平移。
    config["waist_shoulder"]["base_link_Z_waist"] = 0.1411f;
    config["waist_shoulder"].remove("base_link_X_waist");
    config["waist_shoulder"].remove("pitch_roll_axis_distance");
    const std::vector<float> d12 = {0.015f, 0.0f, 0.0f};
    config["left_arm"]["shoulder_inter_axis_translation"] = d12;
    config["right_arm"]["shoulder_inter_axis_translation"] = d12;
    config["left_arm"]["l1"] = 0.330f;
    config["right_arm"]["l1"] = 0.330f;
    config["left_arm"]["l2"] = 0.264f;
    config["right_arm"]["l2"] = 0.264f;
    config["left_arm"]["length_upper"] = 0.584f;
    config["right_arm"]["length_upper"] = 0.584f;
    config["waist_shoulder"]["left_waist_T_shoulder"]["p"] =
        std::vector<float>{0.0f, 0.217177714f, 0.361008887f};
    config["waist_shoulder"]["right_waist_T_shoulder"]["p"] =
        std::vector<float>{0.0f, -0.217177714f, 0.361008887f};

    WholeBodyKinematic whole_body(config);
    constexpr float kWaist1Yaw = 0.21f;
    constexpr float kWaist2Pitch = 0.08f;
    constexpr float kWaist3Roll = -0.12f;
    float waist1 = kWaist1Yaw;
    float waist2 = kWaist2Pitch;
    float waist3 = kWaist3Roll;
    Eigen::Matrix4f left_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f body_t_waist = Eigen::Matrix4f::Identity();
    whole_body.pWaistKine->forward(
        waist1,
        waist2,
        waist3,
        left_body_t_shoulder,
        right_body_t_shoulder,
        body_t_waist);

    bool passed = true;
    for (const bool is_left : {true, false}) {
        SingleArmKinematic& arm =
            is_left ? *whole_body.pLeftArmKine : *whole_body.pRightArmKine;
        const Eigen::Matrix4f& body_t_shoulder =
            is_left ? left_body_t_shoulder : right_body_t_shoulder;
        const Eigen::Matrix4f oracle_body_t_shoulder =
            mz2603SimplifiedBodyShoulderReference(
                is_left,
                kWaist1Yaw,
                kWaist2Pitch,
                kWaist3Roll);
        const std::string side = is_left ? "left" : "right";
        passed = poseMatches(
                     (side + " MZ2603 body-to-shoulder oracle").c_str(),
                     body_t_shoulder,
                     oracle_body_t_shoulder) &&
                 passed;

        for (const Mz2603ArmSample& sample : mz2603ShoulderRegressionSamples()) {
            const Eigen::VectorXf physical_joint =
                mz2603PhysicalJoint(sample.canonical_joint, is_left);
            Eigen::Matrix4f actual_shoulder_t_target = Eigen::Matrix4f::Identity();
            if (!arm.forwardTargetPose(physical_joint, actual_shoulder_t_target)) {
                LOG_ERROR(
                    "%s %s forwardTargetPose returned false",
                    side.c_str(),
                    sample.name);
                passed = false;
                continue;
            }

            const Eigen::Matrix4f oracle_shoulder_t_target =
                mz2603SimplifiedArmReference(
                    sample.canonical_joint,
                    is_left,
                    Eigen::Vector3f(0.015f, 0.0f, 0.0f));
            const std::string local_name =
                side + " " + sample.name + " local simplified reference";
            passed = poseMatches(
                         local_name.c_str(),
                         actual_shoulder_t_target,
                         oracle_shoulder_t_target) &&
                     passed;

            const std::string body_name =
                side + " " + sample.name + " whole-body simplified reference";
            passed = poseMatches(
                         body_name.c_str(),
                         body_t_shoulder * actual_shoulder_t_target,
                         oracle_body_t_shoulder * oracle_shoulder_t_target) &&
                     passed;

            // 碰撞检测消费肘、腕位置而不是末端位姿；两条 FK 必须使用同一个随动 d12。
            const Eigen::Matrix3f joint1_rotation =
                rotationZ(sample.canonical_joint[0]);
            const Eigen::Matrix3f shoulder_rotation =
                joint1_rotation * rotationY(sample.canonical_joint[1]) *
                rotationX(sample.canonical_joint[2]);
            const Eigen::Matrix3f elbow_rotation = rotationZ(
                (is_left ? -1.0f : 1.0f) * sample.canonical_joint[3]);
            const Eigen::Vector3f expected_elbow =
                joint1_rotation * Eigen::Vector3f(0.015f, 0.0f, 0.0f) +
                shoulder_rotation.col(0) * 0.330f;
            const Eigen::Vector3f expected_wrist =
                expected_elbow + shoulder_rotation * elbow_rotation.col(0) * 0.264f;
            Eigen::Vector3f actual_elbow = Eigen::Vector3f::Zero();
            Eigen::Vector3f actual_wrist = Eigen::Vector3f::Zero();
            if (!arm.forwardLinkPositions(physical_joint, actual_elbow, actual_wrist) ||
                (actual_elbow - expected_elbow).norm() > 1e-5f ||
                (actual_wrist - expected_wrist).norm() > 1e-5f) {
                LOG_ERROR("%s %s collision anchor FK mismatch", side.c_str(), sample.name);
                std::fprintf(
                    stderr, "[FAIL] %s %s collision anchor FK mismatch\n",
                    side.c_str(), sample.name);
                passed = false;
            }

            // theta 从同一 FK 姿态反推后，非共点 IK 应回到同一末端位姿；reference 只用于
            // 选择等价欧拉分支，不能掩盖 d12 放置错误。
            float theta = 0.0f;
            Eigen::VectorXf solved_joint;
            Eigen::Matrix4f solved_elbow = Eigen::Matrix4f::Identity();
            Eigen::Matrix4f solved_wrist = Eigen::Matrix4f::Identity();
            IKSolveDiagnostics diagnostics;
            if (!arm.estimateThetaFromJoint(
                    oracle_shoulder_t_target, physical_joint, theta) ||
                !arm.solve(
                    oracle_shoulder_t_target,
                    solved_joint,
                    theta,
                    solved_elbow,
                    solved_wrist,
                    &physical_joint,
                    &diagnostics)) {
                LOG_ERROR("%s %s non-intersecting FK-to-IK failed", side.c_str(), sample.name);
                std::fprintf(
                    stderr, "[FAIL] %s %s non-intersecting FK-to-IK failed\n",
                    side.c_str(), sample.name);
                passed = false;
                continue;
            }
            Eigen::Matrix4f solved_target = Eigen::Matrix4f::Identity();
            if (!arm.forwardTargetPose(solved_joint, solved_target) ||
                !poseMatches(
                    (side + " " + sample.name + " non-intersecting FK-to-IK").c_str(),
                    solved_target,
                    oracle_shoulder_t_target,
                    5e-4,
                    5e-4) ||
                diagnostics.targetWasReachClamped) {
                LOG_ERROR("%s %s non-intersecting IK result mismatch", side.c_str(), sample.name);
                std::fprintf(
                    stderr, "[FAIL] %s %s non-intersecting IK result mismatch\n",
                    side.c_str(), sample.name);
                passed = false;
            }
        }

        // REMOTE_CONTROL 会把超长目标径向裁到 length_upper。裁剪必须以旋转后的 J2 轴为
        // 原点，且最终碰撞/FK 位置也必须落在同一个 0.584 m 有效半径上。
        const Mz2603ArmSample far_sample = mz2603ShoulderRegressionSamples()[1];
        const Eigen::VectorXf far_reference =
            mz2603PhysicalJoint(far_sample.canonical_joint, is_left);
        Eigen::Matrix4f far_target = mz2603SimplifiedArmReference(
            far_sample.canonical_joint,
            is_left,
            Eigen::Vector3f(0.015f, 0.0f, 0.0f));
        const Eigen::Vector3f far_joint2 =
            rotationZ(far_sample.canonical_joint[0]) *
            Eigen::Vector3f(0.015f, 0.0f, 0.0f);
        far_target.block<3, 1>(0, 3) =
            far_joint2 +
            (far_target.block<3, 1>(0, 3) - far_joint2).normalized() * 0.75f;
        float far_theta = 0.0f;
        Eigen::Matrix4f reference_target = mz2603SimplifiedArmReference(
            far_sample.canonical_joint,
            is_left,
            Eigen::Vector3f(0.015f, 0.0f, 0.0f));
        Eigen::VectorXf far_solution;
        Eigen::Matrix4f far_elbow = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f far_wrist = Eigen::Matrix4f::Identity();
        IKSolveDiagnostics far_diagnostics;
        if (!arm.estimateThetaFromJoint(reference_target, far_reference, far_theta) ||
            !arm.solve(
                far_target,
                far_solution,
                far_theta,
                far_elbow,
                far_wrist,
                &far_reference,
                &far_diagnostics)) {
            LOG_ERROR("%s non-intersecting reach clamp solve failed", side.c_str());
            std::fprintf(
                stderr, "[FAIL] %s non-intersecting reach clamp solve failed\n",
                side.c_str());
            passed = false;
        } else {
            Eigen::Matrix4f far_fk = Eigen::Matrix4f::Identity();
            arm.forwardTargetPose(far_solution, far_fk);
            const float solved_q1 = far_solution[0];
            const Eigen::Vector3f solved_joint2 =
                rotationZ(solved_q1) * Eigen::Vector3f(0.015f, 0.0f, 0.0f);
            const float effective_reach =
                (far_fk.block<3, 1>(0, 3) - solved_joint2).norm();
            if (!far_diagnostics.targetWasReachClamped ||
                std::fabs(effective_reach - 0.584f) > 5e-4f) {
                LOG_ERROR(
                    "%s non-intersecting reach clamp mismatch: clamped=%d reach=%f",
                    side.c_str(),
                    far_diagnostics.targetWasReachClamped ? 1 : 0,
                    effective_reach);
                std::fprintf(
                    stderr,
                    "[FAIL] %s non-intersecting reach clamp mismatch: clamped=%d reach=%f\n",
                    side.c_str(),
                    far_diagnostics.targetWasReachClamped ? 1 : 0,
                    effective_reach);
                passed = false;
            }
        }
    }
    return passed;
}

bool checkMissingOrZeroShoulderInterAxisTranslationKeepsSphericalModel()
{
    const YAML::Node root = loadHotelConfig(
        std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
    bool passed = true;

    for (const bool is_left : {true, false}) {
        YAML::Node missing_config = YAML::Clone(
            root[is_left ? "left_arm" : "right_arm"]);
        missing_config.remove("shoulder_inter_axis_translation");
        YAML::Node zero_config = YAML::Clone(missing_config);
        zero_config["shoulder_inter_axis_translation"] =
            std::vector<float>{0.0f, 0.0f, 0.0f};

        const float joint2_offset = is_left ?
            static_cast<float>(M_PI / 12.0) :
            static_cast<float>(-M_PI / 12.0);
        SingleArmKinematic missing_arm(missing_config, joint2_offset);
        SingleArmKinematic zero_arm(zero_config, joint2_offset);
        const std::string side = is_left ? "left" : "right";

        for (const Mz2603ArmSample& sample : mz2603ShoulderRegressionSamples()) {
            const Eigen::VectorXf physical_joint =
                mz2603PhysicalJoint(sample.canonical_joint, is_left);
            Eigen::Matrix4f missing_fk = Eigen::Matrix4f::Identity();
            Eigen::Matrix4f zero_fk = Eigen::Matrix4f::Identity();
            if (!missing_arm.forwardTargetPose(physical_joint, missing_fk) ||
                !zero_arm.forwardTargetPose(physical_joint, zero_fk)) {
                LOG_ERROR(
                    "%s %s legacy spherical FK returned false",
                    side.c_str(),
                    sample.name);
                passed = false;
                continue;
            }

            const Eigen::Matrix4f spherical_oracle = mz2603SimplifiedArmReference(
                sample.canonical_joint,
                is_left,
                Eigen::Vector3f::Zero(), missing_arm.l1, missing_arm.l2);
            const std::string missing_name =
                side + " " + sample.name + " missing d12 spherical oracle";
            const std::string zero_name =
                side + " " + sample.name + " zero d12 spherical oracle";
            passed = poseMatches(
                         missing_name.c_str(), missing_fk, spherical_oracle) &&
                     passed;
            passed = poseMatches(zero_name.c_str(), zero_fk, spherical_oracle) &&
                     passed;
            if ((missing_fk - zero_fk).cwiseAbs().maxCoeff() > 1e-7f) {
                LOG_ERROR(
                    "%s %s missing and zero d12 changed legacy behavior",
                    side.c_str(),
                    sample.name);
                passed = false;
            }
        }
    }
    return passed;
}

// 物流版（MZ2603, rotation 模式）：Waist1=yaw, Waist2=pitch, Waist3=roll。
// forward() 的形参按 Waist1/Waist2/Waist3 槽位排列，用非零 roll+pitch+yaw 合成一个
// bodyTwaist，再用 bodyWaistRotationToRollPitchYaw() 反解，必须精确 round-trip。
// 这条测试把"正解/反解必须描述同一个旋转组合顺序"钉死——历史上二者一度不一致
// （forward() 是 Rx(roll)*Ry(pitch)*Rz(yaw)，反解却是按 Rz(yaw)*Ry(pitch)*Rx(roll)
// 解的），只是被 sample_roll:false 长期掩盖，未被任何测试捕获。
bool checkRotationWaistForwardInverseRoundTrip()
{
    const YAML::Node config = loadHotelConfig(
        std::string(PROJECT_SOURCE_DIR) + "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
    WholeBodyKinematic whole_body(config);

    // 三个值都必须落在 MZ2603 实际配置的限位内，否则 forward() 会静默 clamp，
    // 让这条测试看起来像 round-trip 失败，实际只是输入值被夹了。
    // pitch 下界是 -0.012（几乎不能为负），roll/yaw 限位分别是 ±0.5236/±0.707。
    const float roll = 0.13f;
    const float pitch = 0.05f;
    const float yaw = 0.21f;

    // forward() 第 1/3 形参是 Waist1/Waist3 槽位（Waist1=yaw, Waist3=roll），
    // 物理概念需要交换后再传，与运行时各调用点的约定一致。
    float waist1 = yaw;
    float waist2 = pitch;
    float waist3 = roll;
    Eigen::Matrix4f left_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f body_t_waist = Eigen::Matrix4f::Identity();
    whole_body.pWaistKine->forward(
        waist1, waist2, waist3, left_body_t_shoulder, right_body_t_shoulder, body_t_waist);

    float decoded_roll = 0.0f;
    float decoded_pitch = 0.0f;
    float decoded_yaw = 0.0f;
    std::tie(decoded_roll, decoded_pitch, decoded_yaw) =
        bodyWaistRotationToRollPitchYaw(body_t_waist);

    const double roll_error = std::fabs(decoded_roll - roll);
    const double pitch_error = std::fabs(decoded_pitch - pitch);
    const double yaw_error = std::fabs(decoded_yaw - yaw);
    if (roll_error > 1e-4 || pitch_error > 1e-4 || yaw_error > 1e-4) {
        LOG_ERROR("rotation waist forward/inverse round-trip mismatch: "
                  "roll_error=%f pitch_error=%f yaw_error=%f",
                  roll_error, pitch_error, yaw_error);
        return false;
    }

    return true;
}

// 酒店版（MZ2501）：验证 target_pose_arms_in_arm_base_link 开关打开后，按
// Larm/Rarm_base_link 解释的目标经 armBaseTargetToShoulderTarget() 换算，与原
// body 系路径解出同一组关节角。该换算硬编码 MZ2501 常量，故只能用酒店配置。
bool checkArmBaseTargetConversionAndSolveCompatibility()
{
    const YAML::Node config = loadHotelConfig(
        std::string(PROJECT_SOURCE_DIR) + "/config/MZ2501_V1.0/analytic_ik_service_node.yaml");
    WholeBodyKinematic whole_body(config);

    float height = 0.16f;
    float pitch = 0.05f;
    float yaw = -0.04f;
    const Eigen::Matrix4f shoulder_t_target = [&]() {
        Eigen::Matrix4f target = Eigen::Matrix4f::Identity();
        target.block<3, 3>(0, 0) =
            (Eigen::AngleAxisf(0.10f, Eigen::Vector3f::UnitZ()) *
             Eigen::AngleAxisf(-0.12f, Eigen::Vector3f::UnitY()) *
             Eigen::AngleAxisf(0.08f, Eigen::Vector3f::UnitX()))
                .toRotationMatrix();
        target.block<3, 1>(0, 3) = Eigen::Vector3f(0.34f, -0.03f, 0.08f);
        return target;
    }();

    bool passed = true;
    for (const bool is_left : {true, false}) {
        float solve_height = height;
        float solve_pitch = pitch;
        float solve_yaw = yaw;
        Eigen::Matrix4f left_body_t_shoulder = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f right_body_t_shoulder = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f body_t_waist = Eigen::Matrix4f::Identity();
        whole_body.pWaistKine->forward(
            solve_height,
            solve_pitch,
            solve_yaw,
            left_body_t_shoulder,
            right_body_t_shoulder,
            body_t_waist);
        const Eigen::Matrix4f body_t_shoulder =
            is_left ? left_body_t_shoulder : right_body_t_shoulder;
        const Eigen::Matrix4f body_t_target = body_t_shoulder * shoulder_t_target;
        const Eigen::Matrix4f arm_base_t_target =
            WholeBodyKinematic::armBaseLinkToShoulderTransform(is_left).inverse() *
            shoulder_t_target;
        const Eigen::Matrix4f converted =
            WholeBodyKinematic::armBaseTargetToShoulderTarget(
                arm_base_t_target,
                is_left);

        const double conversion_error =
            (converted - shoulder_t_target).cwiseAbs().maxCoeff();
        if (conversion_error > 1e-5) {
            LOG_ERROR("arm base conversion mismatch, left=%d, max_error=%f",
                      is_left,
                      conversion_error);
            passed = false;
            continue;
        }

        Eigen::VectorXf old_left = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
        Eigen::VectorXf old_right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
        Eigen::VectorXf new_left = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
        Eigen::VectorXf new_right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
        float old_left_theta = 0.7f;
        float old_right_theta = 2.4f;
        float new_left_theta = 0.7f;
        float new_right_theta = 2.4f;

        auto& fixture_arm = is_left ? *whole_body.pLeftArmKine : *whole_body.pRightArmKine;
        auto& seed = is_left ? old_left_theta : old_right_theta;
        const Eigen::VectorXf reference = referenceForTarget(fixture_arm, shoulder_t_target, seed);
        (is_left ? old_left : old_right) = reference;
        new_left = old_left;
        new_right = old_right;
        new_left_theta = old_left_theta;
        new_right_theta = old_right_theta;
        ArmCommandContinuity history;
        history.maxJointStep = whole_body.armContinuityMaxJointStep();
        history.reference = {old_left, old_right};

        const auto old_result = whole_body.solveWithThetaSampling(
            history,
            old_left,
            old_right,
            is_left ? body_t_target : Eigen::Matrix4f::Identity(),
            is_left ? Eigen::Matrix4f::Identity() : body_t_target,
            is_left,
            !is_left,
            height,
            pitch,
            yaw,
            old_left_theta,
            old_right_theta,
            0.05f,
            nullptr,
            false);
        const auto new_result = whole_body.solveWithThetaSampling(
            history,
            new_left,
            new_right,
            is_left ? arm_base_t_target : Eigen::Matrix4f::Identity(),
            is_left ? Eigen::Matrix4f::Identity() : arm_base_t_target,
            is_left,
            !is_left,
            height,
            pitch,
            yaw,
            new_left_theta,
            new_right_theta,
            0.05f,
            nullptr,
            true);

        if ((is_left && (!old_result.first || !new_result.first)) ||
            (!is_left && (!old_result.second || !new_result.second))) {
            LOG_ERROR("arm base switch solve compatibility failed, left=%d", is_left);
            passed = false;
            continue;
        }

        const Eigen::VectorXf& old_joint_cmd = is_left ? old_left : old_right;
        const Eigen::VectorXf& new_joint_cmd = is_left ? new_left : new_right;
        Eigen::Matrix4f old_fk = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f new_fk = Eigen::Matrix4f::Identity();
        const SingleArmKinematic& arm =
            is_left ? *whole_body.pLeftArmKine : *whole_body.pRightArmKine;
        if (!arm.forwardTargetPose(old_joint_cmd, old_fk) ||
            !arm.forwardTargetPose(new_joint_cmd, new_fk)) {
            LOG_ERROR("arm base switch compatibility FK failed, left=%d", is_left);
            passed = false;
            continue;
        }

        const double old_error = (old_fk - shoulder_t_target).cwiseAbs().maxCoeff();
        const double new_error = (new_fk - shoulder_t_target).cwiseAbs().maxCoeff();
        if (old_error > 1e-3 || new_error > 1e-3) {
            LOG_ERROR(
                "arm base switch FK mismatch, left=%d, old_error=%f, new_error=%f",
                is_left,
                old_error,
                new_error);
            passed = false;
        }
    }
    return passed;
}


Eigen::VectorXf loadVector(const YAML::Node& node, int expected_size, const char* name)
{
    if (!node || !node.IsSequence() || static_cast<int>(node.size()) != expected_size) {
        throw std::runtime_error(std::string("invalid vector config: ") + name);
    }
    Eigen::VectorXf value(expected_size);
    for (int i = 0; i < expected_size; ++i) {
        value[i] = node[i].as<float>();
    }
    return value;
}

bool checkThetaProjectionKeepsNearZeroEquivalent()
{
    const float projected = projectEquivalentAngleToRange(
        2.0f * static_cast<float>(M_PI) - 0.013f,
        -0.1f,
        static_cast<float>(M_PI_2));
    if (std::fabs(projected + 0.013f) > 1e-4f) {
        LOG_ERROR("left near-zero theta projected to %.6f, expected about -0.013", projected);
        return false;
    }

    const float nearest_boundary = projectEquivalentAngleToRange(
        5.0f,
        -0.1f,
        static_cast<float>(M_PI_2));
    if (std::fabs(nearest_boundary + 0.1f) > 1e-4f) {
        LOG_ERROR(
            "out-of-range theta projected to %.6f, expected nearest lower boundary -0.1",
            nearest_boundary);
        return false;
    }
    return true;
}

// Recovery is a search-initialization contract, not an independent FK oracle.
// Probe only the elbow in the solver's positive internal branch and compare
// against strict reconstruction of nearby bent configurations.
bool checkStraightThetaSeedRecovery(const char* version)
{
    try {
        YAML::Node config = YAML::Clone(loadHotelConfig(
            std::string(PROJECT_SOURCE_DIR) + "/config/" + version +
            "/analytic_ik_service_node.yaml"));
        // The hotel production elbow stops before straight. This calibration
        // fixture explicitly permits zero, without changing its model geometry.
        for (const char* side : {"left_arm", "right_arm"}) {
            const int elbow = config[side]["elbow_joint_id"].as<int>();
            if (config[side]["joint_direction"][elbow].as<int>() < 0) {
                config[side]["joint_upper_bound"][elbow] = 0.0f;
            } else {
                config[side]["joint_lower_bound"][elbow] = 0.0f;
            }
        }
        WholeBodyKinematic model(config);
        const auto require_recovery = [](bool condition, const char* message) {
            if (!condition) throw std::runtime_error(message);
        };
        const auto angle_distance = [](float first, float second) {
            return std::abs(std::remainder(first - second,
                2.0f * static_cast<float>(M_PI)));
        };
        for (bool left : {true, false}) {
            auto& arm = left ? *model.pLeftArmKine : *model.pRightArmKine;
            const YAML::Node arm_config = config[left ? "left_arm" : "right_arm"];
            const int elbow = arm_config["elbow_joint_id"].as<int>();
            const float direction = arm_config["joint_direction"][elbow].as<float>();
            for (bool nonzero_shoulder : {false, true}) {
                Eigen::VectorXf canonical = Eigen::VectorXf::Zero(7);
                if (nonzero_shoulder) {
                    canonical << 0.2f, 0.3f, -0.4f, 0.0f, 0.2f, -0.1f, 0.15f;
                }
                const Eigen::VectorXf actual = arm.canonicalToPhysical(canonical);
                const Eigen::VectorXf saved = actual;
                Eigen::Matrix4f pose;
                float strict_theta = 0.0f;
                require_recovery(arm.forwardTargetPose(actual, pose) &&
                    !arm.estimateThetaFromJoint(pose, actual, strict_theta),
                    "straight fixture must reproduce strict reconstruction failure");
                const auto recovered = arm.recoverThetaSeedFromJoint(actual);
                require_recovery(recovered.status == ThetaSeedRecoveryStatus::StraightRecovered &&
                    std::isfinite(recovered.theta) && recovered.virtualElbow > 0.0f &&
                    recovered.virtualElbow <= 0.001001f,
                    "straight geometry must recover using a bounded positive internal elbow");
                require_recovery((actual.array() == saved.array()).all(),
                    "virtual recovery must not change real feedback");
                for (float near_zero : {-0.000002f, 0.000002f}) {
                    Eigen::VectorXf near_straight = canonical;
                    near_straight[elbow] = direction * near_zero;
                    const auto near_result = arm.recoverThetaSeedFromJoint(
                        arm.canonicalToPhysical(near_straight));
                    require_recovery(near_result.status ==
                        ThetaSeedRecoveryStatus::StraightRecovered &&
                        angle_distance(near_result.theta, recovered.theta) < 0.005f,
                        "sub-threshold signed elbow noise must retain the analytic branch");
                }
                for (float bend : {0.0005f, 0.001f, 0.002f, 0.2f}) {
                    Eigen::VectorXf bent = canonical;
                    bent[elbow] = direction * bend;
                    bent = arm.canonicalToPhysical(bent);
                    require_recovery(arm.forwardTargetPose(bent, pose) &&
                        arm.estimateThetaFromJoint(pose, bent, strict_theta),
                        "bent fixture must support strict reconstruction");
                    const auto resolved = arm.recoverThetaSeedFromJoint(bent);
                    require_recovery(resolved.status == ThetaSeedRecoveryStatus::Resolved &&
                        angle_distance(resolved.theta, strict_theta) < 1e-6f &&
                        resolved.virtualElbow == 0.0f,
                        "nondegenerate recovery must preserve strict theta exactly");
                    if (bend < 0.01f) {
                        require_recovery(angle_distance(recovered.theta, strict_theta) < 0.005f,
                            "nearby positive elbow probes must agree on the bending plane");
                    }
                }
                Eigen::VectorXf outside_threshold = canonical;
                outside_threshold[elbow] = direction * 0.00002f;
                require_recovery(arm.recoverThetaSeedFromJoint(
                    arm.canonicalToPhysical(outside_threshold)).status ==
                        ThetaSeedRecoveryStatus::Resolved,
                    "finite bend beyond the geometric threshold must use strict recovery");
            }

            for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity()}) {
                Eigen::VectorXf joint = Eigen::VectorXf::Zero(7);
                joint[2] = invalid;
                require_recovery(arm.recoverThetaSeedFromJoint(joint).status ==
                    ThetaSeedRecoveryStatus::InvalidInput,
                    "nonfinite feedback must not receive a virtual seed");
            }
            require_recovery(arm.recoverThetaSeedFromJoint(Eigen::VectorXf::Zero(6)).status ==
                ThetaSeedRecoveryStatus::InvalidInput,
                "incomplete feedback must not receive a virtual seed");
            Eigen::VectorXf folded = Eigen::VectorXf::Zero(7);
            folded[elbow] = direction * static_cast<float>(M_PI);
            require_recovery(arm.recoverThetaSeedFromJoint(
                arm.canonicalToPhysical(folded)).status ==
                    ThetaSeedRecoveryStatus::DegenerateGeometry,
                "folded geometry must not be mistaken for straight recovery");

            // Limit fixtures include a physical elbow zero offset, so a raw J4
            // sign/zero implementation cannot accidentally pass these cases.
            for (float room : {0.0005f, 0.000001f, 0.0f}) {
                YAML::Node limited = YAML::Clone(arm_config);
                std::vector<float> offsets(7, 0.0f);
                offsets[elbow] = 0.03f;
                limited["joint_zero_offset"] = offsets;
                const float end = offsets[elbow] + direction * room;
                constexpr float degrees = 180.0f / static_cast<float>(M_PI);
                limited["joint_lower_bound"][elbow] =
                    (std::min(offsets[elbow], end) - 1e-7f) * degrees;
                limited["joint_upper_bound"][elbow] =
                    (std::max(offsets[elbow], end) + 1e-7f) * degrees;
                SingleArmKinematic narrow(limited, arm.getJoint2Offset());
                const auto recovered = narrow.recoverThetaSeedFromJoint(
                    narrow.canonicalToPhysical(Eigen::VectorXf::Zero(7)));
                if (room > 0.0001f) {
                    require_recovery(recovered.status == ThetaSeedRecoveryStatus::StraightRecovered &&
                        recovered.virtualElbow <= room + 1e-7f,
                        "virtual elbow must shrink to available physical limit room");
                } else {
                    require_recovery(recovered.status == ThetaSeedRecoveryStatus::DegenerateGeometry,
                        "insufficient elbow room must fail instead of inventing a seed");
                }
            }
        }
        return true;
    } catch (const std::exception& error) {
        LOG_ERROR("%s theta recovery: %s", version, error.what());
        return false;
    }
}

bool checkResetHomeThetaSeedDoesNotJumpAcrossCycles(const char* version)
{
    const YAML::Node config = loadHotelConfig(
        std::string(PROJECT_SOURCE_DIR) + "/config/" + version + "/analytic_ik_service_node.yaml");
    const YAML::Node general = config["general_config"];
    WholeBodyKinematic whole_body(config);

    const Eigen::VectorXf home_left = loadVector(
        general["reset_home_left_qpos"], SIZE_LEFT_ARM, "reset_home_left_qpos");
    Eigen::VectorXf first_left = home_left;
    Eigen::VectorXf second_left = home_left;
    Eigen::VectorXf disabled_right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
    Eigen::Matrix4f home_left_shoulder_t_target = Eigen::Matrix4f::Identity();
    if (!whole_body.pLeftArmKine->forwardTargetPose(home_left, home_left_shoulder_t_target)) {
        LOG_ERROR("%s reset home left FK failed", version);
        return false;
    }

    const Eigen::VectorXf home_waist_cmd = loadVector(
        general["reset_home_waist_qpos"], SIZE_WAIST, "reset_home_waist_qpos");
    Eigen::VectorXf home_waist_publish_input = Eigen::VectorXf::Zero(SIZE_WAIST);
    if (whole_body.pWaistKine->waistJointOutputSign.size() < static_cast<std::size_t>(SIZE_WAIST)) {
        LOG_ERROR("%s waist_joint_output_sign size is invalid", version);
        return false;
    }
    // reset_home_waist_qpos 是最终 /ik_joint_cmd 命令空间；运行时 reset 在调用
    // publish_joint_cmd 前会反补偿 waist_joint_output_sign。这里复刻同一转换，
    // 再把发布前内部关节空间喂给腰部 forward() 做 FK->IK 回归。
    for (int i = 0; i < SIZE_WAIST; ++i) {
        const int output_sign = whole_body.pWaistKine->waistJointOutputSign[static_cast<std::size_t>(i)];
        if (output_sign == 0) {
            LOG_ERROR("%s waist_joint_output_sign[%d] must not be zero", version, i);
            return false;
        }
        home_waist_publish_input[i] = home_waist_cmd[i] / static_cast<float>(output_sign);
    }
    Eigen::Matrix4f left_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_body_t_shoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f body_t_waist = Eigen::Matrix4f::Identity();
    float waist0 = home_waist_publish_input[0];
    float waist1 = home_waist_publish_input[1];
    float waist2 = home_waist_publish_input[2];
    whole_body.pWaistKine->forward(
        waist0,
        waist1,
        waist2,
        left_body_t_shoulder,
        right_body_t_shoulder,
        body_t_waist);
    const Eigen::Matrix4f home_left_body_t_target =
        left_body_t_shoulder * home_left_shoulder_t_target;

    float left_theta_seed = 2.0f * static_cast<float>(M_PI) - 0.013f;
    float right_theta_seed = 2.4f;
    ArmCommandContinuity history;
    history.maxJointStep = whole_body.armContinuityMaxJointStep();
    history.reference = {first_left, disabled_right};
    const auto first_result = whole_body.solveWithThetaSampling(
        history,
        first_left,
        disabled_right,
        home_left_body_t_target,
        Eigen::Matrix4f::Identity(),
        true,
        false,
        waist0,
        waist1,
        waist2,
        left_theta_seed,
        right_theta_seed,
        0.05f,
        nullptr,
        false);
    if (!first_result.first) {
        LOG_ERROR("%s first reset-home IK cycle failed", version);
        return false;
    }

    history.recordPublished({true, false}, {first_result.first, false},
                            first_left, disabled_right);
    const auto second_result = whole_body.solveWithThetaSampling(
        history,
        second_left,
        disabled_right,
        home_left_body_t_target,
        Eigen::Matrix4f::Identity(),
        true,
        false,
        waist0,
        waist1,
        waist2,
        left_theta_seed,
        right_theta_seed,
        0.05f,
        nullptr,
        false);
    if (!second_result.first) {
        LOG_ERROR("%s second reset-home IK cycle failed", version);
        return false;
    }

    const double first_home_distance = (first_left - home_left).norm();
    const double second_home_distance = (second_left - home_left).norm();
    const double cycle_distance = (second_left - first_left).norm();
    if (second_home_distance > 0.25 || cycle_distance > 0.25) {
        LOG_ERROR(
            "%s reset-home theta seed jumped: first_home=%f second_home=%f cycle=%f seed=%f",
            version,
            first_home_distance,
            second_home_distance,
            cycle_distance,
            left_theta_seed);
        return false;
    }
    if (left_theta_seed < -0.1001f || left_theta_seed > static_cast<float>(M_PI_2) + 1e-4f) {
        LOG_ERROR("%s projected left theta seed outside preferred range: %f", version, left_theta_seed);
        return false;
    }
    return true;
}

int runTests()
{
    for (const char* version : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
        loadHotelConfig(
            std::string(PROJECT_SOURCE_DIR) + "/config/" + version + "/analytic_ik_service_node.yaml");
    }

    const YAML::Node config = loadHotelConfig(
        std::string(PROJECT_SOURCE_DIR) + "/config/MZ2501_V1.0/analytic_ik_service_node.yaml");

    Eigen::Matrix4f target = Eigen::Matrix4f::Identity();
    target.block<3, 3>(0, 0) =
        (Eigen::AngleAxisf(0.20f, Eigen::Vector3f::UnitZ()) *
         Eigen::AngleAxisf(-0.15f, Eigen::Vector3f::UnitY()) *
         Eigen::AngleAxisf(0.25f, Eigen::Vector3f::UnitX()))
            .toRotationMatrix();
    target.block<3, 1>(0, 3) = Eigen::Vector3f(0.36f, -0.04f, 0.11f);

    bool passed = true;
    passed = checkArmForwardConsistency(
        "left", config["left_arm"], target, 0.7f) && passed;
    passed = checkArmForwardConsistency(
        "right", config["right_arm"], target, 2.4f) && passed;
    passed = checkBodyTargetStaysFixedWhenWaistHeightChanges() && passed;
    passed = checkMz2603NonIntersectingShoulderAgainstReference() && passed;
    passed = checkMissingOrZeroShoulderInterAxisTranslationKeepsSphericalModel() && passed;
    passed = checkRotationWaistForwardInverseRoundTrip() && passed;
    passed = checkArmBaseTargetConversionAndSolveCompatibility() && passed;
    passed = checkThetaProjectionKeepsNearZeroEquivalent() && passed;
    passed = checkStraightThetaSeedRecovery("MZ2603_V1.0") && passed;
    passed = checkStraightThetaSeedRecovery("MZ2501_V1.2") && passed;
    passed = checkResetHomeThetaSeedDoesNotJumpAcrossCycles("MZ2501_V1.0") && passed;
    passed = checkResetHomeThetaSeedDoesNotJumpAcrossCycles("MZ2603_V1.0") && passed;

    return passed ? 0 : 1;
}

}  // namespace

int main()
{
    try {
        return runTests();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "kinematic_forward_consistency_test failed: %s\n", error.what());
    } catch (...) {
        std::fprintf(stderr, "kinematic_forward_consistency_test failed: unknown exception\n");
    }
    return 1;
}
