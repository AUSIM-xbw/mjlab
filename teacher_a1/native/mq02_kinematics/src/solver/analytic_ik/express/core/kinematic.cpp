// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#include "ik_config_sections.h"
#include <morphilog.h>
#include "kinematic.h"
#include "whole_body_sampling.h"
#include "arm67_joint_limit.hpp"
#include "elbow_outward_domain.h"
#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <optional>

namespace ik::express_core {
//
// Created by robot on 2025/12/16.
//

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif










#define CHECK_COLLISION
#define CHECK_LIMIT
#define REMOTE_CONTROL

namespace {

struct ElbowCircle {
    Vector3f center, u, v;
    float radius = 0.0f;

    // n.E(theta) = n.center + amplitude*cos(theta-peak).
    bool appendPlaneIntersections(const Vector3f& normal,float plane,std::vector<float>& angles) const {
        const float cosine=radius*normal.dot(u);
        const float sine=radius*normal.dot(v);
        const float amplitude=std::hypot(cosine,sine);
        if (amplitude<1e-8f) return false;
        const float peak=std::atan2(sine,cosine);
        const float threshold=(plane-normal.dot(center))/amplitude;
        angles.push_back(peak);
        if (std::abs(threshold)<=1.f) {
            const float width=std::acos(threshold);
            angles.push_back(peak-width);
            angles.push_back(peak+width);
        }
        return true;
    }
};

bool elbowCircle(float l1,float l2,const Vector3f& AB,ElbowCircle& circle) {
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
    circle={M,U,V,h};
    return true;
}

// Shared geometry for the J1 update and the final frames. Keep the original
// circle expression, norm guards and normalization (including NaN behavior).
bool computeArmShoulderGeometry(
    float l1, float l2, const Eigen::Vector3f& B,
    float cosTheta, float sinTheta,
    Eigen::Vector3f& C, Eigen::Vector3f& X, Eigen::Vector3f& Z)
{
    ElbowCircle circle;
    if (!elbowCircle(l1,l2,B,circle)) return false;
    C=circle.center+circle.radius*(circle.u*cosTheta+circle.v*sinTheta);
    const Eigen::Vector3f AC = C;
    Z = AC.cross(B);
    if (Z.norm() < 1e-9f) return false;
    X = AC.normalized();
    return true;
}

bool computeArmFrames(
    float l1,
    float l2,
    int elbowDirection,
    const Eigen::Vector3f& B,
    float cosTheta,
    float sinTheta,
    Eigen::Matrix4f& shoulderTelbow,
    Eigen::Matrix4f& shoulderTwrist
) {
    Eigen::Vector3f C, X, Z;
    if (!computeArmShoulderGeometry(l1,l2,B,cosTheta,sinTheta,C,X,Z)) return false;
    Z = Z.normalized() * static_cast<float>(elbowDirection);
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

using ArmSampleResult = ArmThetaCandidate;

// The J1 fixed-point update consumes only the first ZYX angle. Keep the
// original asin/cos singularity test (including its NaN behavior), but avoid
// computing the unused third angle on every iteration.
float shoulderYawForIteration(const Eigen::Vector3f& shoulderX)
{
    const float pitch = std::asin(-shoulderX(2));
    if (std::abs(std::cos(pitch)) > 1e-6) {
        return std::atan2(shoulderX(1), shoulderX(0));
    }
    return 0.0f;
}

Eigen::Vector3f rotationErrorVector(
    const Eigen::Matrix3f& achievedRotation,
    const Eigen::Matrix3f& targetRotation)
{
    const Eigen::Matrix3f rotationError = targetRotation * achievedRotation.transpose();
    const Eigen::AngleAxisf angleAxis(rotationError);
    const float angle = angleAxis.angle();
    if (!std::isfinite(angle) || std::fabs(angle) < 1e-6f) {
        return Eigen::Vector3f::Zero();
    }
    return angleAxis.axis() * angle;
}

float unwrapAngleNearReference(float angle, float reference) {
    const float twoPi = 2.0f * static_cast<float>(M_PI);
    return angle + twoPi * std::round((reference - angle) / twoPi);
}

template <typename Derived>
std::string formatEigenValue(const Eigen::MatrixBase<Derived>& value) {
    std::ostringstream oss;
    oss << value;
    return oss.str();
}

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
        return collisionChecker->checkCollisionWithGrippers(
            armSample.bodyTgripper,
            armSample.bodyTelbow.block<3, 1>(0, 3),
            Eigen::Matrix4f::Identity(),
            Eigen::Vector3f::Zero(),
            true,
            false
        );
    }

    return collisionChecker->checkCollisionWithGrippers(
        Eigen::Matrix4f::Identity(),
        Eigen::Vector3f::Zero(),
        armSample.bodyTgripper,
        armSample.bodyTelbow.block<3, 1>(0, 3),
        false,
        true
    );
#else
    (void) collisionChecker;
    (void) armSample;
    (void) isLeftArm;
    return true;
#endif
}

// All contact distances and normals are in the body frame; solve() takes a
// shoulder-frame goal. Probe candidates never enter scoring or seed history.
template<class Solve>
bool translateBodyContact(CollisionChecker& checker, bool left, const ArmBodyPushout& contact,
    const Eigen::Matrix3f& bodyRshoulder, const Eigen::Matrix4f& goal,
    const Solve& solve, ArmThetaCandidate& arm)
{
    if (!contact.valid) return false;
    const auto elbow=[](const ArmThetaCandidate& c) -> Vector3f { return c.bodyTelbow.block<3,1>(0,3); };
    const bool adaptive=checker.contactAwarePushout() && contact.wrist_fraction<1.f-1e-5f;
    float distance=contact.translation.norm();
    if (distance<=1e-8f) return singleArmCollisionFree(&checker,arm,left);
    const Vector3f normal=contact.translation/distance;
    const Vector3f shoulderNormal=bodyRshoulder.transpose()*normal;
    auto translated=[&](float length) {
        Eigen::Matrix4f target=goal;
        target.block<3,1>(0,3)+=shoulderNormal*length;
        return target;
    };
    if (adaptive && contact.wrist_fraction<1.f-1e-5f) {
        constexpr float probeDistance=.001f; // m
        ArmThetaCandidate probe;
        if (!solve(translated(probeDistance),arm.theta,true,probe)) return false;
        const float clearance=checker.pairClearance(probe.bodyTgripper,elbow(probe),contact);
        const float gain=(clearance-contact.clearance)/probeDistance;
        if (!std::isfinite(gain) || gain<=.01f) return false;
        distance/=gain;
    }
    if (adaptive) distance=std::min(distance,checker.translationLimit());
    ArmThetaCandidate translatedArm=arm;
    if (!solve(translated(distance),arm.theta,true,translatedArm)) return false;
    arm=std::move(translatedArm);
    if (!singleArmCollisionFree(&checker,arm,left)) return false;
    arm.diagnostic.target_translation_body=distance*normal;
    return true;
}

// Locate feasible arc boundaries with the same in-limit IK and capsule distance
// predicate used at production candidates. Never interpolate joint commands.
template<class Test,class Accept>
void refineElbowArcBoundaries(std::vector<float> knots,std::vector<float> feasible,
    float lower,float upper,const Test& testArc,const Accept& addArc)
{
    knots.push_back(lower); knots.push_back(upper);
    std::sort(knots.begin(),knots.end());
    knots.erase(std::unique(knots.begin(),knots.end()),knots.end());
    std::sort(feasible.begin(),feasible.end());
    bool previousValid=false;
    float previous=lower;
    for (float angle : knots) {
        ArmThetaCandidate probe;
        bool valid=std::binary_search(feasible.begin(),feasible.end(),angle);
        // Grid points and analytic proposals have already been evaluated. The
        // two search limits can be additional knots without a known result.
        if (!valid && (angle==lower || angle==upper) && testArc(angle,probe)) {
            valid=true;
            addArc(probe);
        }
        if (valid!=previousValid && angle>previous) {
            float good=valid?angle:previous, bad=valid?previous:angle;
            ArmThetaCandidate boundary;
            bool improved=false;
            while (std::abs(good-bad)>.0001f) {
                const float mid=(good+bad)*.5f;
                if (testArc(mid,probe)) {good=mid;boundary=probe;improved=true;}
                else bad=mid;
            }
            if (improved) addArc(boundary);
        }
        previousValid=valid;
        previous=angle;
    }
}

[[maybe_unused]] bool pairCollisionFree(
    CollisionChecker* collisionChecker,
    const ArmSampleResult& leftSample,
    const ArmSampleResult& rightSample
) {
#ifdef CHECK_COLLISION
    if (!leftSample.enabled || !rightSample.enabled) {
        return true;
    }

    return collisionChecker->checkCollisionWithGrippers(
        leftSample.bodyTgripper,
        leftSample.bodyTelbow.block<3, 1>(0, 3),
        rightSample.bodyTgripper,
        rightSample.bodyTelbow.block<3, 1>(0, 3),
        true,
        true
    );
#else
    (void) collisionChecker;
    (void) leftSample;
    (void) rightSample;
    return true;
#endif
}

}  // namespace


void SingleArmKinematic::init(const std::string& yamlFilePath)
{
    init(loadIkConfigSection(yamlFilePath));
}

void SingleArmKinematic::init(const YAML::Node& config)
{
    try {

        if (const auto offset = config["target_pose_link8_T_ee"]) {
            if (!offset.IsSequence() || offset.size()!=4)
                throw std::invalid_argument("target_pose_link8_T_ee must be a 4x4 matrix");
            Eigen::Matrix4f transform;
            for (int i=0;i<4;++i) {
                if (!offset[i].IsSequence() || offset[i].size()!=4)
                    throw std::invalid_argument("target_pose_link8_T_ee must be a 4x4 matrix");
                for (int j=0;j<4;++j) transform(i,j)=offset[i][j].as<float>();
            }
            if (!transform.allFinite() || std::fabs(transform.determinant()) < 1e-6f)
                throw std::invalid_argument("target_pose_link8_T_ee must be finite and invertible");
            analyticToTargetPose = transform.inverse();
        }

        // limb
        numJoints = config["num_joints"].as<int>();
        jointZeroOffset = Eigen::VectorXf::Zero(numJoints);
        if (config["joint_zero_offset"]) {
            const auto offsets = config["joint_zero_offset"].as<std::vector<float>>();
            if (offsets.size() != static_cast<std::size_t>(numJoints))
                throw std::invalid_argument("joint_zero_offset must contain one radian value per joint");
            jointZeroOffset = Eigen::Map<const Eigen::VectorXf>(offsets.data(), numJoints);
        }
        if (config["shoulder_inter_axis_translation"]) {
            const auto xyz = config["shoulder_inter_axis_translation"].as<std::vector<float>>();
            if (xyz.size() != 3) throw std::invalid_argument("shoulder_inter_axis_translation must have three values");
            shoulderInterAxisTranslation = Eigen::Map<const Eigen::Vector3f>(xyz.data());
        }
        if (!jointZeroOffset.allFinite() || !shoulderInterAxisTranslation.allFinite())
            throw std::invalid_argument("arm offsets must be finite");
        l1 = config["l1"].as<float>();
        l2 = config["l2"].as<float>();
        elbowDirection = config["elbow_direction"].as<int>();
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

        LOG_INFO("jointLowerBound: %s", formatEigenValue(jointLowerBound.transpose()).c_str());
        LOG_INFO("jointUpperBound: %s", formatEigenValue(jointUpperBound.transpose()).c_str());

        // joint direction
        std::vector<int> _jointDirection = config["joint_direction"].as<std::vector<int>>();
        jointDirection = Eigen::Map<const Eigen::VectorXi>(_jointDirection.data(), numJoints);

        // shoulder
        std::vector<int> _shoulderSequence = config["shoulder_sequence"].as<std::vector<int>>();
        std::vector<int> _shoulderJointID = config["shoulder_joint_id"].as<std::vector<int>>();
        shoulderSequence = Eigen::Map<const Eigen::Vector3i>(_shoulderSequence.data(), 3);
        shoulderJointID = Eigen::Map<const Eigen::Vector3i>(_shoulderJointID.data(), 3);

        // elbow
        elbowJointID = config["elbow_joint_id"].as<int>();

        // wrist
        std::vector<int> _wristSequence = config["wrist_sequence"].as<std::vector<int>>();
        std::vector<int> _wristJointID = config["wrist_joint_id"].as<std::vector<int>>();
        wristSequence = Eigen::Map<const Eigen::Vector3i>(_wristSequence.data(), 3);
        wristJointID = Eigen::Map<const Eigen::Vector3i>(_wristJointID.data(), 3);

        // joint names
        jointName = config["joint_names"].as<std::vector<std::string>>();

        LOG_INFO("Arm Kinematic Yaml File Load Finish!");

    } catch (const YAML::Exception& e) {
        throw std::runtime_error("Invalid arm configuration: " + std::string(e.what()));
    }

}

Eigen::VectorXf SingleArmKinematic::physicalToCanonical(const Eigen::VectorXf& physical) const
{
    Eigen::VectorXf canonical = physical;
    if (canonical.size() == jointZeroOffset.size()) canonical -= jointZeroOffset;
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
    if (physical.size() == jointZeroOffset.size()) physical += jointZeroOffset;
    return physical;
}

void SingleArmKinematic::calTriangle(Eigen::Matrix4f &shoulderTelbow, Eigen::Matrix4f &shoulderTwrist,
    const Eigen::Vector3f &B, float theta) {
    if (!computeArmFrames(l1, l2, elbowDirection, B, std::cos(theta), std::sin(theta),
                          shoulderTelbow, shoulderTwrist)) {
        shoulderTelbow.setIdentity();
        shoulderTwrist.setIdentity();
    }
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
        getJointBoundsForLimitCheck(jointCmd, i, lowerBound, upperBound);

        if (jointCmd(i) > upperBound) {
            success = false;
            LOG_INFO("joint: %d *** %f upper bound violate %f", i, jointCmd(i), upperBound);
        }
        if (jointCmd(i) < lowerBound) {
            success = false;
            LOG_INFO("joint: %d *** %f lower bound violate %f", i, jointCmd(i), lowerBound);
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
    // Both limits and candidates are physical angles. IK restores the mounting
    // offset before checking/clipping, so these bounds need no second shift.
    lowerBound = jointLowerBound(jointId);
    upperBound = jointUpperBound(jointId);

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
        getJointBoundsForLimitCheck(jointCmd, i, lowerBound, upperBound);
        if (jointCmd(i) > upperBound || jointCmd(i) < lowerBound) {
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

    const Eigen::Matrix3f shoulderRot =
        Rotz(j1, 0, 0, 0).block<3, 3>(0, 0) *
        Roty(j2, 0, 0, 0).block<3, 3>(0, 0) *
        Rotx(j3, 0, 0, 0).block<3, 3>(0, 0);

    const Eigen::Vector3f shoulderPjoint2 =
        Rotz(j1, 0, 0, 0).block<3, 3>(0, 0) * shoulderInterAxisTranslation;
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
    Eigen::Matrix4f& shoulderTtarget,
    Eigen::Vector3f* shoulderPelbowOutput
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

    const Eigen::Matrix4f shoulderYaw = Rotz(j1, 0, 0, 0);
    const Eigen::Matrix3f shoulderRot =
        shoulderYaw.block<3, 3>(0, 0) *
        Roty(j2, 0, 0, 0).block<3, 3>(0, 0) *
        Rotx(j3, 0, 0, 0).block<3, 3>(0, 0);
    const Eigen::Matrix3f elbowRot =
        Rotz(static_cast<float>(elbowDirection) * elbow, 0, 0, 0).block<3, 3>(0, 0);
    const Eigen::Matrix3f wristRtarget =
        Rotx(j5, 0, 0, 0).block<3, 3>(0, 0) *
        Roty(j6, 0, 0, 0).block<3, 3>(0, 0) *
        Rotz(j7, 0, 0, 0).block<3, 3>(0, 0);
    const Eigen::Vector3f shoulderPjoint2 =
        shoulderYaw.block<3, 3>(0, 0) * shoulderInterAxisTranslation;
    const Eigen::Vector3f shoulderPelbow = shoulderPjoint2 + shoulderRot.col(0) * l1;
    const Eigen::Vector3f shoulderPwrist =
        shoulderPelbow + shoulderRot * elbowRot.col(0) * l2;

    shoulderTtarget.setIdentity();
    shoulderTtarget.block<3, 3>(0, 0) = shoulderRot * elbowRot * wristRtarget;
    shoulderTtarget.block<3, 1>(0, 3) = shoulderPwrist;
    if (shoulderPelbowOutput != nullptr) {
        *shoulderPelbowOutput = shoulderPelbow;
    }
    return true;
}

bool SingleArmKinematic::estimateThetaFromJoint(
    const Eigen::Matrix4f& shoulderTtarget,
    const Eigen::VectorXf& jointCmd,
    float& theta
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

    const Eigen::Matrix3f shoulderRot =
        Rotz(j1, 0, 0, 0).block<3, 3>(0, 0) *
        Roty(j2, 0, 0, 0).block<3, 3>(0, 0) *
        Rotx(j3, 0, 0, 0).block<3, 3>(0, 0);

    const Eigen::Vector3f shoulderPjoint2 =
        Rotz(j1, 0, 0, 0).block<3, 3>(0, 0) * shoulderInterAxisTranslation;
    const Eigen::Vector3f shoulderPtarget = shoulderTtarget.block<3, 1>(0, 3) - shoulderPjoint2;
    const float dAB = shoulderPtarget.norm();
    if (dAB < 1e-6f) {
        return false;
    }

    const float t = (1.0f + (l1 * l1 - l2 * l2) / (dAB * dAB)) / 2.0f;
    const Eigen::Vector3f N = shoulderPtarget / dAB;
    const Eigen::Vector3f M = t * shoulderPtarget;
    const Eigen::Vector3f shoulderPelbow = shoulderRot.col(0) * l1;
    const Eigen::Vector3f elbowOffset = shoulderPelbow - M;
    if (elbowOffset.norm() < 1e-6f) {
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

    theta = normalizeAngleTo2PI(std::atan2(elbowOffset.dot(V), elbowOffset.dot(U)));
    return true;
}

bool SingleArmKinematic::buildApproximateSolution(
    const Eigen::VectorXf& rawJointCmd,
    Eigen::VectorXf& approximateJointCmd
) const {
    if (rawJointCmd.size() != numJoints || !rawJointCmd.allFinite()) {
        return false;
    }

    approximateJointCmd = rawJointCmd;

    for (int i = 0; i < numJoints; ++i) {
        float lowerBound = 0.0f;
        float upperBound = 0.0f;
        getJointBoundsForLimitCheck(approximateJointCmd, i, lowerBound, upperBound);

        if (approximateJointCmd(i) > upperBound) {
            approximateJointCmd(i) = upperBound;
        } else if (approximateJointCmd(i) < lowerBound) {
            approximateJointCmd(i) = lowerBound;
        }
    }

    return true;
}

bool SingleArmKinematic::fixedWristTooCloseForElbowArc(const Vector3f& shoulderPwrist) const
{
    const double a = shoulderInterAxisTranslation.x();
    if (!(a > 0 && shoulderInterAxisTranslation.y() == 0 && shoulderInterAxisTranslation.z() == 0 &&
          l1 > 0 && l2 > 0 && lengthLower > 0)) return false;

    const Eigen::Vector3d p = shoulderPwrist.cast<double>();
    // Leave slack for float arm frames, the J1 consistency check and the near-vertical
    // upper arm where the principal Euler extraction takes its singular branch.
    const double slack = 1e-3 * (p.norm() + a + l1 + l2);
    const double minReach = lengthLower - slack;
    if (!(minReach > 0)) return false;

    // In the J1 frame w = Rz(-J1)*p - (a,0,0). When w.x >= 0,
    // |w|^2 = |p|^2 - a^2 - 2*a*w.x is bounded above by |p|^2 - a^2.
    if (p.squaredNorm() - a*a >= minReach*minReach) return false;

    // For w.x < 0 the principal upper arm u=(cos(J2),0,-sin(J2)) gives
    // dot(w,u) <= |p.z|. The elbow triangle requires a larger projection
    // if (|w|^2 + l1^2 - l2^2)/(2*l1) already exceeds that at minimum reach.
    const double minProjection = (minReach*minReach + double(l1)*l1 - double(l2)*l2) / (2.0*l1);
    return minProjection > std::abs(p.z()) + slack;
}

bool SingleArmKinematic::solveWithInterAxisTranslation(
    const Eigen::Matrix4f& target, Eigen::VectorXf& command, float theta,
    Eigen::Matrix4f& elbowFrame, Eigen::Matrix4f& wristFrame,
    const Eigen::VectorXf* reference, const float* validatedReferenceYaw)
{
    command = Eigen::VectorXf::Constant(numJoints, std::numeric_limits<float>::quiet_NaN());
    elbowFrame.setIdentity();
    wristFrame.setIdentity();
    if (!target.allFinite() || !std::isfinite(theta)) return false;
    const Eigen::Vector3f position = target.block<3, 1>(0, 3);
    const bool hasReference = validatedReferenceYaw ||
        (reference && reference->size() == numJoints && reference->allFinite());
    std::array<float, 6> seeds{};
    std::size_t seedCount = 0;
    if (hasReference) seeds[seedCount++] = validatedReferenceYaw ? *validatedReferenceYaw :
        physicalToCanonical(*reference)(shoulderJointID(0)) * jointDirection(shoulderJointID(0));
    for (float seed : {std::atan2(position.y(), position.x()), 0.0f,
                       static_cast<float>(M_PI_2), -static_cast<float>(M_PI_2),
                       static_cast<float>(M_PI)}) seeds[seedCount++] = seed;
    // Theta is invariant across every J1 iteration and retry in this solve.
    const float cosTheta = std::cos(theta), sinTheta = std::sin(theta);
    auto effectiveTarget = [&](float j1, float& length, bool& clipped,
                               Eigen::Vector3f& origin, Eigen::Vector3f& effective) {
        origin = Rotz(j1, 0, 0, 0).block<3, 3>(0, 0) * shoulderInterAxisTranslation;
        effective = position - origin;
        const float norm = effective.norm();
        if (!std::isfinite(norm) || norm < 1e-6f) return false;
        length = std::clamp(norm, lengthLower, lengthUpper);
        clipped = length != norm;
        effective *= length / norm;
        return true;
    };
    auto frames = [&](float j1, float& length, bool& clipped) {
        Eigen::Vector3f origin, effective;
        if (!effectiveTarget(j1, length, clipped, origin, effective)) return false;
        if (!computeArmFrames(l1, l2, elbowDirection, effective, cosTheta, sinTheta,
                              elbowFrame, wristFrame))
            return false;
        elbowFrame.block<3, 1>(0, 3) += origin;
        wristFrame.block<3, 1>(0, 3) += origin;
        return true;
    };
    // Intermediate frames are observable even on failure. Remember the most
    // recent full write and any later elbow-only write, and materialize them
    // only if no final full frame supersedes them. No per-iteration matrices.
    bool pendingFull = false, pendingElbow = false;
    float pendingFullJ1 = 0.0f, pendingElbowJ1 = 0.0f;
    auto iterationX = [&](float j1, float& length, bool& clipped, Eigen::Vector3f& X) {
        Eigen::Vector3f origin, effective, C, Z;
        if (!effectiveTarget(j1, length, clipped, origin, effective) ||
            !computeArmShoulderGeometry(l1,l2,effective,cosTheta,sinTheta,C,X,Z))
            return false;
        // computeArmFrames writes the elbow before checking the wrist norm.
        const Eigen::Vector3f CB = effective - C;
        if (CB.norm() < 1e-6f) {
            pendingElbow = true;
            pendingElbowJ1 = j1;
            return false;
        }
        pendingFull = true;
        pendingFullJ1 = j1;
        pendingElbow = false;
        return true;
    };
    auto materializePending = [&] {
        float ignoredLength = 0.0f;
        bool ignoredClipped = false;
        if (pendingFull) frames(pendingFullJ1, ignoredLength, ignoredClipped);
        if (pendingElbow) frames(pendingElbowJ1, ignoredLength, ignoredClipped);
        pendingFull = pendingElbow = false;
    };
    // The 15 mm translation rotates with J1. Iterate the same principal ZYX
    // solution to consistency, as in main; seeds are numerical retries, not
    // alternate shoulder/wrist Euler branches or extra scored candidates.
    for (std::size_t seed = 0; seed < seedCount; ++seed) {
        float j1 = seeds[seed];
        bool converged = false, clipped = false;
        float length = 0.0f;
        for (int iteration = 0; iteration < 32; ++iteration) {
            Eigen::Vector3f X;
            if (!iterationX(j1, length, clipped, X)) break;
            const float next = unwrapAngleNearReference(
                shoulderYawForIteration(X), j1);
            if (std::abs(next - j1) < 2e-6f) {
                j1 = next;
                converged = true;
                break;
            }
            j1 = next;
        }
        if (!converged) continue;
        // Recompute at the UPDATED J1, exactly as before. A successful full
        // write supersedes all deferred frames. If it fails, restore the prior
        // writes first, then reproduce this call's possible partial write.
        if (!frames(j1, length, clipped)) {
            materializePending();
            frames(j1, length, clipped);
            continue;
        }
        pendingFull = pendingElbow = false;
        const Eigen::Vector3f shoulder = getEulerZYX(elbowFrame.block<3, 3>(0, 0));
        if (std::abs(minAngleDiff(shoulder(0), j1)) > 5e-5f) continue;
        const Eigen::Vector3f wrist = getEulerXYZ(
            wristFrame.block<3, 3>(0, 0).transpose() * target.block<3, 3>(0, 0));
        Eigen::VectorXf internal = Eigen::VectorXf::Zero(numJoints);
        internal(elbowJointID) = static_cast<float>(M_PI) - std::acos(std::clamp(
            (l1 * l1 + l2 * l2 - length * length) / (2.0f * l1 * l2), -1.0f, 1.0f));
        for (int i = 0; i < 3; ++i) {
            internal(shoulderJointID(i)) = shoulder(i);
            internal(wristJointID(i)) = wrist(i);
        }
        for (int i = 0; i < numJoints; ++i) internal(i) *= jointDirection(i);
        command = canonicalToPhysical(internal);
        if (hasReference) {
            for (int id : {shoulderJointID(0), shoulderJointID(2), wristJointID(0), wristJointID(2)})
                command(id) = unwrapAngleNearReference(command(id), (*reference)(id));
        }
        if (!command.allFinite()) continue;
        return jointWithinLimit(command) && !clipped;
    }
    materializePending();
    command.setConstant(std::numeric_limits<float>::quiet_NaN());
    return false;
}

bool SingleArmKinematic::solve(const Eigen::Matrix4f &shoulderTtarget, Eigen::VectorXf &jointCmd, const float& theta,
                                    Eigen::Matrix4f& shoulderTelbow, Eigen::Matrix4f& shoulderTwrist,
                                    const Eigen::VectorXf* referenceJointCmd) {
    if (!shoulderInterAxisTranslation.isZero(0.0f)) {
        return solveWithInterAxisTranslation(shoulderTtarget, jointCmd, theta,
            shoulderTelbow, shoulderTwrist, referenceJointCmd);
    }
    // 关节角度
    jointCmd.resize(numJoints);
    jointCmd.setZero();

    Eigen::Vector3f targetPosition = shoulderTtarget.block<3,1>(0,3);
    float targetNorm = targetPosition.norm();
    bool targetPositionClipped = false;

    // lengthUpper 从 yaml 中读取
    if (targetNorm > (lengthUpper)) {
        targetPosition = targetPosition / targetNorm * lengthUpper;
        targetNorm = lengthUpper;
        targetPositionClipped = true;
#ifndef REMOTE_CONTROL
        return false;
#endif
    }

    // lengthLower 从 yaml 中读取
    if (targetNorm < lengthLower) {
        if (targetNorm < 1e-6f) {
            return false;
        }
        targetPosition = targetPosition / targetNorm * lengthLower;
        targetNorm = lengthLower;
        targetPositionClipped = true;
#ifndef REMOTE_CONTROL
        return false;
#endif
    }

    // elbow joint
    float cosElbow = (l1 * l1 + l2 * l2 - targetNorm * targetNorm) / (2.0 * l1 * l2);
    jointCmd(elbowJointID) = M_PI - std::acos(cosElbow);

    calTriangle(shoulderTelbow, shoulderTwrist, targetPosition, theta);

    // shoulder joint - 使用自定义函数匹配Python scipy的as_euler('ZYX')
    const Eigen::Matrix3f shoulderRot = shoulderTelbow.block<3,3>(0,0);
    const Eigen::Vector3f eulerShoulderPrimary = getEulerZYX(shoulderRot);

    // wrist joint - 使用自定义函数匹配Python scipy的as_euler('XYZ')
    const Eigen::Matrix3f shoulderRtarget = shoulderTtarget.block<3,3>(0,0);
    const Eigen::Matrix3f wristRtarget = shoulderTwrist.block<3,3>(0,0).inverse() * shoulderRtarget;
    const Eigen::Vector3f eulerWristPrimary = getEulerXYZ(wristRtarget);

    // The configured joint ranges use only the principal shoulder/wrist
    // Euler solutions. Leave an out-of-limit principal solution available
    // for the caller's approximate clipping path instead of switching branches.
    for (int i = 0; i < 3; ++i) {
        jointCmd(shoulderJointID(i)) = eulerShoulderPrimary(i);
        jointCmd(wristJointID(i)) = eulerWristPrimary(i);
    }
    for (int i = 0; i < numJoints; ++i) {
        jointCmd(i) *= jointDirection(i);
    }
    jointCmd = canonicalToPhysical(jointCmd);
    if (referenceJointCmd != nullptr && referenceJointCmd->size() == numJoints) {
        // Keep the same principal solution's periodic representation near the
        // reference; this does not introduce an alternate Euler solution.
        for (const int jointId : {
                 shoulderJointID(0), shoulderJointID(2), wristJointID(0), wristJointID(2)}) {
            jointCmd(jointId) = unwrapAngleNearReference(jointCmd(jointId), (*referenceJointCmd)(jointId));
        }
    }

#ifdef CHECK_LIMIT
    return jointWithinLimit(jointCmd) && !targetPositionClipped;
#else
    return !targetPositionClipped;
#endif
}

void WholeBodyKinematic::set(float _height, float _pitch, float _yaw, float _leftTheta, float _rightTheta) {
    set(0.0f, 0.0f, 0.0f, _height, _pitch, _yaw, _leftTheta, _rightTheta);
}

void WholeBodyKinematic::set(
    float _baseX,
    float _baseY,
    float _baseYaw,
    float _height,
    float _pitch,
    float _yaw,
    float _leftTheta,
    float _rightTheta)
{
    baseX = _baseX;
    baseY = _baseY;
    baseYaw = _baseYaw;
    height = _height;
    pitch = _pitch;
    yaw = _yaw;
    leftTheta = _leftTheta;
    rightTheta = _rightTheta;
}

void WholeBodyKinematic::loadSolverParams(const std::string& path)
{
    if (path.empty()) return;
    if (!std::filesystem::exists(path) && !std::filesystem::exists(
            std::filesystem::path(path).parent_path() / "analytic_ik_service_node.yaml")) return;
    loadSolverParams(loadIkConfigSection(path));
}

void WholeBodyKinematic::loadSolverParams(const YAML::Node& root)
{
    const YAML::Node params = root["solver_params"] ? root["solver_params"] : root;
    if (params["theta_search_mode"]) {
        const auto mode=params["theta_search_mode"].as<std::string>();
        if (mode!="full_range" && mode!="centered")
            throw std::invalid_argument("theta_search_mode must be full_range or centered");
        thetaSearchFullRange_=mode=="full_range";
    }
    if (params["theta_search_half_range"])
        thetaSearchHalfRange_ = params["theta_search_half_range"].as<float>();
    if (!std::isfinite(thetaSearchHalfRange_) || thetaSearchHalfRange_ < 0.0f)
        throw std::invalid_argument("theta_search_half_range must be finite and nonnegative");
}

// 原有的接口，利用 theta 进行迭代尝试
std::pair<bool, bool> WholeBodyKinematic::solve(Eigen::VectorXf& left_jointCmd, Eigen::VectorXf& right_jointCmd,
                                    const Eigen::Matrix4f &left_BodyTtarget, const Eigen::Matrix4f &right_BodyTtarget,
                                    bool enableLeft, bool enableRight) {

    /* height, pitch, yaw, theta 的四重循环 */
    Eigen::Matrix4f left_BodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_BodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
    pWaistKine->forward(baseX, baseY, baseYaw, height, pitch, yaw,
                        left_BodyTshoulder,
                        right_BodyTshoulder,
                        bodyTwaist);
    pCollisionChecker->setBodyCapsulesFromTransforms(
        Eigen::Vector3f(baseX, baseY, 0.0f),
        bodyTwaist,
        left_BodyTshoulder,
        right_BodyTshoulder);

    const float REACH_MARGIN = 0.03; // 避免完全伸直

    bool left_success = !enableLeft;
    bool right_success = !enableRight;

    Eigen::Matrix4f left_BodyTelbow = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f left_BodyTwrist = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f left_BodyTgripper = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_BodyTelbow = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_BodyTwrist = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_BodyTgripper = Eigen::Matrix4f::Identity();

    if (enableLeft) {
        Eigen::Matrix4f left_ShoulderTtarget = left_BodyTshoulder.inverse() * left_BodyTtarget;
        const float left_maxReach = pLeftArmKine->l1 + pLeftArmKine->l2 - REACH_MARGIN;

        if (pLeftArmKine->shoulderInterAxisTranslation.isZero(0.0f) &&
            left_ShoulderTtarget.block<3,1>(0,3).norm() > left_maxReach) {
            left_ShoulderTtarget.block<3,1>(0,3) =
                left_ShoulderTtarget.block<3,1>(0,3) /
                left_ShoulderTtarget.block<3,1>(0,3).norm() *
                left_maxReach;
        }

        Eigen::Matrix4f left_shoulderTelbow = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f left_shoulderTwrist = Eigen::Matrix4f::Identity();
        left_success = pLeftArmKine->solve(
            left_ShoulderTtarget, left_jointCmd, leftTheta, left_shoulderTelbow, left_shoulderTwrist
        );

        if (left_success) {
            left_BodyTelbow = left_BodyTshoulder * left_shoulderTelbow;
            left_BodyTwrist = left_BodyTshoulder * left_shoulderTwrist;
            left_BodyTgripper.block<3, 3>(0, 0) = left_BodyTtarget.block<3, 3>(0, 0);
            left_BodyTgripper.block<3, 1>(0, 3) = left_BodyTwrist.block<3, 1>(0, 3);
        }
    }

    if (enableRight) {
        Eigen::Matrix4f right_ShoulderTtarget = right_BodyTshoulder.inverse() * right_BodyTtarget;
        const float right_maxReach = pRightArmKine->l1 + pRightArmKine->l2 - REACH_MARGIN;

        if (pRightArmKine->shoulderInterAxisTranslation.isZero(0.0f) &&
            right_ShoulderTtarget.block<3,1>(0,3).norm() > right_maxReach) {
            right_ShoulderTtarget.block<3,1>(0,3) =
                right_ShoulderTtarget.block<3,1>(0,3) /
                right_ShoulderTtarget.block<3,1>(0,3).norm() *
                right_maxReach;
        }

        Eigen::Matrix4f right_shoulderTelbow = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f right_shoulderTwrist = Eigen::Matrix4f::Identity();

        right_success = pRightArmKine->solve(
            right_ShoulderTtarget, right_jointCmd, rightTheta, right_shoulderTelbow, right_shoulderTwrist
        );

        if (right_success) {
            right_BodyTelbow = right_BodyTshoulder * right_shoulderTelbow;
            right_BodyTwrist = right_BodyTshoulder * right_shoulderTwrist;
            right_BodyTgripper.block<3, 3>(0, 0) = right_BodyTtarget.block<3, 3>(0, 0);
            right_BodyTgripper.block<3, 1>(0, 3) = right_BodyTwrist.block<3, 1>(0, 3);
        }
    }

#ifdef CHECK_COLLISION
    if (left_success && enableLeft) {
        left_success = pCollisionChecker->checkCollisionWithGrippers(
            left_BodyTgripper, left_BodyTelbow.block<3,1>(0,3),
            Eigen::Matrix4f::Identity(), Eigen::Vector3f::Zero(),
            true, false
        );
    }

    if (right_success && enableRight) {
        right_success = pCollisionChecker->checkCollisionWithGrippers(
            Eigen::Matrix4f::Identity(), Eigen::Vector3f::Zero(),
            right_BodyTgripper, right_BodyTelbow.block<3,1>(0,3),
            false, true
        );
    }

    if (left_success && right_success && enableLeft && enableRight) {
        const bool pair_safe = pCollisionChecker->checkCollisionWithGrippers(
            left_BodyTgripper, left_BodyTelbow.block<3,1>(0,3),
            right_BodyTgripper, right_BodyTelbow.block<3,1>(0,3),
            true, true
        );

        if (!pair_safe) {
            left_success = false;
            right_success = false;
        }
    }
#endif

    return {left_success, right_success};
}

/*
新增加的接口，目的很简单，显式输入腰部的 height, pitch, yaw, theta
 */
std::pair<bool, bool> WholeBodyKinematic::sampleSolve(Eigen::VectorXf& left_jointCmd, Eigen::VectorXf& right_jointCmd,
                                    const Eigen::Matrix4f &left_BodyTtarget, const Eigen::Matrix4f &right_BodyTtarget,
                                    bool enableLeft, bool enableRight, float _height, float _pitch, float _yaw, float _left_theta, float _right_theta) {
    return sampleSolve(
        left_jointCmd,
        right_jointCmd,
        left_BodyTtarget,
        right_BodyTtarget,
        enableLeft,
        enableRight,
        0.0f,
        0.0f,
        0.0f,
        _height,
        _pitch,
        _yaw,
        _left_theta,
        _right_theta);
}

std::pair<bool, bool> WholeBodyKinematic::sampleSolve(
                                    Eigen::VectorXf& left_jointCmd, Eigen::VectorXf& right_jointCmd,
                                    const Eigen::Matrix4f &left_BodyTtarget, const Eigen::Matrix4f &right_BodyTtarget,
                                    bool enableLeft, bool enableRight,
                                    float _base_x, float _base_y, float _base_yaw,
                                    float _height, float _pitch, float _yaw, float _left_theta, float _right_theta) {
    // 设置全局变量
    set(_base_x, _base_y, _base_yaw, _height, _pitch, _yaw, _left_theta, _right_theta);
    return solve(left_jointCmd, right_jointCmd, left_BodyTtarget, right_BodyTtarget, enableLeft, enableRight);
}

std::pair<bool, bool> WholeBodyKinematic::solveWithThetaSampling(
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
    IkPoseError* bestError,
    bool* leftExact,
    bool* rightExact,
    WholeBodyIkSamplingDiagnostic* diagnostic
) {
    return solveWithThetaSampling(
        left_jointCmd,
        right_jointCmd,
        left_BodyTtarget,
        right_BodyTtarget,
        enableLeft,
        enableRight,
        0.0f,
        0.0f,
        0.0f,
        _height,
        _pitch,
        _yaw,
        leftThetaSeed,
        rightThetaSeed,
        thetaStep,
        bestError,
        leftExact,
        rightExact,
        diagnostic);
}

std::pair<bool, bool> WholeBodyKinematic::solveWithThetaSampling(
    Eigen::VectorXf& left_jointCmd,
    Eigen::VectorXf& right_jointCmd,
    const Eigen::Matrix4f& left_BodyTtarget,
    const Eigen::Matrix4f& right_BodyTtarget,
    bool enableLeft,
    bool enableRight,
    float _baseX,
    float _baseY,
    float _baseYaw,
    float _height,
    float _pitch,
    float _yaw,
    float& leftThetaSeed,
    float& rightThetaSeed,
    float thetaStep,
    IkPoseError* bestError,
    bool* leftExact,
    bool* rightExact,
    WholeBodyIkSamplingDiagnostic* diagnostic
) {
    if (bestError) *bestError = IkPoseError{};
    if (leftExact) *leftExact = !enableLeft;
    if (rightExact) *rightExact = !enableRight;
    if (diagnostic) {
        *diagnostic = WholeBodyIkSamplingDiagnostic{};
        diagnostic->left.enabled = enableLeft;
        diagnostic->right.enabled = enableRight;
        for (auto* side : {&diagnostic->left, &diagnostic->right}) {
            if (!side->enabled) {
                side->success = side->exact = true;
                side->error = {0.0f, 0.0f};
            }
        }
    }
    if (!enableLeft && !enableRight) {
        if (bestError) *bestError = {0.0f, 0.0f};
        if (diagnostic) {
            diagnostic->error = {0.0f, 0.0f};
            diagnostic->left.error = diagnostic->right.error = {0.0f, 0.0f};
        }
        return {true, true};
    }
    whole_body::WholeBodySamplingInput input;
    input.height = _height; input.pitch = _pitch; input.yaw = _yaw;
    input.joints = {left_jointCmd, right_jointCmd};
    input.targets = {left_BodyTtarget, right_BodyTtarget};
    input.enabled = {enableLeft, enableRight};
    input.theta = {leftThetaSeed, rightThetaSeed};
    whole_body::WaistSample sample;
    sample.base_x = _baseX; sample.base_y = _baseY; sample.base_yaw = _baseYaw;
    sample.height = _height; sample.pitch = _pitch; sample.yaw = _yaw;
    const auto selected = whole_body::solveThetaSamplingAtBody(*this, input, sample, thetaStep);
    if (!selected.selected) return {!enableLeft, !enableRight};
    const auto& candidate = selected.candidate;
    if (enableLeft) { left_jointCmd = candidate.left_joint_cmd; leftThetaSeed = candidate.left_theta; }
    if (enableRight) { right_jointCmd = candidate.right_joint_cmd; rightThetaSeed = candidate.right_theta; }
    if (bestError) *bestError = selected.diagnostic.error;
    if (leftExact) *leftExact = candidate.left_exact;
    if (rightExact) *rightExact = candidate.right_exact;
    if (diagnostic) *diagnostic = selected.diagnostic;
    return {true, true};
}

ArmThetaCandidateSet WholeBodyKinematic::buildArmThetaCandidates(
    const std::array<Eigen::VectorXf, 2>& reference,
    const std::array<Eigen::Matrix4f, 2>& targets,
    const std::array<bool, 2>& enabled,
    const whole_body::WaistSample& sample,
    const std::array<float, 2>& centers, float step,
    const std::function<void(const ArmCollisionSample&)>& collisionObserver)
{
    ArmThetaCandidateSet output;
    if ((!enabled[0]&&!enabled[1]) || !std::isfinite(step) || step<=0) return output;
    for(int side=0;side<2;++side) if(enabled[side]&&!std::isfinite(centers[side])) return output;
    auto body=sample;
    Eigen::Matrix4f shoulders[2],waist;
    pWaistKine->forward(body.base_x,body.base_y,body.base_yaw,
        body.height,body.pitch,body.yaw,shoulders[0],shoulders[1],waist);
    if(body.height!=sample.height || body.pitch!=sample.pitch || body.yaw!=sample.yaw || !waist.allFinite()) return output;
    pCollisionChecker->setBodyCapsulesFromTransforms(Eigen::Vector3f(body.base_x,body.base_y,0),waist,shoulders[0],shoulders[1]);
    SingleArmKinematic* arms[]={pLeftArmKine.get(),pRightArmKine.get()};
    std::array<std::function<void()>,2> finishContacts;
    std::array<bool,2> elbowContact{};
    struct ElbowContactReference {
        float thetaDistance=std::numeric_limits<float>::infinity();
        Vector3f elbow;
        ArmBodyPushout contact;
    };
    std::array<ElbowContactReference,2> contactReferences;
    for(int side=0;side<2;++side) {
        if(!enabled[side]) {
            ArmThetaCandidate dummy;dummy.jointCmd=reference[side];dummy.theta=centers[side];
            dummy.diagnostic.success=dummy.diagnostic.exact=true;dummy.diagnostic.error={0,0};
            output.arms[side].push_back(std::move(dummy));continue;
        }
        if(reference[side].size()!=arms[side]->numJoints || !reference[side].allFinite() || !targets[side].allFinite()) return {};
        const Eigen::Matrix4f localTarget=shoulders[side].inverse()*targets[side];
        const float pi=static_cast<float>(M_PI);
        CenterExpandGenerator<float> generator(thetaSearchFullRange_?-pi:centers[side]-thetaSearchHalfRange_,
                                               thetaSearchFullRange_?pi:centers[side]+thetaSearchHalfRange_);
        generator.setStart(centers[side],step);
        const auto outwardDomain = ElbowOutwardDomain::make(shoulders[side].block<3,1>(0,3),
            body.base_yaw + (pWaistKine->isRotationWaist() ? body.height : body.yaw),
            side == 0, centers[side], thetaSearchHalfRange_, thetaSearchFullRange_);
        // Offset shoulders have a circle origin that moves with J1. Test each
        // theta against its solved circle, rather than cutting a frozen circle
        // built from the previous J1. Every repair/probe uses the same domain.
        const bool offsetShoulder=!arms[side]->shoulderInterAxisTranslation.isZero(0.f);
        const float referenceYaw=offsetShoulder ?
            arms[side]->physicalToCanonical(reference[side])(arms[side]->shoulderJointID(0))*
                arms[side]->jointDirection(arms[side]->shoulderJointID(0)) : 0.f;
        // The deferred contact callback runs after the side loop. Capture both
        // its prepared seed and outward domain by value.
        auto solveTarget=[&,side,outwardDomain,offsetShoulder,referenceYaw](const Eigen::Matrix4f& target,float solveTheta,bool shifted, ArmThetaCandidate& result) {
            if (!outwardDomain.containsTheta(solveTheta)) return false;
            result.theta=solveTheta;
            Eigen::Matrix4f elbowFrame = Eigen::Matrix4f::Constant(std::numeric_limits<float>::quiet_NaN());
            Eigen::Matrix4f wristFrame = elbowFrame;
            const bool exact=offsetShoulder ?
                arms[side]->solveWithInterAxisTranslation(target,result.jointCmd,solveTheta,
                    elbowFrame,wristFrame,&reference[side],&referenceYaw) :
                arms[side]->solve(target,result.jointCmd,solveTheta,elbowFrame,wristFrame,&reference[side]);
            if(!result.jointCmd.allFinite()) return false;
            const Eigen::Vector3f circleElbow = shoulders[side].block<3,3>(0,0) *
                elbowFrame.block<3,1>(0,3) + shoulders[side].block<3,1>(0,3);
            const Eigen::Vector3f circleWrist = shoulders[side].block<3,3>(0,0) *
                wristFrame.block<3,1>(0,3) + shoulders[side].block<3,1>(0,3);
            if (!outwardDomain.containsElbow(circleElbow,circleWrist)) return false;
            if(!exact) {
                Eigen::VectorXf clipped;
                if(!arms[side]->buildApproximateSolution(result.jointCmd,clipped)) return false;
                result.jointCmd=std::move(clipped);
            }
            if(!arms[side]->jointWithinLimit(result.jointCmd)) return false;
            result.exact=exact&&!shifted;
            Eigen::Vector3f elbow;
            if(!result.exact) {
                if(!arms[side]->forwardTargetPose(result.jointCmd,result.shoulderTactual,&elbow)) return false;
            } else {
                result.shoulderTactual=target;
                result.shoulderTactual.block<3,1>(0,3)=wristFrame.block<3,1>(0,3);
                elbow=elbowFrame.block<3,1>(0,3);
            }
            result.bodyTgripper=shoulders[side]*result.shoulderTactual;result.bodyTwrist=result.bodyTgripper;
            result.bodyTelbow.block<3,1>(0,3)=shoulders[side].block<3,3>(0,0)*elbow+shoulders[side].block<3,1>(0,3);
            // Clipping changes the elbow and shoulder-wrist boundary. Recheck
            // the union on paired final FK; passing either raw plane is not
            // permission to skip the final check or the actual theta window.
            Eigen::Vector3f actualElbow = elbow, actualWrist = result.shoulderTactual.block<3,1>(0,3);
            if (result.exact && !arms[side]->forwardLinkPositions(result.jointCmd,actualElbow,actualWrist)) return false;
            if (!outwardDomain.containsElbow(shoulders[side].block<3,3>(0,0) * actualElbow +
                    shoulders[side].block<3,1>(0,3), shoulders[side].block<3,3>(0,0) * actualWrist +
                    shoulders[side].block<3,1>(0,3))) return false;
            if (!exact) {
                float actualTheta = 0.f;
                if (!arms[side]->estimateThetaFromJoint(result.shoulderTactual,result.jointCmd,actualTheta) ||
                    !outwardDomain.containsTheta(actualTheta)) return false;
            }
            return true;
        };
        auto& checker=*pCollisionChecker;
        const bool arcEnabled=checker.targetPushoutEnabled() && checker.contactAwarePushout();
        auto& forearmContact=elbowContact[side];
        auto keepsGoal=[&](const ArmThetaCandidate& arm) {
            return arm.exact && checker.armBodyClearance(arm.bodyTgripper,
                arm.bodyTelbow.block<3,1>(0,3),side==0)>checker.collisionMargin();
        };
        auto accept=[&,side,localTarget](ArmThetaCandidate& result) {
            auto& d=result.diagnostic;d.enabled=d.success=d.has_residual=true;
            d.exact=result.exact;d.has_approximate=!result.exact;d.error={0,0};
            if(!result.exact) {
                const Eigen::Vector3f ep=localTarget.block<3,1>(0,3)-result.shoulderTactual.block<3,1>(0,3);
                const Eigen::Vector3f eo=rotationErrorVector(result.shoulderTactual.block<3,3>(0,0),localTarget.block<3,3>(0,0));
                d.error={ep.norm(),eo.norm()};
                d.position_error_body=shoulders[side].block<3,3>(0,0)*ep;
                d.orientation_error_body=shoulders[side].block<3,3>(0,0)*eo;
            }
            if(std::isfinite(d.error.ep)&&std::isfinite(d.error.eo)) output.arms[side].push_back(std::move(result));
        };
        auto report=[&,side](const ArmThetaCandidate& arm,bool clear) {
            if (collisionObserver) collisionObserver({side,arm.theta,arm.jointCmd,arm.bodyTgripper,
                arm.bodyTelbow.block<3,1>(0,3),arm.exact,clear,arm.round});
        };
        std::vector<std::pair<ArmThetaCandidate,ArmBodyPushout>> pending;
        float theta;
        while(generator.next(theta)) {
            ArmThetaCandidate result;
            result.enabled=true;
            result.round=output.stats.generated_samples[side]++;
            if(!solveTarget(localTarget,theta,false,result)) continue;
            if (singleArmCollisionFree(&checker,result,side==0)) {
                report(result,true);
                accept(result);
            } else if (checker.targetPushoutEnabled()) {
                const auto contact=checker.armBodyPushout(result.bodyTgripper,result.bodyTelbow.block<3,1>(0,3),side==0);
                if (arcEnabled && contact.arm_capsule>=0 && contact.wrist_fraction<1.f-1e-5f) {
                    forearmContact=true;
                    auto& baseline=contactReferences[side];
                    const float distance=std::abs(std::remainder(theta-centers[side],2.f*pi));
                    if (distance<baseline.thetaDistance)
                        baseline={distance,result.bodyTelbow.block<3,1>(0,3),contact};
                }
                pending.emplace_back(std::move(result),contact);
            } else {
                ++output.stats.collision_rejections;
                report(result,false);
            }
        }
        // A supporting plane of the inflated body capsule gives two analytic
        // boundary angles on the elbow circle. The shoulder offset moves with
        // J1, so use these as proposals and verify the actual IK geometry below.
        std::vector<float> planeAngles;
        if (forearmContact) {
            std::array<bool,2> tried{};
            for (const auto& [arm,contact]:pending) {
                if (!contact.valid || contact.wrist_fraction>=1.f-1e-5f || tried[contact.body_capsule]) continue;
                const Vector3f normal=contact.translation.normalized();
                const float plane=checker.forearmSupportPlane(contact.body_capsule,normal);
                if (normal.dot(targets[side].block<3,1>(0,3))<plane) continue;
                const int j1=arms[side]->shoulderJointID(0);
                const float yaw=arms[side]->physicalToCanonical(arm.jointCmd)[j1]*arms[side]->jointDirection[j1];
                const Vector3f origin=Eigen::AngleAxisf(yaw,Vector3f::UnitZ())*arms[side]->shoulderInterAxisTranslation;
                ElbowCircle circle;
                if (!elbowCircle(arms[side]->l1,arms[side]->l2,localTarget.block<3,1>(0,3)-origin,circle)) continue;
                const Vector3f localNormal=shoulders[side].block<3,3>(0,0).transpose()*normal;
                const float localPlane=plane-normal.dot(shoulders[side].block<3,1>(0,3))-localNormal.dot(origin);
                if (!circle.appendPlaneIntersections(localNormal,localPlane,planeAngles)) continue;
                tried[contact.body_capsule]=true;
            }
        }
        finishContacts[side]=[&,side,localTarget,accept,report,solveTarget,
                              pending=std::move(pending)]() mutable {
            for (auto& [arm,contact]:pending) {
                ++output.stats.target_pushout_attempts;
                const bool clear=translateBodyContact(*pCollisionChecker,side==0,contact,shoulders[side].block<3,3>(0,0),
                    localTarget,solveTarget,arm);
                report(arm,clear);
                if (clear) {
                    ++output.stats.target_pushout_successes;
                    arm.diagnostic.collision_repaired=true;
                    arm.contact_fallback=elbowContact[side];
                    accept(arm);
                } else ++output.stats.collision_rejections;
            }
        };
        if (!forearmContact) continue;
        auto& candidates=output.arms[side];
        std::vector<float> feasible;
        for (auto& arm:candidates) {
            arm.contact_fallback=!keepsGoal(arm);
            if (!arm.contact_fallback) feasible.push_back(arm.theta);
        }
        // A fixed gripper or wrist in the inflated torso cannot clear by swivel.
        const auto wrist=targets[side].block<3,1>(0,3);
        if (checker.armBodyClearance(targets[side],wrist,side==0)<=checker.collisionMargin()) continue;
        const float reach=localTarget.block<3,1>(0,3).norm();
        const float offset=arms[side]->shoulderInterAxisTranslation.norm();
        if (reach-offset>arms[side]->lengthUpper || reach+offset<arms[side]->lengthLower) continue;

        // Test the actual elbow locus: on offset shoulders its circle origin
        // moves with J1. Re-solving at theta also checks all physical limits.
        const float lower=thetaSearchFullRange_?-pi:centers[side]-thetaSearchHalfRange_;
        const float upper=thetaSearchFullRange_?pi:centers[side]+thetaSearchHalfRange_;
        auto testArc=[&](float angle,ArmThetaCandidate& arm) {
            arm.enabled=true;
            return solveTarget(localTarget,angle,false,arm) && keepsGoal(arm);
        };
        auto addArc=[&](ArmThetaCandidate& arm) {
            arm.round=output.stats.generated_samples[side]++;
            arm.diagnostic.collision_repaired=true;
            if (collisionObserver) collisionObserver({side,arm.theta,arm.jointCmd,arm.bodyTgripper,
                arm.bodyTelbow.block<3,1>(0,3),true,true,arm.round});
            accept(arm);
        };
        std::vector<float> knots=generator.getValueList();
        for (float angle:planeAngles) {
            angle=thetaSearchFullRange_?std::remainder(angle,2.f*pi):unwrapAngleNearReference(angle,centers[side]);
            if (angle<lower || angle>upper) continue;
            ArmThetaCandidate proposal;
            if (testArc(angle,proposal)) {
                feasible.push_back(angle);
                addArc(proposal);
            }
            knots.push_back(angle);
        }
        if (feasible.empty() && arms[side]->fixedWristTooCloseForElbowArc(localTarget.block<3,1>(0,3)))
            continue;
        refineElbowArcBoundaries(std::move(knots),std::move(feasible),lower,upper,testArc,addArc);
    }
    // A feasible original-goal pair does not dominate a translated candidate:
    // its theta/joint motion can cost more than a small endpoint displacement.
    for (int side=0;side<2;++side)
        if (finishContacts[side]) {
            finishContacts[side]();
            auto& arms=output.arms[side];
            std::sort(arms.begin(),arms.end(),[](const auto& a,const auto& b){return a.round<b.round;});
        }
    for (int side=0;side<2;++side) {
        if (!elbowContact[side]) continue;
        const auto& baseline=contactReferences[side];
        const Vector3f outward=(side==0?1.f:-1.f)*waist.block<3,1>(0,1);
        for (auto& arm:output.arms[side]) {
            const Vector3f elbow=arm.bodyTelbow.block<3,1>(0,3);
            const float gain=pCollisionChecker->pairClearance(arm.bodyTgripper,elbow,baseline.contact)
                -baseline.contact.clearance;
            arm.inward_repair=outward.dot(elbow-baseline.elbow)<=1e-6f || gain<=1e-6f;
        }
    }
    return output;
}

std::vector<ArmThetaCandidateSet> WholeBodyKinematic::buildThetaCandidateGroups(
    const std::array<Eigen::VectorXf,2>& reference,const std::array<Eigen::Matrix4f,2>& targets,
    const std::array<bool,2>& enabled,const whole_body::WaistSample& sample,
    const std::array<float,2>& centers,float step,bool bothOperatorHands,
    const std::function<void(const ArmCollisionSample&)>& collisionObserver)
{
    std::vector<ArmThetaCandidateSet> groups;
    groups.push_back(buildArmThetaCandidates(reference,targets,enabled,sample,centers,step,collisionObserver));
    if (!bothOperatorHands || !enabled[0] || !enabled[1]) return groups;
    const Vector3f retreat=pCollisionChecker->gripperRetreat(targets[0],targets[1]);
    if (retreat.isZero(0.f)) return groups;

    auto adjusted=targets;
    adjusted[0].block<3,1>(0,3)+=retreat;
    adjusted[1].block<3,1>(0,3)-=retreat;
    auto shared=buildArmThetaCandidates(reference,adjusted,enabled,sample,centers,step);
    for (int side=0;side<2;++side) {
        auto& arms=shared.arms[side];
        // Keep every limit-safe, body-safe candidate, including clipping or
        // further body repairs. Rebase its final FK error to the ORIGINAL goal.
        for (auto& arm:arms) {
            arm.exact=false;
            auto& d=arm.diagnostic;
            d.exact=false;
            d.has_approximate=d.has_residual=d.collision_repaired=true;
            d.target_translation_body+=adjusted[side].block<3,1>(0,3)-targets[side].block<3,1>(0,3);
            d.position_error_body=targets[side].block<3,1>(0,3)-arm.bodyTgripper.block<3,1>(0,3);
            d.orientation_error_body=rotationErrorVector(arm.bodyTgripper.block<3,3>(0,0),
                                                        targets[side].block<3,3>(0,0));
            d.error={d.position_error_body.norm(),d.orientation_error_body.norm()};
            arm.round+=groups.front().stats.generated_samples[side];
            if (collisionObserver) collisionObserver({side,arm.theta,arm.jointCmd,arm.bodyTgripper,
                arm.bodyTelbow.block<3,1>(0,3),false,true,arm.round,true});
        }
    }
    groups.push_back(std::move(shared));
    return groups;
}

WholeBodyIkCandidate WholeBodyKinematic::combineArmThetaCandidates(
    const ArmThetaCandidate& left,const ArmThetaCandidate& right,
    const std::array<float,2>& centers,float step) const
{
    WholeBodyIkCandidate result;
    result.joints={left.jointCmd,right.jointCmd};result.theta={left.theta,right.theta};result.exact={left.exact,right.exact};
    result.diagnostic=combineArmThetaDiagnostics(left,right,centers,step);
    return result;
}

WholeBodyIkSamplingDiagnostic WholeBodyKinematic::combineArmThetaDiagnostics(
    const ArmThetaCandidate& left,const ArmThetaCandidate& right,
    const std::array<float,2>& centers,float step) const
{
    WholeBodyIkSamplingDiagnostic d;
    d.left=left.diagnostic;d.right=right.diagnostic;
    d.left_theta_search_center=centers[0];d.right_theta_search_center=centers[1];
    d.theta_search_full_range=thetaSearchFullRange_;
    d.theta_search_half_range=thetaSearchFullRange_?static_cast<float>(M_PI):thetaSearchHalfRange_;d.theta_search_step=step;
    d.error = {0, 0};
    const int enabledCount = int(left.enabled) + int(right.enabled);
    int residualCount = 0;
    for (const auto* arm : {&d.left, &d.right}) {
        if (!arm->enabled || arm->exact) continue;
        d.error.ep += arm->error.ep;
        d.error.eo += arm->error.eo;
        d.position_error_body += arm->position_error_body;
        d.orientation_error_body += arm->orientation_error_body;
        ++residualCount;
    }
    if (enabledCount) {
        d.error.ep /= enabledCount;
        d.error.eo /= enabledCount;
    }
    // Waist search uses the mean corrective displacement of the inexact arms.
    if (residualCount) {
        d.position_error_body /= residualCount;
        d.orientation_error_body /= residualCount;
        d.has_residual = true;
    }
    return d;
}

bool WholeBodyKinematic::armPairCollisionFree(const ArmThetaCandidate& left,const ArmThetaCandidate& right) const
{
#ifdef CHECK_COLLISION
    if(left.enabled&&right.enabled) return pCollisionChecker->checkArmPairCollisionWithGrippers(
        left.bodyTgripper,left.bodyTelbow.block<3,1>(0,3),right.bodyTgripper,right.bodyTelbow.block<3,1>(0,3));
#else
    (void)left;(void)right;
#endif
    return true;
}

ThetaSamplingStats WholeBodyKinematic::forEachThetaCandidate(
    const std::array<Eigen::VectorXf,2>& reference,const std::array<Eigen::Matrix4f,2>& targets,
    const std::array<bool,2>& enabled,const whole_body::WaistSample& sample,
    const std::array<float,2>& centers,float step,
    const std::function<void(const WholeBodyIkCandidate&)>& visitor,
    const std::function<void(const ArmCollisionSample&)>& collisionObserver)
{
    ThetaSamplingStats stats;
    for (const auto& group:buildThetaCandidateGroups(reference,targets,enabled,sample,centers,step,true,collisionObserver)) {
        stats.collision_rejections+=group.stats.collision_rejections;
        stats.target_pushout_attempts+=group.stats.target_pushout_attempts;
        stats.target_pushout_successes+=group.stats.target_pushout_successes;
        for (int side=0;side<2;++side) stats.generated_samples[side]+=group.stats.generated_samples[side];
        stats.generated_pairs+=std::size_t(enabled[0]?group.stats.generated_samples[0]:1)*
                               (enabled[1]?group.stats.generated_samples[1]:1);
        for (const auto& left:group.arms[0]) for (const auto& right:group.arms[1]) {
            ++stats.evaluated_pairs;
            if(!armPairCollisionFree(left,right)){++stats.collision_rejections;continue;}
            visitor(combineArmThetaCandidates(left,right,centers,step));
        }
    }
    return stats;
}
}  // namespace ik::express_core
