// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include "common/analytic_feedback_geometry.h"
#include "ik_config_sections.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <limits>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>
#include "analytic_ik_config.h"
#include "kinematic_utils.h"
#include "kinematic_waist.h"
#include <memory>
#include <utility>
#include <array>
#include <functional>
#include "self_collision_check.h"

namespace ik::express_core {
//
// Created by robot on 2025/12/16.
//



inline Eigen::Matrix4f Translation(float px, float py, float pz){
    Eigen::Matrix4f Trans = Eigen::Matrix4f::Identity();
    Trans(0,3) = px;
    Trans(1,3) = py;
    Trans(2,3) = pz;
    return Trans;
}

inline Eigen::Matrix4f Rotx(float theta, float px, float py, float pz){
    Eigen::Matrix4f rot = Eigen::Matrix4f::Identity();
    rot.row(0) << 1, 0, 0, px;
    rot.row(1) << 0, std::cos(theta), -std::sin(theta), py;
    rot.row(2) << 0, std::sin(theta), std::cos(theta), pz;
    return rot;
}

inline Eigen::Matrix4f Roty(float theta, float px, float py, float pz){
    Eigen::Matrix4f rot = Eigen::Matrix4f::Identity();
    rot.row(0) << std::cos(theta), 0, std::sin(theta), px;
    rot.row(1) << 0, 1, 0, py;
    rot.row(2) << -std::sin(theta), 0, std::cos(theta), pz;
    return rot;
}

inline Eigen::Matrix4f Rotz(float theta, float px, float py, float pz){
    Eigen::Matrix4f rot = Eigen::Matrix4f::Identity();
    rot.row(0) << std::cos(theta), -std::sin(theta), 0, px;
    rot.row(1) << std::sin(theta), std::cos(theta), 0, py;
    rot.row(2) << 0, 0, 1, pz;
    return rot;
}

Eigen::Vector3f getEulerZYX(const Eigen::Matrix3f& rotation);
Eigen::Vector3f getEulerXYZ(const Eigen::Matrix3f& rotation);

// Unweighted error at the analytic target control point: position in metres,
// orientation as the shortest rotation angle in radians.
struct IkPoseError {
    float ep = std::numeric_limits<float>::infinity();
    float eo = std::numeric_limits<float>::infinity();
};

struct ArmIkResidualDiagnostic {
    bool collision_repaired = false;
    Eigen::Vector3f target_translation_body = Eigen::Vector3f::Zero();
    bool enabled = false;
    bool success = false;
    bool exact = false;
    bool has_approximate = false;
    bool has_residual = false;
    IkPoseError error;
    Eigen::Vector3f position_error_body = Eigen::Vector3f::Zero();
    Eigen::Vector3f orientation_error_body = Eigen::Vector3f::Zero();
};

struct WholeBodyIkSamplingDiagnostic {
    // Mean scalar errors over all enabled arms; an exact arm contributes zero.
    IkPoseError error;
    float cost = std::numeric_limits<float>::infinity();
    float arm_delta = 0.0f;
    float left_theta_search_center = std::numeric_limits<float>::quiet_NaN();
    float right_theta_search_center = std::numeric_limits<float>::quiet_NaN();
    float theta_search_half_range = std::numeric_limits<float>::quiet_NaN();
    float theta_search_step = std::numeric_limits<float>::quiet_NaN();
    bool theta_search_full_range = false;
    bool has_residual = false;
    Eigen::Vector3f position_error_body = Eigen::Vector3f::Zero();
    Eigen::Vector3f orientation_error_body = Eigen::Vector3f::Zero();
    ArmIkResidualDiagnostic left;
    ArmIkResidualDiagnostic right;
};

struct WholeBodyIkCandidate {
    std::array<Eigen::VectorXf, 2> joints;
    std::array<float, 2> theta{};
    std::array<bool, 2> exact{};
    WholeBodyIkSamplingDiagnostic diagnostic;
};

struct ThetaSamplingStats {
    int target_pushout_attempts = 0;
    int target_pushout_successes = 0;
    int evaluated_pairs = 0;
    int collision_rejections = 0;
    std::array<int, 2> generated_samples{};
    std::size_t generated_pairs = 0;  // Sum within compatible goal groups.
};

struct ArmCollisionSample {
    int side = 0;
    float theta = 0.0f;
    Eigen::VectorXf joints;
    Eigen::Matrix4f bodyTgripper = Eigen::Matrix4f::Identity();
    Eigen::Vector3f bodyPelbow = Eigen::Vector3f::Zero();
    bool exact = false, collision_free = false;
    int round = 0;
    bool shared_retreat = false;
};

struct ArmThetaCandidate {
    // Diagnostic labels only. All feasible repairs compete by the same cost.
    bool contact_fallback = false;
    bool inward_repair = false;
    bool enabled = false;
    bool exact = true;
    float theta = 0.0f;
    int round = 0;
    Eigen::VectorXf jointCmd;
    Eigen::Matrix4f shoulderTactual = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTelbow = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwrist = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTgripper = Eigen::Matrix4f::Identity();
    ArmIkResidualDiagnostic diagnostic;
};

struct ArmThetaCandidateSet {
    std::array<std::vector<ArmThetaCandidate>, 2> arms;
    ThetaSamplingStats stats;
};

class SingleArmKinematic {
public:
    SingleArmKinematic(const std::string& yamlFilePath, float shoulderOffset = 0.0f)
        : joint2Offset(shoulderOffset) {
        if (!std::isfinite(joint2Offset)) {
            throw std::invalid_argument("arm shoulder offset must be finite");
        }
        init(yamlFilePath);
    }

    SingleArmKinematic(const YAML::Node& config, float shoulderOffset = 0.0f)
        : joint2Offset(shoulderOffset) {
        if (!std::isfinite(joint2Offset)) throw std::invalid_argument("arm shoulder offset must be finite");
        init(config);
    }

    bool solve(const Eigen::Matrix4f& shoulderTtarget, Eigen::VectorXf& jointCmd, const float& theta,
                        Eigen::Matrix4f& shoulderTelbow, Eigen::Matrix4f& shoulderTwrist,
                        const Eigen::VectorXf* referenceJointCmd = nullptr);

    // Sufficient condition that no principal-shoulder solution can reach this fixed wrist.
    bool fixedWristTooCloseForElbowArc(const Eigen::Vector3f& shoulderPwrist) const;

    // 从当前关节角恢复肘/腕在肩坐标系下的位置，仅用于碰撞近似。
    bool forwardLinkPositions(
        const Eigen::VectorXf& jointCmd,
        Eigen::Vector3f& shoulderPelbow,
        Eigen::Vector3f& shoulderPwrist
    ) const;

    // 由当前关节角恢复解析 IK 使用的末端目标位姿（肩坐标系下的 link6 pose）。
    ik::ArmFeedbackGeometry feedbackGeometry() const;

    bool forwardTargetPose(
        const Eigen::VectorXf& jointCmd,
        Eigen::Matrix4f& shoulderTtarget,
        Eigen::Vector3f* shoulderPelbow = nullptr
    ) const;

    // 由当前关节姿态反推出相对当前目标位置的臂形角，用于 theta 搜索 seed。
    // 左右臂统一使用 C = M + h * (U * cos(theta) + V * sin(theta)) 参数化。
    bool estimateThetaFromJoint(
        const Eigen::Matrix4f& shoulderTtarget,
        const Eigen::VectorXf& jointCmd,
        float& theta
    ) const;

    float getJoint2Offset() const { return joint2Offset; }
    // Inverse of target_pose_link8_T_ee: recover the incoming target point
    // from the analytic control-point goal, before any collision pushout.
    const Eigen::Matrix4f& getAnalyticToTargetPose() const { return analyticToTargetPose; }
    // Canonical angles retain joint_direction's sign convention but exclude
    // the physical J2 mounting offset. Feedback and commands are physical.
    Eigen::VectorXf physicalToCanonical(const Eigen::VectorXf& physical) const;
    Eigen::VectorXf canonicalToPhysical(const Eigen::VectorXf& canonical) const;

private:
    friend class WholeBodyKinematic;

    // 利用一个三角函数求解
    void calTriangle(Eigen::Matrix4f &shoulderRelbow, Eigen::Matrix4f &shoulderRwrist,
        const Eigen::Vector3f &B, float theta);

    void getJointBoundsForLimitCheck(
        const Eigen::VectorXf& jointCmd,
        int jointId,
        float& lowerBound,
        float& upperBound
    ) const;

    bool jointWithinLimit(const Eigen::VectorXf& jointCmd) const;

    bool checkJointLimit(Eigen::VectorXf& jointCmd);

    bool buildApproximateSolution(
        const Eigen::VectorXf& rawJointCmd,
        Eigen::VectorXf& approximateJointCmd
    ) const;

    void init(const std::string& yamlFilePath);
    void init(const YAML::Node& config);
    bool solveWithInterAxisTranslation(
        const Eigen::Matrix4f& shoulderTtarget, Eigen::VectorXf& jointCmd, float theta,
        Eigen::Matrix4f& shoulderTelbow, Eigen::Matrix4f& shoulderTwrist,
        const Eigen::VectorXf* referenceJointCmd,
        // Private batch path only: referenceJointCmd was validated and remains
        // unchanged for this arm/body sample. Never retained beyond the call.
        const float* validatedReferenceYaw = nullptr);

public:
    float l1; // 大臂长度 upper limb
    float l2; // 小臂长度 lower limb

private:
    int elbowDirection;
    int numJoints;
    Eigen::VectorXf jointUpperBound;
    Eigen::VectorXf jointLowerBound;
    float joint2Offset = 0.0f;
    Eigen::VectorXf jointZeroOffset;
    Eigen::Matrix4f analyticToTargetPose = Eigen::Matrix4f::Identity();
    Eigen::Vector3f shoulderInterAxisTranslation = Eigen::Vector3f::Zero();
    float lengthUpper = 0.0f;
    float lengthLower = 0.46f;
    bool coupledJoint6WithJoint7 = true;

    // 几何求解配置，求解的顺序和方向需要根据真实机械臂的设计情况进行配置
    // shoulder
    Eigen::Vector3i shoulderSequence;
    Eigen::Vector3i shoulderJointID;
    // elbow
    int elbowJointID;
    // wrist
    Eigen::Vector3i wristSequence;
    Eigen::Vector3i wristJointID;

    // joint direction
    Eigen::VectorXi jointDirection;

public:
    // joint names
    std::vector<std::string> jointName;
};

namespace whole_body { class WaistCandidateExecutor; }

class WholeBodyKinematic {
public:
    WholeBodyKinematic(const std::string& waistConfigYamlPath,
        const std::string& leftArmConfigYamlPath,
        const std::string& rightArmConfigYamlPath) {
        const std::size_t separator = waistConfigYamlPath.find_last_of("/\\");
        const std::string configDir =
            (separator == std::string::npos) ? "." : waistConfigYamlPath.substr(0, separator);
        const std::string collisionConfigYamlPath = configDir + "/self_collision_check.yaml";
        const std::string solverParamsYamlPath = configDir + "/solver_params.yaml";

        loadSolverParams(solverParamsYamlPath);
        const AnalyticIkShoulderOffset offsets =
            loadAnalyticIkShoulderOffset(loadIkConfigSection(waistConfigYamlPath));
        pWaistKine = std::make_unique<WaistKinematic>(
            waistConfigYamlPath, offsets.joint2, offsets.joint2);
        pLeftArmKine = std::make_unique<SingleArmKinematic>(leftArmConfigYamlPath, offsets.left);
        pRightArmKine = std::make_unique<SingleArmKinematic>(rightArmConfigYamlPath, offsets.right);
        pCollisionChecker = std::make_unique<CollisionChecker>(collisionConfigYamlPath);

    }

    explicit WholeBodyKinematic(const YAML::Node& root) {
        loadSolverParams(unifiedIkSection(root, "solver_params"));
        const auto waist = unifiedIkSection(root, "waist_shoulder");
        const auto offsets = loadAnalyticIkShoulderOffset(waist);
        pWaistKine = std::make_unique<WaistKinematic>(waist, offsets.joint2, offsets.joint2);
        pLeftArmKine = std::make_unique<SingleArmKinematic>(unifiedIkSection(root, "left_arm"), offsets.left);
        pRightArmKine = std::make_unique<SingleArmKinematic>(unifiedIkSection(root, "right_arm"), offsets.right);
        pCollisionChecker = std::make_unique<CollisionChecker>(unifiedIkSection(root, "self_collision_check"));
    }

    void set(float _height, float _pitch, float _yaw, float _leftTheta, float _rightTheta);

    void set(float _baseX, float _baseY, float _baseYaw,
             float _height, float _pitch, float _yaw,
             float _leftTheta, float _rightTheta);

    std::pair<bool, bool> solve(Eigen::VectorXf& left_jointCmd, Eigen::VectorXf& right_jointCmd,
                const Eigen::Matrix4f &left_BodyTtarget, const Eigen::Matrix4f &right_BodyTtarget,
                bool enableLeft = true, bool enableRight = true);

    // 显式将身体的 height, pitch, yaw, left/right theta 传入，给 RRT 用的
    std::pair<bool, bool> sampleSolve(Eigen::VectorXf& left_jointCmd, Eigen::VectorXf& right_jointCmd,
                                    const Eigen::Matrix4f &left_BodyTtarget, const Eigen::Matrix4f &right_BodyTtarget,
                                    bool enableLeft, bool enableRight,
                                    float _height, float _pitch, float _yaw, float _left_theta, float _right_theta);

    std::pair<bool, bool> sampleSolve(Eigen::VectorXf& left_jointCmd, Eigen::VectorXf& right_jointCmd,
                                    const Eigen::Matrix4f &left_BodyTtarget, const Eigen::Matrix4f &right_BodyTtarget,
                                    bool enableLeft, bool enableRight,
                                    float _base_x, float _base_y, float _base_yaw,
                                    float _height, float _pitch, float _yaw, float _left_theta, float _right_theta);

    std::pair<bool, bool> solveWithThetaSampling(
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
        float thetaStep = 0.1f,
        IkPoseError* bestError = nullptr,
        bool* leftExact = nullptr,
        bool* rightExact = nullptr,
        WholeBodyIkSamplingDiagnostic* diagnostic = nullptr
    );

    std::pair<bool, bool> solveWithThetaSampling(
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
        float thetaStep = 0.1f,
        IkPoseError* bestError = nullptr,
        bool* leftExact = nullptr,
        bool* rightExact = nullptr,
        WholeBodyIkSamplingDiagnostic* diagnostic = nullptr
    );

    void loadSolverParams(const std::string& solverParamsYamlPath);
    void loadSolverParams(const YAML::Node& root);

    // Independent arm samples: physical limits and arm/body collision only.
    // Cached errors and geometry use the final clipped joints. No history update.
    ArmThetaCandidateSet buildArmThetaCandidates(
        const std::array<Eigen::VectorXf, 2>& reference,
        const std::array<Eigen::Matrix4f, 2>& targets,
        const std::array<bool, 2>& enabled,
        const whole_body::WaistSample& sample,
        const std::array<float, 2>& thetaCenters, float thetaStep,
        const std::function<void(const ArmCollisionSample&)>& collisionObserver = {});

    // Each set is an independent Cartesian product. Shared retreats must pair
    // two halves of the same correction and never combine with nominal arms.
    std::vector<ArmThetaCandidateSet> buildThetaCandidateGroups(
        const std::array<Eigen::VectorXf,2>& reference,const std::array<Eigen::Matrix4f,2>& targets,
        const std::array<bool,2>& enabled,const whole_body::WaistSample& sample,
        const std::array<float,2>& centers,float step,bool bothOperatorHands,
        const std::function<void(const ArmCollisionSample&)>& collisionObserver = {});

    // Frozen samples, independent model/collision state per worker, output in
    // input order. Like the other model methods, calls must be serialized.
    std::vector<std::vector<ArmThetaCandidateSet>> buildThetaCandidateGroupsBatch(
        const std::array<Eigen::VectorXf,2>& reference,
        const std::array<Eigen::Matrix4f,2>& targets,
        const std::array<bool,2>& enabled,
        const std::vector<whole_body::WaistSample>& samples,
        const std::array<float,2>& centers, float step, bool bothOperatorHands,
        int workers);

    // Same diagnostic reduction as the owning pair, without copying joints.
    WholeBodyIkSamplingDiagnostic combineArmThetaDiagnostics(
        const ArmThetaCandidate& left, const ArmThetaCandidate& right,
        const std::array<float, 2>& thetaCenters, float thetaStep) const;
    WholeBodyIkCandidate combineArmThetaCandidates(
        const ArmThetaCandidate& left, const ArmThetaCandidate& right,
        const std::array<float, 2>& thetaCenters, float thetaStep) const;
    bool armPairCollisionFree(const ArmThetaCandidate& left, const ArmThetaCandidate& right) const;

    // Exhaustive diagnostic/compatibility enumeration of all independent pairs.
    // Production selection uses cached arm candidates and defers pair collision.
    ThetaSamplingStats forEachThetaCandidate(
        const std::array<Eigen::VectorXf, 2>& reference,
        const std::array<Eigen::Matrix4f, 2>& targets,
        const std::array<bool, 2>& enabled,
        const whole_body::WaistSample& sample,
        const std::array<float, 2>& thetaCenters,
        float thetaStep,
        const std::function<void(const WholeBodyIkCandidate&)>& visitor,
        // Optional visualization hook, after clipping and checking each arm,
        // including rejected samples. It must not mutate the solver.
        const std::function<void(const ArmCollisionSample&)>& collisionObserver = {});

private:
    WholeBodyKinematic() = default;
    std::unique_ptr<WholeBodyKinematic> makeSamplingWorker() const;
    // Persistent sleeping workers; no process-global pool or YAML reads in a solve.
    std::shared_ptr<whole_body::WaistCandidateExecutor> waistExecutor_;
    bool thetaSearchFullRange_ = false;
    float thetaSearchHalfRange_ = static_cast<float>(M_PI / 12.0) - 0.01f;

public:
    // for debug
    std::vector<Eigen::VectorXf> debugJointCmdList;

    std::unique_ptr<WaistKinematic> pWaistKine;
    std::unique_ptr<SingleArmKinematic> pLeftArmKine;
    std::unique_ptr<SingleArmKinematic> pRightArmKine;
    std::unique_ptr<CollisionChecker> pCollisionChecker;
public:
    float baseX = 0.0f;
    float baseY = 0.0f;
    float baseYaw = 0.0f;

    // waist
    float height = 0.1;
    float pitch = 0.0;
    float yaw = 0.0;

    // 臂姿角
    float leftTheta = 0.0f;
    float rightTheta = 0.0f;

};
}  // namespace ik::express_core
