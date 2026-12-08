//
// Created by robot on 2025/12/16.
//

#ifndef KINEMATIC_H
#define KINEMATIC_H
#include "common/analytic_feedback_geometry.h"

#include <iostream>
#include <fstream>
#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <limits>
#include <vector>
#include <cmath>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>
#include "solver/analytic_ik/hotel/core/kinematic_utils.h"
#include <memory>
#include <solver/analytic_ik/hotel/core/self_collision_check.h>
#include "common/config/analytic_ik_config.h"
#include "solver/analytic_ik/hotel/core/kinematic_solver_params.h"

// 近似解诊断（酒店版自由求解在建裁剪解时回填；不影响候选生成与最终选择）。
struct IKApproximationDiagnostics {
    bool attempted = false;
    bool built = false;
    float positionError = 0.0f;
    float orientationError = 0.0f;
    float weightedError = 0.0f;
    int violatingJointCount = 0;
};

// Optional diagnostics populated alongside a solve; these fields do not affect
// candidate generation, limit checks, or the selected command.
struct IKSolveDiagnostics {
    bool triangleValid = true;
    bool hasOverallCandidate = false;
    bool hasValidCandidate = false;
    int candidateCount = 0;
    int limitRejectedCandidateCount = 0;
    int firstLimitViolationJoint = -1;
    float firstLimitViolation = 0.0f;
    float firstLimitJointValue = 0.0f;
    float firstLimitLowerBound = 0.0f;
    float firstLimitUpperBound = 0.0f;
    float targetNormBeforeClamp = 0.0f;
    float targetNormAfterClamp = 0.0f;
    bool targetWasReachClamped = false;
};

// 解析分支的物理关节值；连续选择器统一做投影、真实误差和安全判断。
struct IKBranchCandidate {
    Eigen::VectorXf jointCmd;
    float theta = 0.0f;
    bool reachClamped = false;
};

// 每侧是否可发布，以及解析精确、数值跟随、保持和实际到达状态。
// success 覆盖 Held/TargetLimited，不能据此认定已到达原目标。
struct WholeBodySolveResult {
    bool leftSuccess = false;
    bool rightSuccess = false;
    bool leftExact = false;     // 精确解（限位全部满足），而非被裁剪的近似解
    bool rightExact = false;
    // 被采纳解的目标位置是否经过可达裁剪。REMOTE_CONTROL 下超出臂长的目标会被静默
    // 拉回可达球面，随后只要关节限位满足就报精确解——所以 leftExact 为真并不代表
    // 手真的能到达目标。判断「真正可达」必须同时要求 exact 且 !reachClamped。
    bool leftReachClamped = false;
    bool rightReachClamped = false;
    // 有限指令保持不代表本帧目标求解成功；发布方可发关节值，但须单独报告 held。
    bool leftHeld = false;
    bool rightHeld = false;
    // 连续邻域优化取得进展，不能当作原目标的解析精确解。
    bool leftTargetLimited = false;
    bool rightTargetLimited = false;
    // 连续优化后独立检查未加权 FK 残差与原始球壳；不等同于解析精确解。
    bool leftTargetReached = false;
    bool rightTargetReached = false;
    // 自由求解（retarget）用：逐侧裁剪解的近似误差，无解时为 +inf。
    // 重构版走 TargetReached/TargetLimited，不使用这两个字段。
    float leftApproximateError = std::numeric_limits<float>::infinity();
    float rightApproximateError = std::numeric_limits<float>::infinity();
};

// 主循环拥有的发布历史。试解只读该快照，只有实际发布后才提交；禁用或 reset
// 清空历史，首次启用从反馈锚定。maxJointStep 是每个新目标的 rad 门槛，不是速度限幅。
struct ArmCommandContinuity {
    float maxJointStep = 0.0f;
    std::array<Eigen::VectorXf, 2> reference;

    void reset();
    void beginTarget(const std::array<bool, 2>& enabled,
                     const Eigen::VectorXf& leftFeedback,
                     const Eigen::VectorXf& rightFeedback);
    // 只提交成功发布的有效侧；失败侧保留最后一次有限命令，夹爪发布不得调用。
    void recordPublished(const std::array<bool, 2>& enabled,
                         const std::array<bool, 2>& success,
                         const Eigen::VectorXf& leftCommand,
                         const Eigen::VectorXf& rightCommand);
};

// solveWithWaistSampling 的结果与诊断。
// 失败语义：solved == false 表示连近似解都构造不出来，此时腰部维持采样中心，
// 双臂关节由调用方按 IK 失败发布 NaN；roll/pitch/yaw 始终填有效值。
struct WaistIkResult {
    WholeBodySolveResult armDetail;
    bool solved = false;         // 有可发布的腰部 + 双臂解
    bool exact = false;          // 双臂原目标实际到达；FK 锚定目标共用数值到达判据
    float roll = 0.0f;
    float pitch = 0.0f;
    float yaw = 0.0f;
    float zeroCost = 0.0f;       // 相对各轴吸引目标的加权 L2 代价
    // 槽位化结果。rotation 仍同时填充上面的物理 roll/pitch/yaw 字段以兼容既有调用方；
    // lift 使用 Waist1=height、Waist2=pitch、Waist3=yaw，不再借用 roll 字段承载高度。
    float waist1 = 0.0f;
    float waist2 = 0.0f;
    float waist3 = 0.0f;
    float movementCost = 0.0f;   // 相对本轮采样中心的加权 L2 运动量
    bool waistMoved = false;     // 采用了非中心的采样点
    int evaluatedSamples = 0;    // 本轮试解次数，含中心点
    int totalCandidates = 0;     // 剪枝后的候选总数
    bool budgetExhausted = false;// 受 max_samples_per_cycle 截断，未搜完
    // 双臂最大 FK 位置残差(m)，所有腰部策略共用实际输出评分。
    float combinedApproximateError = std::numeric_limits<float>::infinity();
    // 稳定恢复的位置等价候选以最大姿态残差(rad)决胜，不与米直接相加。
    float recoveryOrientationError = std::numeric_limits<float>::infinity();
    // 可达欠缺量（米）：目标离肩距离超出臂长区间的部分，双臂取较大者。
    // 0 表示手臂几何上够得到目标（能否解出还取决于关节限位与碰撞）。
    // reachDeficit 是选中腰部姿态的值，centerReachDeficit 是采样中心的值——
    // 两者一起才能看出腰部这一轮是否在朝「够得到」的方向收敛。
    float reachDeficit = 0.0f;
    float centerReachDeficit = 0.0f;
    // 双臂取较小的有符号径向余量（米），仅供诊断，不代表碰撞/限位裕量。
    // 非共点肩轴为乐观估计；没有启用臂时为 +inf。负值表示径向不可达。
    float radialMargin = std::numeric_limits<float>::quiet_NaN();
    // 稳定选解只比较已经验证的候选，不表示整个采样空间的全局最优。
    bool centerExact = false;
    bool zeroReturnPending = false;
    bool returnGateEnabled = false;
    bool returnGateRetracting = false;
    bool returnGateGeometry = false;
    bool returnGateAllowed = true;
    std::array<int, 2> retractFrames{};
    int reverseAxes = 0;
    float bestExactZeroCost = std::numeric_limits<float>::infinity();
    // 仅统计非中心、已试解且未裁剪的精确候选，不宣称覆盖整个采样窗口。
    int exactCandidateCount = 0;
    int nonReversingExactCandidateCount = 0;
    // 标识联合平滑求解结果，供发布事务提交；probe 不写跨帧历史。
    bool smoothSelection = false;
    float smoothCost = 0.0f;
    float centerSmoothCost = 0.0f;
    int refinementSamples = 0;
    bool refinedFromCenter = false;
    std::array<float, 17> smoothDelta{};
    std::array<bool, 17> smoothMask{};
};

struct PlanarChassisPose {
    float x = 0.0f;
    float y = 0.0f;
    float yaw = 0.0f;
};

// solveWithChassisWaistSampling 的输入。双手目标是 robotWorld 中的解析目标位姿，
// 即外部 EE pose 已右乘各臂 target_pose_link8_T_ee 后的结果。搜索只允许改变底盘
// x/y/yaw 与 lift 腰部 height/pitch/yaw；theta 和世界系双手目标在整轮搜索中保持不变。
struct ChassisWaistIkInput {
    PlanarChassisPose chassis;
    float waistHeight = 0.0f;
    float waistPitch = 0.0f;
    float waistYaw = 0.0f;
    float leftTheta = 0.0f;
    float rightTheta = 0.0f;
    Eigen::Matrix4f worldTLeftTarget = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f worldTRightTarget = Eigen::Matrix4f::Identity();
    // 上一帧已提交的身体状态。离线序列调用方应在首帧之后填写，用于在当前帧选中
    // 候选与上一帧之间探测连续的过渡状态；不提供时保持逐帧独立行为。
    bool hasPreviousBodyState = false;
    PlanarChassisPose previousChassis;
    float previousWaistHeight = 0.0f;
    float previousWaistPitch = 0.0f;
    float previousWaistYaw = 0.0f;
};

// 底盘/腰部搜索结果。exact 只有在双臂解析求解精确、且 REMOTE_CONTROL 没有裁剪
// 目标可达距离时才为真。彻底失败时不改动调用方关节向量，结果保持输入中心状态。
struct ChassisWaistIkResult {
    bool solved = false;
    bool exact = false;
    bool chassisMoved = false;
    bool waistMoved = false;
    bool temporallySmoothed = false;
    bool budgetExhausted = false;
    PlanarChassisPose chassis;
    float waistHeight = 0.0f;
    float waistPitch = 0.0f;
    float waistYaw = 0.0f;
    float centerReachDeficit = 0.0f;
    float selectedReachDeficit = 0.0f;
    float combinedApproximateError = std::numeric_limits<float>::infinity();
    float selectionCost = 0.0f;
    float smoothingAlphaUsed = 1.0f;
    int geometryCandidates = 0;
    int evaluatedIkCandidates = 0;
    WholeBodySolveResult armDetail;
};

// Per-input-source intent history, independent of held-arm and publication
// history. Targets are analytic wrist points in body coordinates (already
// calibrated by the input adapter). One consumed target advances at most once.
struct WaistReturnGateHistory {
    WaistReturnGateHistory() = default;
    explicit WaistReturnGateHistory(const WaistIkParams& params) : params_(params) {}
    void configure(const WaistIkParams& params) { reset(); params_ = params; }
    // Reset on source interruption, reset, resync or abnormal waist freeze.
    void reset();
    // Cache only operator-controlled wrists. Interrupted flags survive callback
    // overwrite; timestamps are reception times, not header or solve times.
    void beginTarget(const std::array<bool, 2>& operator_arms,
                     const std::array<bool, 2>& interrupted,
                     std::chrono::steady_clock::time_point received_at,
                     const std::array<Eigen::Vector3f, 2>& wrists,
                     double timeout_sec);
    // Recompute every historical distance against this frame's common shoulder
    // reference. Repeated candidate/solver evaluation cannot advance counters.
    bool evaluate(const std::array<Eigen::Vector3f, 2>& shoulders);
    std::array<int, 2> continuousFrames() const { return continuous_frames_; }
    std::array<std::size_t, 2> sampleCounts() const {
        return {wrists_[0].size(), wrists_[1].size()};
    }

private:
    WaistIkParams params_;
    std::array<std::deque<Eigen::Vector3f>, 2> wrists_;
    std::array<int, 2> continuous_frames_{};
    std::chrono::steady_clock::time_point received_at_{};
    bool has_target_ = false;
    bool pending_evaluation_ = false;
    bool retracting_ = false;
};

// 被动腰部选解的发布历史（方向、时间确认及软评分增量），不施加速度/加速度限幅。
// 主循环独占：probe 只读，
// recordPublished 只能在最终发布（包括 held-arm 冻结回退）之后调用。
struct WaistSelectionHistory {
    std::array<int, 3> direction{};
    int exactCenterFrames = 0;
    double stableDuration() const;
    std::array<float, 17> predictedDelta() const;
    // 刻意按值返回快照，避免后续发布历史更新改变调用方持有的掩码。
    std::array<bool, 17> deltaMask() const {
        return std::array<bool, 17>(delta_mask_);
    }

    // 清空方向、回零确认及目标会话信息；reset/退出被动控制时调用。
    void reset();

    // 新目标使能组合变化或接收间隔超过 timeout_sec 时清空历史。
    // now 来自 steady clock；普通零位移帧不会导致历史丢失。
    void beginTarget(const std::array<bool, 2>& operator_arms,
                     std::chrono::steady_clock::time_point now,
                     double timeout_sec);

    // 按最终发布前的运动学槽位差记录非零方向；微小浮点残差不算运动。
    // frozen=true 清空全部记忆，禁止将被拒绝的试解方向带到下一轮。
    void recordPublished(const std::array<float, 3>& previous,
                         const std::array<float, 3>& published,
                         const WaistIkResult& result, bool frozen);

private:
    std::array<bool, 2> operator_arms_{};
    std::chrono::steady_clock::time_point last_target_time_{};
    bool has_target_ = false;
    bool has_stable_since_ = false;
    std::chrono::steady_clock::time_point stable_since_{};
    std::chrono::steady_clock::time_point published_time_{};
    bool has_published_time_ = false;
    double published_interval_ = 0.0;
    std::array<float, 17> delta_{};
    std::array<bool, 17> delta_mask_{};
};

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
    rot.row(1) << 0, cos(theta), -sin(theta), py;
    rot.row(2) << 0, sin(theta), cos(theta), pz;
    return rot;
}

inline Eigen::Matrix4f Roty(float theta, float px, float py, float pz){
    Eigen::Matrix4f rot = Eigen::Matrix4f::Identity();
    rot.row(0) << cos(theta), 0, sin(theta), px;
    rot.row(1) << 0, 1, 0, py;
    rot.row(2) << -sin(theta), 0, cos(theta), pz;
    return rot;
}

inline Eigen::Matrix4f Rotz(float theta, float px, float py, float pz){
    Eigen::Matrix4f rot = Eigen::Matrix4f::Identity();
    rot.row(0) << cos(theta), -sin(theta), 0, px;
    rot.row(1) << sin(theta), cos(theta), 0, py;
    rot.row(2) << 0, 0, 1, pz;
    return rot;
}


enum class WaistType { kLift, kRotation };

class WaistKinematic {
public:
    ik::WaistFeedbackGeometry feedbackGeometry() const;
    WaistKinematic(const std::string& yamlFilePath, float leftOffset = 0.0f, float rightOffset = 0.0f){
        init(yamlFilePath);
        setShoulderOffsets(leftOffset, rightOffset);
    }

    explicit WaistKinematic(const YAML::Node& config, float leftOffset = 0.0f, float rightOffset = 0.0f) {
        init(config);
        setShoulderOffsets(leftOffset, rightOffset);
    }

    // height/pitch/yaw 三个形参始终对应 Waist1/Waist2/Waist3 槽位。
    // 酒店版(lift)：height 是升降高度(m)。物流版(rotation)：height 承载物理量 yaw，
    // yaw 形参承载物理量 roll（Waist1=yaw, Waist2=pitch, Waist3=roll），pitch 不变。
    // rotation 的轴间平移在 pitch 后、roll 前施加；返回 shoulder/waist 的 body 系
    // 位姿，并将三个输入按关节限位原地裁剪。lift 保持原有升降模型。
    void forward(float& height, float& pitch, float& yaw,
        Eigen::Matrix4f& leftBodyTshoulder,
        Eigen::Matrix4f& rightBodyTshoulder,
        Eigen::Matrix4f& bodyTwaist);

    void setShoulderOffsets(float leftOffset, float rightOffset);

    // 原地裁剪 Waist1/2/3 的运动学位置；内部限位由最终关节空间的 YAML 换算。
    // NaN 保持 NaN，不在这里改变发布有效掩码。主动/hold 输入应使用 clampPublishInput。
    void clampJoints(float& height, float& pitch, float& yaw) const {
        height = std::clamp(height, heightLowerBound, heightUpperBound);
        pitch  = std::clamp(pitch,  pitchLowerBound,  pitchUpperBound);
        yaw    = std::clamp(yaw,    yawLowerBound,    yawUpperBound);
    }

    // 裁剪主动/hold 的发布前槽位：先换算到运动学空间，裁剪后恢复发布输入。
    // 原地修改三个槽位，保留 NaN；不能用于已经是运动学位置的被动 IK 候选。
    void clampPublishInput(float& slot1, float& slot2, float& slot3) const;

    // 检查最终关节空间的配置位置，不修改或静默裁剪；非法值抛 invalid_argument，
    // 错误包含 parameter_name、关节槽位和值域，供启动时检查 reset home。
    void validateCommandPosition(const std::array<float, 3>& command,
                                 const std::string& parameter_name) const;

private:
    void init(const std::string& yamlFilePath);
    void init(const YAML::Node& config);

    // 保留配置的最终关节区间，用于 home 一致性检查；几何/FK 使用换算后的标量界限。
    std::array<float, 3> joint_command_lower_bounds_{};
    std::array<float, 3> joint_command_upper_bounds_{};

    Eigen::Matrix4f leftWaistTshoulder; // left shoulder 在 waist 中的固定坐标系
    Eigen::Matrix4f rightWaistTshoulder; // right shoulder 在 waist 中的固定坐标系
    Eigen::Matrix4f rawLeftWaistTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rawRightWaistTshoulder = Eigen::Matrix4f::Identity();
    float leftShoulderOffset = 0.0f;
    float rightShoulderOffset = 0.0f;

    float heightLowerBound;  // 酒店版=升降bounds(m)，物流版=Waist1(yaw) bounds(rad)
    float heightUpperBound;  // 酒店版=升降bounds(m)，物流版=Waist1(yaw) bounds(rad)

    // Waist2 槽位 bounds：始终为 pitch bounds(rad)
    float pitchLowerBound;
    float pitchUpperBound;

    float yawLowerBound;  // 酒店版=yaw bounds(rad)，物流版=Waist3(roll) bounds(rad)
    float yawUpperBound;  // 酒店版=yaw bounds(rad)，物流版=Waist3(roll) bounds(rad)

    float baseLinkZWaist = 0.0f;
    // rotation 零腰位的高度仍为 baseLinkZWaist；轴间距不能重复计入此高度。
    // 基座 X 偏置不随 yaw 旋转，pitch→roll 轴间平移随 yaw/pitch 而不随 roll。
    float baseLinkXWaist = 0.0f;
    float pitchRollAxisDistance = 0.0f;

public:
    WaistType waistType = WaistType::kLift;
    std::vector<int> waistJointDirection;

    // 发布到 /ik_joint_cmd 之前，在发布边界对 Waist1/Waist2/Waist3 逐位相乘的符号修正。
    // 与 waistJointDirection 是两个独立概念，不要合并：
    //   waistJointDirection 参与「物理量 <-> 关节值」的双向换算，会影响手臂 IK 的
    //     腰部参考帧（main.cpp 里 currentWaist* = currentWaistJointState / direction）；
    //   waistJointOutputSign 只作用于最终发布值，不参与任何运动学换算。
    // 存在的原因：酒店版 MZ2501 的 Waist3 硬件「指令方向」与「反馈方向」相反。main
    // 分支通过 publish_joint_cmd 里一处索引错位（pitch 乘 direction[0]、yaw 乘
    // direction[1]）无意间实现了对 Waist3 的全局取反，并以此形态通过了长期实机验证。
    // 合并时把该行为显式化为本字段：酒店配 [1, 1, -1]，物流缺省 [1, 1, 1]（等价于不修正）。
    // 一般换算关系是 sign = [1, direction[0], direction[1]]。
    // 这不是冗余项，禁止当作「多余的符号」清理掉。
    std::vector<int> waistJointOutputSign{1, 1, 1};
    // waist joint names
    std::vector<std::string> waistJointName;
};

enum class ThetaSeedRecoveryStatus {
    Resolved,
    StraightRecovered,
    InvalidInput,
    DegenerateGeometry
};

// Recovery describes a search seed, never a publishable joint command. Failed
// results contain no theta so callers cannot mistake stale state for recovery.
struct ThetaSeedRecoveryResult {
    ThetaSeedRecoveryStatus status = ThetaSeedRecoveryStatus::InvalidInput;
    float theta = std::numeric_limits<float>::quiet_NaN();
    float virtualElbow = 0.0f;
};

class SingleArmKinematic {
public:
    SingleArmKinematic(const std::string& yamlFilePath, float shoulderOffset = 0.0f) {
        joint2Offset = shoulderOffset;
        init(yamlFilePath);

    }

    explicit SingleArmKinematic(const YAML::Node& config, float shoulderOffset = 0.0f) {
        joint2Offset = shoulderOffset;
        init(config);
    }

    // 求给定 theta 的几何解析解；false 时 jointCmd 可能为越限原始分支。
    // 传 branches 时仅追加完整几何候选，不选解，返回值和 jointCmd 不供发布使用；
    // 限位、连续性、碰撞及最终排序由整身选择器统一完成。
    bool solve(const Eigen::Matrix4f& shoulderTtarget, Eigen::VectorXf& jointCmd, const float& theta,
                        Eigen::Matrix4f& shoulderTelbow, Eigen::Matrix4f& shoulderTwrist,
                        const Eigen::VectorXf* referenceJointCmd = nullptr,
                        IKSolveDiagnostics* diagnostics = nullptr,
                        float maxJointDelta = std::numeric_limits<float>::infinity(),
                        std::vector<IKBranchCandidate>* branches = nullptr);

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
        Eigen::Matrix4f& shoulderTtarget
    ) const;

    // 由当前关节姿态反推出相对当前目标位置的臂形角，用于 theta 搜索 seed。
    // 左右臂统一使用 C = M + h * (U * cos(theta) + V * sin(theta)) 参数化。
    bool estimateThetaFromJoint(
        const Eigen::Matrix4f& shoulderTtarget,
        const Eigen::VectorXf& jointCmd,
        float& theta
    ) const;

    // Recover a seed from physical feedback without changing feedback or solver
    // state. Only straight-arm degeneracy permits a virtual positive internal
    // elbow bend; invalid/folded geometry fails. No historical seed is used.
    ThetaSeedRecoveryResult recoverThetaSeedFromJoint(
        const Eigen::VectorXf& jointCmd) const;

    float getJoint2Offset() const { return joint2Offset; }
    // 执行器反馈是物理关节角；解析链使用扣除安装/标定零位后的 canonical 关节角。
    // joint2Offset 保留 MZ2603 肩部安装角语义，YAML joint_zero_offset 用于其余
    // 逐关节标定；两个偏置在 J2 上若同时存在则相加。
    Eigen::VectorXf physicalToCanonical(const Eigen::VectorXf& physical) const;
    Eigen::VectorXf canonicalToPhysical(const Eigen::VectorXf& canonical) const;

private:
    friend class WholeBodyKinematic;
    SolverParams solverParams_;

    // 利用一个三角函数求解
    bool calTriangle(Eigen::Matrix4f &shoulderRelbow, Eigen::Matrix4f &shoulderRwrist,
        const Eigen::Vector3f &B, float theta);

    void getJointBoundsForLimitCheck(
        const Eigen::VectorXf& jointCmd,
        int jointId,
        float& lowerBound,
        float& upperBound
    ) const;

    bool jointWithinLimit(const Eigen::VectorXf& jointCmd) const;

    // 酒店版自由求解用：在原始解越限时构造一个带误差度量的裁剪解。
    bool buildApproximateSolution(
        const Eigen::Matrix4f& shoulderTtarget,
        const Eigen::VectorXf& rawJointCmd,
        Eigen::VectorXf& approximateJointCmd,
        float& error,
        IKApproximationDiagnostics* diagnostics = nullptr
    ) const;

    bool checkJointLimit(Eigen::VectorXf& jointCmd);

    // 求解 J1 与 J2 轴不共点的机械臂。轴间平移会随 canonical J1 旋转，因此不能折算进
    // 固定肩原点或 l1；本路径迭代 J1，并用完整 FK 残差拒绝不自洽候选。
    bool solveWithInterAxisTranslation(
        const Eigen::Matrix4f& shoulderTtarget,
        Eigen::VectorXf& jointCmd,
        float theta,
        Eigen::Matrix4f& shoulderTelbow,
        Eigen::Matrix4f& shoulderTwrist,
        const Eigen::VectorXf* referenceJointCmd,
        IKSolveDiagnostics* diagnostics,
        float maxJointDelta,
        std::vector<IKBranchCandidate>* branches
    );

    void init(const std::string& yamlFilePath);
    void init(const YAML::Node& config);

public:
    float l1; // 大臂长度 upper limb
    float l2; // 小臂长度 lower limb

private:
    int elbowDirection;
    int numJoints;
    Eigen::VectorXf jointUpperBound;
    Eigen::VectorXf jointLowerBound;
    Eigen::VectorXf canonicalJointUpperBound;
    Eigen::VectorXf canonicalJointLowerBound;
    float joint2Offset = 0.0f;
    Eigen::VectorXf jointZeroOffset;
    // canonical J1 旋转后、J2 旋转前的三维轴间平移，单位为米。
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

    float approximatePositionWeight = 1.0f;
    float approximateOrientationWeight = 0.1f;
    // 输入/正解是解析腕点，跟随误差需同时还原为 target_pose 的控制点。
    // 缺失变换禁止显式连续跟随和 gripper 碰撞；未配置 gripper 的旧路径保持原行为。
    Eigen::Matrix4f analyticToTargetPose_ = Eigen::Matrix4f::Identity();
    bool trackingTransformValid_ = false;

public:
    // joint names
    std::vector<std::string> jointName;
};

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
        pWaistKine = std::make_unique<WaistKinematic>(waistConfigYamlPath);
        pLeftArmKine = std::make_unique<SingleArmKinematic>(leftArmConfigYamlPath);
        pRightArmKine = std::make_unique<SingleArmKinematic>(rightArmConfigYamlPath);
        pLeftArmKine->solverParams_ = solverParams_;
        pRightArmKine->solverParams_ = solverParams_;
        pCollisionChecker = std::make_unique<CollisionChecker>(collisionConfigYamlPath);
        // 显式夹爪保护必须能把解析腕点还原为实际工具坐标，不能静默用单位阵。
        if (pCollisionChecker->gripperCapsulesEnabled() &&
            (!pLeftArmKine->trackingTransformValid_ ||
             !pRightArmKine->trackingTransformValid_)) {
            throw std::invalid_argument(
                "gripper collision requires valid left/right "
                "target_pose_link8_T_ee transforms");
        }
    }

    // Unified config must provide waist_shoulder, left_arm, and right_arm.
    // solver_params must explicitly configure the positive continuity step.
    // Missing self_collision_check retains that component's defaults.
    explicit WholeBodyKinematic(const YAML::Node& config) {
        loadSolverParams(config["solver_params"]);
        const AnalyticIkShoulderOffset offsets = loadAnalyticIkShoulderOffset(config);
        pWaistKine = std::make_unique<WaistKinematic>(config["waist_shoulder"], offsets.joint2, offsets.joint2);
        pLeftArmKine = std::make_unique<SingleArmKinematic>(config["left_arm"], offsets.left);
        pRightArmKine = std::make_unique<SingleArmKinematic>(config["right_arm"], offsets.right);
        pLeftArmKine->solverParams_ = solverParams_;
        pRightArmKine->solverParams_ = solverParams_;
        pCollisionChecker = std::make_unique<CollisionChecker>(
            config["self_collision_check"], config["links"]);
        // 两侧都在启动时校验，避免只有首条启用侧目标到达时才暴露无效标定。
        if (pCollisionChecker->gripperCapsulesEnabled() &&
            (!pLeftArmKine->trackingTransformValid_ ||
             !pRightArmKine->trackingTransformValid_)) {
            throw std::invalid_argument(
                "gripper collision requires valid left/right "
                "target_pose_link8_T_ee transforms");
        }
    }

    void set(float _height, float _pitch, float _yaw, float _leftTheta, float _rightTheta);

    // 根据当前腰部槽位和单臂反馈关节角，恢复解析 IK 实际控制点在 body 系下的位姿。
    // waist1/2/3 始终使用关节槽位顺序；isLeftArm 选择左右臂。返回 false 表示关节维度、
    // FK 或结果有限性检查失败，调用方不得把未初始化结果作为 held target。
    bool forwardBodyTargetPose(
        const Eigen::VectorXf& armJointState,
        bool isLeftArm,
        float waist1,
        float waist2,
        float waist3,
        Eigen::Matrix4f& bodyTtarget);

    // Fixed bridge used when arm targets are expressed in Larm/Rarm_base_link.
    static Eigen::Matrix4f armBaseLinkToShoulderTransform(bool isLeftArm);
    static Eigen::Matrix4f armBaseTargetToShoulderTarget(
        const Eigen::Matrix4f& armBaseTtarget,
        bool isLeftArm);

    // 对启用侧采样 theta，按原控制点的 FK 误差优化连续邻域候选。
    // continuity 必传且步长须为有限 (0, pi]，非法步长抛 invalid_argument；
    // 某侧参考/目标无效只返回该侧失败，不能使用空历史绕过连续性。
    // 返回每侧是否有可发布解，含 Held/TargetLimited；细分原因见 detail。
    // 只写本次命令与 seed，发布历史由调用方在实际发布后独立提交。
    std::pair<bool, bool> solveWithThetaSampling(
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
        float thetaStep = 0.1f,
        // 可选：回传实际到达与回退状态，供腰部采样判据使用。
        WholeBodySolveResult* detail = nullptr,
        // 目标位姿是否已表达在 Larm/Rarm_base_link 系。为 true 时改走
        // armBaseTargetToShoulderTarget() 换算，该路径硬编码 MZ2501 常量、且绕过
        // bodyTwaist 与 waistTshoulder，因此与操作员被动控制腰互斥，也不适用于 MZ2603。
        bool targetsInArmBaseLink = false
    );


    // 酒店版自由 theta 求解（无 continuity / reference 锚定），仅供 retarget 链路。
    // 目标相对当前关节位置是跳变的，与重构版的「连续小步」语义不匹配。
    std::pair<bool, bool> solveWithThetaSamplingFree(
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
        WholeBodySolveResult* detail = nullptr,
        bool feasibilityProbeOnly = false,
        bool targetsInArmBaseLink = false
    );

    // 操作员被动控制腰：只给定双手目标，反算腰部关节。
    // continuity 与主动入口相同，试解和正式求解使用同一只读快照。
    //
    // 求解顺序：先采样腰部，再在该采样值下求解双臂 IK。判据分三层：
    //   Tier 1 存在精确解的采样点中按机型偏好取首个候选；
    //   Tier 2 没有实际到达解时，比较几何欠缺或最终关节的真实 FK 残差；
    //   都不成立才算失败。
    //
    // MZ2603 的 centerRoll/centerPitch/centerYaw 是物理角；MZ2501 lift 模式按
    // Waist1(height)/Waist2(pitch)/Waist3(yaw) 解释同三个历史形参。范围与步长来自
    // solver_params.waist_ik，jointEnabled 是唯一的逐关节采样许可（空指针=全开）。
    // 调用方将 lift Waist1 的 active/hold/disabled 转为 false，并传入固定参考高度；
    // 本层只负责采样，不决定主动轴的最终发布命令。
    // 两款腰型仅使用槽位配置及联合指令平滑策略，非槽位配置抛 invalid_argument。
    // 保留可达/held 硬约束，时间与帧数确认后按联合指令
    // 峰值/均值/增量变化软评分和有界吸引收益选择；细化与粗搜索共用候选预算。
    // 没有可用粗回零点时允许从精确中心细化，恢复阶段不丢弃已验证的粗精确解。
    // attractionTarget 按 Waist1/2/3 指定独立目标，lift 为 height/pitch/yaw
    // (m/rad/rad)，rotation 为 yaw/pitch/roll (rad)，覆盖 resetHeight。
    // 禁用/零权重轴不计入代价，也不受目标单调约束。
    // 显式目标必须有限且在限位内，否则在试解前抛 invalid_argument。
    // 省略三轴目标保留旧行为：lift 高度正权重且使能时以 resetHeight（米）为目标；
    // 调用方须从所选 generalConfig 的 reset 值除以 direction 得到，不能混入发布符号。
    // 零权重/关闭高度轴忽略该参数；否则缺失或非有限时抛 std::invalid_argument。
    // rotation 缺省吸引目标为三轴零角，始终忽略 resetHeight。
    // 稳定回归时各参与轴误差不得增大或跨目标，窗口内补目标候选。
    // 必须传入调用方持有的 selectionHistory，
    // 缺失时在试解前抛出 std::invalid_argument。
    //
    // 约束：
    //   - 与 AGENTS.md 中「手臂 IK 使用 /body_state 当前腰部姿态」不同，本函数为每个
    //     腰部假设重新求解双臂，臂 IK 参考帧是被假设的腰部姿态而非实测姿态。
    //     否则采样没有意义。这是本模式有意的契约差异。
    //   - centerPitch 等于零位时若零位就在限位边界上（MZ2603 的 pitch 下限为 -0.012），
    //     负方向候选会被限位筛除，属预期行为。
    //   - 非中心试解次数受 max_samples_per_cycle 限制，中心及正式求解另计；
    //     稳定策略不在首个精确候选处返回。预算耗尽时只能在已探测
    //     的候选中决策，不保证当前采样窗口的全局最优。
    //
    // 失败语义：返回 {left_success, right_success}，语义与 solveWithThetaSampling
    // 一致（未启用侧报 true）。彻底失败时不改动 left_jointCmd/right_jointCmd 与
    // theta seed，waistResult.solved 为 false 且腰部值为采样中心。
    // FK 锚定目标与操作员目标共用候选及恢复规则；调用方负责目标生命周期。
    // returnGateHistory 属于对应输入源，每个 beginTarget 后最多评估一次趋势；
    // 内部 probe 不推进它。开启 gate 但缺少此历史时仅允许几何条件 B 放行。
    std::pair<bool, bool> solveWithWaistSampling(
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
        const std::array<bool, 3>* jointEnabled = nullptr,
        const WaistSelectionHistory* selectionHistory = nullptr,
        float resetHeight = std::numeric_limits<float>::quiet_NaN(),
        const std::array<float, 3>* attractionTarget = nullptr,
        WaistReturnGateHistory* returnGateHistory = nullptr
    );

    // Human2Robot 离线搜索：固定 left/right theta 与 world-frame 双手目标，只采样
    // chassis x/y/yaw 和 lift-waist height/pitch/yaw。候选范围、步长和预算来自
    // solver_params.chassis_waist_ik。当前只支持 waist_type == "lift"；rotation 腰部
    // 的槽位定义不同，调用时会安全失败并保留输入状态。
    std::pair<bool, bool> solveWithChassisWaistSampling(
        Eigen::VectorXf& left_jointCmd,
        Eigen::VectorXf& right_jointCmd,
        const ChassisWaistIkInput& input,
        bool enableLeft,
        bool enableRight,
        ChassisWaistIkResult& result
    );

    // 按对应腰型的 Waist1/2/3 限位校验显式目标，不修改目标或模型。
    // 非槽位配置、非有限或超限值抛 invalid_argument；启动和求解共用。
    void validateWaistAttractionTarget(const std::array<float, 3>& target) const;

    // 腰部采样求解器是否可用。两款腰型的槽位配置自动启用，旧配置仍读取
    // solver_params.waist_ik.enable；控制来源由 general_config.waist_control_mode 选择。
    bool waistIkEnabled() const;
    // True only for the explicitly enabled optional permission gate.
    bool waistReturnGateEnabled() const;

    // 返回方向历史失效时间（秒），只用于目标会话判断，不约束运动速度。
    double waistSelectionHistoryTimeoutSec() const;

    const SolverParams& solverParams() const { return solverParams_; }

    float armContinuityMaxJointStep() const { return armContinuityMaxJointStep_; }

    void loadSolverParams(const std::string& solverParamsYamlPath);
    void loadSolverParams(const YAML::Node& config);

public:
    // for debug
    std::vector<Eigen::VectorXf> debugJointCmdList;

    std::unique_ptr<WaistKinematic> pWaistKine;
    std::unique_ptr<SingleArmKinematic> pLeftArmKine;
    std::unique_ptr<SingleArmKinematic> pRightArmKine;
    std::unique_ptr<CollisionChecker> pCollisionChecker;
public:
    // waist
    float height = 0.1;
    float pitch = 0.0;
    float yaw = 0.0;

    // 保留公开臂姿角状态；正式求解的 set() 会用显式 seed 覆盖构造初值。
    float leftTheta = 0.0f;
    float rightTheta = 0.0f;

private:
    SolverParams solverParams_;
    float armContinuityMaxJointStep_ = std::numeric_limits<float>::quiet_NaN();
    // 共用求解入口；连续试解运行完整搜索但关闭诊断，发布历史始终只读。
    std::pair<bool, bool> solveWithThetaSamplingImpl(
        const ArmCommandContinuity& continuity,
        Eigen::VectorXf& left, Eigen::VectorXf& right,
        const Eigen::Matrix4f& leftTarget, const Eigen::Matrix4f& rightTarget,
        bool enableLeft, bool enableRight, float height, float pitch, float yaw,
        float& leftSeed, float& rightSeed, float thetaStep,
        WholeBodySolveResult* detail,
        bool targetsInArmBaseLink,
        bool emitDiagnostics = true);

};

#endif //KINEMATIC_H
