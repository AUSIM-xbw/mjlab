#include "hotel_fixture.h"
#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

#include "common/robot_model/global_params.h"
#include "common/config/analytic_ik_config.h"
#include "common/config/general_config.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"
#include "solver/analytic_ik/hotel/core/kinematic_utils.h"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// 被动腰部 IK 采样的无头测试。
//
// 覆盖 lift/rotation 的槽位、限位、独立吸引目标和恢复判据。候选仍需通过
// 原始目标的 FK/连续性检查；联合平滑不承诺每帧选择零位代价最低的候选。

namespace {

constexpr float kSampleRange = 0.04f;
constexpr float kSampleStep = 0.02f;
constexpr float kProbeThetaStep = 0.05f;
constexpr float kCommitThetaStep = 0.05f;
constexpr float kZeroTolerance = 0.01f;
constexpr float kZeroImproveEpsilon = 0.005f;

// 断言诊断走 stderr 而不是 LOG_ERROR：morphilog 的 init_for_node 在裸测试进程里
// 拿不到它需要的运行环境，会静默失败，导致 LOG_* 全部被丢弃、断言失败时看不到原因
// （仓库既有测试都有这个问题）。测试自带的输出必须无条件可见。
bool expect(bool condition, const char* message)
{
    if (!condition) {
        std::fprintf(stderr, "[FAIL] %s\n", message);
        return false;
    }
    return true;
}

std::string configPath()
{
    return std::string(PROJECT_SOURCE_DIR) + "/config/MZ2603_V1.0/analytic_ik_service_node.yaml";
}

std::string liftConfigPath(const char* version = "MZ2501_V1.0")
{
    return std::string(PROJECT_SOURCE_DIR) + "/config/" + version +
        "/analytic_ik_service_node.yaml";
}

// 全零 J4 超出生产肘关节限位，不能作为连续性历史。使用机型正确的
// 弯肘物理参考，保留零肩/腕角来避免给腰部策略额外施加臂形偏好。
Eigen::VectorXf initialArmReference(
    const WholeBodyKinematic& wholeBody, bool isLeft)
{
    Eigen::VectorXf reference = Eigen::VectorXf::Zero(7);
    reference[3] = !isLeft &&
        wholeBody.pWaistKine->waistType == WaistType::kRotation ? 1.0f : -1.0f;
    return reference;
}

// 腰部网格和恢复策略用例需要在一次试解中覆盖较远的手臂几何分支。
// 参考取调用前的实际关节快照，显式使用有限 pi 步长隔离腰部策略；
// 生产 0.1 rad 的逐帧跟随由 passive_arm_continuity_test 覆盖四款机型。
ArmCommandContinuity geometryContinuity(
    const Eigen::VectorXf& left, const Eigen::VectorXf& right)
{
    ArmCommandContinuity continuity;
    continuity.maxJointStep = static_cast<float>(M_PI);
    continuity.reference = {left, right};
    return continuity;
}

// 腰部历史夹具只比较位置恢复；姿态权重显式设为零以隔离评分维度，
// 仍使用新连续求解和真实 FK 残差，不能恢复旧腕关节裁剪误差准入。
void usePositionRecoveryObjective(YAML::Node& config)
{
    for (const char* side : {"left_arm", "right_arm"}) {
        config[side]["approximate_ik"]["orientation_weight"] = 0.0f;
    }
}

// Geometry-only cases start after three safe publications over 300 ms. Time
// lifecycle itself is tested with fresh per-sequence histories below and in the
// smoothing contract test. Solvers receive this fixture read-only.
WaistSelectionHistory confirmedHistory()
{
    WaistSelectionHistory history;
    WaistIkResult exact;
    exact.smoothSelection = exact.solved = exact.exact = exact.centerExact = true;
    for (int frame = 0; frame < 3; ++frame) {
        history.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(frame * 100), 0.2);
        history.recordPublished({}, {}, exact, false);
    }
    history.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
        std::chrono::milliseconds(300), 0.2);
    return history;
}

const WaistSelectionHistory& geometryHistory()
{
    static const auto history = confirmedHistory();
    return history;
}

// Coordinate/gate regressions isolate attraction from soft motion ranking. The
// production weights are exercised by passive_joint_smoothing_test and the
// four-model passive_arm_continuity_test; no FK or safety threshold changes here.
void useAttractionOnlyScoring(YAML::Node& config, bool exactTarget = false)
{
    auto waist = config["solver_params"]["solver_params"]["waist_ik"];
    // These geometry fixtures provide no operator history. Test attraction
    // independently; passive_joint_smoothing_test covers the enabled gate.
    waist["return_gate"]["enabled"] = false;
    waist["smooth_mean_weight"] = 0.0;
    waist["smooth_delta_weight"] = 0.0;
    waist["smooth_return_reward"] = 1000000.0;
    waist["smooth_refine_samples"] = 0;
    // Gate/coordinate fixtures require a fixed progress threshold; V1.2
    // deployment tuning must not turn their small motions into deadband holds.
    waist["zero_improve_epsilon"] = kZeroImproveEpsilon;
    // Exact-coordinate fixtures must not stop inside the production deadband;
    // its unchanged physical tolerance is tested separately at the boundaries.
    if (exactTarget) {
        waist["zero_tolerance"] = 1e-6;
        waist["zero_improve_epsilon"] = 1e-7;
    }
}

// 独立测试无高度吸引的几何与恢复边界；双向 pitch 和位置恢复目标
// 是显式夹具条件，选解仍使用唯一联合平滑算法。
YAML::Node makeAngularLiftConfig(const char* version = "MZ2501_V1.0")
{
    YAML::Node config = YAML::Clone(loadHotelConfig(liftConfigPath(version)));
    useAttractionOnlyScoring(config);
    config["waist_shoulder"]["pitch"]["lower_bound"] = -1.57f;
    config["waist_shoulder"]["pitch"]["upper_bound"] = 1.57f;
    usePositionRecoveryObjective(config);
    for (const char* section : {"general_config", "auto_general_config"}) {
        for (int axis = 1; axis <= 3; ++axis) {
            config[section].remove("attraction_target_waist" + std::to_string(axis));
        }
    }
    auto waist = config["solver_params"]["solver_params"]["waist_ik"];

    waist["zero_weight_waist1"] = 0.0f;
    return config;
}

// 加载 MZ2603 配置并覆盖 waist_ik 参数。
// 注意 solver_params 在 yaml 里是双层嵌套的，新键必须写到内层。
YAML::Node makeConfig(bool enable, bool sampleRoll, int maxSamplesPerCycle)
{
    YAML::Node config = loadHotelConfig(configPath());
    useAttractionOnlyScoring(config);
    YAML::Node waistIk = config["solver_params"]["solver_params"]["waist_ik"];
    // Physical RPY callers remain covered, while configuration uses only slots.
    waistIk["enable"] = enable;
    for (int axis = 1; axis <= 3; ++axis) {
        const auto suffix = std::to_string(axis);
        waistIk["sample_range_waist" + suffix] =
            axis == 3 && !sampleRoll ? 0.0f : kSampleRange;
        waistIk["sample_step_waist" + suffix] = kSampleStep;
        waistIk["motion_weight_waist" + suffix] = 1.0f;
        waistIk["zero_weight_waist" + suffix] = 1.0f;
    }
    waistIk["max_samples_per_cycle"] = maxSamplesPerCycle;
    waistIk["zero_tolerance"] = kZeroTolerance;
    waistIk["zero_improve_epsilon"] = kZeroImproveEpsilon;
    return config;
}

float zeroCost(float roll, float pitch, float yaw)
{
    return std::sqrt(roll * roll + pitch * pitch + yaw * yaw);
}

// 在给定腰部姿态下，把一个肩部坐标系下的目标换算成 body 坐标系目标。
Eigen::Matrix4f makeLeftBodyTarget(
    WholeBodyKinematic& wholeBody,
    float roll,
    float pitch,
    float yaw,
    const Eigen::Matrix4f& shoulderTtarget)
{
    Eigen::Matrix4f leftBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rightBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
    // forward() 的形参是 Waist1/Waist2/Waist3 槽位（Waist1=yaw, Waist3=roll），
    // 这里的 roll/yaw 是物理概念，需交换后再传。
    wholeBody.pWaistKine->forward(
        yaw, pitch, roll, leftBodyTshoulder, rightBodyTshoulder, bodyTwaist);
    return leftBodyTshoulder * shoulderTtarget;
}

// 一个位于工作空间内部的舒适目标：模长 0.35 落在 [length_lower, length_upper] 中段。
Eigen::Matrix4f comfortableShoulderTarget()
{
    Eigen::Matrix4f target = Eigen::Matrix4f::Identity();
    target.block<3, 3>(0, 0) =
        (Eigen::AngleAxisf(0.10f, Eigen::Vector3f::UnitZ()) *
         Eigen::AngleAxisf(-0.12f, Eigen::Vector3f::UnitY()) *
         Eigen::AngleAxisf(0.08f, Eigen::Vector3f::UnitX()))
            .toRotationMatrix();
    target.block<3, 1>(0, 3) = Eigen::Vector3f(0.34f, -0.03f, 0.08f);
    return target;
}

// 一个明确超出臂长的目标。MZ2603 的 length_upper 是 0.584，这里取模长约 0.70，
// 欠缺约 0.12 m —— 修复前这种目标会被静默裁剪到 0.584 球面并报「精确解」。
Eigen::Matrix4f outOfReachShoulderTarget(float norm)
{
    Eigen::Matrix4f target = comfortableShoulderTarget();
    const Eigen::Vector3f direction = Eigen::Vector3f(1.0f, -0.05f, 0.15f).normalized();
    target.block<3, 1>(0, 3) = direction * norm;
    return target;
}

// 返回某腰部姿态下左臂求解的完整详情（副本求解，不改动真实状态）。
WholeBodySolveResult probeLeftDetail(
    WholeBodyKinematic& wholeBody,
    const Eigen::Matrix4f& leftBodyTtarget,
    float roll,
    float pitch,
    float yaw)
{
    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WholeBodySolveResult detail;
    // solveWithThetaSampling 的位置参数是 Waist1/Waist2/Waist3 槽位（Waist1=yaw,
    // Waist3=roll），这里的 roll/yaw 是物理概念，需交换后再传。
    wholeBody.solveWithThetaSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        leftBodyTtarget, Eigen::Matrix4f::Identity(),
        true, false,
        yaw, pitch, roll,
        leftSeed, rightSeed,
        kProbeThetaStep,
        &detail);
    return detail;
}

// 只给左臂目标跑一次腰部采样，返回结果。
WaistIkResult runWaistSamplingLeftOnly(
    WholeBodyKinematic& wholeBody,
    const Eigen::Matrix4f& leftBodyTtarget,
    float centerRoll,
    float centerPitch,
    float centerYaw)
{
    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WaistIkResult waistResult;
    wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        leftBodyTtarget, Eigen::Matrix4f::Identity(),
        true, false,
        centerRoll, centerPitch, centerYaw,
        leftSeed, rightSeed,
        kCommitThetaStep,
        waistResult, nullptr, &geometryHistory());
    return waistResult;
}

// 在给定腰部姿态下把右臂肩部坐标系目标换算成 body 坐标系目标。
Eigen::Matrix4f makeRightBodyTarget(
    WholeBodyKinematic& wholeBody,
    float roll,
    float pitch,
    float yaw,
    const Eigen::Matrix4f& shoulderTtarget)
{
    Eigen::Matrix4f leftBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rightBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
    // forward() 的形参是 Waist1/Waist2/Waist3 槽位（Waist1=yaw, Waist3=roll），
    // 这里的 roll/yaw 是物理概念，需交换后再传。
    wholeBody.pWaistKine->forward(
        yaw, pitch, roll, leftBodyTshoulder, rightBodyTshoulder, bodyTwaist);
    return rightBodyTshoulder * shoulderTtarget;
}

// 通用 runner：可任意组合启用哪只手臂。
WaistIkResult runWaistSampling(
    WholeBodyKinematic& wholeBody,
    const Eigen::Matrix4f& leftBodyTtarget,
    const Eigen::Matrix4f& rightBodyTtarget,
    bool enableLeft,
    bool enableRight,
    float centerRoll,
    float centerPitch,
    float centerYaw)
{
    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WaistIkResult waistResult;
    wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        leftBodyTtarget, rightBodyTtarget,
        enableLeft, enableRight,
        centerRoll, centerPitch, centerYaw,
        leftSeed, rightSeed,
        kCommitThetaStep,
        waistResult, nullptr, &geometryHistory());
    return waistResult;
}

// 用同一正式步长判断某个腰部姿态下左臂是否有精确解。这是测试自己的真值来源。
bool probeLeftExact(
    WholeBodyKinematic& wholeBody,
    const Eigen::Matrix4f& leftBodyTtarget,
    float roll,
    float pitch,
    float yaw)
{
    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WholeBodySolveResult detail;
    // 同上：位置参数按 Waist1/Waist2/Waist3 槽位排列，需交换 roll/yaw。
    wholeBody.solveWithThetaSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        leftBodyTtarget, Eigen::Matrix4f::Identity(),
        true, false,
        yaw, pitch, roll,
        leftSeed, rightSeed,
        kProbeThetaStep,
        &detail);
    return detail.leftExact;
}

// ---------------------------------------------------------------------------

// 最关键的一条：解析算出的 deficit 与求解器实际是否触发可达裁剪必须完全一致。
//
// Phase A 在 solve() 之外复刻了一遍可达判据（为了免 IK 地评估所有候选），两处逻辑
// 一旦漂移，整套搜索就建立在错误前提上。这条测试通过公开可观测量交叉验证：
//   waistResult.centerReachDeficit > 0   （解析结论）
//   detail.leftReachClamped              （求解器实际行为）
// 只给左臂目标，使双臂取最大值退化为单臂，避免歧义。
bool checkAnalyticDeficitMatchesSolverFlag()
{
    WholeBodyKinematic wholeBody(makeConfig(true, false, 6));

    bool passed = true;
    int clampedSeen = 0;
    int unclampedSeen = 0;

    // 扫过一串从工作空间内部到明显超出臂长的模长，逐点比对两个结论。
    for (const float norm : {0.35f, 0.45f, 0.55f, 0.58f, 0.60f, 0.65f, 0.70f, 0.80f}) {
        const Eigen::Matrix4f shoulderTarget =
            (norm < 0.40f) ? comfortableShoulderTarget() : outOfReachShoulderTarget(norm);
        const Eigen::Matrix4f leftBodyTtarget =
            makeLeftBodyTarget(wholeBody, 0.0f, 0.0f, 0.0f, shoulderTarget);

        const WholeBodySolveResult detail =
            probeLeftDetail(wholeBody, leftBodyTtarget, 0.0f, 0.0f, 0.0f);
        const WaistIkResult waistResult =
            runWaistSamplingLeftOnly(wholeBody, leftBodyTtarget, 0.0f, 0.0f, 0.0f);

        const bool analyticSaysClamped = waistResult.centerReachDeficit > 0.0f;
        // 求解器只在给出解时才填 reachClamped；无解时该标志无意义，跳过比对。
        if (!detail.leftExact) {
            continue;
        }
        const bool solverSaysClamped = detail.leftReachClamped;

        if (analyticSaysClamped != solverSaysClamped) {
            std::fprintf(stderr,
                "[FAIL] deficit/clamp mismatch at norm=%.3f: analytic=%d solver=%d "
                "deficit=%.6f\n",
                norm, analyticSaysClamped ? 1 : 0, solverSaysClamped ? 1 : 0,
                waistResult.centerReachDeficit);
            passed = false;
        }
        if (solverSaysClamped) {
            ++clampedSeen;
        } else {
            ++unclampedSeen;
        }
    }

    // 两种情形都必须出现过，否则这条测试其实什么都没验证。
    passed = expect(clampedSeen > 0,
        "deficit/clamp cross-check saw no reach-clamped case") && passed;
    passed = expect(unclampedSeen > 0,
        "deficit/clamp cross-check saw no unclamped case") && passed;
    std::fprintf(stderr, "[INFO] deficit/clamp cross-check: clamped=%d unclamped=%d\n",
                 clampedSeen, unclampedSeen);
    return passed;
}

// 开关的解析行为。
// 注意这里不断言 MZ2603 出厂配置里 enable 的具体取值——那是可以随时切换的部署选择，
// 把测试和它绑死会让「打开开关」这个合法操作导致测试失败。
bool checkSwitchDefaults()
{
    bool passed = true;

    WholeBodyKinematic enabledWholeBody(makeConfig(true, false, 6));
    passed = expect(enabledWholeBody.waistIkEnabled(),
        "waist_ik.enable = true should be picked up from config") && passed;

    WholeBodyKinematic disabledWholeBody(makeConfig(false, false, 6));
    passed = expect(!disabledWholeBody.waistIkEnabled(),
        "waist_ik.enable = false should be picked up from config") && passed;

    // 三个 MZ2501 配置都用采样范围/步长识别槽位模式；关节许可仅由
    // general_config 的 waist1_mode 和 Waist2/3 gate 决定，没有第二组采样开关。
    for (const char* version : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
        const YAML::Node liftConfig = loadHotelConfig(
            std::string(PROJECT_SOURCE_DIR) + "/config/" + version + "/analytic_ik_service_node.yaml");
        WholeBodyKinematic liftWholeBody(liftConfig);
        const MQ02GeneralConfig general = loadGeneralConfig(liftConfig["general_config"]);
        const MQ02GeneralConfig automatic = loadGeneralConfig(liftConfig["auto_general_config"]);
        const YAML::Node waistIk = liftConfig["solver_params"]["solver_params"]["waist_ik"];
        // V1.2 uses a wider lift search and different attraction weights; the
        // other hotel models retain their independently validated defaults.
        const bool tunedLiftProfile = std::string(version) == "MZ2501_V1.2";
        const float heightWeight = tunedLiftProfile ? 800.0f : 1600.0f;
        const float angularAttractionWeight = tunedLiftProfile ? 4.0f : 1.0f;
        passed = expect(liftWholeBody.waistIkEnabled(),
            "MZ2501 slot config should make passive solver available") && passed;
        passed = expect(!waistIk["sample_waist1"] && !waistIk["sample_waist2"] &&
                        !waistIk["sample_waist3"] && waistIk["sample_range_waist1"] &&
                        waistIk["sample_range_waist2"] && waistIk["sample_range_waist3"],
            "MZ2501 slot config should not duplicate the three joint gates") && passed;
        passed = expect(
            !waistIk["passive_preference"] &&
            waistIk["sample_range_waist1"].as<float>() ==
                (tunedLiftProfile ? 0.04f : 0.001f) &&
            waistIk["sample_step_waist1"].as<float>() ==
                (tunedLiftProfile ? 0.02f : 0.0005f) &&
            waistIk["motion_weight_waist1"].as<float>() == heightWeight &&
            waistIk["zero_weight_waist1"].as<float>() == heightWeight &&
            waistIk["zero_weight_waist2"].as<float>() == angularAttractionWeight &&
            waistIk["zero_weight_waist3"].as<float>() == angularAttractionWeight &&
            !waistIk["zero_cost_equivalence"] &&
            waistIk["reach_deficit_equivalence"].as<float>() == 0.0005f &&
            waistIk["zero_return_confirm_frames"].as<int>() == 3 &&
            waistIk["zero_return_confirm_sec"].as<double>() == 0.30 &&
            waistIk["smooth_mean_weight"].as<float>() == 0.25f &&
            waistIk["smooth_delta_weight"].as<float>() == 0.5f &&
            waistIk["return_gate"]["retract_min_distance_m"].as<float>() == 0.10f &&
            waistIk["smooth_return_reward"].as<float>() == 1.5f &&
            waistIk["zero_improve_epsilon"].as<float>() == 0.015f &&
            waistIk["smooth_return_hysteresis"].as<float>() == 0.05f &&
            waistIk["smooth_refine_samples"].as<int>() == 3 &&
            waistIk["direction_history_timeout_sec"].as<float>() == 0.20f,
            "MZ2501 versions must preserve model-specific lift sampling and attraction defaults") && passed;
        passed = expect(general.attraction_target_waist_explicit &&
                        automatic.attraction_target_waist_explicit &&
                        general.attraction_target_waist == std::array<float, 3>{0.16f, 0.0f, 0.0f} &&
                        automatic.attraction_target_waist == general.attraction_target_waist,
            "manual and automatic configs must explicitly provide all three attraction defaults") && passed;
        passed = expect((tunedLiftProfile ?
                         general.waist_control_mode == "operator_passive" :
                         (general.waist_control_mode == "operator_active" ||
                          general.waist_control_mode == "operator_passive")) &&
                        general.waist1_mode == Waist1Mode::kActive &&
                        general.waist2_enabled &&
                        general.waist3_enabled,
            "MZ2501 manual config should actively control Waist1") && passed;
        passed = expect(automatic.waist_control_mode == "operator_passive" &&
                        (tunedLiftProfile ? automatic.waist1_mode == Waist1Mode::kPassive :
                         (automatic.waist1_mode == Waist1Mode::kDisabled ||
                          automatic.waist1_mode == Waist1Mode::kHold)) &&
                        automatic.waist2_enabled &&
                        automatic.waist3_enabled,
            "MZ2501 automatic lift mode must match the selected model") && passed;
    }

    // 旧键曾能单独禁止采样；升级后不能悄悄忽略其 false 值并让关节运动。
    YAML::Node obsoleteConfig = loadHotelConfig(liftConfigPath());
    obsoleteConfig["solver_params"]["solver_params"]["waist_ik"]["sample_waist1"] = false;
    WholeBodyKinematic obsoleteWholeBody(obsoleteConfig);
    passed = expect(!obsoleteWholeBody.waistIkEnabled(),
        "obsolete sample_waist* config must fail closed instead of silently enabling sampling") && passed;

    return passed;
}

// 四态必须明确解析；非法值和废弃 gate 不能被旧 YAML 回退吞掉后继续运动。
// 全局 hold 优先，主动总模式则不能隐式启用被动高度求解。
bool checkWaist1ModeConfiguration()
{
    constexpr std::array<const char*, 4> NAMES{
        "disabled", "active", "passive", "hold"};
    constexpr std::array<Waist1Mode, 4> MODES{
        Waist1Mode::kDisabled, Waist1Mode::kActive,
        Waist1Mode::kPassive, Waist1Mode::kHold};
    bool passed = true;
    for (const char* global_mode : {"operator_passive", "hold"}) {
        for (std::size_t i = 0; i < NAMES.size(); ++i) {
            YAML::Node config(YAML::NodeType::Map);
            config["waist_control_mode"] = global_mode;
            config["waist1_mode"] = NAMES[i];
            passed = expect(loadGeneralConfig(config).waist1_mode == MODES[i],
                "passive/hold global modes must accept all four Waist1 modes") && passed;
        }
    }
    for (std::size_t i = 0; i < NAMES.size(); ++i) {
        YAML::Node config(YAML::NodeType::Map);
        config["waist_control_mode"] = "operator_active";
        config["waist1_mode"] = NAMES[i];
        bool rejected = false;
        try {
            const auto general = loadGeneralConfig(config);
            passed = expect(general.waist1_mode == MODES[i],
                "active global mode must retain the requested Waist1 mode") && passed;
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        passed = expect(rejected == (MODES[i] == Waist1Mode::kPassive),
            "active global mode must reject only passive Waist1") && passed;
    }
    for (const char* invalid : {"null", "[]", "{}", "bad", "true", "0"}) {
        YAML::Node config(YAML::NodeType::Map);
        config["waist_control_mode"] = "operator_passive";
        config["waist1_mode"] = YAML::Load(invalid);
        config["initial_at_qpos"] = YAML::Load("[]");
        bool rejected = false;
        try { loadGeneralConfig(config); }
        catch (const std::invalid_argument&) { rejected = true; }
        passed = expect(rejected,
            "invalid Waist1 mode must reject before legacy YAML fallback") && passed;
    }
    for (bool obsolete_value : {false, true}) {
        for (bool has_mode : {false, true}) {
            YAML::Node config(YAML::NodeType::Map);
            config["waist1_enabled"] = obsolete_value;
            if (has_mode) config["waist1_mode"] = "active";
            bool rejected = false;
            try { loadGeneralConfig(config); }
            catch (const std::invalid_argument&) { rejected = true; }
            passed = expect(rejected,
                "obsolete waist1_enabled must reject even beside a valid mode") && passed;
        }
    }
    return passed;
}

// lift 槽位必须保持 height/pitch/yaw 顺序；即使当前姿态已有精确解，pitch/yaw
// 偏离零位时也要继续采样，并选取更靠近零位的精确解。
bool checkLiftExactCenterStillAttractsTowardZero()
{
    YAML::Node config = makeAngularLiftConfig();
    YAML::Node waistIk = config["solver_params"]["solver_params"]["waist_ik"];

    waistIk["max_samples_per_cycle"] = 1000;
    WholeBodyKinematic wholeBody(config);

    constexpr float kHeight = 0.16f;
    constexpr float kPitch = 0.20f;
    constexpr float kYaw = -0.10f;
    Eigen::Matrix4f leftBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rightBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
    float height = kHeight;
    float pitch = kPitch;
    float yaw = kYaw;
    wholeBody.pWaistKine->forward(
        height, pitch, yaw, leftBodyTshoulder, rightBodyTshoulder, bodyTwaist);
    const Eigen::Matrix4f leftBodyTtarget = leftBodyTshoulder * comfortableShoulderTarget();

    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WaistIkResult result;
    const std::array<bool, SIZE_WAIST> enabled = {false, true, true};
    const auto solved = wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        leftBodyTtarget, Eigen::Matrix4f::Identity(),
        true, false,
        kHeight, kPitch, kYaw,
        leftSeed, rightSeed,
        kCommitThetaStep,
        result,
        &enabled, &geometryHistory());

    std::fprintf(stderr,
        "[INFO] lift zero attraction: center_cost=%.6f selected_cost=%.6f "
        "center=(%.3f,%.3f) selected=(%.3f,%.3f)\n",
        std::hypot(kPitch, kYaw), result.zeroCost,
        kPitch, kYaw, result.waist2, result.waist3);

    bool passed = true;
    passed = expect(solved.first && result.exact,
        "lift center target should have an exact solution") && passed;
    passed = expect(result.waist1 == kHeight,
        "disabled lift axis must preserve the Waist1 sampling center") && passed;
    passed = expect(result.waistMoved && result.zeroCost < std::hypot(kPitch, kYaw),
        "exact lift center must keep sampling toward pitch/yaw zero") && passed;
    passed = expect(result.waist2 != kPitch || result.waist3 != kYaw,
        "lift result must not be locked at an off-zero exact center") && passed;
    return passed;
}

// Waist1=height 的零位权重为 0；即使允许采样，也不能把升降柱吸向 0、reset
// 或其他固定高度。只开 Waist1 时，当前精确解必须保持原高度。
bool checkLiftHeightHasNoZeroAttraction()
{
    YAML::Node config = makeAngularLiftConfig();
    YAML::Node waistIk = config["solver_params"]["solver_params"]["waist_ik"];

    waistIk["max_samples_per_cycle"] = 1000;
    WholeBodyKinematic wholeBody(config);

    constexpr float kHeight = 0.17f;
    constexpr float kPitch = 0.20f;
    constexpr float kYaw = -0.10f;
    Eigen::Matrix4f leftShoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rightShoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyWaist = Eigen::Matrix4f::Identity();
    float height = kHeight;
    float pitch = kPitch;
    float yaw = kYaw;
    wholeBody.pWaistKine->forward(
        height, pitch, yaw, leftShoulder, rightShoulder, bodyWaist);

    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WaistIkResult result;
    const std::array<bool, SIZE_WAIST> enabled = {true, false, false};
    const auto solved = wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        leftShoulder * comfortableShoulderTarget(), Eigen::Matrix4f::Identity(),
        true, false,
        kHeight, kPitch, kYaw,
        leftSeed, rightSeed,
        kCommitThetaStep,
        result,
        &enabled, &geometryHistory());

    bool passed = true;
    passed = expect(solved.first && result.exact,
        "height-only lift center target should have an exact solution") && passed;
    passed = expect(!result.waistMoved && result.waist1 == kHeight,
        "height must not be attracted to zero or reset when angular cost cannot improve") && passed;
    return passed;
}

// 三个 waist*_enabled 是唯一的轴采样许可：全关时无候选；只开 pitch/yaw 时
// height 保持中心；只开 height 时允许其对竖直目标做最小可达补偿。
bool checkLiftHeightGateControlsThirdDegreeOfFreedom()
{
    YAML::Node config = makeAngularLiftConfig();
    WholeBodyKinematic wholeBody(config);
    constexpr float kHeight = 0.16f;

    Eigen::Matrix4f leftShoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rightShoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyWaist = Eigen::Matrix4f::Identity();
    float height = kHeight;
    float pitch = 0.0f;
    float yaw = 0.0f;
    wholeBody.pWaistKine->forward(
        height, pitch, yaw, leftShoulder, rightShoulder, bodyWaist);
    Eigen::Matrix4f shoulderTarget = comfortableShoulderTarget();
    const Eigen::Vector3f localUp =
        leftShoulder.block<3, 3>(0, 0).transpose() * Eigen::Vector3f::UnitZ();
    const Eigen::Vector3f comfortableDirection =
        shoulderTarget.block<3, 1>(0, 3).normalized();
    const Eigen::Vector3f reachDirection = (localUp + comfortableDirection).normalized();
    shoulderTarget.block<3, 1>(0, 3) = reachDirection * 0.5551f;
    const Eigen::Matrix4f bodyTarget = leftShoulder * shoulderTarget;

    auto run = [&](const std::array<bool, SIZE_WAIST>& enabled) {
        Eigen::VectorXf left = initialArmReference(wholeBody, true);
        Eigen::VectorXf right = initialArmReference(wholeBody, false);
        float leftSeed = 0.02f;
        float rightSeed = static_cast<float>(M_PI) - 0.02f;
        WaistIkResult result;
        wholeBody.solveWithWaistSampling(geometryContinuity(left, right),
            left, right, bodyTarget, Eigen::Matrix4f::Identity(),
            true, false, kHeight, 0.0f, 0.0f,
            leftSeed, rightSeed, kCommitThetaStep, result, &enabled, &geometryHistory());
        return result;
    };

    const WaistIkResult heldWaist = run({false, false, false});
    const WaistIkResult pitchOnly = run({false, true, false});
    const WaistIkResult yawOnly = run({false, false, true});
    const WaistIkResult pitchYaw = run({false, true, true});
    const WaistIkResult heightOnly = run({true, false, false});
    std::fprintf(stderr,
        "[INFO] lift gates: held=%.6f pitch_yaw=%.6f height_only=%.6f deficit=%.6f candidates=%d\n",
        heldWaist.waist1, pitchYaw.waist1,
        heightOnly.waist1, heightOnly.reachDeficit, heightOnly.totalCandidates);
    bool passed = true;
    passed = expect(heldWaist.totalCandidates == 0 && heldWaist.waist1 == kHeight,
        "all disabled waist joints must produce no sampling candidates") && passed;
    passed = expect(pitchOnly.totalCandidates > 0 && yawOnly.totalCandidates > 0 &&
                    pitchYaw.totalCandidates > 0 && pitchYaw.waist1 == kHeight,
        "enabled pitch/yaw must be sampled without moving disabled height") && passed;
    passed = expect(heightOnly.waist1 > kHeight,
        "enabled lift height should move upward to reduce the vertical reach deficit") && passed;
    passed = expect(heightOnly.waist2 == 0.0f && heightOnly.waist3 == 0.0f,
        "disabled lift pitch/yaw must stay at their centers") && passed;
    return passed;
}

// 规则 2 前半：已在零位且精确可达时不采样，只求解一次。
bool checkFastPathHoldsAtZero()
{
    WholeBodyKinematic wholeBody(makeConfig(true, false, 6));

    const Eigen::Matrix4f leftBodyTtarget =
        makeLeftBodyTarget(wholeBody, 0.0f, 0.0f, 0.0f, comfortableShoulderTarget());

    if (!probeLeftExact(wholeBody, leftBodyTtarget, 0.0f, 0.0f, 0.0f)) {
        std::fprintf(stderr, "[FAIL] test setup target is not exactly reachable at waist "
                     "zero; adjust comfortableShoulderTarget()\n");
        return false;
    }

    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WaistIkResult waistResult;

    const auto result = wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        leftBodyTtarget, Eigen::Matrix4f::Identity(),
        true, false,
        0.0f, 0.0f, 0.0f,
        leftSeed, rightSeed,
        kCommitThetaStep,
        waistResult, nullptr, &geometryHistory());

    bool passed = true;
    passed = expect(result.first, "left IK should solve at waist zero") && passed;
    passed = expect(waistResult.solved, "waistResult.solved should be true") && passed;
    passed = expect(waistResult.exact, "waist zero solution should be exact") && passed;
    passed = expect(waistResult.evaluatedSamples == 1,
        "fast path must probe only the center sample") && passed;
    passed = expect(!waistResult.waistMoved, "waist must not move when already at zero") && passed;
    passed = expect(waistResult.roll == 0.0f && waistResult.pitch == 0.0f &&
                    waistResult.yaw == 0.0f,
        "waist output should stay at zero") && passed;
    return passed;
}

// A disabled slot preserves its supplied reset/hold center, including nonzero roll.
bool checkRollHoldsCenterWhenSamplingDisabled()
{
    WholeBodyKinematic wholeBody(makeConfig(true, /*sampleRoll=*/false, 6));

    const Eigen::Matrix4f leftBodyTtarget =
        makeLeftBodyTarget(wholeBody, 0.0f, 0.10f, 0.0f, comfortableShoulderTarget());

    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WaistIkResult waistResult;

    const std::array<bool, 3> enabled{true, true, false};
    wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        leftBodyTtarget, Eigen::Matrix4f::Identity(),
        true, false,
        0.30f, 0.10f, 0.0f,
        leftSeed, rightSeed,
        kCommitThetaStep,
        waistResult, &enabled, &geometryHistory());

    return expect(waistResult.roll == 0.30f,
        "disabled roll slot must preserve its nonzero center");
}

// Isolate the physical roll slot: enabling it must permit a safe return while
// the other two gates keep their nonzero centers. Candidate counts are not a
// contract because monotone filtering and the probe budget can prune the grid.
bool checkRollSamplingPermitsReturn()
{
    constexpr float centerRoll = 0.10f;
    constexpr float centerPitch = 0.20f;
    constexpr float centerYaw = 0.15f;
    bool passed = true;
    for (const bool sampleRoll : {false, true}) {
        WholeBodyKinematic wholeBody(makeConfig(true, true, 6));
        const auto target = makeLeftBodyTarget(wholeBody, centerRoll,
            centerPitch, centerYaw, comfortableShoulderTarget());
        Eigen::VectorXf left = initialArmReference(wholeBody, true);
        Eigen::VectorXf right = initialArmReference(wholeBody, false);
        float leftSeed = 0.02f, rightSeed = 3.12f;
        const std::array<bool, 3> enabled{false, false, sampleRoll};
        WaistIkResult result;
        wholeBody.solveWithWaistSampling(geometryContinuity(left, right),
            left, right, target, Eigen::Matrix4f::Identity(), true, false,
            centerRoll, centerPitch, centerYaw, leftSeed, rightSeed,
            kCommitThetaStep, result, &enabled, &geometryHistory());
        passed = expect(result.exact && result.waist1 == centerYaw &&
                        result.waist2 == centerPitch && result.evaluatedSamples <= 7,
            "roll-only return must preserve exactness, other gates and budget") && passed;
        passed = expect(sampleRoll ? (result.waist3 < centerRoll && result.waist3 >= 0.0f)
                                   : result.waist3 == centerRoll,
            "only an enabled roll slot may approach its attraction target") && passed;
    }
    return passed;
}

// 单周期试解次数受 max_samples_per_cycle 硬限制（中心点额外算一次）。
bool checkBudgetCapLimitsProbes()
{
    constexpr int kBudget = 2;
    WholeBodyKinematic wholeBody(makeConfig(true, false, kBudget));

    // 中心离零位很远，会触发采样；预算限制必须生效。
    const float centerPitch = 0.30f;
    const float centerYaw = 0.30f;
    const Eigen::Matrix4f leftBodyTtarget = makeLeftBodyTarget(
        wholeBody, 0.0f, centerPitch, centerYaw, comfortableShoulderTarget());

    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WaistIkResult waistResult;

    wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        leftBodyTtarget, Eigen::Matrix4f::Identity(),
        true, false,
        0.0f, centerPitch, centerYaw,
        leftSeed, rightSeed,
        kCommitThetaStep,
        waistResult, nullptr, &geometryHistory());

    return expect(waistResult.evaluatedSamples <= kBudget + 1,
        "probe count must not exceed max_samples_per_cycle plus the center sample");
}

// 腰部试解和正式求解共用 theta 步长与连续性快照，重复求解不得产生假阳性。
bool checkProbeMatchesFormalSolve()
{
    WholeBodyKinematic wholeBody(makeConfig(true, false, 6));
    const Eigen::Matrix4f shoulderTarget = comfortableShoulderTarget();

    bool passed = true;
    int checked = 0;
    for (const float pitch : {0.0f, 0.05f, 0.10f, 0.20f, 0.30f}) {
        for (const float yaw : {-0.20f, 0.0f, 0.20f}) {
            const Eigen::Matrix4f leftBodyTtarget =
                makeLeftBodyTarget(wholeBody, 0.0f, pitch, yaw, shoulderTarget);
            if (!probeLeftExact(wholeBody, leftBodyTtarget, 0.0f, pitch, yaw)) {
                continue;
            }
            ++checked;

            Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
            Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
            float leftSeed = 0.02f;
            float rightSeed = static_cast<float>(M_PI) - 0.02f;
            WholeBodySolveResult detail;
            // 位置参数按 Waist1/Waist2/Waist3 槽位排列（Waist1=yaw, Waist3=roll），
            // roll 固定为 0.0f，需交换到第 3 个实参位置。
            wholeBody.solveWithThetaSampling(geometryContinuity(leftJointCmd, rightJointCmd),
                leftJointCmd, rightJointCmd,
                leftBodyTtarget, Eigen::Matrix4f::Identity(),
                true, false,
                yaw, pitch, 0.0f,
                leftSeed, rightSeed,
                kCommitThetaStep,
                &detail);
            passed = expect(detail.leftExact,
                "same-snapshot probe reported exact but formal solve did not") && passed;
        }
    }

    passed = expect(checked > 0,
        "no-false-positive check needs at least one exactly reachable pose") && passed;
    return passed;
}

// 被可达裁剪的解不得算作「精确可达」——这正是本次修复的 bug。
bool checkReachClampedIsNotTreatedAsExact()
{
    WholeBodyKinematic wholeBody(makeConfig(true, false, 6));

    const Eigen::Matrix4f leftBodyTtarget =
        makeLeftBodyTarget(wholeBody, 0.0f, 0.0f, 0.0f, outOfReachShoulderTarget(0.70f));

    const WholeBodySolveResult detail =
        probeLeftDetail(wholeBody, leftBodyTtarget, 0.0f, 0.0f, 0.0f);
    const WaistIkResult waistResult =
        runWaistSamplingLeftOnly(wholeBody, leftBodyTtarget, 0.0f, 0.0f, 0.0f);

    bool passed = true;
    // 原始解析几何仍会径向裁剪。连续选择器可以改选数值候选，因此不能
    // 要求最终命令一定带 raw exact 标记；应直接验证几何裁剪和未到达语义。
    Eigen::VectorXf raw = initialArmReference(wholeBody, true);
    Eigen::Matrix4f elbow, wrist;
    IKSolveDiagnostics diagnostics;
    wholeBody.pLeftArmKine->solve(outOfReachShoulderTarget(0.70f), raw,
        0.02f, elbow, wrist, nullptr, &diagnostics);
    passed = expect(diagnostics.targetWasReachClamped &&
                    detail.leftSuccess && !detail.leftTargetReached,
        "clipped geometry must produce a finite fallback without reporting target arrival") && passed;
    // 修复后：腰部判据必须不认这个「精确」。
    passed = expect(!waistResult.exact,
        "reach-clamped solution must not count as exactly reachable") && passed;
    passed = expect(waistResult.centerReachDeficit > 0.0f,
        "center reach deficit should be positive for an out-of-reach target") && passed;
    return passed;
}

// 非回归核心：够不到的目标绝不能从「静默少伸一截」退化成「发 NaN」。
bool checkReachLimitedNeverPublishesNaN()
{
    WholeBodyKinematic wholeBody(makeConfig(true, false, 6));

    bool passed = true;
    for (const float norm : {0.62f, 0.70f, 0.85f, 1.00f}) {
        const Eigen::Matrix4f leftBodyTtarget =
            makeLeftBodyTarget(wholeBody, 0.0f, 0.0f, 0.0f, outOfReachShoulderTarget(norm));

        Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
        Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
        float leftSeed = 0.02f;
        float rightSeed = static_cast<float>(M_PI) - 0.02f;
        WaistIkResult waistResult;
        const auto result = wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
            leftJointCmd, rightJointCmd,
            leftBodyTtarget, Eigen::Matrix4f::Identity(),
            true, false,
            0.0f, 0.0f, 0.0f,
            leftSeed, rightSeed,
            kCommitThetaStep,
            waistResult, nullptr, &geometryHistory());

        if (!expect(result.first && waistResult.solved,
                "out-of-reach target must still yield a publishable solution")) {
            std::fprintf(stderr, "[FAIL]   at norm=%.3f deficit=%.6f\n",
                         norm, waistResult.centerReachDeficit);
            passed = false;
            continue;
        }
        passed = expect(leftJointCmd.allFinite(),
            "published left joint command must be finite, never NaN") && passed;
        passed = expect(std::isfinite(waistResult.roll) &&
                        std::isfinite(waistResult.pitch) &&
                        std::isfinite(waistResult.yaw),
            "published waist command must be finite") && passed;
    }
    return passed;
}

// 跨周期收敛：把上一轮结果回填为新的采样中心，deficit 必须单调不增且确实下降过。
// 这验证的是「deficit 作为连续量提供了下降梯度」这一核心设计意图。
//
// 测试不预设 pitch/yaw 的符号约定与肩部坐标系朝向——那些猜错会让断言毫无意义。
// 改为先用公开可观测量 centerReachDeficit 探测 deficit 地形，挑一个确实存在下降方向的
// 目标，再验证搜索能沿着它收敛。
bool checkWaistReducesReachDeficitAcrossCycles()
{
    WholeBodyKinematic wholeBody(makeConfig(true, false, 6));

    // 传入任意腰部姿态即可读到该姿态下的 deficit（centerReachDeficit 就是中心点的值）。
    auto deficitAt = [&](const Eigen::Matrix4f& target, float pitch, float yaw) {
        return runWaistSamplingLeftOnly(wholeBody, target, 0.0f, pitch, yaw)
            .centerReachDeficit;
    };

    // 在若干方向里找一个「零位够不到、且邻域内存在更小 deficit」的目标。
    const std::vector<Eigen::Vector3f> directions = {
        Eigen::Vector3f(1.0f, -0.05f, 0.15f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, -1.0f),
        Eigen::Vector3f(0.0f, 1.0f, 0.0f),
        Eigen::Vector3f(0.0f, -1.0f, 0.0f),
        Eigen::Vector3f(1.0f, 0.0f, 0.0f),
        Eigen::Vector3f(-1.0f, 0.0f, 0.0f),
    };

    Eigen::Matrix4f chosenTarget = Eigen::Matrix4f::Identity();
    bool foundSetup = false;
    float setupInitialDeficit = 0.0f;
    for (const Eigen::Vector3f& direction : directions) {
        Eigen::Matrix4f shoulderTarget = comfortableShoulderTarget();
        shoulderTarget.block<3, 1>(0, 3) = direction.normalized() * 0.68f;
        const Eigen::Matrix4f target =
            makeLeftBodyTarget(wholeBody, 0.0f, 0.0f, 0.0f, shoulderTarget);

        const float d0 = deficitAt(target, 0.0f, 0.0f);
        if (d0 <= 0.0f) {
            continue;
        }
        // 邻域探测：网格里是否存在 deficit 更小的采样点。
        float bestNeighbour = d0;
        for (const float dp : {kSampleRange, -kSampleRange}) {
            bestNeighbour = std::min(bestNeighbour, deficitAt(target, dp, 0.0f));
        }
        for (const float dy : {kSampleRange, -kSampleRange}) {
            bestNeighbour = std::min(bestNeighbour, deficitAt(target, 0.0f, dy));
        }
        if (bestNeighbour < d0 - 1e-5f) {
            chosenTarget = target;
            setupInitialDeficit = d0;
            foundSetup = true;
            break;
        }
    }

    if (!expect(foundSetup,
            "convergence test found no out-of-reach target with a descent direction")) {
        return false;
    }

    float centerRoll = 0.0f;
    float centerPitch = 0.0f;
    float centerYaw = 0.0f;
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);

    float previousDeficit = std::numeric_limits<float>::infinity();
    bool passed = true;
    bool sawStrictDecrease = false;

    for (int cycle = 0; cycle < 12; ++cycle) {
        WaistIkResult waistResult;
        wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
            leftJointCmd, rightJointCmd,
            chosenTarget, Eigen::Matrix4f::Identity(),
            true, false,
            centerRoll, centerPitch, centerYaw,
            leftSeed, rightSeed,
            kCommitThetaStep,
            waistResult, nullptr, &geometryHistory());

        const float deficit = waistResult.reachDeficit;
        if (deficit > previousDeficit + 1e-6f) {
            std::fprintf(stderr,
                "[FAIL] reach deficit increased at cycle %d: %.6f -> %.6f\n",
                cycle, previousDeficit, deficit);
            passed = false;
        }
        if (deficit < previousDeficit - 1e-6f) {
            sawStrictDecrease = true;
        }
        previousDeficit = deficit;

        // 回填为下一周期的采样中心，模拟主循环行为。
        centerRoll = waistResult.roll;
        centerPitch = waistResult.pitch;
        centerYaw = waistResult.yaw;

        if (deficit <= 0.0f) {
            break;  // 已经补齐欠缺，手真的够得到了
        }
    }

    passed = expect(sawStrictDecrease,
        "reach deficit must strictly decrease at least once across cycles") && passed;
    passed = expect(previousDeficit < setupInitialDeficit - 1e-6f,
        "final reach deficit must be smaller than the initial one") && passed;
    std::fprintf(stderr, "[INFO] deficit convergence: %.6f -> %.6f (pitch=%.4f yaw=%.4f)\n",
                 setupInitialDeficit, previousDeficit, centerPitch, centerYaw);
    return passed;
}

// 双臂 deficit 用「取最大」而非「求和」合成。
// 构造左右两臂欠缺量不同的目标，则 max 与 sum 可区分：
//   max = 较大者，  sum = 两者之和
bool checkDualArmDeficitUsesWorstArm()
{
    WholeBodyKinematic wholeBody(makeConfig(true, false, 0));

    const Eigen::Matrix4f leftBodyTtarget =
        makeLeftBodyTarget(wholeBody, 0.0f, 0.0f, 0.0f, outOfReachShoulderTarget(0.63f));
    const Eigen::Matrix4f rightBodyTtarget =
        makeRightBodyTarget(wholeBody, 0.0f, 0.0f, 0.0f, outOfReachShoulderTarget(0.75f));

    const float leftOnly = runWaistSampling(
        wholeBody, leftBodyTtarget, Eigen::Matrix4f::Identity(),
        true, false, 0.0f, 0.0f, 0.0f).centerReachDeficit;
    const float rightOnly = runWaistSampling(
        wholeBody, Eigen::Matrix4f::Identity(), rightBodyTtarget,
        false, true, 0.0f, 0.0f, 0.0f).centerReachDeficit;
    const float dual = runWaistSampling(
        wholeBody, leftBodyTtarget, rightBodyTtarget,
        true, true, 0.0f, 0.0f, 0.0f).centerReachDeficit;

    const float expectedMax = std::max(leftOnly, rightOnly);
    const float wouldBeSum = leftOnly + rightOnly;

    bool passed = true;
    // 前提：两臂欠缺量都非零且明显不同，否则 max 与 sum 无法区分。
    passed = expect(leftOnly > 1e-4f && rightOnly > 1e-4f,
        "dual-arm test needs both arms out of reach") && passed;
    passed = expect(std::fabs(leftOnly - rightOnly) > 1e-3f,
        "dual-arm test needs the two deficits to differ") && passed;

    passed = expect(std::fabs(dual - expectedMax) < 1e-5f,
        "dual-arm deficit must equal the worse arm (max), not the sum") && passed;
    passed = expect(dual < wouldBeSum - 1e-4f,
        "dual-arm deficit must be strictly below the sum of the two") && passed;

    std::fprintf(stderr, "[INFO] dual-arm deficit: left=%.6f right=%.6f dual=%.6f "
                 "(max=%.6f sum=%.6f)\n",
                 leftOnly, rightOnly, dual, expectedMax, wouldBeSum);
    return passed;
}

// 未启用的臂视为满足：只给右臂目标时左臂不应影响可行性判定。
bool checkSingleArmTargetIsHandled()
{
    WholeBodyKinematic wholeBody(makeConfig(true, false, 6));

    Eigen::Matrix4f rightShoulderTarget = comfortableShoulderTarget();
    rightShoulderTarget.block<3, 1>(0, 3) = Eigen::Vector3f(0.34f, 0.03f, 0.08f);

    Eigen::Matrix4f leftBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rightBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
    float roll = 0.0f;
    float pitch = 0.0f;
    float yaw = 0.0f;
    wholeBody.pWaistKine->forward(
        yaw, pitch, roll, leftBodyTshoulder, rightBodyTshoulder, bodyTwaist);
    const Eigen::Matrix4f rightBodyTtarget = rightBodyTshoulder * rightShoulderTarget;

    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WaistIkResult waistResult;

    const auto result = wholeBody.solveWithWaistSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd, rightJointCmd,
        Eigen::Matrix4f::Identity(), rightBodyTtarget,
        /*enableLeft=*/false, /*enableRight=*/true,
        0.0f, 0.0f, 0.0f,
        leftSeed, rightSeed,
        kCommitThetaStep,
        waistResult, nullptr, &geometryHistory());

    bool passed = true;
    passed = expect(result.first,
        "disabled left arm must report success, matching solveWithThetaSampling") && passed;
    passed = expect(waistResult.evaluatedSamples >= 1,
        "single-arm target should still evaluate at least the center sample") && passed;
    return passed;
}

// 复现「左手松开、右手继续遥操并带动腰部」中的核心几何约束：左手目标先由
// body_state 对应关节角 FK 锚定；腰部姿态改变后，重新解算左臂应能让同一解析控制点
// 继续留在原 body 系位姿，而不是冻结左臂关节随腰部一起扫动。
bool checkHeldArmCompensationCase(
    const std::string& modelConfigPath,
    const std::array<float, 3>& initialWaist,
    const std::array<float, 3>& movedWaist,
    const char* modelName)
{
    YAML::Node config = loadHotelConfig(modelConfigPath);
    WholeBodyKinematic wholeBody(config);

    Eigen::Matrix4f leftBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rightBodyTshoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f bodyTwaist = Eigen::Matrix4f::Identity();
    float waist1 = initialWaist[0];
    float waist2 = initialWaist[1];
    float waist3 = initialWaist[2];
    wholeBody.pWaistKine->forward(
        waist1,
        waist2,
        waist3,
        leftBodyTshoulder,
        rightBodyTshoulder,
        bodyTwaist);
    const Eigen::Matrix4f originalTarget =
        leftBodyTshoulder * comfortableShoulderTarget();

    Eigen::VectorXf leftJointCmd = initialArmReference(wholeBody, true);
    Eigen::VectorXf rightJointCmd = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WholeBodySolveResult initialDetail;
    wholeBody.solveWithThetaSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd,
        rightJointCmd,
        originalTarget,
        Eigen::Matrix4f::Identity(),
        true,
        false,
        initialWaist[0],
        initialWaist[1],
        initialWaist[2],
        leftSeed,
        rightSeed,
        kCommitThetaStep,
        &initialDetail);

    Eigen::Matrix4f heldTarget = Eigen::Matrix4f::Identity();
    bool passed = true;
    passed = expect(initialDetail.leftExact && !initialDetail.leftReachClamped,
        "held-arm fixture must have an exact initial left-arm solution") && passed;
    passed = expect(wholeBody.forwardBodyTargetPose(
        leftJointCmd,
        true,
        initialWaist[0],
        initialWaist[1],
        initialWaist[2],
        heldTarget),
        "held-arm target must be recoverable from feedback FK") && passed;
    passed = expect((heldTarget - originalTarget).cwiseAbs().maxCoeff() < 2e-4f,
        "feedback FK must recover the same analytic body-frame target") && passed;

    WholeBodySolveResult movedDetail;
    wholeBody.solveWithThetaSampling(geometryContinuity(leftJointCmd, rightJointCmd),
        leftJointCmd,
        rightJointCmd,
        heldTarget,
        Eigen::Matrix4f::Identity(),
        true,
        false,
        movedWaist[0],
        movedWaist[1],
        movedWaist[2],
        leftSeed,
        rightSeed,
        kCommitThetaStep,
        &movedDetail);

    Eigen::Matrix4f compensatedTarget = Eigen::Matrix4f::Identity();
    // 此用例验证补偿几何是否到达；FK 锚定目标与普通双手共用数值恢复，
    // 运行时等价性和连续性由被动控制集成测试及连续性测试覆盖。
    passed = expect(movedDetail.leftTargetReached,
        "compensation geometry must reach the original target after waist motion") && passed;
    passed = expect(wholeBody.forwardBodyTargetPose(
        leftJointCmd,
        true,
        movedWaist[0],
        movedWaist[1],
        movedWaist[2],
        compensatedTarget),
        "compensated held-arm command must support FK verification") && passed;
    passed = expect((compensatedTarget - heldTarget).cwiseAbs().maxCoeff() < 2e-4f,
        "held arm must preserve its body-frame target while waist moves") && passed;
    if (!passed) {
        std::fprintf(stderr, "[FAIL] held-arm compensation model=%s\n", modelName);
    }
    return passed;
}

bool checkHeldArmCompensatesForWaistMotion()
{
    bool passed = checkHeldArmCompensationCase(
        liftConfigPath(),
        {0.16f, 0.20f, -0.10f},
        {0.16f, 0.18f, -0.08f},
        "MZ2501");
    passed = checkHeldArmCompensationCase(
        configPath(),
        {-0.10f, 0.10f, 0.05f},
        {-0.08f, 0.08f, 0.04f},
        "MZ2603") && passed;
    return passed;
}

// 联合平滑的角轴夹具显式使用零高度权重；实际三轴吸引
// 另用各版本生产配置测试，避免更改默认值时悄悄改变已有序列的测试前提。
YAML::Node makeSmoothLiftConfig(int budget = 6)
{
    YAML::Node config = makeAngularLiftConfig();
    YAML::Node waist = config["solver_params"]["solver_params"]["waist_ik"];

    waist["reach_deficit_equivalence"] = 0.0005f;
    waist["zero_return_confirm_frames"] = 3;
    waist["direction_history_timeout_sec"] = 0.20;
    waist["max_samples_per_cycle"] = budget;
    return config;
}

// lift 接口直接使用 Waist1/2/3 槽位；构造 body 目标后在多帧间保持不变。
Eigen::Matrix4f makeSmoothLiftTarget(
    WholeBodyKinematic& wholeBody,
    const std::array<float, 3>& center,
    const Eigen::Matrix4f& shoulderTarget = comfortableShoulderTarget())
{
    Eigen::Matrix4f left = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f body = Eigen::Matrix4f::Identity();
    auto joints = center;
    wholeBody.pWaistKine->forward(joints[0], joints[1], joints[2], left, right, body);
    return left * shoulderTarget;
}

// 每次试验从相同手臂 seed 开始，只有调用方显式提交才修改历史。
WaistIkResult runSmoothLift(
    WholeBodyKinematic& wholeBody,
    const Eigen::Matrix4f& target,
    const std::array<float, 3>& center,
    const WaistSelectionHistory& history,
    const std::array<bool, 3>& enabled = {false, true, true},
    const std::array<float, 3>* attraction = nullptr)
{
    Eigen::VectorXf left = initialArmReference(wholeBody, true);
    Eigen::VectorXf right = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f;
    float rightSeed = static_cast<float>(M_PI) - 0.02f;
    WaistIkResult result;
    wholeBody.solveWithWaistSampling(geometryContinuity(left, right),
        left, right, target, Eigen::Matrix4f::Identity(), true, false,
        center[0], center[1], center[2], leftSeed, rightSeed,
        kCommitThetaStep, result, &enabled, &history,
        std::numeric_limits<float>::quiet_NaN(), attraction);
    return result;
}

// 使用确定的 steady 时间检查生命周期，避免 sleep 和壁钟变化导致偶发失败。
bool checkSmoothHistoryLifecycle()
{
    WaistSelectionHistory history;
    WaistIkResult exact;
    exact.centerExact = true;
    exact.solved = true;
    exact.exact = true;
    exact.smoothSelection = true;
    const auto start = std::chrono::steady_clock::time_point{};
    const std::array<float, 3> first{0.16f, 0.20f, -0.10f};
    const std::array<float, 3> second{0.16f, 0.18f, -0.08f};
    history.beginTarget({true, false}, start, 0.20);
    history.recordPublished(first, second, exact, false);
    bool passed = expect(history.direction == std::array<int, 3>{0, -1, 1} &&
                         history.exactCenterFrames == 1,
        "publish must record slot directions and one exact-center frame");
    history.beginTarget({true, false}, start + std::chrono::milliseconds(20), 0.20);
    history.recordPublished(second, second, exact, false);
    passed = expect(history.direction == std::array<int, 3>{0, -1, 1} &&
                    history.exactCenterFrames == 2,
        "ordinary zero-motion hold must retain the last nonzero directions") && passed;
    history.beginTarget({true, true}, start + std::chrono::milliseconds(40), 0.20);
    passed = expect(history.direction == std::array<int, 3>{} &&
                    history.exactCenterFrames == 0,
        "operator arm-mask change must invalidate previous motion history") && passed;
    history.recordPublished(first, second, exact, false);
    history.beginTarget({true, true}, start + std::chrono::milliseconds(240), 0.20);
    passed = expect(history.direction == std::array<int, 3>{0, -1, 1} &&
                    history.exactCenterFrames == 1,
        "exactly 200 ms is still inside the direction-history timeout boundary") && passed;
    history.beginTarget({true, true}, start + std::chrono::milliseconds(441), 0.20);
    passed = expect(history.direction == std::array<int, 3>{} &&
                    history.exactCenterFrames == 0,
        "a target gap longer than 200 ms must clear direction and confirmation") && passed;
    history.recordPublished(first, second, exact, false);
    history.recordPublished(second, second, exact, true);
    passed = expect(history.direction == std::array<int, 3>{} &&
                    history.exactCenterFrames == 0,
        "held-arm failure freeze must clear rejected candidate history") && passed;
    history.recordPublished(first, second, exact, false);
    WaistIkResult inexact = exact;
    inexact.centerExact = false;
    history.recordPublished(second, second, inexact, false);
    passed = expect(history.exactCenterFrames == 0,
        "one inexact center must restart zero-return confirmation") && passed;
    history.reset();
    passed = expect(history.direction == std::array<int, 3>{} &&
                    history.exactCenterFrames == 0,
        "reset must clear all externally visible selection memory") && passed;
    return passed;
}

// 新策略的迟滞需要调用方持久保存历史；省略指针必须显式报错，不能永久停在确认态。
bool checkSmoothRequiresHistory()
{
    WholeBodyKinematic wholeBody(makeSmoothLiftConfig());
    const std::array<float, 3> center{0.16f, 0.20f, 0.011f};
    const auto target = makeSmoothLiftTarget(wholeBody, center);
    Eigen::VectorXf left = initialArmReference(wholeBody, true);
    Eigen::VectorXf right = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f, rightSeed = 3.12f;
    const std::array<bool, 3> enabled{false, true, true};
    WaistIkResult result;
    bool rejected = false;
    try {
        wholeBody.solveWithWaistSampling(geometryContinuity(left, right),
            left, right, target, Eigen::Matrix4f::Identity(), true, false,
            center[0], center[1], center[2], leftSeed, rightSeed,
            kCommitThetaStep, result, &enabled, nullptr);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    return expect(rejected, "joint smoothing must reject absent publication history");
}

// 舒适工作空间内给静止手目标叠加 0.1 mm 交替扰动，并回填真实选中腰位。
// 检查的是该确定场景的闭环选解连续性，不把它当成所有可达边界的证明。
bool checkSmoothSmallTargetNoise()
{
    WholeBodyKinematic wholeBody(makeSmoothLiftConfig());
    std::array<float, 3> center{0.16f, 0.20f, 0.011f};
    const auto target = makeSmoothLiftTarget(wholeBody, center);
    WaistSelectionHistory history;
    history = confirmedHistory();
    history.direction = {0, -1, 1};
    bool passed = true;
    bool progressed = false;
    for (int frame = 0; frame < 12; ++frame) {
        history.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(300 + frame * 20), 0.2);
        Eigen::Matrix4f noisy = target;
        noisy(0, 3) += frame % 2 == 0 ? 0.0001f : -0.0001f;
        const auto result = runSmoothLift(wholeBody, noisy, center, history);
        passed = expect(result.exact && result.centerExact &&
                        result.waist2 >= 0.0f && result.waist2 <= center[1] + 1e-6f &&
                        result.waist3 >= 0.0f && result.waist3 <= center[2] + 1e-6f,
            "small alternating target noise must retain exactness and per-axis monotone return") && passed;
        passed = expect(result.zeroCost <= std::hypot(center[1], center[2]) + 1e-6f &&
                        result.evaluatedSamples <= 7,
            "noisy target sequence must preserve zero progress and the production probe budget") && passed;
        progressed = progressed || result.waistMoved;
        const std::array<float, 3> published{result.waist1, result.waist2, result.waist3};
        history.recordPublished(center, published, result, false);
        center = published;
    }
    return expect(progressed,
        "noise suppression must not pass by keeping the off-zero waist permanently still") && passed;
}

// 新策略不能将缺失或非法阈值悄悄替换成默认值，否则部署参数错误会改变实机选解。
bool checkSmoothParametersFailClosed()
{
    bool passed = true;
    for (const char* key : {"reach_deficit_equivalence",
                            "zero_return_confirm_frames", "direction_history_timeout_sec"}) {
        YAML::Node missing = makeSmoothLiftConfig();
        missing["solver_params"]["solver_params"]["waist_ik"].remove(key);
        WholeBodyKinematic missingWholeBody(missing);
        passed = expect(!missingWholeBody.waistIkEnabled(),
            "joint smoothing with a missing required parameter must fail closed") && passed;
        YAML::Node negative = makeSmoothLiftConfig();
        negative["solver_params"]["solver_params"]["waist_ik"][key] = -1;
        WholeBodyKinematic negativeWholeBody(negative);
        passed = expect(!negativeWholeBody.waistIkEnabled(),
            "joint smoothing with a negative threshold must fail closed") && passed;
        YAML::Node malformed = makeSmoothLiftConfig();
        malformed["solver_params"]["solver_params"]["waist_ik"][key] = "invalid";
        WholeBodyKinematic malformedWholeBody(malformed);
        passed = expect(!malformedWholeBody.waistIkEnabled(),
            "joint smoothing with a malformed parameter must fail closed") && passed;
    }
    for (const char* key : {"reach_deficit_equivalence",
                            "direction_history_timeout_sec"}) {
        for (const float value : {std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity()}) {
            YAML::Node config = makeSmoothLiftConfig();
            config["solver_params"]["solver_params"]["waist_ik"][key] = value;
            WholeBodyKinematic wholeBody(config);
            passed = expect(!wholeBody.waistIkEnabled(),
                "nonfinite joint smoothing threshold must fail closed") && passed;
        }
    }
    for (const char* key : {"zero_return_confirm_frames", "direction_history_timeout_sec"}) {
        YAML::Node config = makeSmoothLiftConfig();
        config["solver_params"]["solver_params"]["waist_ik"][key] = 0;
        WholeBodyKinematic wholeBody(config);
        passed = expect(!wholeBody.waistIkEnabled(),
            "confirmation count and history timeout must be strictly positive") && passed;
    }
    return passed;
}

// 仅开放升降时，向上的越界目标只有升高能改善；即使历史向下也必须立即反向。
// 故意放宽等价带覆盖中心，检查“少运动”不能把恢复可达性变成永久静止。
bool checkSmoothDeficitStillMakesProgress()
{
    YAML::Node config = makeSmoothLiftConfig();
    config["solver_params"]["solver_params"]["waist_ik"]
        ["reach_deficit_equivalence"] = 0.01f;
    WholeBodyKinematic wholeBody(config);
    const std::array<float, 3> center{0.16f, 0.0f, 0.0f};
    Eigen::Matrix4f left = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f body = Eigen::Matrix4f::Identity();
    auto slots = center;
    wholeBody.pWaistKine->forward(slots[0], slots[1], slots[2], left, right, body);
    Eigen::Matrix4f shoulder = comfortableShoulderTarget();
    const Eigen::Vector3f localUp = left.block<3, 3>(0, 0).transpose() * Eigen::Vector3f::UnitZ();
    shoulder.block<3, 1>(0, 3) =
        (localUp + shoulder.block<3, 1>(0, 3).normalized()).normalized() * 0.58f;
    const Eigen::Matrix4f target = left * shoulder;
    WaistSelectionHistory history;
    history.direction = {-1, 0, 0};
    const WaistIkResult result = runSmoothLift(
        wholeBody, target, center, history, {true, false, false});
    std::fprintf(stderr, "[INFO] stable deficit: center=%.7f selected=%.7f lift=%.7f\n",
                 result.centerReachDeficit, result.reachDeficit, result.waist1);
    bool passed = expect(result.centerReachDeficit > 0.0f && !result.centerExact,
        "deficit fixture must start outside geometric reach");
    passed = expect(result.solved && result.waist1 > center[0] &&
                    result.reachDeficit < result.centerReachDeficit - 1e-6f,
        "deficit recovery must make progress even when center is in the equivalence band") && passed;
    passed = expect(result.waist2 == center[1] && result.waist3 == center[2] &&
                    result.reverseAxes == 1 && !result.zeroReturnPending,
        "reach recovery may immediately reverse enabled lift without waiting for zero return") && passed;
    return passed;
}

// 真实反向帧的最小快照：2026-09-23 sim_test_ik_waist_v12，MCAP SHA256
// 9f621cf8e8338715d1904ae014b78593762272a9603e1702f70576dc8ab09e81。
// 时间是命令 header 发布时间相对 bag 起点，目标按接收时间关联。body_state 未录制，
// 上一条命令只是离线关节参考；
// theta 从该参考 FK 反推所得。这些常量验证选解机制，不等同完整运行时回放。
struct BagWaistFixture {
    float time;
    float pitch;
    float yaw;
    std::array<float, 3> rightPosition;
    std::array<float, 7> leftReference;
    std::array<float, 7> rightReference;
    float leftTheta;
};

const std::array<BagWaistFixture, 3> BAG_WAIST_FIXTURES{{
    {6.205885f, 0.360000014f, 0.159999996f,
     {0.607304454f, -0.249999776f, 0.199999765f},
     {-0.480519801f, 0.008296978f, 0.095738292f, -1.064048648f,
      -0.034871005f, 0.039643746f, -0.391766787f},
     {0.848390222f, -0.214081675f, 0.034315947f, -0.601845920f,
      0.058698535f, -0.009574859f, -0.466826200f}, 0.1200000f},
    {8.081421f, 0.520000041f, 0.279999971f,
     {0.719533205f, -0.249999553f, 0.199999526f},
     {-0.541169047f, -0.001075437f, 0.271884710f, -1.216470003f,
      -0.124291793f, -0.020410141f, -0.354983389f},
     {1.091541171f, -0.350400597f, 0.074446097f, -0.618624389f,
      0.046075258f, -0.029509416f, -0.354064941f}, 0.2700001f},
    {11.932413f, 0.619999945f, 0.379999876f,
     {0.786953092f, -0.249999419f, 0.199999392f},
     {-0.610068202f, 0.001881426f, 0.440063775f, -1.279286862f,
      -0.221943617f, -0.095366605f, -0.361190081f},
     {1.263586044f, -0.463467807f, 0.112883925f, -0.633981645f,
      0.001404274f, -0.064412422f, -0.263106912f}, 0.4200001f}
}};

// bag 中的 quaternion 按 x/y/z/w 排列；右乘各自 link8_T_ee 后才是 IK 控制点。
std::array<Eigen::Matrix4f, 2> bagTargets(
    const YAML::Node& config, const BagWaistFixture& frame)
{
    std::array<Eigen::Matrix4f, 2> targets{
        Eigen::Matrix4f::Identity(), Eigen::Matrix4f::Identity()};
    targets[0].block<3, 3>(0, 0) = Eigen::Quaternionf(0.5f, 0.5f, 0.5f, 0.5f).toRotationMatrix();
    targets[0].block<3, 1>(0, 3) = Eigen::Vector3f(0.425195098f, 0.25f, 0.20f);
    targets[1].block<3, 3>(0, 0) = Eigen::Quaternionf(
        -0.514608003f, -0.484951028f, -0.514610149f, -0.484951028f).normalized().toRotationMatrix();
    targets[1].block<3, 1>(0, 3) = Eigen::Vector3f(
        frame.rightPosition[0], frame.rightPosition[1], frame.rightPosition[2]);
    for (int side = 0; side < 2; ++side) {
        const YAML::Node matrix = config[side == 0 ? "left_arm" : "right_arm"]["target_pose_link8_T_ee"];
        Eigen::Matrix4f offset;
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) offset(row, col) = matrix[row][col].as<float>();
        }
        targets[side] = (targets[side] * offset).eval();
    }
    return targets;
}

// 恢复可达性不能因为单个 zeroCost 带而排除已证明可行的顺势候选；回零则每轴
// 必须朝零或保持，不能用增加 yaw 换取 pitch 更大幅度的下降。
bool checkBagRecoveryAndMonotoneReturn()
{
    bool passed = true;
    for (std::size_t index = 0; index < BAG_WAIST_FIXTURES.size(); ++index) {
        const auto& frame = BAG_WAIST_FIXTURES[index];
        YAML::Node config = loadHotelConfig(std::string(PROJECT_SOURCE_DIR) +
            "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
        config["solver_params"]["solver_params"]["waist_ik"]["max_samples_per_cycle"] = 6;
        WholeBodyKinematic wholeBody(config);
        const auto targets = bagTargets(config, frame);
        Eigen::VectorXf left = Eigen::Map<const Eigen::Matrix<float, 7, 1>>(frame.leftReference.data());
        Eigen::VectorXf right = Eigen::Map<const Eigen::Matrix<float, 7, 1>>(frame.rightReference.data());
        float leftSeed = frame.leftTheta;
        float rightSeed = 3.1215927f;
        if (index < 2) {
            auto probeLeft = left;
            auto probeRight = right;
            float probeLeftSeed = leftSeed, probeRightSeed = rightSeed;
            WholeBodySolveResult detail;
            wholeBody.solveWithThetaSampling(geometryContinuity(probeLeft, probeRight), probeLeft, probeRight,
                targets[0], targets[1], true, true, 0.16f,
                frame.pitch + 0.02f, frame.yaw - 0.02f,
                probeLeftSeed, probeRightSeed, kProbeThetaStep, &detail);
            passed = expect(detail.leftTargetReached && detail.rightTargetReached,
                "bag regression must independently prove a nonreversing exact recovery candidate") && passed;
        }
        WaistSelectionHistory history;
        history.direction = index < 2 ? std::array<int, 3>{0, 1, -1}
                                      : std::array<int, 3>{0, -1, -1};
        if (index >= 2) history = confirmedHistory();
        const auto originalDirection = history.direction;
        const int originalFrames = history.exactCenterFrames;
        const std::array<bool, 3> enabled{false, true, true};
        WaistIkResult result;
        wholeBody.solveWithWaistSampling(geometryContinuity(left, right), left, right, targets[0], targets[1], true, true,
            0.16f, frame.pitch, frame.yaw, leftSeed, rightSeed,
            kCommitThetaStep, result, &enabled, &history);
        std::fprintf(stderr,
            "[INFO] bag regression t=%.6f center=(%.6f,%.6f) selected=(%.6f,%.6f) "
            "center_exact=%d exact=%d reversals=%d probes=%d\n",
            frame.time, frame.pitch, frame.yaw, result.waist2, result.waist3,
            result.centerExact, result.exact, result.reverseAxes, result.evaluatedSamples);
        passed = expect(result.exact && result.evaluatedSamples <= 7 && result.waist1 == 0.16f,
            "bag regression must preserve exactness, the production budget and disabled lift") && passed;
        passed = expect(history.direction == originalDirection && history.exactCenterFrames == originalFrames,
            "bag candidate search must not mutate selection history") && passed;
        if (index < 2) {
            passed = expect(!result.centerExact && result.reverseAxes == 0 &&
                            result.waist2 >= frame.pitch - 1e-6f && result.waist3 <= frame.yaw + 1e-6f,
                "recovery must choose an available nonreversing exact candidate outside the old zero band") && passed;
            passed = expect(result.nonReversingExactCandidateCount > 0 &&
                            result.nonReversingExactCandidateCount <= result.exactCandidateCount &&
                            result.exactCandidateCount <= 6 && std::isfinite(result.radialMargin) &&
                            result.radialMargin >= -1e-6f,
                "recovery diagnostics must count verified candidates within budget and report nonnegative radial margin") && passed;
            if (index == 0) {
                // 只开 pitch 后，恢复该真实目标必须增加 pitch；历史向负也不能阻止它。
                history.direction = {0, -1, 0};
                left = Eigen::Map<const Eigen::Matrix<float, 7, 1>>(frame.leftReference.data());
                right = Eigen::Map<const Eigen::Matrix<float, 7, 1>>(frame.rightReference.data());
                leftSeed = frame.leftTheta;
                rightSeed = 3.1215927f;
                const std::array<bool, 3> pitchOnly{false, true, false};
                WaistIkResult necessary;
                wholeBody.solveWithWaistSampling(geometryContinuity(left, right), left, right, targets[0], targets[1], true, true,
                    0.16f, frame.pitch, frame.yaw, leftSeed, rightSeed,
                    kCommitThetaStep, necessary, &pitchOnly, &history);
                passed = expect(necessary.exact && necessary.waist2 > frame.pitch &&
                                necessary.waist3 == frame.yaw && necessary.reverseAxes == 1,
                    "recovery must permit reversal when no exact nonreversing enabled-axis candidate exists") && passed;
            }
        } else {
            passed = expect(result.centerExact && result.waist2 >= 0.0f && result.waist3 >= 0.0f &&
                            result.waist2 <= frame.pitch + 1e-6f && result.waist3 <= frame.yaw + 1e-6f,
                "zero return must not increase either axis or cross zero; holding is allowed") && passed;
        }
    }
    return passed;
}

// 以真实可达姿态为起点，右手缓慢外伸、保持、回收、再次反向；左手固定。
// 反馈代理回填本轮实际关节解，检查每帧双臂 FK 与目标一致，以及回零阶段逐轴单调。
// 这是合成闭环求解序列，不冒充录制包重放或实机动态验证。
bool checkSmoothSlowReachReturnAndReverseSequence(
    float step = 0.001f, bool negativeYaw = false)
{
    YAML::Node config = loadHotelConfig(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    useAttractionOnlyScoring(config);

    config["solver_params"]["solver_params"]["waist_ik"]["max_samples_per_cycle"] = 6;
    WholeBodyKinematic wholeBody(config);
    auto frame = BAG_WAIST_FIXTURES[0];
    std::array<float, 3> center{0.16f, frame.pitch, frame.yaw};
    if (negativeYaw) center[2] = -0.16f;
    Eigen::VectorXf left = Eigen::Map<const Eigen::Matrix<float, 7, 1>>(frame.leftReference.data());
    Eigen::VectorXf right = Eigen::Map<const Eigen::Matrix<float, 7, 1>>(frame.rightReference.data());
    float leftSeed = frame.leftTheta, rightSeed = 3.1215927f;
    auto initialTargets = bagTargets(config, frame);
    if (negativeYaw) {
        // 负 yaw 不能只翻转原 bag 的腰位：用同一组合法手臂关节重新做完整 body FK，
        // 生成对应的真实控制点目标。第一帧正式 IK 将再次验证该起点可达。
        if (!wholeBody.forwardBodyTargetPose(left, true, center[0], center[1], center[2], initialTargets[0]) ||
            !wholeBody.forwardBodyTargetPose(right, false, center[0], center[1], center[2], initialTargets[1])) {
            return expect(false, "negative-yaw sequence must start from valid dual-arm forward kinematics");
        }
    }
    WaistSelectionHistory history;
    history.direction = {0, 1, -1};
    const std::array<bool, 3> enabled{false, true, true};
    bool passed = true;
    int movedFrames = 0, recoveryFrames = 0, returnFrames = 0;
    float outwardCost = 0.0f, retractedCost = 0.0f;
    const int motionFrames = static_cast<int>(std::lround((negativeYaw ? 0.06f : 0.12f) / step));
    constexpr int HOLD_FRAMES = 30;
    const int retractStart = motionFrames + HOLD_FRAMES;
    const int retractEnd = retractStart + motionFrames;
    const int reverseStart = retractEnd + HOLD_FRAMES;
    for (int cycle = 0; cycle < reverseStart + HOLD_FRAMES; ++cycle) {
        // 保持相同外伸距离，用不同每帧位移验证选解没有暗含固定运动速率。
        const int offset = cycle < motionFrames ? cycle : cycle < retractStart ? motionFrames - 1 :
            cycle < retractEnd ? retractEnd - 1 - cycle : cycle < reverseStart ? 0 : cycle - reverseStart;
        auto targets = initialTargets;
        targets[1](0, 3) += step * offset;
        history.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(cycle * 20), 0.2);
        const int confirmedBefore = history.exactCenterFrames;
        WaistIkResult result;
        wholeBody.solveWithWaistSampling(geometryContinuity(left, right), left, right, targets[0], targets[1], true, true,
            center[0], center[1], center[2], leftSeed, rightSeed,
            kCommitThetaStep, result, &enabled, &history);
        if (!expect(result.exact && result.evaluatedSamples <= 7 &&
                    std::isfinite(result.radialMargin) && result.radialMargin >= -1e-6f,
                "slow reach/hold/return/reverse sequence must retain exact dual-arm IK within budget")) {
            std::fprintf(stderr, "[INFO] failing sequence step=%.6f negative_yaw=%d cycle=%d target_x=%.6f\n",
                         step, negativeYaw, cycle, targets[1](0, 3));
            return false;
        }
        const std::array<float, 3> selected{result.waist1, result.waist2, result.waist3};
        if (result.centerExact && confirmedBefore >= 2) {
            ++returnFrames;
            for (int axis = 1; axis < 3; ++axis) {
                passed = expect(std::fabs(selected[axis]) <= std::fabs(center[axis]) + 1e-6f &&
                                selected[axis] * center[axis] >= -1e-8f,
                    "confirmed return sequence must remain monotone on each angular axis") && passed;
            }
        }
        recoveryFrames += !result.centerExact;
        movedFrames += result.waistMoved;
        for (int side = 0; side < 2; ++side) {
            Eigen::Matrix4f actual;
            const bool valid = wholeBody.forwardBodyTargetPose(side == 0 ? left : right, side == 0,
                selected[0], selected[1], selected[2], actual);
            passed = expect(valid && (actual.block<3, 1>(0, 3) - targets[side].block<3, 1>(0, 3)).norm() < 5e-5f,
                "selected waist and arm commands must share the same exact control-point target") && passed;
        }
        history.recordPublished(center, selected, result, false);
        center = selected;
        if (cycle == retractStart - 1) outwardCost = result.zeroCost;
        if (cycle == reverseStart - 1) retractedCost = result.zeroCost;
    }
    std::fprintf(stderr, "[INFO] slow sequence step=%.6f negative_yaw=%d moved=%d recovery=%d return=%d "
        "cost_out=%.6f cost_back=%.6f\n", step, negativeYaw, movedFrames, recoveryFrames,
        returnFrames, outwardCost, retractedCost);
    passed = expect(movedFrames > 0 && recoveryFrames > 0 && returnFrames > 0 && retractedCost < outwardCost,
        "long sequence must exercise both phases and recover toward zero after retraction") && passed;
    return passed;
}

// 原 0.02 网格无法从 +/-0.015 精确落零；显式零点候选必须遵守逐轴 gate。
bool checkSmoothNearZeroSamplesAndGates()
{
    bool passed = true;
    // This fixture requires a grid that misses +/-0.015; production now uses
    // 0.005 rad, which already contains zero and cannot test explicit insertion.
    auto config = makeSmoothLiftConfig();
    auto waist = config["solver_params"]["solver_params"]["waist_ik"];
    waist["sample_step_waist2"] = 0.02f;
    waist["sample_step_waist3"] = 0.02f;
    for (const float sign : {-1.0f, 1.0f}) {
        WholeBodyKinematic wholeBody(config);
        const std::array<float, 3> center{0.16f, sign * 0.015f, -sign * 0.015f};
        const auto target = makeSmoothLiftTarget(wholeBody, center);
        WaistSelectionHistory history;
        history = confirmedHistory();
        // 回零允许反转“远离零位”的历史方向；该记忆只约束恢复可达阶段。
        history.direction = {0, static_cast<int>(sign), -static_cast<int>(sign)};
        const auto result = runSmoothLift(wholeBody, target, center, history);
        passed = expect(result.exact && std::fabs(result.waist2) < 1e-7f &&
                        std::fabs(result.waist3) < 1e-7f && result.reverseAxes == 2,
            "confirmed zero return must select explicit zero samples despite old outward directions") && passed;
        const auto gated = runSmoothLift(wholeBody, target, center, history, {false, true, false});
        passed = expect(gated.exact && std::fabs(gated.waist2) < 1e-7f &&
                        gated.waist1 == center[0] && gated.waist3 == center[2],
            "zero candidate insertion must preserve disabled waist axes bit for bit") && passed;
        passed = expect(history.exactCenterFrames == 3 &&
                        history.direction == std::array<int, 3>{0, static_cast<int>(sign), -static_cast<int>(sign)},
            "near-zero probing must leave caller-owned history unchanged") && passed;
    }
    return passed;
}

// 用真实 V1.2 双臂 FK 构造固定目标；仅允许升降，独立验证它从 reset
// 两侧趋近且双手保持不动。改用另一 reset 高度可抓住硬编码 0.16 的实现。
bool checkLiftAttractsToResetHeight()
{
    bool passed = true;
    for (const float home : {0.16f, 0.19f}) {
        YAML::Node config = loadHotelConfig(std::string(PROJECT_SOURCE_DIR) +
            "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    useAttractionOnlyScoring(config, true);

        config["general_config"]["reset_home_waist_qpos"][0] = home;
        config["solver_params"]["solver_params"]["waist_ik"]["zero_weight_waist1"] = 1600.0f;
        WholeBodyKinematic wholeBody(config);
        for (const float error : {-0.003f, 0.003f, -0.0007f, 0.0007f, 0.0f}) {
            std::array<float, 3> center{home + error, 0.0f, 0.0f};
            Eigen::VectorXf left(7), right(7);
            left << 0.3f, 0.2f, 0.1f, -1.0f, 0.1f, 0.1f, 0.1f;
            right << -0.3f, -0.2f, -0.1f, -1.0f, -0.1f, -0.1f, -0.1f;
            std::array<Eigen::Matrix4f, 2> targets;
            passed = expect(wholeBody.forwardBodyTargetPose(left, true,
                center[0], 0.0f, 0.0f, targets[0]) &&
                wholeBody.forwardBodyTargetPose(right, false,
                center[0], 0.0f, 0.0f, targets[1]),
                "height attraction fixture must have valid dual-arm FK") && passed;
            float leftSeed = 0.02f, rightSeed = 3.1215927f;
            WaistSelectionHistory history;
            const std::array<bool, 3> enabled{true, false, false};
            bool moved = false;
            for (int frame = 0; frame < 80; ++frame) {
                history.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
                    std::chrono::milliseconds(frame * 20), 0.2);
                WaistIkResult result;
                wholeBody.solveWithWaistSampling(geometryContinuity(left, right), left, right, targets[0], targets[1],
                    true, true, center[0], 0.0f, 0.0f, leftSeed, rightSeed,
                    kCommitThetaStep, result, &enabled, &history,
                    loadGeneralConfig(config["general_config"]).reset_home_waist_qpos[0]);
                passed = expect(result.exact && result.centerExact,
                    "height return must preserve both exact unclamped arm targets") && passed;
                if (frame < 15 || error == 0.0f) {
                    passed = expect(!result.waistMoved,
                        "height return must wait for confirmation and hold at home") && passed;
                }
                const float before = center[0] - home;
                const float after = result.waist1 - home;
                passed = expect(std::fabs(after) <= std::fabs(before) + 1e-7f &&
                                before * after >= -1e-10f,
                    "height return must approach reset without overshooting") && passed;
                passed = expect(result.waist2 == 0.0f && result.waist3 == 0.0f &&
                                result.evaluatedSamples <= 7,
                    "height return must obey gates and production probe budget") && passed;
                for (int side = 0; side < 2; ++side) {
                    Eigen::Matrix4f actual;
                    passed = expect(wholeBody.forwardBodyTargetPose(side == 0 ? left : right,
                        side == 0, result.waist1, 0.0f, 0.0f, actual) &&
                        (actual - targets[side]).cwiseAbs().maxCoeff() < 2e-4f,
                        "height return must keep both body-frame control points fixed") && passed;
                }
                const std::array<float, 3> selected{result.waist1, result.waist2, result.waist3};
                history.recordPublished(center, selected, result, false);
                center = selected;
                moved = moved || result.waistMoved;
            }
            std::fprintf(stderr, "[INFO] reset height home=%.6f initial_error=%.6f final=%.6f\n",
                home, error, center[0]);
            passed = expect((error == 0.0f || moved) && std::fabs(center[0] - home) < 1e-7f,
                "reachable height-only return must settle at configured reset, not zero") && passed;
        }
    }
    return passed;
}

// 正权重高度只影响主动回归：关闭轴仍保持，接近 home 进入死区，恢复可达
// 则允许立刻远离 home。非法/缺失目标必须拒绝，不能默默退化成朝高度零回归。
bool checkLiftResetAttractionBoundaries()
{
    YAML::Node config = loadHotelConfig(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    useAttractionOnlyScoring(config);

    // 本例验证旧 reset-height 接口的 gate/恢复优先级，目标几何含腕限位
    // 近似；固定旧准入，不能让新生产姿态权重把恢复候选提前过滤掉。
    usePositionRecoveryObjective(config);
    WholeBodyKinematic wholeBody(config);
    const float home = loadGeneralConfig(config["general_config"]).reset_home_waist_qpos[0];
    const std::array<float, 3> center{home + 0.003f, 0.0f, 0.0f};
    const auto target = makeSmoothLiftTarget(wholeBody, center);
    auto run = [&](const Eigen::Matrix4f& goal, const std::array<float, 3>& waist,
                   const std::array<bool, 3>& enabled, int confirmed, float reset) {
        Eigen::VectorXf left = initialArmReference(wholeBody, true);
        Eigen::VectorXf right = initialArmReference(wholeBody, false);
        float leftSeed = 0.02f, rightSeed = 3.1215927f;
        WaistSelectionHistory history;
        if (confirmed >= 3) history = confirmedHistory();
        WaistIkResult result;
        wholeBody.solveWithWaistSampling(geometryContinuity(left, right), left, right, goal, Eigen::Matrix4f::Identity(),
            true, false, waist[0], waist[1], waist[2], leftSeed, rightSeed,
            kCommitThetaStep, result, &enabled, &history, reset);
        return result;
    };
    bool passed = true;
    const float missing = std::numeric_limits<float>::quiet_NaN();
    const auto disabled = run(target, center, {false, true, true}, 3, missing);
    passed = expect(disabled.exact && !disabled.waistMoved && disabled.waist1 == center[0] &&
                    disabled.zeroCost == 0.0f && disabled.evaluatedSamples == 1,
        "disabled height must not leave a constant attraction cost or require a reset target") && passed;
    const std::array<float, 3> tilted{center[0], 0.02f, -0.02f};
    const auto tiltedTarget = makeSmoothLiftTarget(wholeBody, tilted);
    const auto angularReturn = run(tiltedTarget, tilted, {false, true, true}, 3, missing);
    const YAML::Node waistIk = config["solver_params"]["solver_params"]["waist_ik"];
    // Compare both ends in the configured weighted norm; disabled height must
    // contribute neither an attraction cost nor motion.
    const float initialAngularCost = std::sqrt(
        waistIk["zero_weight_waist2"].as<float>() * tilted[1] * tilted[1] +
        waistIk["zero_weight_waist3"].as<float>() * tilted[2] * tilted[2]);
    passed = expect(angularReturn.exact && angularReturn.waistMoved,
        "disabled height must still permit exact angular zero return") && passed;
    passed = expect(angularReturn.waist1 == tilted[0],
        "angular zero return must preserve disabled height") && passed;
    passed = expect(angularReturn.zeroCost < initialAngularCost,
        "angular zero return must improve the configured weighted cost") && passed;
    for (float error : {-0.0001f, 0.0001f}) {
        const std::array<float, 3> near{home + error, 0.0f, 0.0f};
        const auto nearTarget = makeSmoothLiftTarget(wholeBody, near);
        const auto held = run(nearTarget, near, {true, false, false}, 3, home);
        passed = expect(held.exact && !held.waistMoved && held.waist1 == near[0] &&
                        held.evaluatedSamples == 1,
            "height inside weighted zero tolerance must hold without sampling") && passed;
    }
    for (float invalid : {missing, std::numeric_limits<float>::infinity()}) {
        bool rejected = false;
        try {
            run(target, center, {true, false, false}, 3, invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        passed = expect(rejected, "height attraction must reject absent/nonfinite reset height") && passed;
    }

    // 构造上方略超臂长的目标：中心在 home 之上，只有继续上升才减小欠缺。
    // 这是几何边界测试，不依赖吸引评分来产生测试真值。
    Eigen::Matrix4f leftShoulder, rightShoulder, bodyWaist;
    auto waist = center;
    wholeBody.pWaistKine->forward(waist[0], waist[1], waist[2],
        leftShoulder, rightShoulder, bodyWaist);
    Eigen::Matrix4f shoulderTarget = comfortableShoulderTarget();
    const Eigen::Vector3f localUp =
        leftShoulder.block<3, 3>(0, 0).transpose() * Eigen::Vector3f::UnitZ();
    const Eigen::Vector3f reachDirection =
        (localUp + shoulderTarget.block<3, 1>(0, 3).normalized()).normalized();
    shoulderTarget.block<3, 1>(0, 3) = reachDirection * 0.5551f;
    const auto recovered = run(leftShoulder * shoulderTarget, center,
        {true, false, false}, 0, home);
    passed = expect(!recovered.centerExact && !recovered.zeroReturnPending &&
                    recovered.waist1 > center[0] &&
                    recovered.reachDeficit < recovered.centerReachDeficit,
        "reach recovery must immediately permit moving farther from reset height") && passed;
    return passed;
}

// 独立三轴目标必须覆盖 reset 和角轴零位：用双臂固定 body 目标验证从吸引点
// 两侧回归。改变 reset 而保持吸引点不变，且每轮 FK 校验防止只改腰不补偿手臂。
// 试解次数包含一次中心探测，所以上限为配置的非中心预算加 1。
bool checkIndependentWaistAttractionTargets(const char* version, float pitch = 0.08f)
{
    bool passed = true;
    const std::array<float, 3> command{0.19f, pitch, -0.08f};
    // 外部配置与 reset 都是最终关节命令；MZ2501 pitch 的运动学符号相反。
    const std::array<float, 3> attraction{0.19f, -pitch, -0.08f};
    for (const float reset : {0.16f, 0.21f}) {
        YAML::Node config = loadHotelConfig(liftConfigPath(version));
        useAttractionOnlyScoring(config, true);

        // 中心试解另计；预算由实际机型配置决定，V1.2 与 V1.0/V1.1 不同。
        const int maxProbes = config["solver_params"]["solver_params"]["waist_ik"]
            ["max_samples_per_cycle"].as<int>() + 1;

        // 双向符号回归需要允许正负目标，独立于生产配置的负 pitch 单边限位。
        config["waist_shoulder"]["pitch"]["lower_bound"] = -1.57f;
        config["waist_shoulder"]["pitch"]["upper_bound"] = 1.57f;
        config["general_config"]["reset_home_waist_qpos"][0] = reset;
        for (int axis = 0; axis < 3; ++axis) {
            config["general_config"]["attraction_target_waist" + std::to_string(axis + 1)] =
                command[axis];
        }
        const auto general = loadGeneralConfig(config["general_config"]);
        WholeBodyKinematic wholeBody(config);
        const auto kinematicTarget = waistCommandToKinematic(
            general.attraction_target_waist, wholeBody.pWaistKine->waistJointDirection);
        wholeBody.validateWaistAttractionTarget(kinematicTarget);
        for (const float sign : {-1.0f, 1.0f}) {
            std::array<float, 3> center{attraction[0] + sign * 0.0007f,
                attraction[1] + sign * 0.015f, attraction[2] - sign * 0.015f};
            Eigen::VectorXf left(7), right(7);
            left << 0.3f, 0.2f, 0.1f, -1.0f, 0.1f, 0.1f, 0.1f;
            right << -0.3f, -0.2f, -0.1f, -1.0f, -0.1f, -0.1f, -0.1f;
            std::array<Eigen::Matrix4f, 2> targets;
            passed = expect(wholeBody.forwardBodyTargetPose(left, true,
                center[0], center[1], center[2], targets[0]) &&
                wholeBody.forwardBodyTargetPose(right, false,
                center[0], center[1], center[2], targets[1]),
                "independent target fixture must provide dual-arm FK") && passed;
            float leftSeed = 0.02f, rightSeed = 3.1215927f;
            WaistSelectionHistory history;
            const std::array<bool, 3> enabled{true, true, true};
            for (int frame = 0; frame < 80; ++frame) {
            history.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
                std::chrono::milliseconds(frame * 20), 0.2);
                WaistIkResult result;
                wholeBody.solveWithWaistSampling(geometryContinuity(left, right), left, right, targets[0], targets[1],
                    true, true, center[0], center[1], center[2], leftSeed, rightSeed,
                    kCommitThetaStep, result, &enabled, &history,
                    general.reset_home_waist_qpos[0], &kinematicTarget);
                passed = expect(result.exact && result.centerExact && result.evaluatedSamples <= maxProbes,
                    "independent targets must retain exactness and production budget") && passed;
                if (frame < 15) {
                    passed = expect(!result.waistMoved,
                        "independent attraction must wait for 300 ms confirmation") && passed;
                }
                const std::array<float, 3> selected{result.waist1, result.waist2, result.waist3};
                for (int axis = 0; axis < 3; ++axis) {
                    const float before = center[axis] - attraction[axis];
                    const float after = selected[axis] - attraction[axis];
                    passed = expect(std::fabs(after) <= std::fabs(before) + 1e-6f &&
                                    before * after >= -1e-9f,
                        "each axis must approach its configured target without crossing it") && passed;
                }
                for (int side = 0; side < 2; ++side) {
                    Eigen::Matrix4f actual;
                    passed = expect(wholeBody.forwardBodyTargetPose(side == 0 ? left : right,
                        side == 0, selected[0], selected[1], selected[2], actual) &&
                        (actual - targets[side]).cwiseAbs().maxCoeff() < 2e-4f,
                        "independent attraction must keep both body-frame control points fixed") && passed;
                }
                history.recordPublished(center, selected, result, false);
                center = selected;
            }
            std::fprintf(stderr, "[INFO] independent attraction model=%s reset=%.3f sign=%.0f "
                "selected=(%.6f,%.6f,%.6f)\n", version, reset, sign, center[0], center[1], center[2]);
            for (int axis = 0; axis < 3; ++axis) {
                passed = expect(std::fabs(center[axis] - attraction[axis]) < 1e-6f,
                    "three independent attraction targets must override reset and angular zero") && passed;
            }
        }
    }
    return passed;
}

// 参数必须来自节点选中的 general 段，不能误读共享 solver_params 或另一节点。
// 新字段非法即拒绝，旧字段解析失败也不能绕过此校验；限位复用启动时的同一接口。
bool checkAttractionTargetConfiguration(const char* version)
{
    bool passed = true;
    YAML::Node config = loadHotelConfig(liftConfigPath(version));
    constexpr std::array<const char*, 3> keys{
        "attraction_target_waist1", "attraction_target_waist2", "attraction_target_waist3"};
    const auto general = loadGeneralConfig(config["general_config"]);
    passed = expect(general.attraction_target_waist_explicit &&
                    general.attraction_target_waist == std::array<float, 3>{0.16f, 0.0f, 0.0f},
        "MZ2501 manual config must explicitly provide the three attraction defaults") && passed;
    config["auto_general_config"][keys[0]] = 0.19f;
    config["auto_general_config"][keys[1]] = -0.08f;
    config["auto_general_config"][keys[2]] = -0.08f;
    const auto automatic = loadGeneralConfig(config["auto_general_config"]);
    passed = expect(automatic.attraction_target_waist_explicit &&
                    automatic.attraction_target_waist == std::array<float, 3>{0.19f, -0.08f, -0.08f} &&
                    loadGeneralConfig(config["general_config"]).attraction_target_waist ==
                        general.attraction_target_waist,
        "manual and automatic attraction targets must be loaded independently") && passed;
    auto legacy = YAML::Clone(config["general_config"]);
    for (const char* key : keys) legacy.remove(key);
    passed = expect(!loadGeneralConfig(legacy).attraction_target_waist_explicit &&
                    !loadGeneralConfig(YAML::Node(YAML::NodeType::Map)).attraction_target_waist_explicit,
        "all missing attraction fields must retain the legacy reset/zero fallback") && passed;

    for (const char* key : keys) {
        auto partial = YAML::Clone(config["general_config"]);
        partial.remove(key);
        bool rejected = false;
        try { loadGeneralConfig(partial); }
        catch (const std::invalid_argument& error) {
            rejected = std::string(error.what()).find(key) != std::string::npos;
        }
        passed = expect(rejected, "partially provided targets must name the missing field") && passed;
        for (const char* invalid : {"null", "[]", "bad", ".nan", ".inf", "1e100"}) {
            auto malformed = YAML::Clone(config["general_config"]);
            malformed[key] = YAML::Load(invalid);
            malformed["initial_at_qpos"] = YAML::Load("[]");
            rejected = false;
            try { loadGeneralConfig(malformed); }
            catch (const std::invalid_argument& error) {
                rejected = std::string(error.what()).find(key) != std::string::npos;
            }
            passed = expect(rejected,
                "malformed attraction must fail explicitly before any legacy fallback") && passed;
        }
    }
    WholeBodyKinematic wholeBody(config);
    wholeBody.validateWaistAttractionTarget(waistCommandToKinematic(
        automatic.attraction_target_waist, wholeBody.pWaistKine->waistJointDirection));
    for (int axis = 0; axis < 3; ++axis) {
        for (float value : {-1000.0f, 1000.0f, std::numeric_limits<float>::quiet_NaN()}) {
            auto invalid = general.attraction_target_waist;
            invalid[axis] = value;
            bool rejected = false;
            try { wholeBody.validateWaistAttractionTarget(invalid); }
            catch (const std::invalid_argument& error) {
                rejected = std::string(error.what()).find(keys[axis]) != std::string::npos;
            }
            passed = expect(rejected, "startup validation must reject invalid targets on every axis") && passed;
        }
    }
    // 显式目标依赖槽位采样；不能等到首帧求解才发现缺配置，启动校验须同样拒绝。
    auto noSlots = YAML::Clone(config);
    auto waistIk = noSlots["solver_params"]["solver_params"]["waist_ik"];
    for (int axis = 1; axis <= 3; ++axis) {
        waistIk.remove("sample_range_waist" + std::to_string(axis));
        waistIk.remove("sample_step_waist" + std::to_string(axis));
    }
    waistIk["enable"] = true;
    WholeBodyKinematic legacySampling(noSlots);
    bool rejected = false;
    try { legacySampling.validateWaistAttractionTarget(general.attraction_target_waist); }
    catch (const std::invalid_argument&) { rejected = true; }
    passed = expect(rejected, "startup must reject explicit targets without slot sampling configuration") && passed;
    auto missingRotationSlots = makeConfig(true, false, 6);
    auto rotationWaist = missingRotationSlots["solver_params"]["solver_params"]["waist_ik"];
    for (int axis = 1; axis <= 3; ++axis) {
        rotationWaist.remove("sample_range_waist" + std::to_string(axis));
        rotationWaist.remove("sample_step_waist" + std::to_string(axis));
    }
    WholeBodyKinematic rotation(missingRotationSlots);
    rejected = false;
    try { rotation.validateWaistAttractionTarget(general.attraction_target_waist); }
    catch (const std::invalid_argument&) { rejected = true; }
    passed = expect(rejected, "legacy rotation without slot parameters must reject explicit attraction") && passed;
    return passed;
}

// 显式目标下被禁用或零权重的轴不得留下常量误差，且允许其他轴正常回归。
// 兼容 reset 参数故意省略为 NaN，验证有效显式目标不会依赖它。
bool checkExplicitAttractionGatesAndWeights(const char* version)
{
    bool passed = true;
    const std::array<float, 3> attraction{0.19f, 0.08f, -0.08f};
    for (int ignored = 0; ignored < 3; ++ignored) {
        for (bool zeroWeight : {false, true}) {
            YAML::Node config = loadHotelConfig(liftConfigPath(version));
    useAttractionOnlyScoring(config);

            if (zeroWeight) {
                config["solver_params"]["solver_params"]["waist_ik"]
                    ["zero_weight_waist" + std::to_string(ignored + 1)] = 0.0f;
            }
            WholeBodyKinematic wholeBody(config);
            auto center = attraction;
            center[ignored] += ignored == 0 ? 0.003f : 0.1f;
            auto enabled = std::array<bool, 3>{true, true, true};
            enabled[ignored] = zeroWeight;
            WaistSelectionHistory history;
            history = confirmedHistory();
            const auto target = makeSmoothLiftTarget(wholeBody, center);
            const auto held = runSmoothLift(wholeBody, target, center, history, enabled, &attraction);
            passed = expect(held.exact && !held.waistMoved && held.zeroCost == 0.0f &&
                            held.evaluatedSamples == 1,
                "disabled or zero-weight error must not prevent the at-target fast path") && passed;
            if (!zeroWeight) {
                const int moving = (ignored + 1) % 3;
                center[moving] += moving == 0 ? 0.0007f : 0.015f;
                const auto movedTarget = makeSmoothLiftTarget(wholeBody, center);
                const auto moved = runSmoothLift(wholeBody, movedTarget, center, history,
                    enabled, &attraction);
                const std::array<float, 3> selected{moved.waist1, moved.waist2, moved.waist3};
                passed = expect(moved.exact && moved.waistMoved && selected[ignored] == center[ignored] &&
                                std::fabs(selected[moving] - attraction[moving]) <
                                    std::fabs(center[moving] - attraction[moving]),
                    "a disabled axis must not move or block another axis approaching its target") && passed;
            }
        }
    }
    return passed;
}

// 非对称限位区分“先转换再校验”和误校验原始命令；同时锁定两种节点配置入口。
bool checkAttractionCommandLimits(const char* version)
{
    bool passed = true;
    auto config = loadHotelConfig(liftConfigPath(version));
    config["waist_shoulder"]["pitch"]["lower_bound"] = -0.4f;
    config["waist_shoulder"]["pitch"]["upper_bound"] = 0.1f;
    WholeBodyKinematic wholeBody(config);
    const auto& direction = wholeBody.pWaistKine->waistJointDirection;
    for (const char* section : {"general_config", "auto_general_config"}) {
        for (float pitch : {0.31f, -0.31f}) {
            config[section]["attraction_target_waist1"] = 0.16f;
            config[section]["attraction_target_waist2"] = pitch;
            config[section]["attraction_target_waist3"] = 0.2f;
            const auto general = loadGeneralConfig(config[section]);
            const auto target = waistCommandToKinematic(
                general.attraction_target_waist, direction);
            passed = expect(target == std::array<float, 3>{0.16f, -pitch, 0.2f},
                "command conversion must reverse pitch only in both config sections") && passed;
            bool rejected = false;
            try { wholeBody.validateWaistAttractionTarget(target); }
            catch (const std::invalid_argument&) { rejected = true; }
            passed = expect(rejected == (pitch > 0.0f),
                "attraction commands must obey the YAML joint-command limits") && passed;
        }
    }
    // 非法方向必须在初始化发布前失败，不能除零或读取越界。
    for (const std::vector<int>& invalid : {
             std::vector<int>{1, -1}, std::vector<int>{1, 0, 1},
             std::vector<int>{1, -1, 1, 1}}) {
        bool rejected = false;
        try { waistCommandToKinematic({0.16f, -0.31f, 0.2f}, invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        passed = expect(rejected, "invalid waist directions must reject conversion") && passed;
    }
    return passed;
}

// 从最终关节位置构造输入，直接验证 YAML 边界；不能把内部限位当成期望值。
// forward 与采样裁剪必须一致，rotation 还需保留 yaw/pitch/roll 槽位映射。
bool checkWaistCommandLimits(const char* version)
{
    bool passed = true;
    const bool rotation = std::string(version) == "MZ2603_V1.0";
    const std::array<const char*, 3> names = rotation
        ? std::array<const char*, 3>{"yaw", "pitch", "roll"}
        : std::array<const char*, 3>{"height", "pitch", "yaw"};
    for (int axis = rotation ? 0 : 1; axis < 3; ++axis) {
        for (const auto& bounds : {std::array<float, 2>{-1.57f, 0.0f},
                                  std::array<float, 2>{0.0f, 1.57f},
                                  std::array<float, 2>{-0.8f, 0.2f}}) {
            auto config = loadHotelConfig(liftConfigPath(version));
            config["waist_shoulder"][names[axis]]["lower_bound"] = bounds[0];
            config["waist_shoulder"][names[axis]]["upper_bound"] = bounds[1];
            WaistKinematic waist(config["waist_shoulder"]);
            for (float value : {-2.0f, -0.31f, 0.0f, 0.31f, 2.0f}) {
                std::array<float, 3> command{rotation ? 0.0f : 0.16f, 0.0f, 0.0f};
                command[axis] = value;
                auto slots = waistCommandToKinematic(command, waist.waistJointDirection);
                auto forwardSlots = slots;
                waist.clampJoints(slots[0], slots[1], slots[2]);
                const float expected = std::clamp(value, bounds[0], bounds[1]);
                passed = expect(std::fabs(slots[axis] * waist.waistJointDirection[axis] -
                                         expected) < 1e-6f,
                    "clamped joint command must obey the configured asymmetric interval") && passed;
                Eigen::Matrix4f left, right, body;
                waist.forward(forwardSlots[0], forwardSlots[1], forwardSlots[2], left, right, body);
                passed = expect(forwardSlots == slots,
                    "forward and sampling must share the same converted waist limits") && passed;
            }
        }
    }
    return passed;
}

// home 必须在最终关节空间内逐轴检查；零/短方向和坏区间在任何 FK 前拒绝。
bool checkWaistLimitValidation(const char* version)
{
    bool passed = true;
    auto config = loadHotelConfig(liftConfigPath(version));
    const bool rotation = std::string(version) == "MZ2603_V1.0";
    config["waist_shoulder"]["pitch"]["lower_bound"] = -0.4f;
    config["waist_shoulder"]["pitch"]["upper_bound"] = 0.1f;
    WaistKinematic waist(config["waist_shoulder"]);
    for (float pitch : {-0.4f, -0.31f, 0.1f, 0.31f,
                        std::numeric_limits<float>::quiet_NaN()}) {
        const std::array<float, 3> home{rotation ? 0.0f : 0.16f, pitch, 0.0f};
        bool rejected = false;
        try { waist.validateCommandPosition(home, "reset_home_waist_qpos"); }
        catch (const std::invalid_argument& error) {
            rejected = true;
            const std::string message = error.what();
            passed = expect(message.find("reset_home_waist_qpos[1]") != std::string::npos &&
                            message.find("Waist2") != std::string::npos &&
                            message.find("[-0.400000, 0.100000]") != std::string::npos,
                "invalid home must identify its axis and command-space limits") && passed;
        }
        passed = expect(rejected == (!std::isfinite(pitch) || pitch > 0.1f),
            "legal negative home and inclusive endpoints must be accepted without clipping") && passed;
    }
    for (const auto& bounds : {std::array<float, 2>{0.1f, -0.4f},
                              std::array<float, 2>{NAN, 0.1f},
                              std::array<float, 2>{-0.4f, INFINITY}}) {
        auto bad = YAML::Clone(config["waist_shoulder"]);
        bad["pitch"]["lower_bound"] = bounds[0];
        bad["pitch"]["upper_bound"] = bounds[1];
        bool rejected = false;
        try { WaistKinematic invalid(bad); }
        catch (const std::invalid_argument&) { rejected = true; }
        passed = expect(rejected, "reversed or nonfinite waist limits must reject loading") && passed;
    }
    for (const char* key : {"waist_joint_direction", "waist_joint_output_sign"}) {
        auto bad = YAML::Clone(config["waist_shoulder"]);
        bad[key] = std::vector<int>{1, 0, 1};
        bool rejected = false;
        try { WaistKinematic invalid(bad); }
        catch (const std::invalid_argument&) { rejected = true; }
        passed = expect(rejected, "zero signs must reject loading before inverse conversion") && passed;
    }
    auto shortDirection = YAML::Clone(config["waist_shoulder"]);
    shortDirection["waist_joint_direction"] = std::vector<int>{1, -1};
    bool rejected = false;
    try { WaistKinematic invalid(shortDirection); }
    catch (const std::invalid_argument&) { rejected = true; }
    passed = expect(rejected, "short directions must reject loading") && passed;
    return passed;
}


// yaw 与 roll 使用故意不对称的限位；关闭采样时合法中心必须逐位保持。
// 旧实现把物理 roll/pitch/yaw 直接用于槽位限位，会错误裁剪 yaw。
bool checkRotationAsymmetricSlotLimits()
{
    auto config = makeConfig(true, true, 0);
    auto waist = config["waist_shoulder"];
    waist["yaw"]["lower_bound"] = -0.5f;
    waist["yaw"]["upper_bound"] = 0.5f;
    waist["roll"]["lower_bound"] = -0.05f;
    waist["roll"]["upper_bound"] = 0.05f;
    WholeBodyKinematic wholeBody(config);
    const float roll = 0.02f, pitch = 0.08f, yaw = 0.25f;
    const auto target = makeLeftBodyTarget(wholeBody, roll, pitch, yaw,
                                         comfortableShoulderTarget());
    Eigen::VectorXf left = initialArmReference(wholeBody, true);
    Eigen::VectorXf right = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f, rightSeed = 3.12f;
    const std::array<bool, 3> enabled{false, false, false};
    WaistIkResult result;
    wholeBody.solveWithWaistSampling(geometryContinuity(left, right), left, right, target, Eigen::Matrix4f::Identity(),
        true, false, roll, pitch, yaw, leftSeed, rightSeed, kCommitThetaStep,
        result, &enabled, &geometryHistory());
    std::fprintf(stderr, "[INFO] rotation limits: slots=(%.6f,%.6f,%.6f)\n",
                 result.waist1, result.waist2, result.waist3);
    bool passed = expect(result.waist1 == yaw && result.waist2 == pitch && result.waist3 == roll,
        "rotation asymmetric limits must preserve a legal gated yaw/pitch/roll center");
    // yaw 候选仍大于 roll 上限；候选限位若错用 RPY 顺序会把它们全部删掉。
    config["solver_params"]["solver_params"]["waist_ik"]["max_samples_per_cycle"] = 6;
    WholeBodyKinematic sampling(config);
    const std::array<bool, 3> yawOnly{true, false, false};
    sampling.solveWithWaistSampling(geometryContinuity(left, right), left, right, target, Eigen::Matrix4f::Identity(),
        true, false, roll, pitch, yaw, leftSeed, rightSeed, kCommitThetaStep, result, &yawOnly, &geometryHistory());
    passed = expect(result.exact && result.waist1 < yaw && result.waist1 > 0.05f &&
                    result.waist2 == pitch && result.waist3 == roll,
        "rotation candidate limits must allow legal yaw beyond the roll bound") && passed;
    return passed;
}

// 物流三个槽位使用一致角轴单位；公开求解入口仍按物理 RPY 入参。
YAML::Node makeSmoothRotationConfig(int budget = 6)
{
    auto config = makeConfig(true, true, budget);
    auto waist = config["solver_params"]["solver_params"]["waist_ik"];
    for (int axis = 1; axis <= 3; ++axis) {
        const std::string suffix = std::to_string(axis);
        waist["sample_range_waist" + suffix] = 0.04f;
        waist["sample_step_waist" + suffix] = 0.02f;
        waist["zero_weight_waist" + suffix] = 1.0f;
        waist["motion_weight_waist" + suffix] = 1.0f;
    }

    waist["reach_deficit_equivalence"] = 0.0005f;
    waist["zero_return_confirm_frames"] = 3;
    waist["direction_history_timeout_sec"] = 0.20f;
    useAttractionOnlyScoring(config, true);
    return config;
}

// 测试内部统一用槽位；仅在兼容的 rotation 求解入口转换成物理 RPY。
WaistIkResult runSmoothRotation(
    WholeBodyKinematic& wholeBody, const Eigen::Matrix4f& target,
    const std::array<float, 3>& center, const WaistSelectionHistory* history,
    const std::array<bool, 3>& enabled, const std::array<float, 3>& attraction)
{
    Eigen::VectorXf left = initialArmReference(wholeBody, true);
    Eigen::VectorXf right = initialArmReference(wholeBody, false);
    float leftSeed = 0.02f, rightSeed = 3.1215927f;
    WaistIkResult result;
    wholeBody.solveWithWaistSampling(geometryContinuity(left, right), left, right, target, Eigen::Matrix4f::Identity(),
        true, false, center[2], center[1], center[0], leftSeed, rightSeed,
        kCommitThetaStep, result, &enabled, history,
        std::numeric_limits<float>::quiet_NaN(), &attraction);
    return result;
}

// 非零、非对称目标可以同时捕获 yaw/roll 交换和错误使用 reset/零目标的问题。
// 连续帧只提交最终槽位结果；试解不能污染调用方方向与确认计数。
bool checkRotationSmoothAttractionAndHistory()
{
    bool passed = true;
    const std::array<float, 3> attraction{0.12f, 0.08f, -0.06f};
    for (const float sign : {-1.0f, 1.0f}) {
        WholeBodyKinematic wholeBody(makeSmoothRotationConfig());
        auto center = attraction;
        for (int axis = 0; axis < 3; ++axis) {
            center[axis] += sign * (axis == 1 ? -0.015f : 0.015f);
        }
        const auto target = makeSmoothLiftTarget(wholeBody, center);
        WaistSelectionHistory history;
        history.direction = {1, -1, 1};
        for (int frame = 0; frame < 80; ++frame) {
            history.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
                std::chrono::milliseconds(frame * 20), 0.2);
            const auto direction = history.direction;
            const int confirmed = history.exactCenterFrames;
            const auto result = runSmoothRotation(wholeBody, target, center, &history,
                                                   {true, true, true}, attraction);
            const std::array<float, 3> selected{result.waist1, result.waist2, result.waist3};
            passed = expect(result.smoothSelection && result.centerExact && result.exact &&
                            result.evaluatedSamples <= 7,
                "rotation must use exact joint smoothing within the production probe budget") && passed;
            passed = expect(result.roll == selected[2] && result.pitch == selected[1] &&
                            result.yaw == selected[0],
                "rotation result must preserve both slot and physical RPY contracts") && passed;
            passed = expect(history.direction == direction && history.exactCenterFrames == confirmed,
                "rotation probing must not mutate caller-owned history") && passed;
            if (frame < 15) {
                passed = expect(result.zeroReturnPending && selected == center,
                    "rotation must wait for 300 ms of exact publications before attraction") && passed;
            }
            for (int axis = 0; axis < 3; ++axis) {
                const float before = center[axis] - attraction[axis];
                const float after = selected[axis] - attraction[axis];
                passed = expect(std::fabs(after) <= std::fabs(before) + 1e-6f &&
                                before * after >= -1e-9f,
                    "rotation attraction must approach each target without crossing") && passed;
            }
            history.recordPublished(center, selected, result, false);
            center = selected;
        }
        for (int axis = 0; axis < 3; ++axis) {
            passed = expect(std::fabs(center[axis] - attraction[axis]) < 1e-6f,
                "rotation must reach independent nonzero targets using inserted target samples") && passed;
        }
        history.recordPublished(center, center, WaistIkResult{}, true);
        passed = expect(history.direction == std::array<int, 3>{} && history.exactCenterFrames == 0,
            "rotation freeze must discard selection history") && passed;
        bool rejected = false;
        try { runSmoothRotation(wholeBody, target, center, nullptr, {true, true, true}, attraction); }
        catch (const std::invalid_argument&) { rejected = true; }
        passed = expect(rejected, "rotation joint smoothing must reject absent history") && passed;
    }
    return passed;
}

// 三个角轴分别验证 gate 与零权重：前者禁止运动，后者只取消吸引。
// 另一个参与轴仍须能回归，防止被忽略轴的常量误差污染容差。
bool checkRotationAttractionGatesAndWeights()
{
    bool passed = true;
    const std::array<float, 3> attraction{0.12f, 0.08f, -0.06f};
    for (int ignored = 0; ignored < 3; ++ignored) {
        for (const bool gate : {false, true}) {
            auto config = makeSmoothRotationConfig();
            if (!gate) {
                config["solver_params"]["solver_params"]["waist_ik"]
                    ["zero_weight_waist" + std::to_string(ignored + 1)] = 0.0f;
            }
            WholeBodyKinematic wholeBody(config);
            std::array<bool, 3> enabled{true, true, true};
            enabled[ignored] = !gate;
            auto center = attraction;
            center[ignored] += 0.06f;
            WaistSelectionHistory history;
            history = confirmedHistory();
            auto target = makeSmoothLiftTarget(wholeBody, center);
            auto held = runSmoothRotation(wholeBody, target, center, &history, enabled, attraction);
            passed = expect(held.exact && !held.waistMoved && held.zeroCost < 1e-6f,
                "rotation disabled/zero-weight axis must not leave a constant attraction cost") && passed;
            const int moving = (ignored + 1) % 3;
            center[moving] += 0.015f;
            target = makeSmoothLiftTarget(wholeBody, center);
            const auto result = runSmoothRotation(wholeBody, target, center, &history, enabled, attraction);
            const std::array<float, 3> selected{result.waist1, result.waist2, result.waist3};
            passed = expect(result.exact && (!gate || selected[ignored] == center[ignored]) &&
                            std::fabs(selected[moving] - attraction[moving]) < 1e-6f,
                "rotation gated axis must stay while another axis returns to its target") && passed;
        }
    }
    return passed;
}

// 恢复可达不能等待回归确认。远目标没有精确候选时仍须严格改善欠缺，
// 即使这要求逆转历史方向或远离吸引目标。
bool checkRotationSmoothRecovery()
{
    WholeBodyKinematic wholeBody(makeSmoothRotationConfig());
    const std::array<float, 3> center{0.0f, 0.08f, 0.0f};
    const auto target = makeSmoothLiftTarget(wholeBody, center, outOfReachShoulderTarget(0.70f));
    WaistSelectionHistory history;
    history.direction = {-1, -1, -1};
    const auto result = runSmoothRotation(wholeBody, target, center, &history,
                                           {true, true, true}, center);
    std::fprintf(stderr, "[INFO] rotation recovery: deficit=%.7f -> %.7f slots=(%.6f,%.6f,%.6f)\n",
        result.centerReachDeficit, result.reachDeficit, result.waist1, result.waist2, result.waist3);
    return expect(result.smoothSelection && !result.centerExact && !result.zeroReturnPending &&
                  result.waistMoved && result.reachDeficit < result.centerReachDeficit &&
                  result.evaluatedSamples <= 7 && history.exactCenterFrames == 0,
        "rotation recovery must improve unreachable target immediately without confirmation");
}

// 非有限采样范围可破坏候选枚举，非有限权重会破坏排序；必须在运行前关闭。
bool checkRotationNonfiniteSlotParameters()
{
    bool passed = true;
    for (int axis = 1; axis <= 3; ++axis) {
        for (const char* prefix : {"sample_range_waist", "sample_step_waist",
                                  "motion_weight_waist", "zero_weight_waist"}) {
            for (const float value : {std::numeric_limits<float>::quiet_NaN(),
                                      std::numeric_limits<float>::infinity()}) {
                auto config = makeSmoothRotationConfig();
                const std::string key = std::string(prefix) + std::to_string(axis);
                config["solver_params"]["solver_params"]["waist_ik"][key] = value;
                WholeBodyKinematic wholeBody(config);
                if (wholeBody.waistIkEnabled()) {
                    std::fprintf(stderr, "[FAIL] nonfinite rotation parameter accepted: %s=%g\n",
                                 key.c_str(), value);
                    passed = false;
                }
            }
        }
    }
    return passed;
}

// 生产物流显式选择 rotation 参数入口；手动/auto 均默认 hold，
// gate 与零角吸引目标独立保存，切换全局模式后仍使用相同配置。
bool checkRotationProductionAndTargetValidation()
{
    const auto config = loadHotelConfig(configPath());
    const auto general = loadGeneralConfig(config["general_config"], true);
    const auto automatic = loadGeneralConfig(config["auto_general_config"], true);
    const auto waist = config["solver_params"]["solver_params"]["waist_ik"];
    bool passed = expect(general.waist_control_mode == "hold" &&
        automatic.waist_control_mode == "hold" &&
        general.waist1_enabled && general.waist2_enabled && !general.waist3_enabled &&
        automatic.waist1_enabled && automatic.waist2_enabled && !automatic.waist3_enabled &&
        general.attraction_target_waist_explicit && automatic.attraction_target_waist_explicit &&
        general.attraction_target_waist == std::array<float, 3>{0.0f, 0.0f, 0.0f} &&
        automatic.attraction_target_waist == general.attraction_target_waist,
        "rotation production must keep hold defaults, yaw/pitch gates and zero targets");
    passed = expect(!waist["passive_preference"] && !waist["zero_cost_equivalence"] &&
        !waist["sample_roll"] && !waist["sample_range"] && !waist["sample_step"],
        "rotation production must use the shared smooth slot schema") && passed;
    for (int axis = 1; axis <= 3; ++axis) {
        const auto suffix = std::to_string(axis);
        passed = expect(waist["sample_range_waist" + suffix] &&
            waist["sample_step_waist" + suffix] && waist["motion_weight_waist" + suffix] &&
            waist["zero_weight_waist" + suffix] &&
            waist["motion_weight_waist" + suffix].as<float>() == 1.0f &&
            waist["zero_weight_waist" + suffix].as<float>() == 1.0f,
            "rotation must configure every angular slot with unit weights") && passed;
    }
    WholeBodyKinematic wholeBody(makeSmoothRotationConfig());
    for (int axis = 0; axis < 3; ++axis) {
        for (const float invalid : {std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::infinity(), 10.0f}) {
            std::array<float, 3> target{};
            target[axis] = invalid;
            bool rejected = false;
            try { wholeBody.validateWaistAttractionTarget(target); }
            catch (const std::invalid_argument&) { rejected = true; }
            passed = expect(rejected, "rotation must reject nonfinite or out-of-limit targets") && passed;
        }
        auto partial = YAML::Clone(config["general_config"]);
        partial.remove("attraction_target_waist" + std::to_string(axis + 1));
        bool rejected = false;
        try { loadGeneralConfig(partial, true); }
        catch (const std::exception&) { rejected = true; }
        passed = expect(rejected, "rotation partial target configuration must be rejected") && passed;
    }
    // 三项全缺失仍允许旧调用方按角轴零位回归，不得把缺省 resetHeight=NaN 当 yaw。
    Eigen::VectorXf left = initialArmReference(wholeBody, true), right = initialArmReference(wholeBody, false);
    const std::array<float, 3> center{0.02f, 0.02f, 0.02f};
    const auto target = makeSmoothLiftTarget(wholeBody, center);
    const std::array<bool, 3> enabled{true, true, true};
    WaistSelectionHistory history;
    history = confirmedHistory();
    float leftSeed = 0.02f, rightSeed = 3.12f;
    WaistIkResult result;
    wholeBody.solveWithWaistSampling(geometryContinuity(left, right), left, right, target, Eigen::Matrix4f::Identity(), true, false,
        center[2], center[1], center[0], leftSeed, rightSeed, kCommitThetaStep, result, &enabled, &history);
    passed = expect(result.smoothSelection && result.exact && std::isfinite(result.zeroCost) &&
                    result.zeroCost < zeroCost(center[0], center[1], center[2]),
        "rotation slot API without explicit targets must retain finite zero attraction") && passed;
    return passed;
}

// 正式求解必须从调用前快照出发，不能继承未采纳候选写入的关节或 seed。
// 旧粗/细 theta 排名反转入口已经删除；此处检查完整搜索后的输出与对所选腰部
// 独立正式求解逐位相同，既覆盖采纳候选，也覆盖中心回退。
bool checkRotationFormalRecoveryRollback(
    WholeBodyKinematic& wholeBody,
    const std::array<Eigen::Matrix4f, 2>& targets,
    const std::array<Eigen::VectorXf, 2>& reference,
    const std::array<float, 3>& center)
{
    const std::array<bool, 3> enabled{true, true, false};
    const std::array<float, 3> attraction{};
    auto boundaryTargets = targets;
    boundaryTargets[0](0, 3) += 0.15f;
    const std::array<float, 2> boundarySeeds{0.8199999332f, 2.521592617f};
    auto selectedQ = reference;
    auto selectedSeeds = boundarySeeds;
    WaistSelectionHistory confirmed;
    confirmed = confirmedHistory();
    WaistIkResult result;
    wholeBody.solveWithWaistSampling(
        geometryContinuity(selectedQ[0], selectedQ[1]), selectedQ[0], selectedQ[1],
        boundaryTargets[0], boundaryTargets[1], true, true,
        center[2], center[1], center[0], selectedSeeds[0], selectedSeeds[1],
        kCommitThetaStep, result, &enabled, &confirmed, 0.0f, &attraction);

    auto expectedQ = reference;
    auto expectedSeeds = boundarySeeds;
    wholeBody.solveWithThetaSampling(
        geometryContinuity(expectedQ[0], expectedQ[1]), expectedQ[0], expectedQ[1],
        boundaryTargets[0], boundaryTargets[1], true, true,
        result.waist1, result.waist2, result.waist3,
        expectedSeeds[0], expectedSeeds[1], kCommitThetaStep);
    return expect(result.solved && result.waist3 == center[2] &&
                  selectedSeeds == expectedSeeds &&
                  (selectedQ[0] - expectedQ[0]).cwiseAbs().maxCoeff() == 0.0f &&
                  (selectedQ[1] - expectedQ[1]).cwiseAbs().maxCoeff() == 0.0f &&
                  confirmed.exactCenterFrames == 3,
        "selected waist must use the original command/seed snapshot without probe contamination");
}

// not_reset_bug 的两个原始目标快照：0.59193 s 左臂裁剪、15.60085 s 右臂裁剪。
// 无反馈记录，所以关节仅作为上一命令参考；从返回关节重算 FK 比较原始目标误差，
// 不把 Phase A 径向下界或 solve() 的 exact 标记当作到达目标的证据。
YAML::Node rotationBagConfig(int budget = 6)
{
    auto config = makeSmoothRotationConfig(budget);
    // 692117e narrowed production limits after this recording; reproduce the
    // recorded command space explicitly without changing production limits.
    config["waist_shoulder"]["pitch"]["lower_bound"] = -0.012f;
    config["waist_shoulder"]["pitch"]["upper_bound"] = 0.87266f;
    config["waist_shoulder"]["yaw"]["lower_bound"] = -0.707f;
    config["waist_shoulder"]["yaw"]["upper_bound"] = 0.707f;
    return config;
}

bool checkRotationBagClampedRecovery()
{
    const std::array<std::array<float, 2>, 2> targetX{{
        {0.429955661f, 0.813614845f}, {0.663258731f, 0.584529817f}}};
    const std::array<std::array<float, 7>, 2> leftReference{{
        {-0.478300005f, 0.101097673f, 0.902299166f, -2.06406951f,
         0.253437489f, -0.378116936f, 0.369655609f},
        {-1.29306817f, 0.0513859093f, 0.973230302f, -1.44479394f,
         -0.375734806f, -0.691632509f, 0.250082225f}}};
    const std::array<std::array<float, 7>, 2> rightReference{{
        {-0.00669629127f, -1.17686391f, 0.175404891f, 1.63358235f,
         1.46519649f, 0.502977014f, -0.53189373f},
        {-0.538712502f, -1.00812054f, -0.0300075915f, 2.06406951f,
         1.4928453f, 0.5983181f, -1.14867759f}}};
    bool passed = true;
    for (std::size_t frame = 0; frame < targetX.size(); ++frame) {
        auto config = rotationBagConfig();
        WholeBodyKinematic wholeBody(config);
        const std::array<float, 3> center{0.579999983f, 0.640000343f, 0.0f};
        const std::array<float, 3> witness{center[0] + 0.04f, center[1] - 0.04f, 0.0f};
        std::array<Eigen::Matrix4f, 2> raw, offset, targets;
        std::array<Eigen::VectorXf, 2> reference;
        std::array<float, 2> seeds{};
        for (int side = 0; side < 2; ++side) {
            raw[side] = Eigen::Matrix4f::Identity();
            // Quaternion constructor order is w/x/y/z; recorded poses use x/y/z/w.
            raw[side].block<3, 3>(0, 0) = (side == 0
                ? Eigen::Quaternionf(0.5f, 0.5f, 0.5f, 0.5f)
                : Eigen::Quaternionf(-0.5f, 0.5f, -0.5f, 0.5f)).toRotationMatrix();
            raw[side].block<3, 1>(0, 3) = Eigen::Vector3f(
                targetX[frame][side], side == 0 ? 0.204854384f : -0.239764795f, 0.2f);
            auto matrix = config[side == 0 ? "left_arm" : "right_arm"]["target_pose_link8_T_ee"];
            for (int row = 0; row < 4; ++row) {
                for (int col = 0; col < 4; ++col) offset[side](row, col) = matrix[row][col].as<float>();
            }
            targets[side] = raw[side] * offset[side];
            reference[side].resize(7);
            for (int joint = 0; joint < 7; ++joint) {
                reference[side][joint] = side == 0
                    ? leftReference[frame][joint] : rightReference[frame][joint];
            }
            auto* arm = side == 0 ? wholeBody.pLeftArmKine.get() : wholeBody.pRightArmKine.get();
            Eigen::Matrix4f shoulder;
            passed = expect(arm->forwardTargetPose(reference[side], shoulder) &&
                            arm->estimateThetaFromJoint(shoulder, reference[side], seeds[side]),
                "recorded command must provide a valid reconstructed theta reference") && passed;
            seeds[side] = projectEquivalentAngleToRange(seeds[side], side == 0 ? -0.1f : 1.47f,
                side == 0 ? 1.570796327f : 3.141592654f);
        }
        // 原始消息控制点残差：解析 FK 先撤销 TCP 变换，防止比较不同末端导致伪改善。
        auto residual = [&](const std::array<Eigen::VectorXf, 2>& q,
                            const std::array<float, 3>& waist) {
            float worst = 0.0f;
            for (int side = 0; side < 2; ++side) {
                Eigen::Matrix4f actual;
                if (!q[side].allFinite() || !wholeBody.forwardBodyTargetPose(q[side], side == 0,
                    waist[0], waist[1], waist[2], actual)) return std::numeric_limits<float>::infinity();
                actual = (actual * offset[side].inverse()).eval();
                worst = std::max(worst,
                    (actual.block<3, 1>(0, 3) - raw[side].block<3, 1>(0, 3)).norm());
            }
            return worst;
        };
        auto solveAt = [&](const std::array<float, 3>& waist) {
            auto q = reference;
            auto theta = seeds;
            wholeBody.solveWithThetaSampling(geometryContinuity(q[0], q[1]), q[0], q[1], targets[0], targets[1], true, true,
                waist[0], waist[1], waist[2], theta[0], theta[1], kCommitThetaStep);
            return residual(q, waist);
        };
        const float before = solveAt(center);
        const float possible = solveAt(witness);
        passed = expect(before > 0.015f && possible < before - 0.005f,
            "bag fixture must demonstrate a finite improving local candidate through FK") && passed;
        auto q = reference;
        auto theta = seeds;
        WaistSelectionHistory history;
        const std::array<bool, 3> enabled{true, true, false};
        const std::array<float, 3> attraction{};
        WaistIkResult result;
        wholeBody.solveWithWaistSampling(geometryContinuity(q[0], q[1]), q[0], q[1], targets[0], targets[1], true, true,
            center[2], center[1], center[0], theta[0], theta[1], kCommitThetaStep,
            result, &enabled, &history, 0.0f, &attraction);
        const std::array<float, 3> selected{result.waist1, result.waist2, result.waist3};
        const float after = residual(q, selected);
        std::fprintf(stderr, "[INFO] rotation bag recovery frame=%zu residual=%.8f -> %.8f witness=%.8f\n",
            frame, before, after, possible);
        passed = expect(result.solved && result.waistMoved && std::isfinite(after) &&
                        after < before - 1e-4f && result.waist3 == center[2],
            "reach-clamped rotation must reduce real target error without moving the gated roll") && passed;

        // 第二快照的零腰已有联合精确解；两手目标都不再变化也应能先恢复可达
        // 再回零，不能依赖操作员额外移动原本固定的另一只手来解除停滞。
        if (frame == 1) {
            auto current = selected;
            history.recordPublished(center, current, result, false);
            for (int cycle = 0; cycle < 80; ++cycle) {
                history.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
                    std::chrono::milliseconds(cycle * 20), 0.2);
                wholeBody.solveWithWaistSampling(geometryContinuity(q[0], q[1]), q[0], q[1], targets[0], targets[1], true, true,
                    current[2], current[1], current[0], theta[0], theta[1], kCommitThetaStep,
                    result, &enabled, &history, 0.0f, &attraction);
                const std::array<float, 3> next{result.waist1, result.waist2, result.waist3};
                history.recordPublished(current, next, result, false);
                current = next;
                if (result.exact && result.zeroCost <= kZeroTolerance) break;
            }
            std::fprintf(stderr, "[INFO] rotation bag fixed targets final=(%.6f,%.6f,%.6f) residual=%.8f\n",
                current[0], current[1], current[2], residual(q, current));
            passed = expect(result.exact && result.zeroCost <= kZeroTolerance &&
                            residual(q, current) < 1e-4f && current[2] == 0.0f,
                "fixed dual-hand targets must recover and return without moving the other hand") && passed;

            // 从同一个已证可达的双手目标出发，左右轮流独自伸远再收回；另一
            // 目标完全固定。只要求此受控序列回零，不泛化为任意轨迹必然收敛。
            for (int movingSide = 0; movingSide < 2; ++movingSide) {
                auto sequenceQ = reference;
                auto sequenceSeeds = seeds;
                std::array<float, 3> sequenceWaist{};
                WaistSelectionHistory sequenceHistory;
                wholeBody.solveWithThetaSampling(geometryContinuity(sequenceQ[0], sequenceQ[1]), sequenceQ[0], sequenceQ[1],
                    targets[0], targets[1], true, true, 0.0f, 0.0f, 0.0f,
                    sequenceSeeds[0], sequenceSeeds[1], kCommitThetaStep);
                bool waistResponded = false;
                bool hadInexactTarget = false;
                for (int cycle = 0; cycle < 112; ++cycle) {
                    sequenceHistory.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
                        std::chrono::milliseconds(cycle * 20), 0.2);
                    auto sequenceTargets = targets;
                    if (cycle < 12) sequenceTargets[movingSide](0, 3) += 0.25f;
                    wholeBody.solveWithWaistSampling(geometryContinuity(sequenceQ[0], sequenceQ[1]), sequenceQ[0], sequenceQ[1],
                        sequenceTargets[0], sequenceTargets[1], true, true,
                        sequenceWaist[2], sequenceWaist[1], sequenceWaist[0],
                        sequenceSeeds[0], sequenceSeeds[1], kCommitThetaStep,
                        result, &enabled, &sequenceHistory, 0.0f, &attraction);
                    const std::array<float, 3> next{result.waist1, result.waist2, result.waist3};
                    sequenceHistory.recordPublished(sequenceWaist, next, result, false);
                    sequenceWaist = next;
                    if (cycle < 12 && result.waistMoved) waistResponded = true;
                    if (cycle < 12 && !result.exact) hadInexactTarget = true;
                    passed = expect(result.solved && sequenceQ[0].allFinite() &&
                                    sequenceQ[1].allFinite() && sequenceWaist[2] == 0.0f,
                        "single moving-hand sequence must retain finite commands and roll gate") && passed;
                    if (cycle >= 12 && result.exact && result.zeroCost <= kZeroTolerance) break;
                }
                std::fprintf(stderr, "[INFO] rotation single moving hand=%d responded=%d final=(%.6f,%.6f) error=%.8f\n",
                    movingSide, waistResponded, sequenceWaist[0], sequenceWaist[1],
                    residual(sequenceQ, sequenceWaist));
                if (!result.exact || result.zeroCost > kZeroTolerance) {
                    std::fprintf(stderr, "[INFO] sequence stalled seed=(%.9g,%.9g) exact=%d centerExact=%d deficit=%.9g samples=%d budget=%d\n",
                        sequenceSeeds[0], sequenceSeeds[1], result.exact, result.centerExact,
                        result.centerReachDeficit, result.evaluatedSamples, result.budgetExhausted);
                }
                passed = expect(waistResponded && hadInexactTarget && result.exact && result.zeroCost <= kZeroTolerance &&
                                residual(sequenceQ, sequenceWaist) < 1e-4f,
                    "each hand must recover and return without changing the opposite hand target") && passed;
            }

            passed = checkRotationFormalRecoveryRollback(wholeBody, targets, reference, center) && passed;
        }

        // 没有候选预算时必须与相同输入快照的正式中心求解一致；不能先试错再
        // 携带某候选写过的关节/seed 回退，或把几何候选直接当成已验证解发布。
        auto noBudgetConfig = YAML::Clone(config);
        noBudgetConfig["solver_params"]["solver_params"]["waist_ik"]
            ["max_samples_per_cycle"] = 0;
        WholeBodyKinematic noBudget(noBudgetConfig);
        auto expectedQ = reference;
        auto expectedSeeds = seeds;
        noBudget.solveWithThetaSampling(geometryContinuity(expectedQ[0], expectedQ[1]), expectedQ[0], expectedQ[1], targets[0], targets[1],
            true, true, center[0], center[1], center[2], expectedSeeds[0], expectedSeeds[1],
            kCommitThetaStep);
        q = reference;
        theta = seeds;
        noBudget.solveWithWaistSampling(geometryContinuity(q[0], q[1]), q[0], q[1], targets[0], targets[1], true, true,
            center[2], center[1], center[0], theta[0], theta[1], kCommitThetaStep,
            result, &enabled, &history, 0.0f, &attraction);
        passed = expect(!result.waistMoved && result.waist1 == center[0] &&
                        result.waist2 == center[1] && result.waist3 == center[2] &&
                        theta == expectedSeeds &&
                        (q[0] - expectedQ[0]).cwiseAbs().maxCoeff() == 0.0f &&
                        (q[1] - expectedQ[1]).cwiseAbs().maxCoeff() == 0.0f,
            "zero budget must preserve formal center commands and seeds without candidate contamination") && passed;
    }
    return passed;
}

}  // namespace

int main(int argc, char** argv)
{
    bool passed = true;
    if (argc == 2 && std::string(argv[1]) == "--waist-command-limits") {
        for (const char* version : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2", "MZ2603_V1.0"}) {
            passed = checkWaistCommandLimits(version) && passed;
            passed = checkWaistLimitValidation(version) && passed;
            if (std::string(version) != "MZ2603_V1.0") {
                passed = checkAttractionCommandLimits(version) && passed;
            }
        }
        return passed ? 0 : 1;
    }
    // 独立入口允许保留用户本地初始化/gate 配置，聚焦配置目标到实际求解的回归。
    if (argc == 2 && std::string(argv[1]) == "--attraction-command-space") {
        for (const char* version : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
            for (float pitch : {-0.31f, 0.31f}) {
                passed = checkIndependentWaistAttractionTargets(version, pitch) && passed;
            }
            passed = checkAttractionCommandLimits(version) && passed;
        }
        return passed ? 0 : 1;
    }
    passed = checkRotationBagClampedRecovery() && passed;
    passed = checkRotationAsymmetricSlotLimits() && passed;
    passed = checkRotationSmoothAttractionAndHistory() && passed;
    passed = checkRotationAttractionGatesAndWeights() && passed;
    passed = checkRotationSmoothRecovery() && passed;
    passed = checkRotationNonfiniteSlotParameters() && passed;
    passed = checkRotationProductionAndTargetValidation() && passed;
    passed = checkAnalyticDeficitMatchesSolverFlag() && passed;
    for (const char* version : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2", "MZ2603_V1.0"}) {
        passed = checkWaistCommandLimits(version) && passed;
        passed = checkWaistLimitValidation(version) && passed;
    }
    passed = checkLiftAttractsToResetHeight() && passed;
    passed = checkLiftResetAttractionBoundaries() && passed;
    for (const char* version : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
        std::fprintf(stderr, "[INFO] attraction regression model=%s\n", version);
        passed = checkIndependentWaistAttractionTargets(version) && passed;
        passed = checkAttractionCommandLimits(version) && passed;
        passed = checkAttractionTargetConfiguration(version) && passed;
        passed = checkExplicitAttractionGatesAndWeights(version) && passed;
    }
    passed = checkSwitchDefaults() && passed;
    passed = checkWaist1ModeConfiguration() && passed;
    passed = checkLiftExactCenterStillAttractsTowardZero() && passed;
    passed = checkLiftHeightHasNoZeroAttraction() && passed;
    passed = checkLiftHeightGateControlsThirdDegreeOfFreedom() && passed;
    passed = checkFastPathHoldsAtZero() && passed;
    passed = checkRollHoldsCenterWhenSamplingDisabled() && passed;
    passed = checkRollSamplingPermitsReturn() && passed;
    passed = checkBudgetCapLimitsProbes() && passed;
    passed = checkProbeMatchesFormalSolve() && passed;
    passed = checkSingleArmTargetIsHandled() && passed;
    passed = checkHeldArmCompensatesForWaistMotion() && passed;
    passed = checkReachClampedIsNotTreatedAsExact() && passed;
    passed = checkReachLimitedNeverPublishesNaN() && passed;
    passed = checkWaistReducesReachDeficitAcrossCycles() && passed;
    passed = checkDualArmDeficitUsesWorstArm() && passed;
    passed = checkSmoothHistoryLifecycle() && passed;
    passed = checkSmoothRequiresHistory() && passed;
    passed = checkSmoothSmallTargetNoise() && passed;
    passed = checkSmoothDeficitStillMakesProgress() && passed;
    passed = checkSmoothParametersFailClosed() && passed;
    passed = checkBagRecoveryAndMonotoneReturn() && passed;
    passed = checkSmoothNearZeroSamplesAndGates() && passed;
    passed = checkSmoothSlowReachReturnAndReverseSequence() && passed;
    passed = checkSmoothSlowReachReturnAndReverseSequence(0.0005f, true) && passed;
    passed = checkSmoothSlowReachReturnAndReverseSequence(0.0015f, true) && passed;
    return passed ? 0 : 1;
}
