#ifndef MQ02_KINEMATIC_SOLVER_PARAMS_H
#define MQ02_KINEMATIC_SOLVER_PARAMS_H

// Per-model parameters. Continuous and Skeleton strategies read their owning
// model configuration; constructing another model must not change these values.
#include "common/robot_model/global_params.h"
#include <cmath>


// 操作员被动腰部 IK 的采样参数，对应 solver_params.waist_ik。
// 两款腰型共用逐槽位参数及联合指令平滑选解，旧非槽位配置拒绝启用。
struct WaistIkParams {
    bool enable = false;
    float sampleRange = 0.04f;
    float sampleStep = 0.02f;
    int maxSamplesPerCycle = 6;
    float zeroTolerance = 0.01f;
    float zeroImproveEpsilon = 0.005f;
    // 独立采样范围/步长标识 Waist1/2/3 槽位配置，与腰型无关。
    // 逐关节采样许可由 general_config 的开关传入。
    bool useSlotConfig = false;
    std::array<float, SIZE_WAIST> sampleRangeWaist = {0.04f, 0.04f, 0.04f};
    std::array<float, SIZE_WAIST> sampleStepWaist = {0.02f, 0.02f, 0.02f};
    std::array<float, SIZE_WAIST> motionWeightWaist = {1.0f, 1.0f, 1.0f};
    std::array<float, SIZE_WAIST> zeroWeightWaist = {0.0f, 1.0f, 1.0f};
    float reachDeficitEquivalence = 0.0005f;
    int zeroReturnConfirmFrames = 3;
    double directionHistoryTimeoutSec = 0.20;
    double zeroReturnConfirmSec = 0.30;
    float smoothMeanWeight = 0.25f;
    float smoothDeltaWeight = 0.5f;
    float smoothReturnReward = 0.5f;
    float smoothReturnHysteresis = 0.05f;
    int smoothRefineSamples = 3;
    // Optional permission gate; disabled retains the original sampling path.
    bool returnGateEnabled = false;
    int retractWindowFrames = 8;
    float retractNoiseTolerance = 0.0005f;
    float retractMinDistance = 0.010f;
    int retractMaxWaitFrames = 50;
};

// Human2Robot 离线底盘/腰部搜索参数。这里的腰部名称按 lift 机型物理含义排列；
// rotation 机型的槽位语义不同，接口当前会拒绝该机型，避免静默交换错误。
struct ChassisWaistIkParams {
    float baseXRange = 0.15f;
    float baseXStep = 0.05f;
    float baseYRange = 0.10f;
    float baseYStep = 0.05f;
    float baseYawRange = 0.174532925f;
    float baseYawStep = 0.087266463f;
    float waistHeightRange = 0.04f;
    float waistHeightStep = 0.02f;
    bool waistPitchUsesAbsoluteRange = false;
    float waistPitchMin = 0.0f;
    float waistPitchMax = 0.523598776f;
    float waistPitchMinOffset = -0.523598776f;
    float waistPitchMaxOffset = 0.523598776f;
    float waistPitchStep = 0.087266463f;
    float waistYawRange = 0.174532925f;
    float waistYawStep = 0.087266463f;
    int maxGeometryCandidates = 512;
    int maxIkCandidates = 32;
    float baseTranslationWeight = 1.0f;
    float baseYawWeight = 0.2f;
    float waistHeightWeight = 1.0f;
    float waistPitchWeight = 0.2f;
    float waistYawWeight = 0.2f;
    float temporalSmoothingAlpha = 0.10f;
};


struct SolverParams {
    float recommendedLeftThetaMin = 0.0f;
    float recommendedLeftThetaMax = static_cast<float>(M_PI_2);
    float recommendedRightThetaMin = static_cast<float>(M_PI_2);
    float recommendedRightThetaMax = static_cast<float>(M_PI);
    // 近似解准入阈值：自由求解（retarget）用它决定裁剪解是否可接受。
    float approximateErrorThreshold = 0.2f;
    float jointDistanceTieBreakEpsilon = 0.03f;
    float shoulderJointWeight = 4.0f;
    WaistIkParams waistIk;
    ChassisWaistIkParams chassisWaistIk;
};



#endif  // MQ02_KINEMATIC_SOLVER_PARAMS_H
