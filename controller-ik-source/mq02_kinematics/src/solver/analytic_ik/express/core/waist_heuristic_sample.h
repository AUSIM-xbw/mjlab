// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include "waist_motion_sampling.h"
#include <Eigen/Core>
#include <cstddef>
#include <array>
#include <limits>
#include <optional>
#include <vector>
#include <functional>

namespace ik::express_core {
namespace whole_body {

struct WaistTargetDynamicConfig {
    bool enabled = false;
    float near_distance = 0.30f;
    float far_distance = 0.60f;
    float min_weight = 0.01f;
    float max_weight = 0.50f;

    void validate() const;
    float weight(float distance, float fallback) const;
};

struct WaistHeuristicWeights {
    float position_error = 100.0f;
    float orientation_error = 10.0f;
    float base_delta = 0.05f;
    float waist_delta = 0.05f;
    float waist_target = 0.01f;
    // Multiplier for the physical yaw attraction only; other axes keep 1x.
    float waist_yaw_target_scale = 1.0f;
    // Absolute physical-yaw attraction weight; when present, overrides the multiplier.
    std::optional<float> waist_yaw_target_weight;
    float yawTargetWeight() const {
        return waist_yaw_target_weight.value_or(waist_target * waist_yaw_target_scale);
    }
    float manipulability = 0.1f;
    float arm_delta = 1.0f;
    // Scale each physical joint delta before the combined two-arm L2 norm.
    std::array<float, 7> arm_joint_delta{1, 1, 1, 1, 1, 1, 1};
    float left_theta_target = 0.0f;
    float right_theta_target = 0.0f;
    float left_theta_delta = 0.0f;
    float right_theta_delta = 0.0f;

    // 底盘高频晃动惩罚（当前帧 base_x/y 与上一帧方向相反时惩罚）
    bool enable_base_invert = false;
    float base_invert = 1.0f;   // base_invert_weight
};

struct WaistHeuristicTargets {
    float waist_height = 0.0f;
    float waist_pitch = 0.0f;
    float waist_yaw = 0.0f;
    float left_theta = 0.0f;
    float right_theta = 3.14159265358979323846f;
};

struct WaistHeuristicState {
    WaistSample waist;
    Eigen::VectorXf left_joint_cmd;
    Eigen::VectorXf right_joint_cmd;
    float left_theta = 0.0f;
    float right_theta = 0.0f;
};

struct WaistHeuristicRecordInput {
    WaistSample sample;
    bool left_enabled = true;
    bool right_enabled = true;
    bool left_success = false;
    bool right_success = false;
    bool left_exact = false;
    bool right_exact = false;
    float left_theta = 0.0f;
    float right_theta = 0.0f;
    Eigen::VectorXf left_joint_cmd;
    Eigen::VectorXf right_joint_cmd;
    float ep = std::numeric_limits<float>::infinity();
    float eo = std::numeric_limits<float>::infinity();
    bool has_residual = false;
    Eigen::Vector3f position_error_body = Eigen::Vector3f::Zero();
    Eigen::Vector3f orientation_error_body = Eigen::Vector3f::Zero();
    float residual_score = std::numeric_limits<float>::infinity();
    float manipulability_score = std::numeric_limits<float>::quiet_NaN();
    float base_invert_penalty = 0.0f;   // 底盘反向惩罚原始量（未加权）
};

struct WaistHeuristicCandidate {
    WaistSample sample;
    bool left_success = false;
    bool right_success = false;
    bool left_exact = false;
    bool right_exact = false;
    float left_theta = 0.0f;
    float right_theta = 0.0f;
    Eigen::VectorXf left_joint_cmd;
    Eigen::VectorXf right_joint_cmd;
    float ep = std::numeric_limits<float>::infinity();
    float eo = std::numeric_limits<float>::infinity();
    float manipulability_score = std::numeric_limits<float>::quiet_NaN();
    float cost = std::numeric_limits<float>::infinity();
    float arm_delta = 0.0f;
    float weighted_arm_delta = 0.0f;

    bool usable() const;
    bool exact() const;
};

// Weighted terms constant across all theta rounds of one body sample. Keep
// components separate to preserve the original floating-point addition order.
struct BodyScoreTerms {
    float base_delta = 0.0f;
    float waist_delta = 0.0f;
    float waist_target = 0.0f;
    float base_invert = 0.0f;
    float waist_acceleration = 0.0f;
    PitchReturnScore pitch_return;
};

struct ArmScoreTerms {
    float weighted_delta_squared = 0.0f;
    float theta_target = 0.0f;
    float theta_delta = 0.0f;
};

class WaistHeuristicSampler {
public:
    WaistHeuristicSampler(
        const WaistSamplingAxis& baseXAxis,
        const WaistSamplingAxis& baseYAxis,
        const WaistSamplingAxis& baseYawAxis,
        const WaistSamplingAxis& heightAxis,
        const WaistSamplingAxis& pitchAxis,
        const WaistSamplingAxis& yawAxis,
        const WaistHeuristicWeights& weights,
        const WaistHeuristicTargets& targets,
        int maxSamples,
        const WaistHeuristicState& currentState,
        bool rotationWaist = false,
        const WaistMotionConfig& motionConfig = {},
        const std::optional<WaistMotionState>& motion = {});

    bool nextSample(WaistSample& sample);
    // Consume only the precomputed motion-history prefix. Never advance the
    // residual-dependent queue when this prefix is exhausted.
    bool nextIndependentSample(WaistSample& sample) {
        return preferredIndex_ < preferred_.size() && nextSample(sample);
    }
    void recordResult(const WaistHeuristicRecordInput& result);
    // Used to score every complete theta pair with the same full objective.
    float scoreCandidate(
        const WaistHeuristicRecordInput& result,
        const std::function<float()>& evaluateManipulability = {},
        float incumbent = std::numeric_limits<float>::infinity(),
        float* evaluatedManipulability = nullptr) const;
    BodyScoreTerms prepareBodyScore(const WaistSample& sample, float baseInvertPenalty = 0.0f) const;
    ArmScoreTerms prepareArmScore(int side, const Eigen::VectorXf& joints, float theta, bool enabled) const;
    float scoreCandidateLowerBound(const WaistHeuristicRecordInput& result,
        const BodyScoreTerms& bodyTerms, const std::array<ArmScoreTerms, 2>& arms) const;
    float scoreCandidateWithPreparedArms(
        const WaistHeuristicRecordInput& result, const BodyScoreTerms& bodyTerms,
        const std::array<ArmScoreTerms, 2>& arms,
        const std::function<float()>& evaluateManipulability = {},
        float incumbent = std::numeric_limits<float>::infinity(),
        float* evaluatedManipulability = nullptr) const;
    float scoreCandidate(
        const WaistHeuristicRecordInput& result, const BodyScoreTerms& bodyTerms,
        const std::function<float()>& evaluateManipulability = {},
        float incumbent = std::numeric_limits<float>::infinity(),
        float* evaluatedManipulability = nullptr) const;
    void recordScoredResult(const WaistHeuristicRecordInput& result, float cost,
                            bool generateResidualCandidates = true);
    WaistHeuristicCandidate makeCandidate(const WaistHeuristicRecordInput& result, float cost) const;

    const WaistHeuristicCandidate* bestExact() const;
    const WaistHeuristicCandidate* bestApproximate() const;
    const WaistHeuristicCandidate* bestSelectable() const;

    int evaluatedSamples() const { return evaluatedSamples_; }
    int maxSamples() const { return maxSamples_; }
    int exactCandidateCount() const;
    int approximateCandidateCount() const;
    const std::vector<WaistHeuristicCandidate>& candidates() const { return candidates_; }

private:
    float armDelta(const WaistHeuristicRecordInput& result) const;
    float weightedArmDelta(const WaistHeuristicRecordInput& result) const;
    float thetaTargetCost(const WaistHeuristicRecordInput& result) const;
    float thetaDeltaCost(const WaistHeuristicRecordInput& result) const;
    float normalizedAbsDelta(float value, float reference, const WaistSamplingAxis& axis) const;
    const WaistHeuristicCandidate* bestMatching(bool requireExact) const;

    WaistSamplingAxis baseXAxis_;
    WaistSamplingAxis baseYAxis_;
    WaistSamplingAxis baseYawAxis_;
    WaistSamplingAxis heightAxis_;
    WaistSamplingAxis pitchAxis_;
    WaistSamplingAxis yawAxis_;
    WaistHeuristicWeights weights_;
    WaistHeuristicTargets targets_;
    int maxSamples_ = 1;
    int evaluatedSamples_ = 0;
    WaistHeuristicState currentState_;
    bool rotationWaist_ = false;
    WaistSamplingQueue queue_;
    WaistMotionConfig motionConfig_;
    std::optional<WaistMotionState> motion_;
    std::vector<WaistSample> preferred_, visited_;
    size_t preferredIndex_ = 0;
    std::vector<WaistHeuristicCandidate> candidates_;
};

}  // namespace whole_body
}  // namespace ik::express_core
