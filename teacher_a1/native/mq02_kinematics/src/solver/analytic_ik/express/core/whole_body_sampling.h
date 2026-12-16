// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include "kinematic.h"
#include "waist_heuristic_sample.h"
#include <array>
#include <optional>

namespace ik::express_core {
namespace whole_body {

struct WholeBodySamplingInput {
    float height = 0.0f;
    float pitch = 0.0f;
    float yaw = 0.0f;
    std::array<Eigen::VectorXf, 2> joints;
    // Analytic control-point goals in the current base_link frame.
    std::array<Eigen::Matrix4f, 2> targets;
    std::array<float, 2> theta{};
    std::array<bool, 2> enabled{true, true};
    // A runtime may add a held-arm FK goal for collision-safe waist motion.
    // Such synthetic goals must not become operator attraction targets or
    // count as a second operator-enabled hand for waist search gating.
    // When unset, enabled is also the operator hand mask.
    std::optional<std::array<bool, 2>> attraction_enabled;
    // Actual wrist positions in base_link from one fresh feedback FK snapshot.
    // Not candidate FK, previous commands, or TCP targets. Missing means unavailable.
    std::optional<std::array<Eigen::Vector3f, 2>> measured_wrist_positions;
    // Last relative chassis command, used by the production inversion penalty.
    std::optional<WaistMotionState> waist_motion;
    float previous_base_x = 0.0f;
    float previous_base_y = 0.0f;
};

struct WholeBodySamplingResult {
    bool config_valid = false;
    bool selected = false;
    // Original target-point distances to zero-waist shoulders; disabled sides
    // remain NaN (JSON null). One effective weight is shared by this solve.
    std::array<float, 2> waist_target_distances{
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    float effective_waist_target_weight = 0.0f;
    float effective_waist_yaw_target_weight = 0.0f;
    // Per-solve targets in Waist1/2/3 slot order; never mutate YAML targets.
    WaistHeuristicTargets effective_waist_targets;
    bool waist_yaw_target_from_midpoint = false;
    float waist_acceleration_cost = 0.0f;
    PitchReturnScore pitch_return;
    float waist_delta_cost = 0.0f;
    float waist_target_cost = 0.0f;
    int evaluated_samples = 0;
    int max_samples = 0;
    // Per-body best candidates before the final cross-arm collision filter.
    int exact_candidates = 0;
    int approximate_candidates = 0;
    // Pairs whose exact non-manipulability score was evaluated lazily.
    int evaluated_theta_pairs = 0;
    int collision_rejections = 0;
    int target_pushout_attempts = 0;
    int target_pushout_successes = 0;
    int arm_pair_collision_checks = 0;
    int arm_pair_collision_rejections = 0;
    int manipulability_evaluations = 0;
    // Cartesian combinations surviving both independent arm-vs-body filters.
    std::size_t available_theta_pairs = 0;
    WaistHeuristicCandidate candidate;
    WholeBodyIkSamplingDiagnostic diagnostic;
    std::array<WaistSamplingAxis, 6> axes;
};

// Shared production outer search: relative chassis x/y/yaw, bounded waist
// height/pitch/yaw, per-candidate theta search, residual guidance and scoring.
// parallel_waist_sampling parallelizes only the independent motion-history
// prefix. Total budget and ordered residual-guided serial tail are unchanged.
// With exactly one operator-enabled hand, only waist pitch may be searched;
// the other waist slots stay at the input reference. Chassis config is unchanged.
// Optional body_observer may copy visited samples; it must not mutate/reenter the solver.
WholeBodySamplingResult solveWholeBodySampling(
    WholeBodyKinematic& model, const WholeBodySamplingInput& input,
    float theta_step = 0.05f,
    const std::function<void(const WaistSample&)>& body_observer = {});

// Fixed-body compatibility entry point, using the identical complete-candidate
// objective as the outer body search.
WholeBodySamplingResult solveThetaSamplingAtBody(
    WholeBodyKinematic& model, const WholeBodySamplingInput& input,
    const WaistSample& sample, float theta_step = 0.05f);

}  // namespace whole_body
}  // namespace ik::express_core
