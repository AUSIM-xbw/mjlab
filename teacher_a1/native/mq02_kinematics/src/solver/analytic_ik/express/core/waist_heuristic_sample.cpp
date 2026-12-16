// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#include "waist_heuristic_sample.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ik::express_core {
namespace whole_body {

namespace {

constexpr float kManipulabilityScoreEpsilon = 1e-4f;

float finiteOrInfinity(float value)
{
    return std::isfinite(value) ? value : std::numeric_limits<float>::infinity();
}

float manipulabilityPenalty(float score)
{
    if (!std::isfinite(score) || score <= 0.0f) {
        return std::numeric_limits<float>::infinity();
    }
    return 1.0f / (score + kManipulabilityScoreEpsilon);
}

}  // namespace

void WaistTargetDynamicConfig::validate() const
{
    if (!std::isfinite(near_distance) || !std::isfinite(far_distance) ||
        !std::isfinite(min_weight) || !std::isfinite(max_weight) ||
        near_distance < 0 || far_distance <= near_distance ||
        min_weight < 0 || max_weight < min_weight)
        throw std::invalid_argument("waist_target_dynamic requires finite 0 <= near < far and 0 <= min_weight <= max_weight");
}

float WaistTargetDynamicConfig::weight(float distance, float fallback) const
{
    if (!enabled) return fallback;
    if (!std::isfinite(distance) || distance < 0)
        return std::numeric_limits<float>::infinity();
    const float u = std::clamp((distance-near_distance)/(far_distance-near_distance), 0.f, 1.f);
    return min_weight + (max_weight-min_weight)*(1.f-u*u*(3.f-2.f*u));
}

bool WaistHeuristicCandidate::usable() const
{
    return left_success && right_success && std::isfinite(cost);
}

bool WaistHeuristicCandidate::exact() const
{
    return usable() && left_exact && right_exact;
}

WaistHeuristicSampler::WaistHeuristicSampler(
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
    bool rotationWaist, const WaistMotionConfig& motionConfig,
    const std::optional<WaistMotionState>& motion)
    : baseXAxis_(baseXAxis),
      baseYAxis_(baseYAxis),
      baseYawAxis_(baseYawAxis),
      heightAxis_(heightAxis),
      pitchAxis_(pitchAxis),
      yawAxis_(yawAxis),
      weights_(weights),
      targets_(targets),
      maxSamples_(std::max(1, maxSamples)),
      currentState_(currentState),
      rotationWaist_(rotationWaist),
      queue_(
          baseXAxis,
          baseYAxis,
          baseYawAxis,
          heightAxis,
          pitchAxis,
          yawAxis,
          currentState.waist.base_x,
          currentState.waist.base_y,
          currentState.waist.base_yaw,
          currentState.waist.height,
          currentState.waist.pitch,
          currentState.waist.yaw), motionConfig_(motionConfig), motion_(motion)
{
    motionConfig_.validate();
    if (!motionConfig_.enabled) motion_.reset();
    if (motion_) {
        if (!motion_->velocity.allFinite() || !std::isfinite(motion_->dt) ||
            !std::isfinite(motion_->previous_dt) || motion_->dt < motionConfig_.min_dt ||
            motion_->dt > motionConfig_.reset_gap || motion_->previous_dt < motionConfig_.min_dt ||
            motion_->previous_dt > motionConfig_.reset_gap)
            throw std::invalid_argument("invalid waist motion state");
        // Reserve at least 40% of the existing total budget for exploration.
        const int local=std::min(motionConfig_.local_samples,int(maxSamples_*.6f));
        preferred_=waistMotionCandidates(currentState_.waist,{heightAxis_,pitchAxis_,yawAxis_},
            *motion_,motionConfig_,rotationWaist_,local);
    }
    for (float weight : {weights_.position_error, weights_.orientation_error, weights_.base_delta,
                         weights_.waist_delta, weights_.waist_target, weights_.waist_yaw_target_scale,
                         weights_.manipulability,
                         weights_.arm_delta, weights_.base_invert,
                         weights_.left_theta_target, weights_.right_theta_target,
                         weights_.left_theta_delta, weights_.right_theta_delta}) {
        if (!std::isfinite(weight) || weight < 0.0f)
            throw std::invalid_argument("candidate weights must be finite and nonnegative");
    }
    if (weights_.waist_yaw_target_weight &&
        (!std::isfinite(*weights_.waist_yaw_target_weight) || *weights_.waist_yaw_target_weight < 0.0f))
        throw std::invalid_argument("waist_yaw_target_weight must be finite and nonnegative");
    if (!std::isfinite(targets_.left_theta) || !std::isfinite(targets_.right_theta))
        throw std::invalid_argument("theta targets must be finite");
    for (float weight : weights_.arm_joint_delta)
        if (!std::isfinite(weight) || weight < 0.0f)
            throw std::invalid_argument("arm joint delta weights must be finite and nonnegative");
}

bool WaistHeuristicSampler::nextSample(WaistSample& sample)
{
    if (evaluatedSamples_ >= maxSamples_) {
        return false;
    }
    if (preferredIndex_<preferred_.size()) sample=preferred_[preferredIndex_++];
    else {
        bool unique=false;
        while (queue_.next(sample)) {
            unique=std::none_of(visited_.begin(),visited_.end(),[&](const WaistSample& s) {
                return std::fabs(sample.base_x-s.base_x)<1e-5f && std::fabs(sample.base_y-s.base_y)<1e-5f &&
                    std::fabs(sample.base_yaw-s.base_yaw)<1e-5f &&
                    (waistPosition(sample)-waistPosition(s)).cwiseAbs().maxCoeff()<1e-5f;
            });
            if(unique)break;
        }
        if(!unique)return false;
    }
    if(motion_)visited_.push_back(sample);
    ++evaluatedSamples_;
    return true;
}

void WaistHeuristicSampler::recordResult(const WaistHeuristicRecordInput& result)
{
    recordScoredResult(result, scoreCandidate(result));
}

void WaistHeuristicSampler::recordScoredResult(const WaistHeuristicRecordInput& result, float cost,
                                             bool generateResidualCandidates)
{
    candidates_.push_back(makeCandidate(result, cost));
    if (generateResidualCandidates && result.has_residual) {
        queue_.addResidualCandidates(result.sample, result.position_error_body,
            result.orientation_error_body, result.residual_score, rotationWaist_);
    }
}

WaistHeuristicCandidate WaistHeuristicSampler::makeCandidate(
    const WaistHeuristicRecordInput& result, float cost) const
{
    WaistHeuristicCandidate candidate;
    candidate.sample = result.sample;
    candidate.left_success = result.left_success;
    candidate.right_success = result.right_success;
    candidate.left_exact = result.left_exact;
    candidate.right_exact = result.right_exact;
    candidate.left_theta = result.left_theta;
    candidate.right_theta = result.right_theta;
    candidate.left_joint_cmd = result.left_joint_cmd;
    candidate.right_joint_cmd = result.right_joint_cmd;
    candidate.ep = finiteOrInfinity(result.ep);
    candidate.eo = finiteOrInfinity(result.eo);
    candidate.manipulability_score = result.manipulability_score;
    candidate.cost = cost;
    candidate.arm_delta = armDelta(result);
    candidate.weighted_arm_delta = weightedArmDelta(result);
    return candidate;
}

const WaistHeuristicCandidate* WaistHeuristicSampler::bestExact() const
{
    return bestMatching(true);
}

const WaistHeuristicCandidate* WaistHeuristicSampler::bestApproximate() const
{
    return bestMatching(false);
}

const WaistHeuristicCandidate* WaistHeuristicSampler::bestSelectable() const
{
    const WaistHeuristicCandidate* best = nullptr;
    for (const auto& candidate : candidates_) {
        if (candidate.usable() && (!best || candidate.cost < best->cost)) best = &candidate;
    }
    return best;
}

int WaistHeuristicSampler::exactCandidateCount() const
{
    return static_cast<int>(std::count_if(
        candidates_.begin(), candidates_.end(),
        [](const WaistHeuristicCandidate& candidate) { return candidate.exact(); }));
}

int WaistHeuristicSampler::approximateCandidateCount() const
{
    return static_cast<int>(std::count_if(
        candidates_.begin(), candidates_.end(),
        [](const WaistHeuristicCandidate& candidate) {
            return candidate.usable() && !candidate.exact();
        }));
}

float WaistHeuristicSampler::armDelta(const WaistHeuristicRecordInput& result) const
{
    float squared = 0.0f;
    const Eigen::VectorXf* values[] = {&result.left_joint_cmd, &result.right_joint_cmd};
    const Eigen::VectorXf* reference[] = {&currentState_.left_joint_cmd, &currentState_.right_joint_cmd};
    const bool enabled[] = {result.left_enabled, result.right_enabled};
    for (int side = 0; side < 2; ++side) {
        if (!enabled[side]) continue;
        if (values[side]->size() != reference[side]->size() || !values[side]->allFinite() || !reference[side]->allFinite())
            return std::numeric_limits<float>::infinity();
        squared += (*values[side] - *reference[side]).squaredNorm();
    }
    return std::sqrt(squared);
}

float WaistHeuristicSampler::weightedArmDelta(const WaistHeuristicRecordInput& result) const
{
    // Preserve the original floating-point reduction for default model weights.
    if (std::all_of(weights_.arm_joint_delta.begin(),weights_.arm_joint_delta.end(),
                    [](float w){return w==1.0f;})) return armDelta(result);
    const Eigen::Map<const Eigen::Matrix<float,7,1>> scales(weights_.arm_joint_delta.data());
    const Eigen::VectorXf* values[] = {&result.left_joint_cmd,&result.right_joint_cmd};
    const Eigen::VectorXf* reference[] = {&currentState_.left_joint_cmd,&currentState_.right_joint_cmd};
    const bool enabled[] = {result.left_enabled,result.right_enabled};
    float squared=0.0f;
    for (int side=0;side<2;++side) {
        if (!enabled[side]) continue;
        if (values[side]->size()!=7 || reference[side]->size()!=7 ||
            !values[side]->allFinite() || !reference[side]->allFinite())
            return std::numeric_limits<float>::infinity();
        // Physical limited joints do not wrap through +/-pi.
        const Eigen::Matrix<float,7,1> delta=(*values[side]-*reference[side]).cwiseProduct(scales);
        squared+=delta.squaredNorm();
    }
    return std::sqrt(squared);
}

float WaistHeuristicSampler::scoreCandidate(
    const WaistHeuristicRecordInput& result,
    const std::function<float()>& evaluateManipulability,
    float incumbent, float* evaluatedManipulability) const
{
    return scoreCandidate(result, prepareBodyScore(result.sample, result.base_invert_penalty),
        evaluateManipulability, incumbent, evaluatedManipulability);
}

BodyScoreTerms WaistHeuristicSampler::prepareBodyScore(
    const WaistSample& sample, float baseInvertPenalty) const
{
    const float baseDelta =
        normalizedAbsDelta(sample.base_x, currentState_.waist.base_x, baseXAxis_) +
        normalizedAbsDelta(sample.base_y, currentState_.waist.base_y, baseYAxis_) +
        normalizedAbsDelta(sample.base_yaw, currentState_.waist.base_yaw, baseYawAxis_);
    auto heightAxis=heightAxis_,pitchAxis=pitchAxis_,yawAxis=yawAxis_;
    if (motionConfig_.enabled) {
        heightAxis.search_step=pitchAxis.search_step=yawAxis.search_step=motionConfig_.position_cost_scale;
    }
    const float waistDelta =
        normalizedAbsDelta(sample.height, currentState_.waist.height, heightAxis) +
        normalizedAbsDelta(sample.pitch, currentState_.waist.pitch, pitchAxis) +
        normalizedAbsDelta(sample.yaw, currentState_.waist.yaw, yawAxis);
    const float waistTarget =
        (rotationWaist_ ? weights_.waist_yaw_target_scale : 1.0f) *
            normalizedAbsDelta(sample.height, targets_.waist_height, heightAxis) +
        normalizedAbsDelta(sample.pitch, targets_.waist_pitch, pitchAxis) +
        (rotationWaist_ ? 1.0f : weights_.waist_yaw_target_scale) *
            normalizedAbsDelta(sample.yaw, targets_.waist_yaw, yawAxis);
    float targetCost = weights_.waist_target * waistTarget;
    if (weights_.waist_yaw_target_weight) {
        const float height = normalizedAbsDelta(sample.height, targets_.waist_height, heightAxis);
        const float pitch = normalizedAbsDelta(sample.pitch, targets_.waist_pitch, pitchAxis);
        const float yaw = normalizedAbsDelta(sample.yaw, targets_.waist_yaw, yawAxis);
        targetCost = weights_.waist_target * (pitch + (rotationWaist_ ? yaw : height)) +
            weights_.yawTargetWeight() * (rotationWaist_ ? height : yaw);
    }
    BodyScoreTerms terms{weights_.base_delta * baseDelta, weights_.waist_delta * waistDelta,
        targetCost,
        weights_.enable_base_invert ? weights_.base_invert * baseInvertPenalty : 0.0f,0.f,{}};
    if (motion_) terms.waist_acceleration=waistAccelerationCost(sample,currentState_.waist,*motion_,
        motionConfig_,rotationWaist_,{heightAxis_,pitchAxis_,yawAxis_},&terms.pitch_return);
    return terms;
}

float WaistHeuristicSampler::thetaTargetCost(const WaistHeuristicRecordInput& result) const
{
    float cost = 0.0f;
    const bool enabled[] = {result.left_enabled,result.right_enabled};
    const float weights[] = {weights_.left_theta_target,weights_.right_theta_target};
    const float theta[] = {result.left_theta,result.right_theta};
    const float targets[] = {targets_.left_theta,targets_.right_theta};
    constexpr float twoPi = 6.28318530717958647692f;
    for (int side=0;side<2;++side) {
        if (!enabled[side] || weights[side] == 0.0f) continue;
        if (!std::isfinite(theta[side])) return std::numeric_limits<float>::infinity();
        cost += weights[side] * std::fabs(std::remainder(theta[side]-targets[side],twoPi));
    }
    return cost;
}

float WaistHeuristicSampler::thetaDeltaCost(const WaistHeuristicRecordInput& result) const
{
    float cost=0.0f;
    const bool enabled[]={result.left_enabled,result.right_enabled};
    const float weights[]={weights_.left_theta_delta,weights_.right_theta_delta};
    const float theta[]={result.left_theta,result.right_theta};
    const float previous[]={currentState_.left_theta,currentState_.right_theta};
    constexpr float twoPi=6.28318530717958647692f;
    for(int side=0;side<2;++side) {
        if(!enabled[side] || weights[side]==0.0f)continue;
        if(!std::isfinite(theta[side]) || !std::isfinite(previous[side]))
            return std::numeric_limits<float>::infinity();
        cost+=weights[side]*std::fabs(std::remainder(theta[side]-previous[side],twoPi));
    }
    return cost;
}

ArmScoreTerms WaistHeuristicSampler::prepareArmScore(
    int side,const Eigen::VectorXf& joints,float theta,bool enabled) const
{
    ArmScoreTerms terms;
    if(!enabled) return terms;
    const auto& reference=side==0?currentState_.left_joint_cmd:currentState_.right_joint_cmd;
    if(joints.size()!=reference.size() || !joints.allFinite() || !reference.allFinite()) {
        terms.weighted_delta_squared=std::numeric_limits<float>::infinity();return terms;
    }
    if(std::all_of(weights_.arm_joint_delta.begin(),weights_.arm_joint_delta.end(),[](float w){return w==1.f;})) {
        terms.weighted_delta_squared=(joints-reference).squaredNorm();
    } else {
        if(joints.size()!=7){terms.weighted_delta_squared=std::numeric_limits<float>::infinity();return terms;}
        const Eigen::Map<const Eigen::Matrix<float,7,1>> scales(weights_.arm_joint_delta.data());
        const Eigen::Matrix<float,7,1> delta=(joints-reference).cwiseProduct(scales);
        terms.weighted_delta_squared=delta.squaredNorm();
    }
    const float targetWeight=side==0?weights_.left_theta_target:weights_.right_theta_target;
    const float deltaWeight=side==0?weights_.left_theta_delta:weights_.right_theta_delta;
    constexpr float twoPi=6.28318530717958647692f;
    if(targetWeight>0) terms.theta_target=targetWeight*std::fabs(std::remainder(theta-
        (side==0?targets_.left_theta:targets_.right_theta),twoPi));
    if(deltaWeight>0) terms.theta_delta=deltaWeight*std::fabs(std::remainder(theta-
        (side==0?currentState_.left_theta:currentState_.right_theta),twoPi));
    return terms;
}

float WaistHeuristicSampler::scoreCandidate(
    const WaistHeuristicRecordInput& result, const BodyScoreTerms& bodyTerms,
    const std::function<float()>& evaluateManipulability,
    float incumbent, float* evaluatedManipulability) const
{
    const std::array<ArmScoreTerms,2> arms={
        prepareArmScore(0,result.left_joint_cmd,result.left_theta,result.left_enabled),
        prepareArmScore(1,result.right_joint_cmd,result.right_theta,result.right_enabled)};
    return scoreCandidateWithPreparedArms(result,bodyTerms,arms,evaluateManipulability,incumbent,evaluatedManipulability);
}

float WaistHeuristicSampler::scoreCandidateLowerBound(
    const WaistHeuristicRecordInput& result,const BodyScoreTerms& bodyTerms,
    const std::array<ArmScoreTerms,2>& arms) const
{
    if (!result.left_success || !result.right_success) {
        return std::numeric_limits<float>::infinity();
    }
    const float ep = finiteOrInfinity(result.ep);
    const float eo = finiteOrInfinity(result.eo);
    if (!std::isfinite(ep) || !std::isfinite(eo)) {
        return std::numeric_limits<float>::infinity();
    }

    return weights_.position_error * ep +
           weights_.orientation_error * eo +
           bodyTerms.base_delta + bodyTerms.waist_delta + bodyTerms.waist_target +
           bodyTerms.base_invert + bodyTerms.waist_acceleration + bodyTerms.pitch_return.speed_cost + weights_.arm_delta * std::sqrt(arms[0].weighted_delta_squared+arms[1].weighted_delta_squared) +
           (arms[0].theta_target+arms[1].theta_target) + (arms[0].theta_delta+arms[1].theta_delta);
}

float WaistHeuristicSampler::scoreCandidateWithPreparedArms(
    const WaistHeuristicRecordInput& result,const BodyScoreTerms& bodyTerms,
    const std::array<ArmScoreTerms,2>& arms,const std::function<float()>& evaluateManipulability,
    float incumbent,float* evaluatedManipulability) const
{
    const float lowerBound=scoreCandidateLowerBound(result,bodyTerms,arms);
    // All weights and penalties are nonnegative. This is a bound of this same
    // objective, not an additional ranking policy. Equality cannot replace the
    // earlier candidate under the stable, strictly-lower-cost tie rule.
    if (!std::isfinite(lowerBound) || lowerBound >= incumbent)
        return std::numeric_limits<float>::infinity();
    float manipulabilityCost = 0.0f;
    if (weights_.manipulability > 0.0f) {
        const float score = evaluateManipulability ? evaluateManipulability() : result.manipulability_score;
        if (evaluatedManipulability) *evaluatedManipulability = score;
        const float penalty = manipulabilityPenalty(score);
        if (!std::isfinite(penalty)) return std::numeric_limits<float>::infinity();
        manipulabilityCost = weights_.manipulability * penalty;
    }
    return lowerBound + manipulabilityCost;
}

float WaistHeuristicSampler::normalizedAbsDelta(
    float value,
    float reference,
    const WaistSamplingAxis& axis) const
{
    const float step = std::fabs(axis.search_step);
    if (step <= 0.0f) {
        return std::fabs(value - reference);
    }
    return std::fabs(value - reference) / step;
}

const WaistHeuristicCandidate* WaistHeuristicSampler::bestMatching(bool requireExact) const
{
    const WaistHeuristicCandidate* best = nullptr;
    for (const WaistHeuristicCandidate& candidate : candidates_) {
        if (!candidate.usable()) {
            continue;
        }

        if (requireExact) {
            if (!candidate.exact()) {
                continue;
            }
        } else if (candidate.exact()) {
            continue;
        }

        if (best == nullptr || candidate.cost < best->cost) {
            best = &candidate;
        }
    }
    return best;
}

}  // namespace whole_body
}  // namespace ik::express_core
