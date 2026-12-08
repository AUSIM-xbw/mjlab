// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#include "whole_body_sampling.h"
#include "whole_body_manipulability.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <tuple>

namespace ik::express_core {
namespace whole_body {
namespace {

// Order every feasible candidate by the same complete objective.
// The pair adds the coupled joint norm and whole-body manipulability to the score.
class BodyCandidateStream {
public:
    struct PairScore {
        float cost = std::numeric_limits<float>::infinity();
        std::size_t left = 0;
        std::size_t right = 0;
        float manipulability = std::numeric_limits<float>::quiet_NaN();
    };
    BodyCandidateStream(WholeBodyKinematic& model, const WholeBodySamplingInput& input,
        const WaistSample& sample, float step, const BodyScoreTerms& bodyTerms,
        const WaistHeuristicSampler& scorer, WholeBodySamplingResult& result, ArmThetaCandidateSet arms)
        : model_(model), input_(input), sample_(sample), step_(step), bodyTerms_(bodyTerms),
          scorer_(scorer), result_(result), weights_(model.pWaistKine->getWaistHeuristicWeights()),
          arms_(std::move(arms))
    {
        result_.collision_rejections += arms_.stats.collision_rejections;
        result_.target_pushout_attempts += arms_.stats.target_pushout_attempts;
        result_.target_pushout_successes += arms_.stats.target_pushout_successes;
        result_.available_theta_pairs += arms_.arms[0].size()*arms_.arms[1].size();
        const int active = int(input.enabled[0])+int(input.enabled[1]);
        if (!active || arms_.arms[0].empty() || arms_.arms[1].empty()) return;
        for (int side=0;side<2;++side) {
            caches_[side].resize(arms_.arms[side].size());
            for (std::size_t i=0;i<arms_.arms[side].size();++i) {
                const auto& arm=arms_.arms[side][i];auto& cache=caches_[side][i];
                cache.terms=scorer.prepareArmScore(side,arm.jointCmd,arm.theta,arm.enabled);
                // Each arm contributes its pose error divided by the enabled arm count.
                // sqrt(dl^2+dr^2) >= (dl+dr)/sqrt(active).
                const auto& error=arm.diagnostic.error;
                cache.bound=(double(weights_.position_error)*error.ep+double(weights_.orientation_error)*error.eo)/active+
                    double(weights_.arm_delta)*std::sqrt(double(cache.terms.weighted_delta_squared)/active)+
                    cache.terms.theta_target+cache.terms.theta_delta;
                if (std::isfinite(cache.bound)) order_[side].push_back(i);
            }
            std::stable_sort(order_[side].begin(),order_[side].end(),[&](auto a,auto b) {
                return caches_[side][a].bound<caches_[side][b].bound;
            });
        }
        if (order_[1].empty()) return;
        // One sorted row per left sample: no top-K truncation and no visited grid.
        for (std::size_t row=0;row<order_[0].size();++row) pushFrontier(row,0);
    }

    std::optional<PairScore> next()
    {
        while (!frontier_.empty() || !ready_.empty()) {
            if (!ready_.empty() && (frontier_.empty() || frontier_.top().bound>ready_.top().cost)) {
                const auto pair=ready_.top();ready_.pop();return pair;
            }
            const auto item=frontier_.top();frontier_.pop();
            PairScore pair{0,order_[0][item.row],order_[1][item.column]};
            const auto record=scoreRecordFor(pair);
            const std::array<ArmScoreTerms,2> terms={caches_[0][pair.left].terms,caches_[1][pair.right].terms};
            if (!item.exactLowerBound) {
                if (item.column+1<order_[1].size()) pushFrontier(item.row,item.column+1);
                ++result_.evaluated_theta_pairs;
                pair.cost=scorer_.scoreCandidateLowerBound(record,bodyTerms_,terms);
                if (std::isfinite(pair.cost)) {
                    if (weights_.manipulability==0) ready_.push(pair);
                    else frontier_.push({pair.cost,item.row,item.column,true});
                }
                continue;
            }
            // A tighter bound includes the exact combined error average and
            // joint norm. Only competitive pairs reach the expensive SVD.
            pair.cost=scorer_.scoreCandidateWithPreparedArms(record,bodyTerms_,terms,[&]() {
                ++result_.manipulability_evaluations;
                return computeWholeBodyManipulabilityFromJacobians(jacobian(0,pair.left),jacobian(1,pair.right),
                    input_.enabled[0],input_.enabled[1]);
            },std::numeric_limits<float>::infinity(),&pair.manipulability);
            if (std::isfinite(pair.cost)) ready_.push(pair);
        }
        return {};
    }

    WaistHeuristicRecordInput recordFor(const PairScore& score) const
    {
        auto record=scoreRecordFor(score);
        record.left_joint_cmd=arms_.arms[0][score.left].jointCmd;
        record.right_joint_cmd=arms_.arms[1][score.right].jointCmd;
        return record;
    }
    WholeBodyIkSamplingDiagnostic diagnosticFor(const PairScore& score) const
    {
        return model_.combineArmThetaDiagnostics(arms_.arms[0][score.left],arms_.arms[1][score.right],input_.theta,step_);
    }
    bool collisionFree(const PairScore& score) const
    {
        if (input_.enabled[0] && input_.enabled[1]) ++result_.arm_pair_collision_checks;
        return model_.armPairCollisionFree(arms_.arms[0][score.left],arms_.arms[1][score.right]);
    }
private:
    // Prepared-arm scoring consumes errors and cached terms, not joint vectors.
    // Only recordFor() materializes joints for the sampler/history or selection.
    WaistHeuristicRecordInput scoreRecordFor(const PairScore& score) const
    {
        const auto& left=arms_.arms[0][score.left];
        const auto& right=arms_.arms[1][score.right];
        const auto diagnostic=diagnosticFor(score);
        WaistHeuristicRecordInput record;
        record.sample=sample_;record.left_enabled=input_.enabled[0];record.right_enabled=input_.enabled[1];
        record.left_success=record.right_success=true;
        record.left_exact=left.exact;record.right_exact=right.exact;
        record.left_theta=left.theta;record.right_theta=right.theta;
        record.ep=diagnostic.error.ep;record.eo=diagnostic.error.eo;
        record.has_residual=diagnostic.has_residual;
        record.position_error_body=diagnostic.position_error_body;
        record.orientation_error_body=diagnostic.orientation_error_body;
        record.residual_score=score.cost;record.manipulability_score=score.manipulability;
        return record;
    }
    struct ArmCache { ArmScoreTerms terms; double bound=0; Eigen::MatrixXf jacobian; bool hasJacobian=false; };
    struct Frontier {
        double bound = std::numeric_limits<double>::infinity();
        std::size_t row = 0;
        std::size_t column = 0;
        bool exactLowerBound = false;
    };
    struct FrontierGreater {
        bool operator()(const Frontier& a,const Frontier& b) const {
            return std::tie(a.bound,a.row,a.column,a.exactLowerBound)>
                   std::tie(b.bound,b.row,b.column,b.exactLowerBound);
        }
    };
    struct ScoreGreater {
        bool operator()(const PairScore& a,const PairScore& b) const {
            return std::tie(a.cost,a.left,a.right)>std::tie(b.cost,b.left,b.right);
        }
    };
    void pushFrontier(std::size_t row,std::size_t column)
    {
        const double bound=caches_[0][order_[0][row]].bound+caches_[1][order_[1][column]].bound+
            double(bodyTerms_.base_delta)+bodyTerms_.waist_delta+bodyTerms_.waist_target+bodyTerms_.base_invert+bodyTerms_.waist_acceleration+bodyTerms_.pitch_return.speed_cost;
        // Conservative roundoff allowance for the float objective's reductions.
        const double safeBound=bound-64*std::numeric_limits<float>::epsilon()*(1+std::fabs(bound));
        frontier_.push({safeBound,row,column,false});
    }
    const Eigen::MatrixXf& jacobian(int side,std::size_t index)
    {
        auto& cache=caches_[side][index];
        if (!input_.enabled[side] || cache.hasJacobian) return cache.jacobian;
        WholeBodyManipulabilityInput m;
        m.sample=sample_;m.enable_left=side==0;m.enable_right=side==1;
        m.left_joint_cmd=side==0?arms_.arms[0][index].jointCmd:input_.joints[0];
        m.right_joint_cmd=side==1?arms_.arms[1][index].jointCmd:input_.joints[1];
        m.height_axis=result_.axes[3];m.pitch_axis=result_.axes[4];m.yaw_axis=result_.axes[5];
        cache.jacobian=computeWholeBodyTaskJacobian(*model_.pWaistKine,*model_.pLeftArmKine,*model_.pRightArmKine,m);
        cache.hasJacobian=true;return cache.jacobian;
    }
    WholeBodyKinematic& model_;
    const WholeBodySamplingInput& input_;
    WaistSample sample_;float step_;BodyScoreTerms bodyTerms_;
    const WaistHeuristicSampler& scorer_;WholeBodySamplingResult& result_;
    const WaistHeuristicWeights& weights_;
    ArmThetaCandidateSet arms_;
    std::array<std::vector<ArmCache>,2> caches_;
    std::array<std::vector<std::size_t>,2> order_;
    std::priority_queue<Frontier,std::vector<Frontier>,FrontierGreater> frontier_;
    std::priority_queue<PairScore,std::vector<PairScore>,ScoreGreater> ready_;
};


WholeBodySamplingResult solveSampling(
    WholeBodyKinematic& model, const WholeBodySamplingInput& input,
    float thetaStep, const WaistSample* fixedBody,
    const std::function<void(const WaistSample&)>& bodyObserver)
{
    WholeBodySamplingResult result;
    auto& waist = *model.pWaistKine;
    result.effective_waist_targets = waist.getWaistHeuristicTargets();
    result.axes = {
        makeRelativeWaistSamplingAxis(0.0f, waist.getBaseXSearchLowerBound(),
            waist.getBaseXSearchUpperBound(), waist.getBaseXSearchStep()),
        makeRelativeWaistSamplingAxis(0.0f, waist.getBaseYSearchLowerBound(),
            waist.getBaseYSearchUpperBound(), waist.getBaseYSearchStep()),
        makeRelativeWaistSamplingAxis(0.0f, waist.getBaseYawSearchLowerBound(),
            waist.getBaseYawSearchUpperBound(), waist.getBaseYawSearchStep()),
        makeBoundedRelativeWaistSamplingAxis(input.height, waist.getHeightLowerBound(),
            waist.getHeightUpperBound(), waist.getHeightSearchLowerBound(),
            waist.getHeightSearchUpperBound(), waist.getHeightSearchStep()),
        makeBoundedRelativeWaistSamplingAxis(input.pitch, waist.getPitchLowerBound(),
            waist.getPitchUpperBound(), waist.getPitchSearchLowerBound(),
            waist.getPitchSearchUpperBound(), waist.getPitchSearchStep()),
        makeBoundedRelativeWaistSamplingAxis(input.yaw, waist.getYawLowerBound(),
            waist.getYawUpperBound(), waist.getYawSearchLowerBound(),
            waist.getYawSearchUpperBound(), waist.getYawSearchStep())};
    result.max_samples = fixedBody ? 1 : waist.getMaxWaistSample();
    for (const auto& axis : result.axes) {
        if (!waistSamplingAxisValid(axis)) return result;
    }
    // Express may enable a synthetic held-arm FK goal for safe waist motion.
    // Use the original operator mask when present, rather than counting that
    // held goal as a second enabled hand. Narrow per-call bounds so both grid
    // samples and residual-guided samples keep non-pitch waist axes fixed.
    const auto operatorEnabled = input.attraction_enabled.value_or(input.enabled);
    if (!fixedBody && operatorEnabled[0] != operatorEnabled[1]) {
        result.axes[3] = makeBoundedRelativeWaistSamplingAxis(input.height,
            waist.getHeightLowerBound(), waist.getHeightUpperBound(),
            0.0f, 0.0f, waist.getHeightSearchStep());
        result.axes[5] = makeBoundedRelativeWaistSamplingAxis(input.yaw,
            waist.getYawLowerBound(), waist.getYawUpperBound(),
            0.0f, 0.0f, waist.getYawSearchStep());
        if (!waistSamplingAxisValid(result.axes[3]) ||
            !waistSamplingAxisValid(result.axes[5])) return result;
    }
    if (!std::isfinite(thetaStep) || thetaStep <= 0.0f) return result;
    result.config_valid = true;
    WaistHeuristicState current;
    current.waist.height = input.height;
    current.waist.pitch = input.pitch;
    current.waist.yaw = input.yaw;
    current.left_joint_cmd = input.joints[0];
    current.right_joint_cmd = input.joints[1];
    current.left_theta = input.theta[0];current.right_theta = input.theta[1];
    auto weights = waist.getWaistHeuristicWeights();
    const auto& shoulders = waist.getZeroWaistShoulderPositions();
    const SingleArmKinematic* armModels[] = {model.pLeftArmKine.get(), model.pRightArmKine.get()};
    float distance = 0.f;
    bool active = false;
    std::array<Eigen::Vector3f, 2> originalTargetPositions;
    for (int side=0;side<2;++side) {
        if (!input.attraction_enabled.value_or(input.enabled)[side]) continue;
        const Eigen::Matrix4f target = input.targets[side] * armModels[side]->getAnalyticToTargetPose();
        originalTargetPositions[side] = target.block<3,1>(0,3);
        const float d = (target.block<3,1>(0,3)-shoulders[side]).norm();
        if (!std::isfinite(d)) return result;
        result.waist_target_distances[side] = d;
        distance = std::max(distance,d);
        active = true;
    }
    if (active) weights.waist_target = waist.getWaistTargetDynamicConfig().weight(distance, weights.waist_target);
    result.effective_waist_target_weight = weights.waist_target;
    result.effective_waist_yaw_target_weight = weights.yawTargetWeight();
    if (waist.yawTargetFromHandMidpoint() && input.attraction_enabled.value_or(input.enabled)[0] && input.attraction_enabled.value_or(input.enabled)[1]) {
        // Freeze one bearing for the entire solve, including parallel waist workers.
        // Measured mode must never silently fall back to commanded EE goals.
        Eigen::Vector3f midpoint = Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN());
        if (waist.yawMidpointUsesMeasuredWrists()) {
            auto& targets = result.effective_waist_targets;
            if (waist.isRotationWaist()) targets.waist_height = input.height;
            else targets.waist_yaw = input.yaw;
            if (input.measured_wrist_positions &&
                (*input.measured_wrist_positions)[0].allFinite() &&
                (*input.measured_wrist_positions)[1].allFinite())
                midpoint = .5f * (*input.measured_wrist_positions)[0] +
                           .5f * (*input.measured_wrist_positions)[1];
        } else {
            midpoint = .5f * originalTargetPositions[0] + .5f * originalTargetPositions[1];
        }
        if (midpoint.allFinite() && std::hypot(midpoint.x(), midpoint.y()) > 1e-6f) {
            const float angle = std::atan2(midpoint.y(), midpoint.x());
            auto& targets = result.effective_waist_targets;
            if (waist.isRotationWaist()) {
                targets.waist_height = std::clamp(angle, waist.getHeightLowerBound(), waist.getHeightUpperBound());
            } else {
                targets.waist_yaw = std::clamp(angle, waist.getYawLowerBound(), waist.getYawUpperBound());
            }
            result.waist_yaw_target_from_midpoint = true;
        }
    }
    WaistHeuristicSampler sampler(result.axes[0], result.axes[1], result.axes[2],
        result.axes[3], result.axes[4], result.axes[5], weights,
        result.effective_waist_targets, result.max_samples, current, waist.isRotationWaist(),
        waist.getWaistMotionConfig(), input.waist_motion);
    std::vector<std::unique_ptr<BodyCandidateStream>> bodies;
    struct GlobalPair {
        BodyCandidateStream::PairScore pair;
        std::size_t body = 0;
    };
    const auto greater=[](const GlobalPair& a,const GlobalPair& b) {
        return std::tie(a.pair.cost,a.body,a.pair.left,a.pair.right)>
               std::tie(b.pair.cost,b.body,b.pair.left,b.pair.right);
    };
    std::priority_queue<GlobalPair,std::vector<GlobalPair>,decltype(greater)> global(greater);
    const auto buildGroups = [&](const WaistSample& sample) {
        return model.buildThetaCandidateGroups(input.joints,input.targets,input.enabled,sample,input.theta,
            thetaStep,operatorEnabled[0] && operatorEnabled[1]);
    };
    auto evaluateBody = [&](const WaistSample& sample, std::vector<ArmThetaCandidateSet> groups) {
        if (bodyObserver) bodyObserver(sample);
        float baseInvertPenalty=0;
        if (weights.enable_base_invert) {
            if (sample.base_x*input.previous_base_x<0) baseInvertPenalty+=std::fabs(input.previous_base_x);
            if (sample.base_y*input.previous_base_y<0) baseInvertPenalty+=std::fabs(input.previous_base_y);
        }
        const auto terms=sampler.prepareBodyScore(sample,baseInvertPenalty);
        std::optional<GlobalPair> guide;
        for (auto& group:groups) {
            auto stream=std::make_unique<BodyCandidateStream>(model,input,sample,thetaStep,terms,
                sampler,result,std::move(group));
            if (const auto first=stream->next()) {
                GlobalPair choice{*first,bodies.size()};
                global.push(choice);
                if (!guide || greater(*guide,choice)) guide=choice;
            }
            bodies.push_back(std::move(stream));
        }
        if (guide) sampler.recordScoredResult(bodies[guide->body]->recordFor(guide->pair),guide->pair.cost);
        else {
            WaistHeuristicRecordInput failed;failed.sample=sample;
            sampler.recordScoredResult(failed,std::numeric_limits<float>::infinity());
        }
    };
    if (fixedBody) {
        evaluateBody(*fixedBody,buildGroups(*fixedBody));
        result.evaluated_samples = 1;
    } else {
        WaistSample sample;
        if (waist.parallelWaistSamplingEnabled()) {
            // Only the precomputed motion-history prefix is independent of
            // this event's residuals. Keep the original total budget and local
            // allocation; do not fill a short prefix with adaptive queue items.
            for (;;) {
                std::vector<WaistSample> batch;
                while (batch.size() < 12 && sampler.nextIndependentSample(sample))
                    batch.push_back(sample);
                if (batch.empty()) break;
                auto groups = model.buildThetaCandidateGroupsBatch(input.joints,input.targets,input.enabled,
                    batch,input.theta,thetaStep,operatorEnabled[0] && operatorEnabled[1],
                    waist.getWaistSamplingWorkers());
                // Replay every score/residual in serial order before reading
                // the adaptive queue, including deterministic tie-breaks.
                for (std::size_t i = 0; i < batch.size(); ++i)
                    evaluateBody(batch[i],std::move(groups[i]));
            }
        }
        // Without a valid motion prefix the entire search remains serial.
        while (sampler.nextSample(sample)) evaluateBody(sample,buildGroups(sample));
        result.evaluated_samples = sampler.evaluatedSamples();
    }
    result.exact_candidates = sampler.exactCandidateCount();
    result.approximate_candidates = sampler.approximateCandidateCount();
    // Verify each final pair in complete-score order, regardless of repair type.
    // A rejected best pair does not discard its body sample or either arm list.
    while (!global.empty()) {
        const auto best=global.top();global.pop();auto& stream=*bodies[best.body];
        if (stream.collisionFree(best.pair)) {
            result.selected=true;
            result.candidate=sampler.makeCandidate(stream.recordFor(best.pair),best.pair.cost);
            const auto bodyTerms = sampler.prepareBodyScore(result.candidate.sample);
            result.waist_acceleration_cost = bodyTerms.waist_acceleration;
            result.pitch_return = bodyTerms.pitch_return;
            result.waist_delta_cost = bodyTerms.waist_delta;
            result.waist_target_cost = bodyTerms.waist_target;
            result.diagnostic=stream.diagnosticFor(best.pair);
            result.diagnostic.cost=best.pair.cost;
            result.diagnostic.arm_delta=result.candidate.arm_delta;
            const auto& selected=result.candidate;
            model.set(selected.sample.base_x,selected.sample.base_y,selected.sample.base_yaw,
                selected.sample.height,selected.sample.pitch,selected.sample.yaw,
                selected.left_theta,selected.right_theta);
            break;
        }
        ++result.arm_pair_collision_rejections;++result.collision_rejections;
        if (const auto next=stream.next()) global.push({*next,best.body});
    }
    return result;
}

}  // namespace

WholeBodySamplingResult solveWholeBodySampling(
    WholeBodyKinematic& model, const WholeBodySamplingInput& input, float thetaStep,
    const std::function<void(const WaistSample&)>& bodyObserver)
{
    return solveSampling(model, input, thetaStep, nullptr, bodyObserver);
}

WholeBodySamplingResult solveThetaSamplingAtBody(
    WholeBodyKinematic& model, const WholeBodySamplingInput& input,
    const WaistSample& sample, float thetaStep)
{
    return solveSampling(model, input, thetaStep, &sample, {});
}

}  // namespace whole_body
}  // namespace ik::express_core
