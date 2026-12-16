// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include "waist_sampling_utils.h"
#include <array>
#include <optional>
#include <stdexcept>

namespace ik::express_core {
namespace whole_body {
struct PitchReturnConfig {
    bool enabled = false;
    float slow_distance = .15f, acceleration_multiplier = 4.f;
    float max_return_speed = .20f, slowdown_time_constant = .8f;
    float speed_reference = .10f, speed_weight = .10f;
    float proposal_deceleration = .5f;
    // Smooth direction gating around rest; also keeps braking-to-rest penalized.
    float direction_blend_speed = .01f;
    void validate() const {
        for (float x : {slow_distance,max_return_speed,slowdown_time_constant,
                        speed_reference,proposal_deceleration,direction_blend_speed})
            if (!std::isfinite(x) || x<=0) throw std::invalid_argument("pitch_return positive scales required");
        if (!std::isfinite(acceleration_multiplier) || acceleration_multiplier<1 ||
            !std::isfinite(speed_weight) || speed_weight<0)
            throw std::invalid_argument("pitch_return requires multiplier >= 1 and weight >= 0");
    }
};
struct PitchReturnScore {
    float strength = 0.f;
    float speed_envelope = 0.f;
    float acceleration_weight = 0.f;
    float speed_cost = 0.f;
};
// Motion quantities use solver waist slots; signs cancel in squared penalties.
// Only physical pitch/yaw are smoothed (rotation: slots 1/0; lift: slots 1/2).
struct WaistMotionConfig {
    bool enabled = false;
    int local_samples = 12;
    float nominal_dt = .02f, min_dt = .005f, reset_gap = .15f;
    float min_step = .0001f;
    float pitch_acceleration_reference = 2.f, yaw_acceleration_reference = 2.f;
    float pitch_acceleration_weight = .002f, yaw_acceleration_weight = .002f;
    // Opt-in: weights describe this fixed reference period, not the input rate.
    // Keep nominal_dt's history-recovery role independent of score tuning.
    bool yaw_time_normalization = false;
    bool pitch_time_normalization = false;
    float yaw_reference_dt = .02f;
    float pitch_reference_dt = .02f;
    float position_cost_scale = .02f;
    PitchReturnConfig pitch_return;
    void validate() const {
        pitch_return.validate();
        for (float x : {nominal_dt,min_dt,reset_gap,min_step,pitch_acceleration_reference,
                        yaw_acceleration_reference,position_cost_scale,yaw_reference_dt,pitch_reference_dt})
            if (!std::isfinite(x) || x<=0) throw std::invalid_argument("waist_motion positive scales required");
        for (float x : {pitch_acceleration_weight,yaw_acceleration_weight})
            if (!std::isfinite(x) || x<0) throw std::invalid_argument("waist_motion nonnegative weights required");
        if (local_samples<1 || min_dt>nominal_dt || nominal_dt>reset_gap)
            throw std::invalid_argument("invalid waist_motion budget/time bounds");
        if (yaw_reference_dt < 1e-6f || yaw_reference_dt > 10.f)
            throw std::invalid_argument("yaw_reference_dt must be in [1e-6, 10] seconds");
        if (pitch_reference_dt < 1e-6f || pitch_reference_dt > 10.f)
            throw std::invalid_argument("pitch_reference_dt must be in [1e-6, 10] seconds");
    }
};
struct WaistMotionState {
    Eigen::Vector3f velocity = Eigen::Vector3f::Zero();
    float dt = .02f, previous_dt = .02f;
};
class WaistMotionHistory {
public:
    void reset() { valid_=false; velocity_.setZero(); }
    WaistMotionState prepare(double stamp, const Eigen::Vector3f& reference, const WaistMotionConfig& c) const {
        WaistMotionState s; s.dt=s.previous_dt=c.nominal_dt;
        const double dt=stamp-stamp_;
        if (valid_ && std::isfinite(stamp) && dt>=c.min_dt && dt<=c.reset_gap &&
            (reference-position_).cwiseAbs().maxCoeff()<1e-5f) {
            s.velocity=velocity_;s.dt=float(dt);s.previous_dt=dt_;
        }
        return s;
    }
    // Call only after a successful output. Failure must not advance history.
    void accept(double stamp, const Eigen::Vector3f& reference, const Eigen::Vector3f& selected,
                const WaistMotionConfig& c) {
        const auto s=prepare(stamp,reference,c);
        if (!std::isfinite(stamp) || !reference.allFinite() || !selected.allFinite()) { reset();return; }
        velocity_=(selected-reference)/s.dt;dt_=s.dt;position_=selected;stamp_=stamp;valid_=true;
    }
private:
    bool valid_=false;
    double stamp_=0;
    float dt_=.02f;
    Eigen::Vector3f position_=Eigen::Vector3f::Zero(),velocity_=Eigen::Vector3f::Zero();
};
inline Eigen::Vector3f waistPosition(const WaistSample& q) { return {q.height,q.pitch,q.yaw}; }
inline float pitchReturnEnvelope(float reference, const PitchReturnConfig& c) {
    return std::min(c.max_return_speed,std::fabs(reference)/c.slowdown_time_constant);
}
inline float smoothUnit(float x) {
    x=std::clamp(x,0.f,1.f);return x*x*(3.f-2.f*x);
}
inline PitchReturnScore pitchReturnScore(float pitch,float reference,const WaistMotionState& motion,
    const WaistMotionConfig& config) {
    PitchReturnScore result;
    result.acceleration_weight=config.pitch_acceleration_weight;
    if (!config.enabled || !config.pitch_return.enabled) return result;
    const auto& c=config.pitch_return;
    result.speed_envelope=pitchReturnEnvelope(reference,c);
    // At zero retain the arrival side for a final braking step; from rest at
    // zero there is no return direction. The formula also supports negative pitch.
    const float side=reference>0 ? 1.f : reference<0 ? -1.f :
        (motion.velocity[1]<0 ? 1.f : motion.velocity[1]>0 ? -1.f : 0.f);
    const float inward=-side*(pitch-reference)/motion.dt;
    const float previousInward=-side*motion.velocity[1];
    result.strength=smoothUnit(std::max(inward,previousInward)/c.direction_blend_speed)*
        (1.f-smoothUnit(-inward/c.direction_blend_speed));
    const float proximity=smoothUnit(1.f-std::fabs(reference)/c.slow_distance);
    result.acceleration_weight*=1.f+(c.acceleration_multiplier-1.f)*proximity*result.strength;
    const float excess=std::max(0.f,inward-result.speed_envelope)/c.speed_reference;
    result.speed_cost=c.speed_weight*excess*excess;
    return result;
}
inline float waistAccelerationCost(const WaistSample& q,const WaistSample& reference,
    const WaistMotionState& motion,const WaistMotionConfig& config,bool rotation,
    const std::array<WaistSamplingAxis,3>& axes,PitchReturnScore* returnScore=nullptr) {
    if (returnScore) *returnScore={};
    const Eigen::Vector3f velocity=(waistPosition(q)-waistPosition(reference))/motion.dt;
    const Eigen::Vector3f accel=2.f*(velocity-motion.velocity)/(motion.dt+motion.previous_dt);
    const int yaw=rotation?0:2;
    float cost=0;
    if (axes[1].upper_bound>axes[1].lower_bound) {
        auto pitch=pitchReturnScore(q.pitch,reference.pitch,motion,config);
        if (config.pitch_time_normalization) {
            // Normalize the effective weight after the near-zero return multiplier.
            // Return speed cost/envelope and braking proposals retain physical time.
            const float sensitivity = motion.dt * (motion.dt + motion.previous_dt) * .5f;
            pitch.acceleration_weight *= sensitivity / (config.pitch_reference_dt * config.pitch_reference_dt);
        }
        if (returnScore) *returnScore=pitch;
        cost+=pitch.acceleration_weight*std::pow(accel[1]/config.pitch_acceleration_reference,2);
    }
    if (axes[yaw].upper_bound>axes[yaw].lower_bound) {
        float weight = config.yaw_acceleration_weight;
        if (config.yaw_time_normalization) {
            // A candidate acceleration changes position by a * dt*(dt+previous_dt)/2.
            // Scale its penalty by that same sensitivity: a shorter source period
            // must not make staying at rest artificially cheaper than starting.
            const float sensitivity = motion.dt * (motion.dt + motion.previous_dt) * .5f;
            weight *= sensitivity / (config.yaw_reference_dt * config.yaw_reference_dt);
        }
        cost+=weight*std::pow(accel[yaw]/config.yaw_acceleration_reference,2);
    }
    return cost;
}
inline std::vector<WaistSample> waistMotionCandidates(const WaistSample& current,
    const std::array<WaistSamplingAxis,3>& axes,const WaistMotionState& m,
    const WaistMotionConfig& c,bool rotation,int budget) {
    std::vector<WaistSample> result;
    const int yaw=rotation?0:2;
    const Eigen::Vector3f q=waistPosition(current);
    Eigen::Vector3f v=m.velocity;
    for(int i=0;i<3;++i) if (i!=1 && i!=yaw) v[i]=0;
    const auto add=[&](Eigen::Vector3f value) {
        for(int i=0;i<3;++i)value[i]=clampWaistAxisValue(value[i],axes[i]);
        for(const auto& r:result)if((waistPosition(r)-value).cwiseAbs().maxCoeff()<1e-5f)return;
        auto s=current;s.height=value[0];s.pitch=value[1];s.yaw=value[2];result.push_back(s);
    };
    const Eigen::Vector3f predicted=q+v*m.dt;
    add(predicted);add(q+v*(.5f*m.dt));add(q);
    if (c.pitch_return.enabled && axes[1].upper_bound>axes[1].lower_bound && q[1]*v[1]<0.f) {
        const auto& ret=c.pitch_return;
        const float speed=std::fabs(v[1]);
        const float desired=std::min(speed,pitchReturnEnvelope(q[1],ret));
        // Bounded change in the candidate's finite-difference velocity only;
        // this is a proposal, never an output acceleration or velocity clamp.
        const float braked=std::max(desired,speed-ret.proposal_deceleration*(m.dt+m.previous_dt)*.5f);
        for (float nextSpeed : {braked,.5f*(speed+braked)}) {
            auto next=predicted;
            next[1]=std::copysign(std::max(0.f,std::fabs(q[1])-nextSpeed*m.dt),q[1]);
            add(next);
        }
    }
    const float dp=std::max(c.min_step,c.pitch_acceleration_reference*m.dt*(m.dt+m.previous_dt)*.5f);
    const float dy=std::max(c.min_step,c.yaw_acceleration_reference*m.dt*(m.dt+m.previous_dt)*.5f);
    if (c.yaw_time_normalization && axes[yaw].upper_bound > axes[yaw].lower_bound) {
        // Reserve both yaw directions before the coarse/diagonal tail fills the
        // existing budget. Reference and pitch-return proposals keep priority.
        // At 100 Hz the half step is 1e-4 rad, above the existing 1e-5 dedup bound.
        for (float sign : {-1.f, 1.f}) {
            auto next = predicted;
            next[yaw] += sign * .5f * dy;
            add(next);
        }
    }
    // Interleave axes and diagonals; don't let the first axis consume the budget.
    for (float scale : {1.f,2.f,.5f,4.f}) {
        for (const auto& direction : std::array<std::array<int,2>,8>{{{1,0},{-1,0},{0,1},{0,-1},{1,1},{-1,-1},{1,-1},{-1,1}}}) {
            auto next=predicted;next[1]+=scale*direction[0]*dp;next[yaw]+=scale*direction[1]*dy;add(next);
        }
    }
    if(int(result.size())>budget)result.resize(budget);
    return result;
}
}
}  // namespace ik::express_core
