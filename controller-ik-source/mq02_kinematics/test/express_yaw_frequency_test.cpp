#include "solver/analytic_ik/express/core/whole_body_sampling.h"
#include <iostream>
#include <stdexcept>

namespace w = ik::express_core::whole_body;
namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
w::WaistMotionConfig config(bool enabled) {
    w::WaistMotionConfig c;
    c.enabled = true;
    c.yaw_time_normalization = enabled;
    c.yaw_acceleration_weight = .01f;
    c.pitch_acceleration_weight = .003f;
    return c;
}
float startStep(float dt, bool enabled) {
    const auto c = config(enabled);
    w::WaistMotionState m;
    m.dt = m.previous_dt = dt;
    w::WaistHeuristicState state;
    state.waist.pitch = .35f;
    w::WaistHeuristicWeights weights;
    weights.waist_delta = .1f;
    weights.waist_yaw_target_weight = .5f;
    w::WaistHeuristicTargets target;
    target.waist_height = -.2f;
    target.waist_pitch = .35f;
    const auto zero = w::makeWaistSamplingAxis(0, 0, .02f);
    const auto yaw = w::makeBoundedRelativeWaistSamplingAxis(0, -.5f, .5f, -.04f, .04f, .02f);
    const auto pitch = w::makeBoundedRelativeWaistSamplingAxis(.35f, 0, .5f, -.04f, .04f, .02f);
    w::WaistHeuristicSampler sampler(zero, zero, zero, yaw, pitch, zero,
        weights, target, 20, state, true, c, m);
    const auto samples = w::waistMotionCandidates(state.waist, {yaw, pitch, zero}, m, c, true, 12);
    float best = std::numeric_limits<float>::infinity(), step = 0;
    bool negativeSmall = false, positiveSmall = false;
    for (const auto& s : samples) {
        negativeSmall |= std::abs(s.height + dt * dt) < 1e-7f;
        positiveSmall |= std::abs(s.height - dt * dt) < 1e-7f;
        const auto terms = sampler.prepareBodyScore(s);
        const float score = terms.waist_target + terms.waist_delta + terms.waist_acceleration;
        if (score < best) { best = score; step = s.height; }
    }
    if (enabled) require(negativeSmall && positiveSmall, "budget lost small yaw direction");
    require(samples.size() <= 12, "local budget exceeded");
    return step;
}
void scoreAndHistory() {
    require(startStep(.01f, false) == 0, "baseline no longer reproduces 100 Hz stall");
    const float q50 = startStep(.02f, true), q100 = startStep(.01f, true);
    require(q50 < 0 && q100 < 0, "normalized yaw must start at both rates");
    require(std::abs(q50 / .0004f - q100 / .0001f) < 1e-4f,
        "same local objective must select matching physical acceleration");
    w::WaistSample origin, candidate;
    candidate.height = .0003f;
    candidate.pitch = .0003f;
    w::WaistMotionState m;
    m.dt = .01f;
    m.previous_dt = .02f;
    const auto axis = w::makeWaistSamplingAxis(-.5f, .5f, .02f);
    const auto locked = w::makeWaistSamplingAxis(0, 0, .02f);
    const auto c = config(true), old = config(false);
    const float yaw = w::waistAccelerationCost(candidate, origin, m, c, true, {axis, locked, locked});
    require(std::abs(yaw - .00375f) < 1e-7f, "mixed interval physical yaw score");
    require(w::waistAccelerationCost(candidate, origin, m, c, true, {locked, axis, locked}) ==
        w::waistAccelerationCost(candidate, origin, m, old, true, {locked, axis, locked}),
        "pitch penalty changed");
    const auto held = w::waistMotionCandidates(origin, {locked, axis, locked}, m, c, true, 12);
    const auto legacyHeld = w::waistMotionCandidates(origin, {locked, axis, locked}, m, old, true, 12);
    require(held.size() == legacyHeld.size(), "locked yaw changed pitch candidate count");
    for (std::size_t i = 0; i < held.size(); ++i)
        require(w::waistPosition(held[i]) == w::waistPosition(legacyHeld[i]),
            "locked yaw changed pitch candidate order");
    m.dt = m.previous_dt = .02f;
    require(w::waistAccelerationCost(candidate, origin, m, c, true, {axis, axis, locked}) ==
        w::waistAccelerationCost(candidate, origin, m, old, true, {axis, axis, locked}),
        "50 Hz reference penalty changed");
    w::WaistMotionHistory history;
    const Eigen::Vector3f q = Eigen::Vector3f::Zero();
    history.accept(1, q, q, c);
    require(std::abs(history.prepare(1.01, q, c).dt - .01f) < 1e-6f, "real source dt lost");
    require(history.prepare(1, q, c).dt == c.nominal_dt, "duplicate time fallback");
    require(history.prepare(.99, q, c).dt == c.nominal_dt, "backward time fallback");
    require(history.prepare(1.2, q, c).dt == c.nominal_dt, "gap fallback");
    history.reset();
    require(history.prepare(1.01, q, c).velocity.isZero(), "reset retained velocity");
}
void pitchScore() {
    auto c = config(true);
    c.pitch_time_normalization = true;
    c.pitch_return.enabled = true;
    const auto axis = w::makeWaistSamplingAxis(-.5f, .5f, .02f);
    const auto locked = w::makeWaistSamplingAxis(0, 0, .02f);
    const std::array<w::WaistSamplingAxis, 3> axes{locked, axis, locked};
    // Exercise both return sides, motion away from zero, and braking at zero.
    for (float reference : {-.12f, -.01f, 0.f, .01f, .12f}) {
        for (float speed : {-.25f, -.02f, 0.f, .02f, .25f}) {
            for (const auto& periods : std::array<std::array<float, 2>, 4>{{
                    {.02f, .02f}, {.01f, .01f}, {.01f, .02f}, {.013f, .007f}}}) {
                w::WaistMotionState m;
                m.dt = periods[0]; m.previous_dt = periods[1]; m.velocity[1] = speed;
                w::WaistSample origin, candidate;
                origin.pitch = reference;
                candidate.pitch = reference + (speed + .5f * (m.dt + m.previous_dt)) * m.dt;
                auto old = c; old.pitch_time_normalization = false;
                w::PitchReturnScore before, after;
                const float legacy = w::waistAccelerationCost(candidate, origin, m, old, true, axes, &before);
                const float normalized = w::waistAccelerationCost(candidate, origin, m, c, true, axes, &after);
                const float scale = m.dt * (m.dt + m.previous_dt) / (2 * .02f * .02f);
                require(std::abs(normalized - legacy * scale) < 1e-7f, "pitch effective cost normalization");
                require(before.strength == after.strength && before.speed_cost == after.speed_cost &&
                    before.speed_envelope == after.speed_envelope, "pitch physical return terms changed");
                require(std::abs(after.acceleration_weight - before.acceleration_weight * scale) < 1e-7f,
                    "pitch diagnostic does not report effective weight");
                const auto a = w::waistMotionCandidates(origin, axes, m, old, true, 12);
                const auto b = w::waistMotionCandidates(origin, axes, m, c, true, 12);
                require(a.size() == b.size(), "pitch normalization changed proposal count");
                for (std::size_t i = 0; i < a.size(); ++i)
                    require(w::waistPosition(a[i]) == w::waistPosition(b[i]), "pitch braking proposal changed");
            }
        }
    }
    // Isolate the local pitch objective: legacy 100 Hz holds despite target error.
    const auto start = [&](float dt, bool normalize) {
        auto motionConfig = c;
        motionConfig.pitch_time_normalization = normalize;
        motionConfig.pitch_return.enabled = false;
        w::WaistMotionState m; m.dt = m.previous_dt = dt;
        w::WaistHeuristicState state; state.waist.pitch = .1f;
        w::WaistHeuristicWeights weights;
        weights.waist_delta = .1f; weights.waist_target = .2f;
        w::WaistHeuristicTargets target; target.waist_pitch = .35f;
        w::WaistHeuristicSampler sampler(locked, locked, locked, locked, axis, locked,
            weights, target, 20, state, true, motionConfig, m);
        float best = std::numeric_limits<float>::infinity(), selected = state.waist.pitch;
        for (const auto& q : w::waistMotionCandidates(state.waist, axes, m, motionConfig, true, 12)) {
            const auto terms = sampler.prepareBodyScore(q);
            const float cost = terms.waist_target + terms.waist_delta + terms.waist_acceleration;
            if (cost < best) { best = cost; selected = q.pitch; }
        }
        return selected - state.waist.pitch;
    };
    require(start(.01f, false) == 0.f && start(.02f, false) > 0.f, "legacy pitch stall not reproduced");
    const float step50 = start(.02f, true), step100 = start(.01f, true);
    require(step50 > 0 && step100 > 0, "normalized pitch must start at both rates");
    require(std::abs(step50 / (.02f * .02f) - step100 / (.01f * .01f)) < .001f,
        "normalized pitch physical acceleration differs");
}
void configuration(const std::string& root) {
    for (const auto* model : {"MZ2603_V1.0", "MZ2603_V1.1"}) {
        auto yaml = YAML::LoadFile(root + "/config/" + model + "/analytic_ik_service_node.yaml");
        ik::express_core::WholeBodyKinematic current(yaml);
        require(current.pWaistKine->getWaistMotionConfig().yaw_time_normalization, "production opt-in missing");
        require(current.pWaistKine->getWaistMotionConfig().pitch_time_normalization, "pitch production opt-in missing");
        auto motion = yaml["wbs_solver"]["waist_sampling"]["waist_motion"];
        motion.remove("yaw_time_normalization");
        motion.remove("yaw_reference_dt");
        motion.remove("pitch_time_normalization");
        motion.remove("pitch_reference_dt");
        ik::express_core::WholeBodyKinematic legacy(yaml);
        require(!legacy.pWaistKine->getWaistMotionConfig().yaw_time_normalization, "legacy opt-in default changed");
        require(!legacy.pWaistKine->getWaistMotionConfig().pitch_time_normalization, "pitch legacy default changed");
        for (const auto* key : {"yaw_reference_dt", "pitch_reference_dt"}) {
            for (float invalid : {0.f, -1.f, 1e-7f, 11.f, std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
                motion[key] = invalid;
                bool rejected = false;
                try { ik::express_core::WholeBodyKinematic bad(yaml); }
                catch (const std::invalid_argument& e) {
                    rejected = std::string(e.what()).find("waist_motion") != std::string::npos ||
                        std::string(e.what()).find(key) != std::string::npos;
                }
                require(rejected, "invalid reference period not rejected");
            }
            motion.remove(key);
        }
    }
}
}
int main(int argc, char** argv) {
    try {
        require(argc == 2, "usage: express_yaw_frequency_test SOURCE_ROOT");
        scoreAndHistory();
        pitchScore();
        configuration(argv[1]);
        std::cout << "yaw/pitch frequency scores, return behavior, candidates, history and configuration passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
    } catch (...) {
        std::cerr << "unknown yaw frequency test failure\n";
    }
    return 1;
}
