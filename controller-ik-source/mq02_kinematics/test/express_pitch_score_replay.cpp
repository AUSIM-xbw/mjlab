// Isolated production waist scoring/candidates, not full-arm IK or a plant model.
#include "solver/analytic_ik/express/core/whole_body_sampling.h"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace w = ik::express_core::whole_body;
int main(int argc, char** argv) {
    try {
        if (argc != 6) throw std::invalid_argument("usage: CONFIG OUTPUT rise|fall|return|sine 50|100|switch|jitter config|pitch-legacy");
        ik::express_core::WholeBodyKinematic model(YAML::LoadFile(argv[1]));
        auto c = model.pWaistKine->getWaistMotionConfig();
        const std::string mode = argv[5], scenario = argv[3], rate = argv[4];
        if (mode == "pitch-legacy") c.pitch_time_normalization = false;
        else if (mode != "config") throw std::invalid_argument("unknown mode");
        if (scenario != "rise" && scenario != "fall" && scenario != "return" && scenario != "sine")
            throw std::invalid_argument("unknown scenario");
        if (rate != "50" && rate != "100" && rate != "switch" && rate != "jitter")
            throw std::invalid_argument("unknown rate");
        const auto locked = w::makeWaistSamplingAxis(0, 0, .02f);
        const auto yawAxis = w::makeWaistSamplingAxis(model.pWaistKine->getHeightLowerBound(),
            model.pWaistKine->getHeightUpperBound(), model.pWaistKine->getHeightSearchStep());
        const auto pitchAxis = w::makeWaistSamplingAxis(model.pWaistKine->getPitchLowerBound(),
            model.pWaistKine->getPitchUpperBound(), model.pWaistKine->getPitchSearchStep());
        const std::array<w::WaistSamplingAxis, 3> axes{yawAxis, pitchAxis, locked};
        w::WaistHeuristicState state;
        state.waist.pitch = scenario == "rise" ? .1f : scenario == "fall" ? .5f : scenario == "sine" ? .25f : .12f;
        w::WaistHeuristicWeights weights;
        weights.waist_delta = .1f;
        // Fix an in-range attraction weight to isolate time scaling from the
        // full solver's arm geometry and distance-dependent attraction weight.
        weights.waist_target = .2f;
        weights.waist_yaw_target_weight = .5f;
        w::WaistMotionHistory history;
        std::ofstream out(argv[2]);
        if (!out) throw std::runtime_error("output unavailable");
        out << std::setprecision(12) << "t,pitch,target_pitch,selected,samples,left_ep,right_ep\n";
        double t = 0.;
        for (std::size_t i = 0; t <= 8. + 1e-8; ++i) {
            const auto motion = history.prepare(t, w::waistPosition(state.waist), c);
            w::WaistHeuristicTargets target;
            target.waist_pitch = scenario == "return" ? 0.f : scenario == "sine" ?
                .25f + .05f * std::sin(2. * 3.14159265358979323846 * std::max(0., t - 1.) / 4.) : .35f;
            w::WaistHeuristicSampler sampler(locked, locked, locked, yawAxis, pitchAxis, locked,
                weights, target, 20, state, true, c, motion);
            const auto candidates = w::waistMotionCandidates(state.waist, axes, motion, c, true, 12);
            auto selected = state.waist;
            float best = std::numeric_limits<float>::infinity();
            for (const auto& candidate : candidates) {
                const auto terms = sampler.prepareBodyScore(candidate);
                const float cost = terms.waist_target + terms.waist_delta + terms.waist_acceleration +
                    terms.pitch_return.speed_cost;
                if (cost < best) { best = cost; selected = candidate; }
            }
            history.accept(t, w::waistPosition(state.waist), w::waistPosition(selected), c);
            state.waist = selected;
            out << t << ',' << selected.pitch << ',' << target.waist_pitch << ",1," << candidates.size() << ",0,0\n";
            const std::array<double, 4> jitter{.007, .013, .009, .011};
            const bool slowPeriod = scenario == "sine" ? t < 3. || t >= 5. : t < .3 || t >= .8;
            t += rate == "50" ? .02 : rate == "100" ? .01 : rate == "jitter" ? jitter[i % 4] :
                slowPeriod ? .02 : .01;
        }
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; }
    catch (...) { std::cerr << "unknown pitch score replay failure\n"; }
    return 1;
}
