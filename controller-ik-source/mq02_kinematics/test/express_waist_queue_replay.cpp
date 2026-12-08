// Compile this driver against each frozen core header and compare output bytes.
// It checks complete dequeue order, including duplicate score updates and ties.
#include "solver/analytic_ik/express/core/waist_sampling_utils.h"
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace w = ik::express_core::whole_body;

static void emit(std::ostream& out, const w::WaistSample& sample)
{
    for (float value : {sample.base_x, sample.base_y, sample.base_yaw,
                        sample.height, sample.pitch, sample.yaw}) {
        std::uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value));
        std::memcpy(&bits, &value, sizeof(bits));
        out << bits << ' ';
    }
    out << '\n';
}

int main(int argc, char** argv)
{
    try {
        if (argc != 2) throw std::runtime_error("usage: express_waist_queue_replay OUTPUT");
        std::ofstream out(argv[1]);
        if (!out) throw std::runtime_error("cannot open output");
        std::size_t total = 0;
        for (int scenario = 0; scenario < 64; ++scenario) {
            std::array<w::WaistSamplingAxis, 6> axes;
            std::array<float, 6> start{};
            for (int axis = 0; axis < 6; ++axis) {
                const bool active = scenario % 4 == 2 || scenario % 4 == 3 ||
                    (scenario % 4 == 1 && (axis == 3 || axis == 4));
                const float scale = scenario % 4 == 3 ? 0.00001f : 0.02f;
                const float center = (axis - 2) * 0.031f;
                axes[axis] = w::makeWaistSamplingAxis(center - (active ? 2 * scale : 0),
                    center + (active ? 2 * scale : 0), scale);
                start[axis] = scenario % 3 == 0 ? axes[axis].lower_bound :
                    scenario % 3 == 1 ? center : axes[axis].upper_bound;
            }
            w::WaistSamplingQueue queue(axes[0], axes[1], axes[2], axes[3], axes[4], axes[5],
                start[0], start[1], start[2], start[3], start[4], start[5]);
            const w::WaistSample initial{start[0], start[1], start[2], start[3], start[4], start[5]};
            out << "scenario " << scenario << '\n';
            w::WaistSample sample;
            int count = 0;
            while (queue.next(sample)) {
                emit(out, sample);
                if (++count > 10000) throw std::runtime_error("queue failed to drain");
                if (count > 24) continue;
                const Eigen::Vector3f position((count % 3 - 1) * .013f,
                    (count % 5 - 2) * .009f, (count % 7 - 3) * .007f);
                const Eigen::Vector3f orientation((count % 4 - 2) * .017f,
                    (count % 6 - 3) * .011f, (count % 3 - 1) * .019f);
                const bool rotation = scenario % 2 != 0;
                const float score = float(count % 5);
                queue.addResidualCandidates(sample, position, orientation, score, rotation);
                // Same proposal, worse/equal/better priority. Already popped poses
                // are also proposed again, and ties retain insertion sequence.
                queue.addResidualCandidates(sample, position, orientation, score + 1, rotation);
                queue.addResidualCandidates(sample, position, orientation, score, rotation);
                queue.addResidualCandidates(sample, position, orientation, score - .5f, rotation);
                queue.addResidualCandidates(initial, Eigen::Vector3f::Zero(),
                    Eigen::Vector3f::Zero(), score, rotation);
                if (count == 1) {
                    queue.addResidualCandidates(sample, position, orientation,
                        std::numeric_limits<float>::infinity(), rotation);
                    queue.addResidualCandidates(sample,
                        Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN()),
                        orientation, score, rotation);
                }
            }
            if (queue.next(sample)) throw std::runtime_error("nonempty drained queue");
            out << "count " << count << '\n';
            total += count;
        }
        if (!out) throw std::runtime_error("output write failed");
        std::cout << "64 scenarios, " << total << " dequeued candidates\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
