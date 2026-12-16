#pragma once
#include "solver/analytic_ik/analytic_types.h"
#include "common/config/general_config.h"
#include "solver/analytic_ik/express/core/whole_body_sampling.h"
#include <map>
namespace ik {
struct ExpressState : SolverState {
    std::uint64_t session = 0;
    struct Source {
        bool seeded = false;
        std::uint64_t resync_serial = 0;
        Eigen::VectorXf q = Eigen::VectorXf::Zero(17);
        std::array<float, 2> theta{};
        std::array<bool, 2> held{};
        std::array<Eigen::Matrix4f, 2> held_targets;
        express_core::whole_body::WaistMotionHistory waist_motion;
    };
    std::map<std::string, Source> sources;
};
struct ExpressOutput : AnalyticOutput {
    express_core::whole_body::WholeBodySamplingResult diagnostic;
};
class ExpressAnalyticSolver final : public Solver {
protected:
    InitResult initialize(const SolverInit& request) override;
    SolverResult solve(const PreparedFrame& frame, const SolverContext& context) override;
    ResetResult clearSession(const ResetContext& context) override;
private:
    bool seed(const AnalyticFeedback& feedback, Preprocess::TimeNs now, ExpressState::Source& state) const;
    bool measuredTargets(const AnalyticFeedback& feedback, std::array<Eigen::Matrix4f, 2>& targets) const;
    bool measuredWrists(const AnalyticFeedback& feedback, Preprocess::TimeNs now,
                        std::array<Eigen::Vector3f, 2>& positions) const;
    std::unique_ptr<express_core::WholeBodyKinematic> model_;
    MQ02GeneralConfig cfg_;
    Eigen::Vector3f direction_, output_sign_, lower_, upper_, home_waist_;
    std::optional<ExpressState::Source> reset_seed_;
    std::uint64_t session_ = 0;
    std::map<std::string, std::uint64_t> resync_serial_;
    double theta_step_ = 0.05;
};
}
