#pragma once
#include "solver/analytic_ik/analytic_types.h"
#include "common/config/general_config.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"
#include <map>
namespace ik {
struct AnalyticState : SolverState {
    bool seeds_initialized = false;
    ArmCommandContinuity continuity;
    WaistSelectionHistory waist_history;
    std::array<float, 2> theta{};
    std::array<float, 3> waist{};  // geometric slots at the published sampling centre
    float active_lift_command = 0.0f;
};

struct HotelAnalyticOutput : AnalyticOutput {
    WholeBodySolveResult arms;
    WaistIkResult waist_result;
};
class HotelAnalyticSolver final : public Solver {
protected:
    InitResult initialize(const SolverInit& request) override;
    SolverResult solve(const PreparedFrame& frame, const SolverContext& context) override;
    ResetResult clearSession(const ResetContext& context) override;

private:
    bool seedFromFeedback(const AnalyticFeedback& feedback, Preprocess::TimeNs now,
                          Preprocess::TimeNs max_age, AnalyticState& state,
                          const std::array<Eigen::VectorXf, 2>* home = nullptr) const;
    std::unique_ptr<WholeBodyKinematic> model_;
    MQ02GeneralConfig config_;
    bool passive_ = false;
    bool hold_ = false;
    bool lift_ = false;
    bool active_lift_ = false;
    bool initial_sync_ = true;
    std::optional<AnalyticState> reset_seed_;
    std::shared_ptr<const SolverState> sync_proposal_;
    std::string sync_source_;
    std::map<std::string, bool> resync_;
    std::map<std::string, WaistReturnGateHistory> return_gate_;
    std::array<std::optional<Eigen::Matrix4f>, 2> held_;
    std::array<bool, 3> sample_axes_{};
    std::array<float, 3> home_geometry_{};
    std::array<float, 3> home_publish_{};
    std::optional<std::array<float, 3>> attraction_;
    std::array<Eigen::Matrix4f, 2> wrist_to_control_;
};

}
