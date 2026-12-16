#ifndef IK_COMMON_SOLVER_H
#define IK_COMMON_SOLVER_H

#include "preprocess/preprocess.h"
#include "common/solver_io_description.h"

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace ik {

enum class Backend { Analytic, Skeleton, Jacobian, Rl };
enum class SolverStatus { Ready, NotInitialized, InvalidInput, WaitingFeedback, Failed };

// Backend-specific values avoid pulling Pinocchio or human2robot into the common
// interface. All values crossing the boundary own their storage and are read-only.
struct SolverOptions { virtual ~SolverOptions() = default; };
struct SolverInput { virtual ~SolverInput() = default; };
struct SolverOutput { virtual ~SolverOutput() = default; };
struct SolverState { virtual ~SolverState() = default; };

struct SolverCapabilities {
    Backend backend = Backend::Analytic;
    Preprocess::SolverRequirements requirements;
    std::vector<std::string> input_schemas;
    std::vector<std::string> waist_types;
    bool event_driven = true;
    bool periodic_step = false;
    bool single_execution_point = true;
};

struct SolverInit {
    std::string id;
    std::shared_ptr<const SolverOptions> options;
};
struct InitResult {
    SolverStatus status = SolverStatus::Failed;
    SolverCapabilities capabilities;
    std::string message;
    std::shared_ptr<const SolverModelDescription> model_description = nullptr;
};

struct PreparedFrame {
    // Metadata/window is the already delivered Preprocess value. It is never
    // revalidated against live caches, a current generation, or an output clock.
    Preprocess::PreparedFrame input;
    std::shared_ptr<const SolverInput> payload;
};
struct SolverContext {
    Preprocess::TimeNs steady_now_ns = 0;
    std::shared_ptr<const SolverState> published;
};
struct SolverResult {
    SolverStatus status = SolverStatus::Failed;
    Preprocess::Ticket ticket;
    Preprocess::FsmState fsm = Preprocess::FsmState::Inactive;
    Preprocess::TimeNs source_stamp_ns = 0;
    std::optional<Preprocess::TimeNs> anchor_stamp_ns;
    std::string message;
    std::shared_ptr<const SolverOutput> output;
    // This is a proposal, not a mutation of the caller's published state.
    std::shared_ptr<const SolverState> proposed_state;
};
struct ResetContext {
    std::string reason;
    // Optional decoded feedback for backend-specific recovery after a physical
    // reset. No publisher or live ROS/cache reference crosses this boundary.
    std::shared_ptr<const SolverInput> input = nullptr;
};
struct ResetResult {
    SolverStatus status = SolverStatus::Ready;
    std::string message;
};

// Called by the owner after all required local publishers completed. A failed
// send leaves history untouched. This is not robot feedback or a downstream ACK.
void recordPublication(const SolverResult& result, bool published,
                       std::shared_ptr<const SolverState>& history);

class Solver {
public:
    virtual ~Solver() = default;
    InitResult init(const SolverInit& request);
    SolverResult step(const PreparedFrame& frame, const SolverContext& context);
    ResetResult reset(const ResetContext& context);

protected:
    virtual InitResult initialize(const SolverInit& request) = 0;
    virtual SolverResult solve(const PreparedFrame& frame, const SolverContext& context) = 0;
    virtual ResetResult clearSession(const ResetContext& context) = 0;

private:
    // Serializes init/step/reset only. Never held by an input or publisher thread.
    std::mutex mutex_;
    bool initialized_ = false;
    Preprocess::SolverRequirements requirements_;
};

}  // namespace ik
#endif
