#include "common/solver.h"

#include <exception>
#include <stdexcept>

namespace ik {

void recordPublication(const SolverResult& result, bool published,
                       std::shared_ptr<const SolverState>& history)
{
    if (published && result.status == SolverStatus::Ready && result.proposed_state) {
        history = result.proposed_state;
    }
}

InitResult Solver::init(const SolverInit& request)
{
    std::lock_guard<std::mutex> lock(mutex_);
    initialized_ = false;
    if (request.id.empty() || !request.options) {
        return {SolverStatus::InvalidInput, {}, "solver id and options are required"};
    }
    try {
        auto result = initialize(request);
        initialized_ = result.status == SolverStatus::Ready;
        if (initialized_) requirements_ = result.capabilities.requirements;
        return result;
    } catch (const std::exception& error) {
        return {SolverStatus::InvalidInput, {}, error.what()};
    }
}

SolverResult Solver::step(const PreparedFrame& frame, const SolverContext& context)
{
    std::lock_guard<std::mutex> lock(mutex_);
    SolverResult result;
    result.ticket = frame.input.ticket;
    result.fsm = frame.input.fsm;
    result.source_stamp_ns = frame.input.source_stamp_ns;
    if (!frame.input.targets.empty()) {
        if (frame.input.anchor_offset >= frame.input.targets.size()) {
            result.status = SolverStatus::InvalidInput;
            result.message = "invalid target anchor offset";
            return result;
        }
        result.anchor_stamp_ns = frame.input.targets[frame.input.anchor_offset].stamp_ns;
    }
    if (!initialized_) {
        result.status = SolverStatus::NotInitialized;
        result.message = "init must succeed before step";
        return result;
    }
    if (frame.input.requested_history != requirements_.target_history ||
        frame.input.requested_future != requirements_.target_future) {
        result.status = SolverStatus::InvalidInput;
        result.message = "target window does not match declared solver requirements";
        return result;
    }
    try {
        auto solved = solve(frame, context);
        solved.ticket = result.ticket;
        solved.fsm = result.fsm;
        solved.source_stamp_ns = result.source_stamp_ns;
        solved.anchor_stamp_ns = result.anchor_stamp_ns;
        result = std::move(solved);
    } catch (const std::invalid_argument& error) {
        result.status = SolverStatus::InvalidInput;
        result.message = error.what();
    } catch (const std::exception& error) {
        result.status = SolverStatus::Failed;
        result.message = error.what();
    }
    return result;
}

ResetResult Solver::reset(const ResetContext& context)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) return {SolverStatus::NotInitialized, "init must succeed before reset"};
    try {
        auto result = clearSession(context);
        if (result.status != SolverStatus::Ready && result.status != SolverStatus::WaitingFeedback) {
            initialized_ = false;
        }
        return result;
    } catch (const std::exception& error) {
        // A failed reset cannot leave an apparently usable half-reset session.
        initialized_ = false;
        return {SolverStatus::Failed, error.what()};
    }
}

}  // namespace ik
