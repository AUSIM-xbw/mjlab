#pragma once

#include "common/solver.h"
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

namespace ik::runtime {

// Only the runtime main thread calls this object. A pinned worker executes one
// synchronous call at a time and owns the backend for its whole lifetime.
class SolverExecutor {
public:
    ~SolverExecutor();
    InitResult init(const std::function<std::unique_ptr<Solver>()>& make_solver,
                   const SolverInit& request, std::optional<int> cpu);
    SolverResult step(const PreparedFrame& frame, const SolverContext& context);
    ResetResult reset(const ResetContext& context);
    void stop();

private:
    void invoke(const std::function<void()>& operation);
    void run();

    std::unique_ptr<Solver> solver_;
    std::mutex mutex_;
    std::condition_variable work_ready_;
    std::condition_variable work_done_;
    const std::function<void()>* pending_ = nullptr;
    std::exception_ptr failure_;
    bool stopping_ = false;
    std::thread thread_;
};

}  // namespace ik::runtime
