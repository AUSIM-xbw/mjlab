#pragma once

#include "force_control/acceleration_mpc.h"

#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace force_control {

enum class BrakeReason { kSolverFailure, kExplicitStop, kProfileTransition, kStreamReferenceShortage };

// Stable log values describe the caller, independently of the solver failure.
inline const char* brakeReasonName(BrakeReason reason) {
    switch (reason) {
        case BrakeReason::kSolverFailure: return "solver_failure";
        case BrakeReason::kExplicitStop: return "explicit_stop";
        case BrakeReason::kProfileTransition: return "profile_transition";
        case BrakeReason::kStreamReferenceShortage: return "stream_reference_shortage";
    }
    return "unknown";
}

// Scalar evidence is captured before brake replaces the original solve result.
// No pointer to an OSQP workspace or mutable trajectory survives publication.
struct BrakeDiagnostic {
    std::string joint;
    BrakeReason reason{BrakeReason::kSolverFailure};
    bool solve_attempted{false};
    AccelerationMpcStatus solve_status{AccelerationMpcStatus::kInvalidInput};
    AccelerationMpcDiagnostics solver;
    AccelerationMpcStatus brake_status{AccelerationMpcStatus::kInvalidInput};
    const char* brake_failure_reason{"none"};
    PlanningState before, after;
    double previous_acceleration{0.0}, acceleration{0.0};
    std::int64_t first_period_ns{0};
    std::int64_t trigger_steady_ns{-1};
    std::size_t reference_points{0};
    std::int64_t reference_begin_ns{0}, reference_end_ns{0};
    bool command_valid{false};
};

struct BrakeFrameContext {
    std::uint64_t epoch{0}, sequence{0};
    std::int64_t ros_ns{0}, steady_ns{0};
    std::string profile;
    int source{0};
};

struct BrakeFrame {
    BrakeFrameContext context;
    // Only actual command-path brake calls, excluding profile feasibility probes.
    std::vector<BrakeDiagnostic> joints;
};

struct BrakeLogEvent {
    const char* event{"begin"};
    const char* end_reason{"none"};
    BrakeFrameContext context, brake_context;
    BrakeDiagnostic diagnostic;
    std::int64_t begin_ros_ns{0};
    std::uint64_t total_count{0}, since_last_log{0};
};

// Preserve the -1 sentinel: converting absent seconds must not print -1000 ms.
inline double diagnosticMilliseconds(double seconds) {
    return seconds < 0.0 ? -1.0 : seconds * 1000.0;
}

// Format only owning snapshots after releasing the trajectory lock. Event time
// may differ from frame_ros_ns for summaries/end; both retain nanosecond stamps.
inline std::string formatBrakeLogEvent(const BrakeLogEvent& event) {
    const auto& d = event.diagnostic;
    const auto& s = d.solver;
    std::ostringstream out;
    out << std::setprecision(17) << "[shared_brake] event=" << event.event
        << " joint=" << d.joint << " reason=" << brakeReasonName(d.reason)
        << " failure=" << s.failure_reason << " end_reason=" << event.end_reason
        << " epoch=" << event.brake_context.epoch
        << " sequence=" << event.brake_context.sequence
        << " profile=" << event.brake_context.profile
        << " source=" << event.brake_context.source
        << " event_ros_ns=" << event.context.ros_ns
        << " frame_ros_ns=" << event.brake_context.ros_ns
        << " frame_steady_ns=" << event.brake_context.steady_ns
        << " trigger_steady_ns=" << d.trigger_steady_ns
        << " trigger_offset_ns=" << (d.trigger_steady_ns < 0 ? -1 :
                d.trigger_steady_ns-event.brake_context.steady_ns)
        << " begin_ros_ns=" << event.begin_ros_ns
        << " count=" << event.total_count << " since_last=" << event.since_last_log
        << " solve_attempted=" << d.solve_attempted
        << " solve_status=" << static_cast<int>(d.solve_status)
        << " api=" << s.api_stage << " api_return=" << s.api_return_code
        << " solve_called=" << s.solve_called << " info_available=" << s.info_available
        << " osqp_status=" << s.status_val
        << " osqp_status_name=" << accelerationMpcOsqpStatusName(s.status_val)
        << " iterations=" << s.iterations
        << " setup_ms=" << diagnosticMilliseconds(s.setup_time_sec)
        << " update_ms=" << diagnosticMilliseconds(s.update_time_sec)
        << " solve_ms=" << diagnosticMilliseconds(s.solve_time_sec)
        << " run_ms=" << diagnosticMilliseconds(s.run_time_sec)
        << " wall_ms=" << diagnosticMilliseconds(s.solve_wall_time_sec)
        << " primal_residual=" << s.primal_residual
        << " dual_residual=" << s.dual_residual
        << " axis_primal_residual=" << s.axis_primal_residual
        << " axis_dual_residual=" << s.axis_dual_residual
        << " axis_primal_tolerance=" << s.axis_primal_tolerance
        << " axis_dual_tolerance=" << s.axis_dual_tolerance
        << " first_dt_ns=" << d.first_period_ns
        << " reference_points=" << d.reference_points
        << " reference_begin_ns=" << d.reference_begin_ns
        << " reference_end_ns=" << d.reference_end_ns
        << " before_time_ns=" << d.before.time_ns
        << " q_before=" << d.before.q << " v_before=" << d.before.v
        << " a_before=" << d.previous_acceleration
        << " after_time_ns=" << d.after.time_ns
        << " q_after=" << d.after.q << " v_after=" << d.after.v
        << " a_after=" << d.acceleration
        << " brake_status=" << static_cast<int>(d.brake_status)
        << " brake_failure=" << d.brake_failure_reason
        << " command_valid=" << d.command_valid;
    return out.str();
}

// Publish-thread-only bookkeeping: no ROS, synchronization or control effects.
// First calls and cause changes are never globally throttled across joints.
class BrakeLogTracker {
 public:
    // Observe one completed process frame. Coalesced epoch/sequence pairs are
    // ignored; continuing faults report at most once per joint per steady second.
    std::vector<BrakeLogEvent> observe(const BrakeFrame& frame) {
        std::vector<BrakeLogEvent> events;
        const auto& context = frame.context;
        if (!context.sequence ||
            (seen_ && context.epoch == last_.epoch &&
             context.sequence == last_.sequence)) return events;
        if (seen_ && (context.epoch != last_.epoch ||
                     context.profile != last_.profile ||
                     context.source != last_.source)) {
            events = finish(context.ros_ns, context.steady_ns, "context_changed");
        }
        seen_ = true;
        last_ = context;
        for (const auto& diagnostic : frame.joints) {
            auto it = active_.find(diagnostic.joint);
            if (it == active_.end()) {
                Episode episode;
                episode.diagnostic = diagnostic;
                episode.context = context;
                episode.begin_ros_ns = context.ros_ns;
                episode.last_log_ns = context.steady_ns;
                episode.total = 1;
                episode.pending = 1;
                events.push_back(makeEvent(episode, "begin", context));
                episode.pending = 0;
                active_.emplace(diagnostic.joint, std::move(episode));
                continue;
            }
            auto& episode = it->second;
            const bool changed = !sameCause(episode.diagnostic, diagnostic);
            episode.diagnostic = diagnostic;
            episode.context = context;
            ++episode.total;
            ++episode.pending;
            if (changed || context.steady_ns - episode.last_log_ns >= REPORT_NS) {
                events.push_back(makeEvent(episode,
                    changed ? "reason_changed" : "ongoing", context));
                episode.pending = 0;
                episode.last_log_ns = context.steady_ns;
            }
        }
        for (auto it = active_.begin(); it != active_.end();) {
            bool present = false;
            for (const auto& diagnostic : frame.joints) {
                if (diagnostic.joint == it->first) { present = true; break; }
            }
            if (present) { ++it; continue; }
            auto event = makeEvent(it->second, "end", context);
            // End means no brake call this tick, not proof of recovered tracking.
            event.end_reason = "no_brake_this_frame";
            events.push_back(std::move(event));
            it = active_.erase(it);
        }
        return events;
    }

    // Query local bookkeeping without touching controller or trajectory state.
    bool hasActiveEpisodes() const { return !active_.empty(); }

    // Close episodes when a hard stop or another gate skips SharedTrajectory.
    // Stored evidence retains its original epoch and last actual brake time.
    std::vector<BrakeLogEvent> finish(std::int64_t ros_ns,
                                     std::int64_t steady_ns,
                                     const char* reason) {
        std::vector<BrakeLogEvent> events;
        for (const auto& entry : active_) {
            auto context = entry.second.context;
            context.ros_ns = ros_ns;
            context.steady_ns = steady_ns;
            auto event = makeEvent(entry.second, "end", context);
            event.end_reason = reason;
            events.push_back(std::move(event));
        }
        active_.clear();
        return events;
    }

 private:
    // A one-second summary bounds repeated-fault logging without hiding a
    // different axis, a changed solver status, or the first failure in a burst.
    static constexpr std::int64_t REPORT_NS = 1000000000LL;
    struct Episode {
        BrakeDiagnostic diagnostic;
        BrakeFrameContext context;
        std::int64_t begin_ros_ns{0}, last_log_ns{0};
        std::uint64_t total{0}, pending{0};
    };

    // Residuals/timings vary each solve and must not defeat repeated-fault limits.
    static bool sameCause(const BrakeDiagnostic& a, const BrakeDiagnostic& b) {
        return a.reason == b.reason && a.solve_attempted == b.solve_attempted &&
            a.solve_status == b.solve_status && a.brake_status == b.brake_status &&
            a.command_valid == b.command_valid &&
            a.solver.status_val == b.solver.status_val &&
            a.solver.api_return_code == b.solver.api_return_code &&
            std::strcmp(a.solver.failure_reason, b.solver.failure_reason) == 0 &&
            std::strcmp(a.solver.api_stage, b.solver.api_stage) == 0 &&
            std::strcmp(a.brake_failure_reason, b.brake_failure_reason) == 0;
    }

    // Return an owning snapshot so logging after unlock never reads shared data.
    static BrakeLogEvent makeEvent(const Episode& episode, const char* kind,
                                    const BrakeFrameContext& context) {
        BrakeLogEvent event;
        event.event = kind;
        event.context = context;
        event.brake_context = episode.context;
        event.diagnostic = episode.diagnostic;
        event.begin_ros_ns = episode.begin_ros_ns;
        event.total_count = episode.total;
        event.since_last_log = episode.pending;
        return event;
    }

    bool seen_{false};
    BrakeFrameContext last_;
    std::unordered_map<std::string, Episode> active_;
};

}  // namespace force_control
