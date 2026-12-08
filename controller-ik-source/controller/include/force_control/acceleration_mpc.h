#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace force_control {

struct AccelerationMpcConfig {
  std::int64_t dt2_ns{20000000};
  int max_horizon_steps{128};
  double max_velocity{3.0};
  double max_acceleration{30.0};
  // Uniform per-state tracking weights, including the terminal state.
  double position_weight{50.0};
  double velocity_weight{10.0};
  double acceleration_weight{0.02};
  double acceleration_change_weight{0.10};
  int max_iterations{1000};
  double tolerance{1e-4};
  double time_limit_sec{0.0025};
  // First issued endpoint must remain stoppable inside the supplied physical joint limits.
  bool stopping_distance_enabled{false};
};

struct PlanningState {
  std::int64_t time_ns{0};
  double q{0.0};
  double v{0.0};
};

// Pure data boundary: the solver does not depend on the interpolation module.
struct PositionBounds {
  double lower{0.0};
  double upper{0.0};
};

struct ReferenceGrid {
  std::vector<std::int64_t> time_ns;
  std::vector<double> q;
  std::vector<double> v;
  std::optional<PositionBounds> position_bounds;
  // First issued block may span the actual elapsed time between command
  // endpoints. Later blocks retain the configured actuator period.
  std::optional<std::int64_t> first_control_period_ns;
};

enum class AccelerationMpcStatus { kSolved, kBraking, kInvalidInput, kSolverFailure };

// Return a static OSQP status name without referencing workspace-owned strings.
// -1 denotes unavailable information; unrecognized numeric values return unknown.
const char* accelerationMpcOsqpStatusName(std::int64_t status) noexcept;
// Build-selected implementation; no OSQP types cross this public boundary.
const char* accelerationMpcBackendName() noexcept;

// Value snapshot copied before workspace cleanup or a brake result replaces the
// failed solve. Names are stable static literals; this record owns no strings.
// -1 means unavailable/not called. An update failure can expose the preceding
// workspace's OSQPInfo, so inspect solve_called before treating it as this solve.
struct AccelerationMpcDiagnostics {
  // Cumulative counters for the current private linear-solver workspace.
  std::uint64_t neon_solve_calls{0}, neon_fallback_calls{0}, neon_repacks{0};
  const char* failure_reason{"none"};
  const char* api_stage{"not_called"};
  std::int64_t api_return_code{-1};
  std::int64_t status_val{-1};
  std::int64_t iterations{-1};
  bool info_available{false};
  bool solve_called{false};
  double setup_time_sec{-1.0};
  double update_time_sec{-1.0};
  double solve_time_sec{-1.0};
  double run_time_sec{-1.0};
  // Steady-clock time around osqp_solve; distinct from OSQP's own timers.
  double solve_wall_time_sec{-1.0};
  double primal_residual{-1.0};
  double dual_residual{-1.0};
  // Legacy per-block evidence fields. Joint acceptance no longer computes these;
  // they remain -1 (unavailable). Raw global OSQP residuals above are retained.
  double axis_primal_residual{-1.0}, axis_dual_residual{-1.0};
  double axis_primal_tolerance{-1.0}, axis_dual_tolerance{-1.0};
};

struct AccelerationMpcResult {
  AccelerationMpcStatus status{AccelerationMpcStatus::kInvalidInput};
  PlanningState next;  // Endpoint of the first control block, not necessarily prediction[1].
  double acceleration{0.0};  // Applied over [start.time, next.time), NOT next a.
  std::vector<double> acceleration_plan;
  std::vector<PlanningState> prediction;
  int iterations{0};
  double solve_time_sec{0.0};
  bool boundary_infeasible{false};
  AccelerationMpcDiagnostics diagnostics;
};

// Piecewise CONSTANT acceleration, state = (q,v). No hard continuous-time jerk
// guarantee. Each instance caches its axis matrices/history. Direct solve()
// owns a scalar workspace; the batch path never invokes the scalar solver.
class AccelerationMpc {
 public:
  explicit AccelerationMpc(AccelerationMpcConfig config);
  ~AccelerationMpc();
  AccelerationMpc(AccelerationMpc&&) noexcept;
  AccelerationMpc& operator=(AccelerationMpc&&) noexcept;
  AccelerationMpc(const AccelerationMpc&) = delete;
  AccelerationMpc& operator=(const AccelerationMpc&) = delete;

  // Solve from start using the supplied grid and previous acceleration. Keeps
  // warm-start history; a non-solved result retains its original diagnostics.
  AccelerationMpcResult solve(const PlanningState& start,
                              const ReferenceGrid& reference,
                              double previous_acceleration);
  // When the previous execution is unavailable, penalize changes within the plan.
  AccelerationMpcResult solve(const PlanningState& start,
                              const ReferenceGrid& reference);
  // Execute a supplied acceleration over the same bounded first control block.
  AccelerationMpcResult applyAcceleration(const PlanningState& start, double acceleration,
      std::optional<PositionBounds> bounds, std::int64_t first_control_period_ns) const;
  // Integrate one bounded deceleration block; invalid inputs keep status
  // kInvalidInput. Does not call OSQP or replace a preceding solve snapshot.
  AccelerationMpcResult brake(const PlanningState& start,
      std::optional<PositionBounds> bounds = std::nullopt,
      std::optional<std::int64_t> first_control_period_ns = std::nullopt) const;
  void reset();
  const AccelerationMpcConfig& config() const noexcept;
  // Includes both endpoints; final interval is clipped to end_ns.
  static std::vector<std::int64_t> timeGrid(
      std::int64_t start_ns, std::int64_t end_ns, std::int64_t dt2_ns,
      int max_steps = 128);
  // Union of IK knots (origin 0), publish boundaries and the reference endpoint.
  // Extra samples evaluate tracking; controls are held over each dt2 block.
  static std::vector<std::int64_t> predictionTimeGrid(
      std::int64_t start_ns, std::int64_t end_ns, std::int64_t reference_dt_ns,
      std::int64_t control_dt_ns, int max_steps = 128);

 private:
  friend class BatchAccelerationMpc;
  class Impl;
  std::unique_ptr<Impl> impl_;
};
// Block-diagonal QP across all admitted axes in one execution frame. Requests
// must contain distinct, live solvers and references for the duration of solve().
// Axis solvers retain tuning, matrix caches, reset identity and warm histories;
// the batch owns the single persistent OSQP workspace. Not thread safe.
class BatchAccelerationMpc {
 public:
  struct Request {
    AccelerationMpc* solver{nullptr};
    PlanningState start;
    const ReferenceGrid* reference{nullptr};
    double previous_acceleration{0.0};
  };
  struct Statistics {
    std::size_t setups{0}, matrix_updates{0}, solves{0};
    std::size_t failed_batches{0}, rejected_axes{0};
    double solve_time_sec{0.0};
  };
  BatchAccelerationMpc();
  ~BatchAccelerationMpc();
  BatchAccelerationMpc(const BatchAccelerationMpc&) = delete;
  BatchAccelerationMpc& operator=(const BatchAccelerationMpc&) = delete;
  // At most one osqp_solve(). Common failures propagate to admitted axes;
  // OSQP_SOLVED is accepted without per-axis residual/control validation.
  // Nonfinite result protection retains the common OSQP evidence. No retries.
  void solve(const std::vector<Request>& requests, std::vector<AccelerationMpcResult>& results);
  Statistics statistics() const;
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace force_control
