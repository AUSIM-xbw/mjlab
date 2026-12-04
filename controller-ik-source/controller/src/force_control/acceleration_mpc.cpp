#include "force_control/acceleration_mpc.h"

#include <Eigen/Core>
#include <osqp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace force_control {
namespace {
bool positive(double x) { return std::isfinite(x) && x > 0.0; }
bool nonnegative(double x) { return std::isfinite(x) && x >= 0.0; }
bool finite(const PlanningState& s) {
  return s.time_ns >= 0 && std::isfinite(s.q) && std::isfinite(s.v);
}
double seconds(std::int64_t ns) { return static_cast<double>(ns) * 1e-9; }
PlanningState integrate(PlanningState state, double a, std::int64_t end_ns) {
  const double h = seconds(end_ns - state.time_ns);
  return {end_ns, state.q + state.v * h + 0.5 * a * h * h, state.v + a * h};
}

// Exact stop distance with acceleration held for each full publish interval.
// The final interval uses a=-v/dt, so this is slightly more conservative than
// continuous-time v*v/(2*a) when the stop does not fall on a tick boundary.
double stoppingDistance(double speed, double acceleration, double dt) {
  const double steps = std::floor(speed / (acceleration * dt));
  const double residual = std::max(0.0, speed - steps * acceleration * dt);
  return 0.5 * dt * (steps * (speed + residual) + residual);
}

bool validBounds(const PositionBounds& bounds) {
  return std::isfinite(bounds.lower) && std::isfinite(bounds.upper) &&
         bounds.lower <= bounds.upper;
}

// Copy only public scalar information. In particular, never retain workspace
// pointers: setup/update failure paths clean up their workspace immediately.
void snapshotInfo(const OSQPSolver* solver, AccelerationMpcDiagnostics& out) {
  if (!solver || !solver->info) return;
  const auto& info = *solver->info;
  out.info_available = true;
  out.status_val = info.status_val;
  out.iterations = info.iter;
  out.setup_time_sec = info.setup_time;
  out.update_time_sec = info.update_time;
  out.solve_time_sec = info.solve_time;
  out.run_time_sec = info.run_time;
  out.primal_residual = info.prim_res;
  out.dual_residual = info.dual_res;
}

struct ControlInterval {
  double lower{0.0}, upper{0.0};
  bool feasible{false};
};

ControlInterval velocityLimitedControl(const PlanningState& state,
                                       const AccelerationMpcConfig& cfg, double duration) {
  const double lower = std::max(-cfg.max_acceleration, (-cfg.max_velocity - state.v) / duration);
  const double upper = std::min(cfg.max_acceleration, (cfg.max_velocity - state.v) / duration);
  return {lower, upper, lower <= upper};
}

ControlInterval stoppableControl(const PlanningState& s,
                               const AccelerationMpcConfig& cfg,
                               const PositionBounds& bounds, std::int64_t first_period_ns) {
  const double h = seconds(first_period_ns);
  auto interval = velocityLimitedControl(s, cfg, h);
  interval.feasible = false;
  if (!validBounds(bounds) || interval.lower > interval.upper) return interval;
  // Roundoff allowance in position only; not a configurable overshoot band.
  constexpr double eps = 1e-10;
  auto extremes = [&](double a) {
    const double q = s.q + s.v * h + 0.5 * a * h * h;
    const double v = s.v + a * h;
    // Only require that the issued endpoint admits a bounded-acceleration stop
    // inside the fixed physical joint limits. No extra future-position QP rows.
    const double lower = q - stoppingDistance(std::max(-v, 0.0), cfg.max_acceleration, seconds(cfg.dt2_ns));
    const double upper = q + stoppingDistance(std::max(v, 0.0), cfg.max_acceleration, seconds(cfg.dt2_ns));
    return PositionBounds{lower, upper};
  };
  auto lowerSafe = [&](double a) { return extremes(a).lower >= bounds.lower - eps; };
  auto upperSafe = [&](double a) { return extremes(a).upper <= bounds.upper + eps; };
  // Both extrema are monotone in a: feasible controls form one interval.
  if (!lowerSafe(interval.upper) || !upperSafe(interval.lower)) return interval;
  if (!lowerSafe(interval.lower)) {
    double lo = interval.lower, hi = interval.upper;
    for (int k = 0; k < 60; ++k) {
      const double mid = lo + (hi - lo) * 0.5;
      if (lowerSafe(mid)) hi = mid; else lo = mid;
    }
    interval.lower = std::min(interval.upper, hi + 1e-7);
  }
  if (!upperSafe(interval.upper)) {
    double lo = interval.lower, hi = interval.upper;
    if (!upperSafe(lo)) return interval;
    for (int k = 0; k < 60; ++k) {
      const double mid = lo + (hi - lo) * 0.5;
      if (upperSafe(mid)) lo = mid; else hi = mid;
    }
    interval.upper = std::max(interval.lower, lo - 1e-7);
  }
  interval.feasible = interval.lower <= interval.upper &&
      lowerSafe(interval.lower) && upperSafe(interval.upper);
  return interval;
}

struct Csc {
  std::vector<OSQPFloat> x;
  std::vector<OSQPInt> i, p;
  OSQPCscMatrix matrix{};
  void assign(const Eigen::MatrixXd& dense, bool upper_only) {
    x.clear(); i.clear(); p.clear();
    for (Eigen::Index col = 0; col < dense.cols(); ++col) {
      p.push_back(static_cast<OSQPInt>(x.size()));
      for (Eigen::Index row = 0; row < dense.rows(); ++row) {
        if (upper_only && row > col) continue;
        // Retain structural zeros: update_data_mat requires a stable sparsity.
        x.push_back(dense(row, col));
        i.push_back(static_cast<OSQPInt>(row));
      }
    }
    p.push_back(static_cast<OSQPInt>(x.size()));
    OSQPCscMatrix_set_data(&matrix, dense.rows(), dense.cols(), x.size(),
                          x.data(), i.data(), p.data());
  }
};
}  // namespace

class AccelerationMpc::Impl {
 public:
  explicit Impl(AccelerationMpcConfig c) : cfg(std::move(c)) {
    if (cfg.dt2_ns <= 0 || cfg.max_horizon_steps < 1 ||
        !positive(cfg.max_velocity) || !positive(cfg.max_acceleration) ||
        !positive(cfg.position_weight) || !nonnegative(cfg.velocity_weight) ||
        !positive(cfg.acceleration_weight) ||
        !nonnegative(cfg.acceleration_change_weight) ||
        cfg.max_iterations <= 0 || !positive(cfg.tolerance) ||
        !positive(cfg.time_limit_sec)) {
      throw std::invalid_argument("invalid acceleration MPC configuration");
    }
  }
  ~Impl() { clear(); }
  void clear() {
    if (solver) osqp_cleanup(solver);
    solver = nullptr;
    dimension = constraint_rows = 0;
    warm.clear();
  }
  AccelerationMpcResult solve(const PlanningState& start, const ReferenceGrid& r,
                              std::optional<double> previous) {
    // Preserve every existing rejection and QP operation order. Diagnostics
    // explain the first failing condition without introducing a recovery path.
    AccelerationMpcResult out;
    out.next = start;
    auto invalid = [&](const char* reason) {
      out.diagnostics.failure_reason = reason;
      return out;
    };
    if (!finite(start)) return invalid("invalid_start_state");
    if (previous && !std::isfinite(*previous))
      return invalid("nonfinite_previous_acceleration");
    if (r.time_ns.size() < 2) return invalid("reference_too_short");
    if (r.q.size() != r.time_ns.size()) return invalid("reference_position_size");
    if (r.v.size() != r.time_ns.size()) return invalid("reference_velocity_size");
    if (r.time_ns.front() != start.time_ns) return invalid("reference_start_time");
    if (r.time_ns.size() - 1 > static_cast<std::size_t>(cfg.max_horizon_steps))
      return invalid("reference_capacity_exceeded");
    if (std::abs(start.v) > cfg.max_velocity + 1e-9)
      return invalid("start_velocity_out_of_bounds");
    const auto first_period = r.first_control_period_ns.value_or(cfg.dt2_ns);
    if (first_period <= 0) return invalid("invalid_first_control_period");
    const auto block_index = [&](std::int64_t offset) {
      return offset < first_period ? std::int64_t{0}
          : 1 + (offset - first_period) / cfg.dt2_ns;
    };
    const int n = static_cast<int>(r.time_ns.size()) - 1;
    std::vector<double> h(n);
    std::vector<std::int64_t> block(n);
    int issued_endpoint = 0, equalities = 0;
    for (int k = 0; k <= n; ++k) {
      if (!std::isfinite(r.q[k])) return invalid("nonfinite_reference_position");
      if (!std::isfinite(r.v[k])) return invalid("nonfinite_reference_velocity");
      if (k > 0) {
        if (r.time_ns[k] <= r.time_ns[k - 1])
          return invalid("reference_time_not_increasing");
        const auto begin = r.time_ns[k - 1] - start.time_ns;
        const auto end = r.time_ns[k] - start.time_ns;
        const auto span = end - begin;
        // The evaluation grid may be finer than the actuator update period,
        // but must explicitly include every control-block boundary.
        if (begin < 0) return invalid("negative_reference_offset");
        if (span <= 0) return invalid("invalid_reference_interval");
        if (block_index(begin) != block_index(end - 1))
          return invalid("reference_crosses_control_boundary");
        h[k - 1] = seconds(span);
        block[k - 1] = block_index(begin);
        if (k > 1 && block[k - 1] == block[k - 2]) ++equalities;
        if (end == first_period) issued_endpoint = k;
      }
    }
    if (!issued_endpoint) return invalid("missing_first_control_endpoint");
    ControlInterval guard;
    if (cfg.stopping_distance_enabled) {
      if (!r.position_bounds) return invalid("missing_position_bounds");
      if (!validBounds(*r.position_bounds)) return invalid("invalid_position_bounds");
      guard = stoppableControl(start, cfg, *r.position_bounds, first_period);
      if (!guard.feasible) {
        out.status = AccelerationMpcStatus::kSolverFailure;
        out.boundary_infeasible = true;
        out.diagnostics.failure_reason = "stopping_boundary_infeasible";
        return out;
      }
    }

    // Condensed model: q = q_base + Bq*a, v = v_base + Bv*a.
    Eigen::MatrixXd bq = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd bv = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd eq(n), ev(n);
    for (int row = 0; row < n; ++row) {
      const double elapsed = seconds(r.time_ns[row + 1] - start.time_ns);
      eq[row] = start.q + start.v * elapsed - r.q[row + 1];
      ev[row] = start.v - r.v[row + 1];
      for (int col = 0; col <= row; ++col) {
        bq(row, col) = h[col] *
            (seconds(r.time_ns[row + 1] - r.time_ns[col]) - 0.5 * h[col]);
        bv(row, col) = h[col];
      }
    }
    // Every predicted state has the same tracking cost, including the last
    // state. The fixed t=0 error is constant and drops out of the condensed QP.
    // Only acceleration energy is integrated by interval duration.
    Eigen::VectorXd energy_weights(n);
    for (int i = 0; i < n; ++i) energy_weights[i] = h[i] / seconds(cfg.dt2_ns);
    Eigen::MatrixXd diff = Eigen::MatrixXd::Identity(n, n);
    for (int i = 1; i < n; ++i) diff(i, i - 1) = -1.0;
    Eigen::VectorXd offset = Eigen::VectorXd::Zero(n);
    if (previous) offset[0] = -*previous;
    else diff(0, 0) = 0.0;
    Eigen::MatrixXd p = 2.0 * (
        cfg.position_weight * bq.transpose() * bq +
        cfg.velocity_weight * bv.transpose() * bv +
        cfg.acceleration_change_weight * diff.transpose() * diff);
    p.diagonal().array() += 2.0 * cfg.acceleration_weight * energy_weights.array();
    Eigen::VectorXd cost = 2.0 * (
        cfg.position_weight * bq.transpose() * eq +
        cfg.velocity_weight * bv.transpose() * ev +
        cfg.acceleration_change_weight * diff.transpose() * offset);
    // Fine-grid accelerations within one publish period represent the same
    // actuator command. Equality rows enforce this in the optimization itself.
    const int rows = 2 * n + equalities;
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(rows, n);
    a.topRows(n).setIdentity();
    a.middleRows(n, n) = bv;
    int equality_row = 2 * n;
    for (int i = 1; i < n; ++i) {
      if (block[i] == block[i - 1]) {
        a(equality_row, i - 1) = -1.0;
        a(equality_row++, i) = 1.0;
      }
    }
    // Slight solver margin; final commands are independently checked below.
    const double amax = cfg.max_acceleration * (cfg.stopping_distance_enabled ? 1.0 : (1.0 - 1e-7));
    const double vmax = cfg.max_velocity;  // a=0 remains feasible at the bound.
    lower.assign(rows, -amax);
    upper.assign(rows, amax);
    for (int i = 0; i < n; ++i) {
      lower[n + i] = -vmax - start.v;
      upper[n + i] = vmax - start.v;
      if (cfg.stopping_distance_enabled) {
        // Normalize velocity rows to acceleration units for the protected
        // joint. Keep other joints' numerical behavior unchanged.
        const double sv = bv.row(i).cwiseAbs().maxCoeff();
        a.row(n + i) /= sv;
        lower[n + i] /= sv; upper[n + i] /= sv;
      }
    }
    for (int i = 2 * n; i < rows; ++i) lower[i] = upper[i] = 0.0;
    if (cfg.stopping_distance_enabled) {
      // The exact feasible interval may require full physical braking. Do not
      // intersect it with the artificial solver margin amax above.
      lower[0] = guard.lower;
      upper[0] = guard.upper;
    }
    linear.assign(cost.data(), cost.data() + n);
    if (!p.allFinite()) return invalid("nonfinite_hessian");
    if (!a.allFinite()) return invalid("nonfinite_constraint_matrix");
    if (!cost.allFinite()) return invalid("nonfinite_linear_cost");
    P.assign(p, true);
    A.assign(a, false);
    if (dimension != n || constraint_rows != rows) clear();
    if (!solver) {
      OSQPSettings settings;
      osqp_set_default_settings(&settings);
      settings.verbose = 0;
      settings.max_iter = cfg.max_iterations;
      settings.eps_abs = cfg.tolerance;
      settings.eps_rel = cfg.tolerance;
      settings.time_limit = cfg.time_limit_sec;
      settings.warm_starting = 1;
      if (cfg.stopping_distance_enabled) settings.rho = 1.0;
      const auto code = osqp_setup(&solver, &P.matrix, linear.data(), &A.matrix,
                                   lower.data(), upper.data(), rows, n, &settings);
      out.diagnostics.api_stage = "setup";
      out.diagnostics.api_return_code = code;
      if (code != 0 || !solver) {
        snapshotInfo(solver, out.diagnostics);
        out.diagnostics.failure_reason = code != 0 ? "osqp_setup_error"
                                                   : "osqp_missing_workspace";
        clear();
        out.status = AccelerationMpcStatus::kSolverFailure;
        return out;
      }
      dimension = n;
      constraint_rows = rows;
    } else {
      // Keep the original short circuit: a failed matrix update must not be
      // followed by a vector update. Save the failing code before cleanup.
      auto code = osqp_update_data_mat(solver, P.x.data(), nullptr, P.x.size(),
                                      A.x.data(), nullptr, A.x.size());
      const bool matrix_update_failed = code != 0;
      out.diagnostics.api_stage = "update_matrix";
      out.diagnostics.api_return_code = code;
      if (code == 0) {
        code = osqp_update_data_vec(solver, linear.data(), lower.data(), upper.data());
        out.diagnostics.api_stage = "update_vector";
        out.diagnostics.api_return_code = code;
      }
      if (code != 0) {
        // This info can belong to the preceding solve; solve_called remains
        // false so a previous OSQP_SOLVED never describes this failed update.
        snapshotInfo(solver, out.diagnostics);
        out.diagnostics.failure_reason =
            matrix_update_failed ? "osqp_update_matrix_error"
                                 : "osqp_update_vector_error";
        clear();
        out.status = AccelerationMpcStatus::kSolverFailure;
        return out;
      }
    }
    if (warm.size() == static_cast<std::size_t>(n)) {
      // Shift one complete publish interval, not one fine-grid sample.
      std::rotate(warm.begin(), warm.begin() + issued_endpoint, warm.end());
      std::fill(warm.end() - issued_endpoint, warm.end(), 0.0);
      osqp_warm_start(solver, warm.data(), nullptr);
    }
    const auto begin = std::chrono::steady_clock::now();
    const auto code = osqp_solve(solver);
    out.solve_time_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    out.iterations = solver->info ? solver->info->iter : 0;
    out.diagnostics.api_stage = "solve";
    out.diagnostics.api_return_code = code;
    out.diagnostics.solve_called = true;
    out.diagnostics.solve_wall_time_sec = out.solve_time_sec;
    snapshotInfo(solver, out.diagnostics);
    if (code != 0 || !solver->info || solver->info->status_val != OSQP_SOLVED ||
        !solver->solution || !solver->solution->x) {
      out.status = AccelerationMpcStatus::kSolverFailure;
      if (code != 0) out.diagnostics.failure_reason = "osqp_solve_api_error";
      else if (!solver->info) out.diagnostics.failure_reason = "osqp_missing_info";
      else if (solver->info->status_val != OSQP_SOLVED)
        out.diagnostics.failure_reason = "osqp_status_not_solved";
      else if (!solver->solution)
        out.diagnostics.failure_reason = "osqp_missing_solution";
      else out.diagnostics.failure_reason = "osqp_missing_solution_vector";
      return out;
    }
    warm.assign(solver->solution->x, solver->solution->x + n);
    PlanningState state = start;
    out.prediction.push_back(start);
    const double tolerance = 20.0 * cfg.tolerance *
        (1.0 + std::max(cfg.max_velocity, cfg.max_acceleration));
    for (int first = 0; first < n;) {
      int last = first + 1;
      while (last < n && block[last] == block[first]) ++last;
      double control = 0.0;
      for (int i = first; i < last; ++i) {
        if (!std::isfinite(warm[i]) || std::abs(warm[i] - warm[first]) > tolerance) {
          out.status = AccelerationMpcStatus::kSolverFailure;
          out.diagnostics.failure_reason = !std::isfinite(warm[i])
              ? "solution_nonfinite" : "solution_control_block_mismatch";
          return out;
        }
        control += warm[i] / (last - first);
      }
      // Project numerical roundoff once for the WHOLE control block. Clipping
      // individual 10 ms controls would break the exact a0 == a1 contract.
      const double duration = seconds(r.time_ns[last] - r.time_ns[first]);
      const auto interval = velocityLimitedControl(state, cfg, duration);
      double lo = interval.lower;
      double hi = interval.upper;
      if (cfg.stopping_distance_enabled && first == 0) {
        lo = std::max(lo, guard.lower);
        hi = std::min(hi, guard.upper);
      }
      if (lo > hi || control < lo - tolerance || control > hi + tolerance) {
        out.status = AccelerationMpcStatus::kSolverFailure;
        out.diagnostics.failure_reason = lo > hi ? "solution_control_infeasible"
                                                 : "solution_control_out_of_bounds";
        return out;
      }
      control = std::clamp(control, lo, hi);
      for (int i = first; i < last; ++i) {
        state = integrate(state, control, r.time_ns[i + 1]);
        if (!finite(state)) {
          out.status = AccelerationMpcStatus::kSolverFailure;
          out.diagnostics.failure_reason = "prediction_nonfinite";
          return out;
        }
        out.acceleration_plan.push_back(control);
        out.prediction.push_back(state);
      }
      first = last;
    }
    out.status = AccelerationMpcStatus::kSolved;
    out.acceleration = out.acceleration_plan.front();
    out.next = out.prediction[issued_endpoint];
    return out;
  }
  AccelerationMpcConfig cfg;
  OSQPSolver* solver{nullptr};
  int dimension{0}, constraint_rows{0};
  Csc P, A;
  std::vector<OSQPFloat> linear, lower, upper, warm;
};

const char* accelerationMpcOsqpStatusName(std::int64_t status) noexcept {
  switch (status) {
    case -1: return "not_available";
    case OSQP_SOLVED: return "OSQP_SOLVED";
    case OSQP_SOLVED_INACCURATE: return "OSQP_SOLVED_INACCURATE";
    case OSQP_PRIMAL_INFEASIBLE: return "OSQP_PRIMAL_INFEASIBLE";
    case OSQP_PRIMAL_INFEASIBLE_INACCURATE:
      return "OSQP_PRIMAL_INFEASIBLE_INACCURATE";
    case OSQP_DUAL_INFEASIBLE: return "OSQP_DUAL_INFEASIBLE";
    case OSQP_DUAL_INFEASIBLE_INACCURATE:
      return "OSQP_DUAL_INFEASIBLE_INACCURATE";
    case OSQP_MAX_ITER_REACHED: return "OSQP_MAX_ITER_REACHED";
    case OSQP_TIME_LIMIT_REACHED: return "OSQP_TIME_LIMIT_REACHED";
    case OSQP_NON_CVX: return "OSQP_NON_CVX";
    case OSQP_SIGINT: return "OSQP_SIGINT";
    case OSQP_UNSOLVED: return "OSQP_UNSOLVED";
    default: return "unknown";
  }
}

AccelerationMpc::AccelerationMpc(AccelerationMpcConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}
AccelerationMpc::~AccelerationMpc() = default;
AccelerationMpc::AccelerationMpc(AccelerationMpc&&) noexcept = default;
AccelerationMpc& AccelerationMpc::operator=(AccelerationMpc&&) noexcept = default;
void AccelerationMpc::reset() { impl_->clear(); }
const AccelerationMpcConfig& AccelerationMpc::config() const noexcept { return impl_->cfg; }
AccelerationMpcResult AccelerationMpc::solve(
    const PlanningState& start, const ReferenceGrid& reference, double previous) {
  return impl_->solve(start, reference, previous);
}

AccelerationMpcResult AccelerationMpc::solve(
    const PlanningState& start, const ReferenceGrid& reference) {
  return impl_->solve(start, reference, std::nullopt);
}

AccelerationMpcResult AccelerationMpc::applyAcceleration(const PlanningState& start,
    double acceleration, std::optional<PositionBounds> bounds, std::int64_t period) const {
  AccelerationMpcResult result;
  result.next = start;
  const auto& cfg = impl_->cfg;
  if (!finite(start) || !std::isfinite(acceleration) || period <= 0 ||
      start.time_ns > std::numeric_limits<std::int64_t>::max() - period ||
      std::abs(start.v) > cfg.max_velocity + 1e-9) {
    result.diagnostics.failure_reason = "invalid_acceleration_step";
    return result;
  }

  auto interval = velocityLimitedControl(start, cfg, seconds(period));
  if (cfg.stopping_distance_enabled) {
    interval = bounds ? stoppableControl(start, cfg, *bounds, period) : ControlInterval{};
    result.boundary_infeasible = !interval.feasible;
  }
  if (!interval.feasible) {
    result.diagnostics.failure_reason = "infeasible_acceleration_interval";
    return result;
  }

  const double applied = std::clamp(acceleration, interval.lower, interval.upper);
  const auto next = integrate(start, applied, start.time_ns + period);
  if (!finite(next)) {
    result.diagnostics.failure_reason = "nonfinite_acceleration_endpoint";
    return result;
  }
  result.next = next;
  result.acceleration = applied;
  result.status = AccelerationMpcStatus::kSolved;
  return result;
}

AccelerationMpcResult AccelerationMpc::brake(const PlanningState& start,
    std::optional<PositionBounds> bounds,
    std::optional<std::int64_t> first_control_period_ns) const {
  // This record describes execution of braking itself. The caller must retain
  // the failed solve diagnostics separately to preserve the trigger reason.
  AccelerationMpcResult result;
  result.next = start;
  const auto& cfg = impl_->cfg;
  const auto first_period = first_control_period_ns.value_or(cfg.dt2_ns);
  auto invalid = [&](const char* reason) {
    result.diagnostics.failure_reason = reason;
    return result;
  };
  if (first_period <= 0) return invalid("brake_invalid_first_control_period");
  if (!finite(start)) return invalid("brake_invalid_start_state");
  if (start.time_ns > std::numeric_limits<std::int64_t>::max() - first_period)
    return invalid("brake_endpoint_time_overflow");
  if (std::abs(start.v) > cfg.max_velocity + 1e-9)
    return invalid("brake_start_velocity_out_of_bounds");
  result.acceleration = std::clamp(-start.v / seconds(first_period),
                                   -cfg.max_acceleration, cfg.max_acceleration);
  result.boundary_infeasible = cfg.stopping_distance_enabled && !bounds;
  if (result.boundary_infeasible)
    result.diagnostics.failure_reason = "brake_missing_position_bounds";
  if (cfg.stopping_distance_enabled && bounds) {
    const auto interval = stoppableControl(start, cfg, *bounds, first_period);
    result.boundary_infeasible = !interval.feasible;
    if (!interval.feasible) {
      result.diagnostics.failure_reason = validBounds(*bounds)
          ? "brake_stopping_boundary_infeasible" : "brake_invalid_position_bounds";
    }
    if (interval.feasible) {
      result.acceleration = std::clamp(result.acceleration, interval.lower, interval.upper);
    }
    // An already-infeasible state cannot be repaired by clipping q. Apply
    // maximum feasible braking and explicitly report the lost guarantee.
  }
  result.next = integrate(start, result.acceleration, start.time_ns + first_period);
  if (!finite(result.next)) return invalid("brake_prediction_nonfinite");
  result.status = AccelerationMpcStatus::kBraking;
  result.acceleration_plan = {result.acceleration};
  result.prediction = {start, result.next};
  return result;
}

std::vector<std::int64_t> AccelerationMpc::timeGrid(
    std::int64_t start, std::int64_t end, std::int64_t dt, int max_steps) {
  if (start < 0 || end <= start || dt <= 0 || max_steps < 1) {
    throw std::invalid_argument("invalid reference grid interval");
  }
  const auto span = end - start;
  const auto count = span / dt + (span % dt != 0);
  if (count > max_steps) throw std::invalid_argument("reference exceeds MPC capacity");
  std::vector<std::int64_t> grid{start};
  for (std::int64_t i = 0; i < count; ++i) {
    grid.push_back(end - grid.back() <= dt ? end : grid.back() + dt);
  }
  return grid;
}
std::vector<std::int64_t> AccelerationMpc::predictionTimeGrid(
    std::int64_t start, std::int64_t end, std::int64_t reference_dt,
    std::int64_t control_dt, int max_steps) {
  if (start < 0 || end <= start || reference_dt <= 0 || control_dt <= 0 || max_steps < 1)
    throw std::invalid_argument("invalid reference/control grid");
  std::vector<std::int64_t> grid{start};
  while (grid.back() < end) {
    const auto current = grid.back();
    const auto to_reference = reference_dt - current % reference_dt;
    const auto to_control = control_dt - (current - start) % control_dt;
    grid.push_back(current + std::min({to_reference, to_control, end - current}));
    if (grid.size() - 1 > static_cast<std::size_t>(max_steps))
      throw std::invalid_argument("MPC evaluation grid exceeds capacity");
  }
  return grid;
}
}  // namespace force_control
