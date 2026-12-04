#include "preview_teacher.h"

#include "distillation_config.hpp"
#include "common/config/fifo_config.h"
#include "force_control/batch_trajectory.h"
#include "postprocess/analytic/analytic_postprocess.h"
#include "preprocess/adapters/analytic_preprocess.h"
#include "solver/analytic_ik/express/express_analytic_solver.h"

#include <osqp.h>

#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>

namespace {
using namespace mz2603_offline;

constexpr std::size_t kTargetFrames = MZ2603_PREVIEW_TARGET_FRAMES;
constexpr std::size_t kPoseValues = 2 * 7;
constexpr TimeNs kTargetPeriodNs = 20'000'000;
constexpr TimeNs kHorizonNs = (kTargetFrames - 1) * kTargetPeriodNs;
constexpr TimeNs kMaxStartNs =
    TimeNs(std::numeric_limits<std::int32_t>::max()) * kNanosPerSecond - kHorizonNs;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int kExact = 1, kApproximate = 2, kIkFailed = 3;
constexpr int kTracking = 1, kBraking = 3;
static_assert(kMpcJoints == MZ2603_PREVIEW_AXES && kBodyJoints == MZ2603_PREVIEW_BODY);
static_assert(kRollHeldJoints == MZ2603_PREVIEW_AXES_16);
static_assert(kMaxControlPeriodNs == kHorizonNs);

thread_local std::string last_error;
#if defined(OSQP_ENABLE_INTERRUPT)
// OSQP's interrupt handler is process-global in this build.
std::mutex osqp_mutex;
#endif

struct Waypoint {
  TimeNs time{};
  std::array<double, kPoseValues> pose{};
  std::array<double, kMpcJoints> position{};
  std::array<double, 2> elbow_angle{};
  std::array<std::array<double, 2>, 2> residual{};
  std::int32_t result{};
};

bool finiteValues(const double* values, std::size_t count) {
  return std::all_of(values, values + count, [](double v) { return std::isfinite(v); });
}

bool validTarget(const double* target) {
  if (!finiteValues(target, kPoseValues)) return false;
  for (std::size_t offset : {std::size_t{0}, std::size_t{7}}) {
    const auto* q = target + offset + 3;
    const double norm = std::hypot(std::hypot(q[0], q[1]), std::hypot(q[2], q[3]));
    if (!std::isfinite(norm) || norm <= 0.0) return false;
  }
  return true;
}

void reportStatus(Mz2603PreviewTick& out, Mz2603PreviewStatus status, TimeNs time,
                  std::string_view reason) {
  out.status = status;
  out.failure_stamp_ns = time;
  const auto n = std::min(reason.size(), sizeof(out.reason) - 1);
  std::copy_n(reason.data(), n, out.reason);
  out.reason[n] = '\0';
}

void writeWaypoint(const Waypoint& waypoint, std::size_t frame,
                   Mz2603PreviewTick& out) {
  out.ik_result[frame] = waypoint.result;
  std::copy(waypoint.position.begin(), waypoint.position.end(), out.ik_position[frame]);
  std::copy(waypoint.elbow_angle.begin(), waypoint.elbow_angle.end(),
            out.ik_elbow_angle[frame]);
  for (std::size_t hand = 0; hand < 2; ++hand)
    std::copy(waypoint.residual[hand].begin(), waypoint.residual[hand].end(),
              out.ik_residual[frame][hand]);
}

std::optional<fc::ReferenceGrid> referenceGrid(
    const std::array<Waypoint, kTargetFrames>& waypoints, std::size_t joint,
    const std::vector<TimeNs>& times, TimeNs period,
    std::optional<fc::PositionBounds> bounds) {
  fc::BatchTrajectory curve;
  std::vector<fc::PositionKnot> knots;
  for (const auto& waypoint : waypoints)
    knots.push_back({waypoint.time, waypoint.position[joint]});
  if (!curve.initialize(knots, false)) return std::nullopt;

  fc::ReferenceGrid grid;
  grid.position_bounds = bounds;
  grid.first_control_period_ns = period;
  grid.time_ns = times;
  for (auto time : grid.time_ns) {
    fc::ReferenceSample sample;
    if (!curve.sample(time, sample)) return std::nullopt;
    grid.q.push_back(sample.q);
    grid.v.push_back(sample.v);
  }
  return grid;
}

template <typename Operation>
int checked(const Operation& operation) {
  try {
    operation();
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
  } catch (...) {
    last_error = "Unknown preview teacher error";
  }
  return -1;
}
}  // namespace

struct Mz2603PreviewTeacher {
  Mz2603PreviewTeacher(const YAML::Node& ik_yaml, const YAML::Node& params,
                       const double* limits, bool hold_roll)
      : hold_roll(hold_roll) {
    const auto config = teleopConfig(params, limits);
    if (ns(config.control_period_sec) != kControlPeriodNs ||
        ns(config.input_period_sec) != kTargetPeriodNs ||
        config.acceleration_mpc.max_horizon_steps < kHorizonNs / kControlPeriodNs)
      throw std::invalid_argument(
          "Preview requires a 5 ms controller grid, 20 ms targets and an 80 ms horizon");
    axes_ = jointMpcAxes(config, hold_roll);

    const auto sampling = ik_yaml["wbs_solver"]["waist_sampling"];
    const auto waist_targets =
        sampling ? sampling["waist_heuristic_targets"] : YAML::Node{};
    if (waist_targets && waist_targets["yaw_from_hand_midpoint"].as<bool>(false) &&
        waist_targets["yaw_midpoint_source"].as<std::string>("target_pose") ==
            "measured_wrist")
      throw std::invalid_argument(
          "Preview yaw reference requires target_pose midpoint source");
    auto options = std::make_shared<ik::AnalyticOptions>();
    options->config = ik_yaml;
    const auto initialized = ik_.init({"analytic", options});
    if (initialized.status != ik::SolverStatus::Ready)
      throw std::invalid_argument(initialized.message);
    const auto waist = std::dynamic_pointer_cast<const ik::WaistIoDescription>(
        initialized.model_description);
    if (!waist) throw std::runtime_error("Missing Express waist descriptor");
    if (hold_roll && waist->lift)
      throw std::invalid_argument("The 16-axis teacher requires the rotational waist");
    postprocess_ = std::make_unique<ik::postprocess::AnalyticPostprocess>(*waist);
    preprocess_ = std::make_unique<ik::Preprocess>(ik::loadFifoOptions(ik_yaml));
    const auto general = loadGeneralConfig(ik_yaml["general_config"], true);
    adapter_ = std::make_shared<ik::AnalyticPreprocess>(
        *waist, general.target_pose_z_offset, true);
    adapter_->loadTargetPoseTransforms(ik_yaml);
    preprocess_->attach("analytic", adapter_);
  }

  void reset() {
    resetIk();
    for (auto& axis : axes_) axis.solver.reset();
    nominal_.reset();
    previous_period_ns_ = 0;
  }

  void step(TimeNs now, const double* q, const double* dq, const double* targets,
            const double* previous_applied_a, TimeNs period, Mz2603PreviewTick& out) {
    out = {};
    out.failure_stamp_ns = -1;
    if (now < 0 || now > kMaxStartNs)
      return reportStatus(out, MZ2603_PREVIEW_INVALID_INPUT, now, "invalid_time");
    if (!validControlPeriod(period))
      return reportStatus(out, MZ2603_PREVIEW_INVALID_INPUT, now,
                          "dt_ns_must_be_a_multiple_of_5ms_from_5ms_to_80ms");
    for (std::size_t i = 0; i < kTargetFrames; ++i)
      out.target_stamp_ns[i] = now + i * kTargetPeriodNs;
    out.control_start_ns = now;
    out.control_end_ns = now + period;

    const bool first = !nominal_;
    if (!first && now != nominal_->front().time_ns + previous_period_ns_)
      return reportStatus(out, MZ2603_PREVIEW_TIME_MISMATCH, now,
                          "expected_previous_control_end");
    if (first && previous_applied_a)
      return reportStatus(out, MZ2603_PREVIEW_INVALID_INPUT, now,
                          "unexpected_applied_acceleration_on_first_tick");
    if (!first && !previous_applied_a)
      return reportStatus(out, MZ2603_PREVIEW_INVALID_INPUT, now,
                          "missing_previous_applied_acceleration");
    std::array<double, kMpcJoints> previous_a{};
    if (!first) {
      std::copy_n(previous_applied_a, kMpcJoints, previous_a.begin());
      if (!finiteValues(previous_a.data(), kMpcJoints))
        return reportStatus(out, MZ2603_PREVIEW_INVALID_INPUT, now,
                            "nonfinite_previous_applied_acceleration");
    }
    const bool body_valid =
        finiteValues(q, kBodyJoints) && finiteValues(dq, kBodyJoints);
    if (first && !body_valid)
      return reportStatus(out, MZ2603_PREVIEW_INVALID_INPUT, now,
                          "nonfinite_body_state");

    const double h = static_cast<double>(previous_period_ns_) * 1e-9;
    std::array<fc::PlanningState, kMpcJoints> next{};
    for (const auto& mpc : axes_) {
      const auto axis = mpc.axis;
      if (first) {
        next[axis] = {now, q[axis], dq[axis]};
      } else {
        const auto& last = (*nominal_)[axis];
        const double a = previous_a[axis];
        // The executor already applied its limits to this acceleration.
        next[axis] = {now, last.q + last.v * h + 0.5 * a * h * h, last.v + a * h};
        if (!std::isfinite(next[axis].q) || !std::isfinite(next[axis].v))
          return reportStatus(out, MZ2603_PREVIEW_INVALID_INPUT, now,
                              "nonfinite_nominal_state");
      }
    }
    // Commit the executed interval before attempting to label the current tick.
    if (!first && period != previous_period_ns_) {
      // A new control grid invalidates the QP workspace and warm start.
      for (auto& axis : axes_) axis.solver.reset();
    }
    nominal_ = next;
    previous_period_ns_ = period;
    out.nominal_valid = 1;
    for (std::size_t axis = 0; axis < kMpcJoints; ++axis) {
      out.position_start[axis] = next[axis].q;
      out.velocity_start[axis] = next[axis].v;
      out.previous_acceleration[axis] = previous_a[axis];
    }
    if (!body_valid)
      return reportStatus(out, MZ2603_PREVIEW_INVALID_INPUT, now,
                          "nonfinite_body_state");

    std::array<Waypoint, kTargetFrames> waypoints{};
    for (std::size_t i = 0; i < kTargetFrames; ++i) {
      const auto* pose = targets + i * kPoseValues;
      const TimeNs time = out.target_stamp_ns[i];
      if (!validTarget(pose))
        return reportStatus(out, MZ2603_PREVIEW_INVALID_INPUT, time,
                            "invalid_dual_hand_target");
      waypoints[i].time = time;
      std::copy_n(pose, kPoseValues, waypoints[i].pose.begin());
    }

    resetIk();
    ik::AnalyticJointEvent feedback;
    feedback.name = bodyNames();
    feedback.position.assign(q, q + kBodyJoints);
    feedback.received_at = steadyTime(now);
    preprocess_->pushDecoded("analytic", feedback);

    std::shared_ptr<const ik::SolverState> history;
    for (std::size_t i = 0; i < kTargetFrames; ++i) {
      auto& waypoint = waypoints[i];
      const auto error = solveIk(waypoint, history, out.ik_calls);
      if (!error.empty()) {
        out.ik_result[i] = kIkFailed;
        return reportStatus(out, MZ2603_PREVIEW_IK_FAILED, waypoint.time, error);
      }
      writeWaypoint(waypoint, i, out);
    }

    const auto times = fc::AccelerationMpc::timeGrid(now, now + kHorizonNs,
                                                      kControlPeriodNs);
    for (auto& mpc : axes_) {
      const auto axis = mpc.axis;
      const auto& start = (*nominal_)[axis];
      const auto grid = referenceGrid(waypoints, axis, times, period, mpc.bounds);
      if (!grid)
        return reportStatus(out, MZ2603_PREVIEW_MPC_FAILED, now,
                            "invalid_mpc_reference");
      fc::AccelerationMpcResult plan;
      {
#if defined(OSQP_ENABLE_INTERRUPT)
        const std::lock_guard<std::mutex> lock(osqp_mutex);
#endif
        plan = mpc.solver.solve(start, *grid, previous_a[axis]);
      }
      if (plan.status == fc::AccelerationMpcStatus::kSolved) {
        out.acceleration[axis] = plan.acceleration;
        out.mpc_status[axis] = kTracking;
        continue;
      }
      const auto brake = mpc.solver.brake(start, mpc.bounds, period);
      if (brake.status != fc::AccelerationMpcStatus::kBraking)
        return reportStatus(out, MZ2603_PREVIEW_MPC_FAILED, now,
                            "invalid_brake_state: " + bodyNames()[axis]);
      out.acceleration[axis] = brake.acceleration;
      out.mpc_status[axis] = kBraking;
      if (out.status == MZ2603_PREVIEW_OK) {
        reportStatus(out, MZ2603_PREVIEW_BRAKING, now,
                     bodyNames()[axis] + ": " + plan.diagnostics.failure_reason);
      }
    }
  }

  const bool hold_roll;
  std::mutex mutex;

 private:
  void resetIk() {
    const auto result = ik_.reset({"preview IK window"});
    if (result.status != ik::SolverStatus::Ready)
      throw std::runtime_error(result.message);
    adapter_->discardTargetPose();
  }

  std::string solveIk(Waypoint& waypoint,
                      std::shared_ptr<const ik::SolverState>& history,
                      std::int32_t& calls) {
    ik::AnalyticPoseEvent event;
    event.stamp = stamp(waypoint.time);
    event.received_at = steadyTime(waypoint.time);
    for (std::size_t i = 0; i < 2; ++i) {
      const auto* p = waypoint.pose.data() + 7 * i;
      event.poses.push_back({{p[0], p[1], p[2]}, {p[3], p[4], p[5], p[6]}});
    }
    event.poses.push_back({{kNaN, kNaN, kNaN}, {kNaN, kNaN, kNaN, kNaN}});
    preprocess_->pushDecoded("analytic", event);
    const auto prepared =
        preprocess_->takePrepared("analytic", waypoint.time, waypoint.time);
    const auto input =
        std::dynamic_pointer_cast<const ik::AnalyticInput>(prepared.frame.payload);
    if (prepared.kind != ik::PreparedInput::Kind::Solve || !input ||
        !input->enabled[0] || !input->enabled[1])
      return "ik_target_or_seed_unavailable";
    ++calls;
    const auto solved = ik_.step(prepared.frame, {waypoint.time, history});
    const auto result =
        std::dynamic_pointer_cast<const ik::ExpressOutput>(solved.output);
    if (solved.status != ik::SolverStatus::Ready || !result)
      return solved.message.empty() ? "ik_solver_failed" : solved.message;
    if (!result->reported_success[0] || !result->reported_success[1] ||
        !result->publishable[0] || !result->publishable[1])
      return "ik_no_dual_hand_solution";
    if (hold_roll && result->geometry_waist[kWaistRollAxis] != 0.0)
      return "ik_roll_not_zero";

    ik::postprocess::AnalyticCommand command;
    command.waist = result->geometry_waist;
    command.left = result->joints[0];
    command.right = result->joints[1];
    command.stamp = event.stamp;
    // Apply the same joint direction and output sign as the ROS IK node. All
    // three waist references come from the geometry used to solve the hands.
    const ik::postprocess::TargetValidity validity{
        false, false, input->enabled, result->reported_success, {true, true, true}, {}};
    const auto masked = postprocess_->mask(command, validity);
    const auto encoded = masked ? postprocess_->prepare(*masked) : std::nullopt;
    if (!encoded || encoded->joints.position.size() < kMpcJoints ||
        !finiteValues(encoded->joints.position.data(), kMpcJoints))
      return "ik_reference_rejected";
    std::copy_n(encoded->joints.position.begin(), kMpcJoints,
                waypoint.position.begin());
    const auto& diagnostic = result->diagnostic;
    waypoint.elbow_angle = {diagnostic.candidate.left_theta,
                            diagnostic.candidate.right_theta};
    const auto& errors = diagnostic.diagnostic;
    waypoint.residual[0] = {errors.left.error.ep, errors.left.error.eo};
    waypoint.residual[1] = {errors.right.error.ep, errors.right.error.eo};
    waypoint.result = diagnostic.candidate.exact() ? kExact : kApproximate;
    ik::recordPublication(solved, true, history);
    return {};
  }

  ik::ExpressAnalyticSolver ik_;
  std::unique_ptr<ik::Preprocess> preprocess_;
  std::shared_ptr<ik::AnalyticPreprocess> adapter_;
  std::unique_ptr<ik::postprocess::AnalyticPostprocess> postprocess_;
  std::vector<JointMpc> axes_;
  std::optional<std::array<fc::PlanningState, kMpcJoints>> nominal_;
  TimeNs previous_period_ns_{};
};

namespace {
Mz2603PreviewTeacher* createTeacher(const char* ik_yaml, const char* mpc_yaml,
                                   const double* limits, bool hold_roll) {
  Mz2603PreviewTeacher* result = nullptr;
  checked([&] {
    if (!ik_yaml || !mpc_yaml || !limits)
      throw std::invalid_argument("Expected preview configuration and URDF limits");
    auto ik = YAML::LoadFile(ik_yaml);
    const auto params = YAML::LoadFile(mpc_yaml)["/**"]["ros__parameters"];
    if (hold_roll) {
      auto general = ik["general_config"];
      auto home = loadGeneralConfig(general, true).reset_home_waist_qpos;
      home[kWaistRollAxis] = 0.0;
      general["reset_home_waist_qpos"] = std::vector<float>(home.begin(), home.end());
      general["waist3_enabled"] = false;
      const auto model_limits = expandRollHeldLimits(limits);
      result = new Mz2603PreviewTeacher(ik, params, model_limits.data(), true);
    } else {
      result = new Mz2603PreviewTeacher(ik, params, limits, false);
    }
  });
  return result;
}
}  // namespace

extern "C" {
const char* mz2603_preview_error(void) { return last_error.c_str(); }

const char* mz2603_preview_joint_name(int32_t index) {
  if (index < 0 || static_cast<std::size_t>(index) >= kBodyJoints) return nullptr;
  return bodyNames()[index].c_str();
}

Mz2603PreviewTeacher* mz2603_preview_create_v4(
    const char* ik_yaml, const char* mpc_yaml, const double* urdf_limits) {
  return createTeacher(ik_yaml, mpc_yaml, urdf_limits, false);
}

void mz2603_preview_destroy(Mz2603PreviewTeacher* teacher) { delete teacher; }

int mz2603_preview_reset(Mz2603PreviewTeacher* teacher) {
  return checked([&] {
    if (!teacher) throw std::invalid_argument("Expected a preview teacher instance");
    const std::lock_guard<std::mutex> lock(teacher->mutex);
    teacher->reset();
  });
}

int mz2603_preview_step_v4(Mz2603PreviewTeacher* teacher, int64_t t_ns,
                           const double* q, const double* dq,
                           const double* target_pose, const double* previous_applied_a,
                           Mz2603PreviewTick* out) {
  return mz2603_preview_step_v5(teacher, t_ns, q, dq, target_pose, previous_applied_a,
                                kControlPeriodNs, out);
}

int mz2603_preview_step_v5(Mz2603PreviewTeacher* teacher, int64_t t_ns,
                           const double* q, const double* dq,
                           const double* target_pose, const double* previous_applied_a,
                           int64_t dt_ns, Mz2603PreviewTick* out) {
  return checked([&] {
    if (!teacher || teacher->hold_roll || !q || !dq || !target_pose || !out)
      throw std::invalid_argument(
          "Expected a 17-axis teacher, input arrays, and an output block");
    const std::lock_guard<std::mutex> lock(teacher->mutex);
    teacher->step(t_ns, q, dq, target_pose, previous_applied_a, dt_ns, *out);
  });
}

const char* mz2603_preview_joint_name_16(int32_t index) {
  return rollHeldJointName(index);
}

Mz2603PreviewTeacher* mz2603_preview_create_16(
    const char* ik_yaml, const char* mpc_yaml, const double* urdf_limits) {
  return createTeacher(ik_yaml, mpc_yaml, urdf_limits, true);
}

int mz2603_preview_step_16(Mz2603PreviewTeacher* teacher, int64_t t_ns,
                           const double* q, const double* dq,
                           const double* target_pose, const double* previous_applied_a,
                           int64_t dt_ns, Mz2603PreviewTick16* out) {
  return checked([&] {
    if (!teacher || !teacher->hold_roll || !q || !dq || !target_pose || !out)
      throw std::invalid_argument(
          "Expected a 16-axis teacher, input arrays, and an output block");
    std::array<double, kBodyJoints> model_q{}, model_dq{};
    std::array<double, kMpcJoints> model_a{};
    expandRollHeld(q, model_q.data());
    expandRollHeld(dq, model_dq.data());
    if (previous_applied_a) expandRollHeld(previous_applied_a, model_a.data());
    Mz2603PreviewTick model{};
    const std::lock_guard<std::mutex> lock(teacher->mutex);
    teacher->step(t_ns, model_q.data(), model_dq.data(), target_pose,
                  previous_applied_a ? model_a.data() : nullptr, dt_ns, model);

    selectRollHeld(model.acceleration, out->acceleration);
    selectRollHeld(model.position_start, out->position_start);
    selectRollHeld(model.velocity_start, out->velocity_start);
    selectRollHeld(model.previous_acceleration, out->previous_acceleration);
    for (std::size_t i = 0; i < kTargetFrames; ++i)
      selectRollHeld(model.ik_position[i], out->ik_position[i]);
    std::memcpy(out->ik_elbow_angle, model.ik_elbow_angle, sizeof(out->ik_elbow_angle));
    std::memcpy(out->ik_residual, model.ik_residual, sizeof(out->ik_residual));
    std::copy_n(model.target_stamp_ns, kTargetFrames, out->target_stamp_ns);
    out->control_start_ns = model.control_start_ns;
    out->control_end_ns = model.control_end_ns;
    out->failure_stamp_ns = model.failure_stamp_ns;
    out->status = model.status;
    std::copy_n(model.ik_result, kTargetFrames, out->ik_result);
    selectRollHeld(model.mpc_status, out->mpc_status);
    out->ik_calls = model.ik_calls;
    out->nominal_valid = model.nominal_valid;
    std::copy_n(model.reason, sizeof(out->reason), out->reason);
  });
}
}  // extern "C"
