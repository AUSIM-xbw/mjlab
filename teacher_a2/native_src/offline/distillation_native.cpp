#include "distillation_config.hpp"
#include "force_control/shared_trajectory.hpp"
#include "common/config/fifo_config.h"
#include "postprocess/analytic/analytic_postprocess.h"
#include "preprocess/adapters/analytic_preprocess.h"
#include "solver/analytic_ik/express/express_analytic_solver.h"

#include <osqp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fc = force_control;
using TimeNs = fc::TimeNs;
using Source = fc::SharedTrajectory::Source;
using namespace mz2603_offline;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr std::size_t kReferenceNodes = 13;  // initial state plus 60 ms / 5 ms

// Arrays at the C boundary use bodyNames() order, with MPC-only arrays ending
// before the two head joints. Python owns each output buffer for a full call.
struct TeacherFrame {
  double position[kBodyJoints], velocity[kBodyJoints], effort[kBodyJoints];
  double acceleration[kMpcJoints], position_start[kMpcJoints], velocity_start[kMpcJoints];
  std::int64_t playback[kMpcJoints], start[kMpcJoints], period[kMpcJoints];
  std::int64_t feedback[kMpcJoints];
  std::int32_t status[kMpcJoints];
  std::int32_t command_valid;
  double previous_acceleration[kMpcJoints];
  std::int64_t endpoint[kMpcJoints];
  std::int32_t reference_count[kMpcJoints];
  std::int64_t reference_stamp[kMpcJoints][kReferenceNodes];
  double reference_position[kMpcJoints][kReferenceNodes];
  double reference_velocity[kMpcJoints][kReferenceNodes];
  std::uint64_t sequence;
};

struct TeacherIkResult {
  std::int64_t stamp;
  std::int32_t result, admitted;
  char reason[160];
  double position[kMpcJoints];
  double elbow_angle[2];
  double residual[2][2];  // Per arm: metres and radians.
};

// Diagnostic side channel, leaving the deployed TeacherIkResult ABI unchanged.
struct DiagnosticIkRepair {
  std::int32_t available = 0;
  std::int32_t exact[2]{}, repaired[2]{};
  double translation[2][3]{};
};

struct NativeRuntime {
  NativeRuntime(YAML::Node ik_yaml, const YAML::Node& params, const char* urdf,
                const double* urdf_limits, TimeNs clock_origin)
      : ik_config(std::move(ik_yaml)), general(loadGeneralConfig(ik_config["general_config"], true)),
        trajectory_config(teleopConfig(params, urdf_limits)),
        delay(params["trajectory_mpc"]["teleop"]["playback_delay_sec"].as<double>()),
        workers(params["shared_trajectory"]["parallelism"].as<std::size_t>()),
        ros_origin(clock_origin),
        force(forceConfig(params, urdf)) {
#if defined(OSQP_ENABLE_INTERRUPT) || !defined(OSQP_ENABLE_PROFILING)
    // Distro OSQP can use a process-global interrupt handler. In that build
    // the original SharedTrajectory only supports serialized solver calls.
    workers = 1;
#endif
    const auto input_ns = ns(trajectory_config.input_period_sec);
    const auto prediction_ns = ns(trajectory_config.prediction_period_sec.value_or(
        trajectory_config.input_period_sec));
    const auto horizon_ns = ns(trajectory_config.prediction_horizon_sec.value_or(0));
    const auto delay_ns = ns(delay);
    const bool current = input_ns == 5'000'000 && prediction_ns == 5'000'000 &&
        horizon_ns == 15'000'000 && delay_ns == 25'000'000;
    native_200hz = current;
    const bool historical = input_ns == 20'000'000 &&
        horizon_ns == 60'000'000 && delay_ns == 80'000'000;
    if (ns(trajectory_config.control_period_sec) != kControlPeriodNs ||
        (!current && !historical) ||
        ik_config["general_config"]["robot_model"].as<std::string>()!="MZ2603_V1.1" ||
        ik_config["general_config"]["waist3_enabled"].as<bool>() ||
        general.reset_home_waist_qpos[2] != 0.0)
      throw std::invalid_argument("Expected zero-roll MZ2603 V1.1 with supported native timing");
    if (ros_origin <= ns(delay) ||
        ros_origin / kNanosPerSecond > std::numeric_limits<std::int32_t>::max())
      throw std::invalid_argument("Invalid ROS clock origin for streaming replay");
    for (const auto& group : trajectory_config.active_groups)
      if (group.type==fc::GroupType::kAccelerationLimited &&
          ns(group.playback_delay_sec.value_or(delay))!=delay_ns)
        throw std::invalid_argument("Controlled groups must share the reference clock");
    auto options = std::make_shared<ik::AnalyticOptions>();
    options->config = ik_config;
    const auto result = solver.init({"analytic", options});
    if (result.status != ik::SolverStatus::Ready) throw std::runtime_error(result.message);
    waist = std::dynamic_pointer_cast<const ik::WaistIoDescription>(result.model_description);
    if (!waist || waist->pose_trajectory_offset_ns != 0)
      throw std::runtime_error("Expected Express IK with source timestamp passthrough");
    const auto limits = params["whole_body_mpc"]["joint_limits"];
    for (std::size_t i = kMpcJoints; i < kBodyJoints; ++i) {
      const auto joint = limits[bodyNames()[i]];
      head_bounds[i - kMpcJoints] = {joint["q_min"].as<double>(), joint["q_max"].as<double>()};
    }
    reset();
  }

  void reset() {
    trajectory_sequence = 0;
    trajectory = std::make_unique<fc::SharedTrajectory>(trajectory_config, delay, workers);
    trajectory->setSource(Source::Ik, kReplayEpochNs, ros_origin);
    for (std::size_t i = kMpcJoints; i < kBodyJoints; ++i)
      trajectory->setTargetPositionBounds(bodyNames()[i], head_bounds[i - kMpcJoints]);
    preprocess = std::make_unique<ik::Preprocess>(ik::loadFifoOptions(ik_config));
    auto adapter = std::make_shared<ik::AnalyticPreprocess>(
        *waist, general.target_pose_z_offset, !native_200hz);
    preprocess->attach("analytic", adapter);
    adapter->configureReturnGateEvents(ik_config["solver_params"]);
    adapter->loadTargetPoseTransforms(ik_config);
    adapter->configureTargetPoseResync(general.target_pose_resync_timeout_sec);
    if (native_200hz)
      adapter->configureTargetPoseJumpFilter(general.target_pose_max_position_jump_m,
          general.target_pose_max_orientation_jump_rad, general.target_pose_arms_in_arm_base_link);
    output = std::make_unique<ik::postprocess::AnalyticPostprocess>(*waist);
    output->configure(general.enable_head_compensation, general.enable_head_follow_hand,
        loadHeadControlConfig(ik_config, general.enable_head_compensation || general.enable_head_follow_hand),
        loadHeadFollowHandConfig(ik_config, general.enable_head_follow_hand),
        general.target_pose_resync_timeout_sec, general.target_pose_arms_in_arm_base_link);
    solver.reset({"trajectory_reset"});
    history.reset();
    force.resetReference();
  }

  void solveTarget(const double* poses, TimeNs target_time, TimeNs available,
                   TimeNs ros_now, TimeNs steady_now, TeacherIkResult& ik_result,
                   const double* diagnostic_ik = nullptr, DiagnosticIkRepair* repair = nullptr) {
    ik_result = {};
    ik_result.stamp = target_time - ros_origin;
    ik_result.result = 3;  // Failed until a valid output plan is built.
    std::fill_n(ik_result.position, kMpcJoints, kNaN);
    std::fill_n(ik_result.elbow_angle, 2, kNaN);
    for (auto& arm : ik_result.residual) std::fill_n(arm, 2, kNaN);
    auto fail = [&ik_result](const std::string& reason) {
      reason.copy(ik_result.reason, sizeof(ik_result.reason) - 1);
    };
    ik::AnalyticPoseEvent event;
    event.stamp = stamp(target_time);
    event.received_at = steadyTime(available);
    event.guard_time = steadyTime(steady_now);
    for (int i = 0; i < 3; ++i) {
      const auto* p = poses + 7 * i;
      event.poses.push_back({{p[0], p[1], p[2]}, {p[3], p[4], p[5], p[6]}});
    }
    preprocess->pushDecoded("analytic", event);
    const auto prepared = preprocess->takePrepared("analytic", ros_now, steady_now);
    const auto pub = std::dynamic_pointer_cast<const ik::AnalyticPublication>(prepared.publication);
    if (prepared.kind != ik::PreparedInput::Kind::Solve || !pub)
      return fail("ik_feedback_or_target_unavailable");
    const auto& target = pub->target;
    if (!native_200hz && (!target.arm_pose_valid[0] || !target.arm_pose_valid[1]))
      return fail("invalid_dual_hand_target");
    const auto solved = solver.step(prepared.frame, {steady_now, history});
    const auto result = std::dynamic_pointer_cast<const ik::ExpressOutput>(solved.output);
    if (solved.status != ik::SolverStatus::Ready || !result)
      return fail(solved.message.empty() ? "ik_solver_failed" : solved.message);
    if (!native_200hz) for (int side = 0; side < 2; ++side) {
      if (!result->reported_success[side] || !result->publishable[side] ||
          !result->joints[side].allFinite()) return fail("ik_no_dual_hand_solution");
    }

    ik::postprocess::AnalyticCommand input;
    input.waist = result->waist_publish_input;
    input.left = result->publishable[0] ? result->joints[0] : pub->feedback.qpos.segment(3, 7).eval();
    input.right = result->publishable[1] ? result->joints[1] : pub->feedback.qpos.segment(10, 7).eval();
    input.gripper = {target.target_gripper[0], target.target_gripper[1]};
    input.pose_driven = true;
    input.stamp = *target.source_stamp;
    input.now = steadyTime(steady_now);
    HeadFollowTarget head;
    head.received_at = target.received_at;
    head.resync_required = target.resync_required;
    for (int side = 0; side < 2; ++side) {
      head.y[side] = result->body_hand_positions[side].y();
      head.valid[side] = target.arm_pose_valid[side] && result->body_hand_positions[side].allFinite();
    }
    input.head_target = &head;
    const ik::postprocess::TargetValidity validity{target.waist_orientation_valid,
        target.waist_height_valid, target.arm_pose_valid, result->publishable,
        result->waist_valid, result->held_target};
    const auto masked = output->mask(input, validity);
    const auto plan = masked ? output->prepare(*masked) : std::nullopt;
    if (!plan) return fail("ik_reference_rejected");

    // Leave the production publication untouched and avoid copying it in
    // ordinary streaming. Keep Express history separate from this intervention.
    std::optional<fc::transport::JointTrajectory> replacement;
    if (diagnostic_ik) {
      for (std::size_t i = 0; i < kRollHeldJoints; ++i) {
        if (!std::isfinite(diagnostic_ik[i])) return fail("diagnostic_ik_not_finite");
      }
      replacement = plan->trajectory;
      auto& point = replacement->points.front();
      for (std::size_t i = 0; i < replacement->joint_names.size(); ++i) {
        const auto axis = bodyIndex(replacement->joint_names[i]);
        if (axis<kMpcJoints && axis!=kWaistRollAxis)
          point.positions[i] = diagnostic_ik[axis < kWaistRollAxis ? axis : axis-1];
      }
    }
    const auto& trajectory_input = replacement ? *replacement : plan->trajectory;
    const auto& waypoint = trajectory_input.points.front();
    for (std::size_t i = 0; i < plan->trajectory.joint_names.size(); ++i) {
      const auto axis = bodyIndex(plan->trajectory.joint_names[i]);
      if (axis < kMpcJoints) ik_result.position[axis] = waypoint.positions[i];
    }
    const auto& selected = result->diagnostic.candidate;
    const auto& diagnostic = result->diagnostic.diagnostic;
    if (repair) {
      repair->available = 1;
      for (int side = 0; side < 2; ++side) {
        const auto& arm = side == 0 ? diagnostic.left : diagnostic.right;
        repair->exact[side] = side == 0 ? selected.left_exact : selected.right_exact;
        repair->repaired[side] = arm.collision_repaired;
        for (int axis = 0; axis < 3; ++axis)
          repair->translation[side][axis] = arm.target_translation_body[axis];
      }
    }
    ik_result.elbow_angle[0] = selected.left_theta;
    ik_result.elbow_angle[1] = selected.right_theta;
    ik_result.residual[0][0] = diagnostic.left.error.ep;
    ik_result.residual[0][1] = diagnostic.left.error.eo;
    ik_result.residual[1][0] = diagnostic.right.error.ep;
    ik_result.residual[1][1] = diagnostic.right.error.eo;

    // Publication commits the IK history even when the downstream trajectory
    // executor cannot admit this point, just as in the ROS path.
    output->commit(*plan);
    ik::recordPublication(solved, true, history);
    const bool any_success = result->reported_success[0] || result->reported_success[1];
    ik_result.result = !any_success ? 3 : result->diagnostic.candidate.exact() ? 1 : 2;
    ik_result.stamp = stampNs(plan->trajectory.header.stamp) - ros_origin;
    std::string reason;
    ik_result.admitted = trajectory->submit(trajectory_input, Source::Ik, steady_now, reason);
    if (!reason.empty()) fail(reason);
  }

  bool applyFeedforward(fc::transport::JointState& command, const fc::BodyCmdAux& aux) {
    return force.process({command.name, command.position, command.velocity, command.effort}, aux);
  }

  void tick(TimeNs elapsed, const double* q, const double* dq, TimeNs feedback_stamp,
            TimeNs feedback_available, const double* targets, const TimeNs* target_times,
            const TimeNs* arrivals, std::size_t target_count,
            TeacherFrame& frame, TeacherIkResult* ik_results,
            const double* diagnostic_ik = nullptr,
            const fc::SharedTrajectory::DiagnosticGrids* diagnostic_grids = nullptr) {
    if (feedback_stamp <= -ros_origin || feedback_available < -kReplayEpochNs ||
        feedback_stamp > feedback_available ||
        feedback_available > elapsed)
      throw std::invalid_argument("Feedback is not available on this decision tick");
    for (std::size_t i = 0; i < target_count; ++i) {
      if (target_times[i] <= -ros_origin || arrivals[i] < -kReplayEpochNs ||
          target_times[i] > arrivals[i] ||
          arrivals[i] > elapsed || (i && arrivals[i] < arrivals[i - 1]))
        throw std::invalid_argument("Target is not available on this decision tick");
    }
    // Express computes waist motion history from the original sec/nanosec
    // stamp. Rebasing that stamp changes the floating-point finite differences.
    const auto ros_now = ros_origin + elapsed;
    const auto steady_now = kReplayEpochNs + elapsed;
    frame = {};
    std::fill_n(frame.acceleration, kMpcJoints, kNaN);
    std::fill_n(frame.position_start, kMpcJoints, kNaN);
    std::fill_n(frame.velocity_start, kMpcJoints, kNaN);
    std::fill_n(frame.position, kBodyJoints, kNaN);
    std::fill_n(frame.velocity, kBodyJoints, kNaN);
    std::fill_n(frame.effort, kBodyJoints, kNaN);
    std::fill_n(frame.previous_acceleration,kMpcJoints,kNaN);
    std::fill_n(frame.endpoint,kMpcJoints,-1);
    for (std::size_t axis=0;axis<kMpcJoints;++axis) {
      std::fill_n(frame.reference_stamp[axis],kReferenceNodes,-1);
      std::fill_n(frame.reference_position[axis],kReferenceNodes,kNaN);
      std::fill_n(frame.reference_velocity[axis],kReferenceNodes,kNaN);
    }

    fc::transport::JointState measured;
    measured.header.stamp = stamp(ros_origin + feedback_stamp);
    measured.name = bodyNames();
    measured.position.assign(q, q + kBodyJoints);
    measured.velocity.assign(dq, dq + kBodyJoints);
    // Roll is a physically locked axis, not a learned or noisy input.
    measured.position[kWaistRollAxis] = 0.0;
    measured.velocity[kWaistRollAxis] = 0.0;
    trajectory->observe(measured, kReplayEpochNs + feedback_available);
    ik::AnalyticJointEvent feedback;
    feedback.name = measured.name;
    feedback.position = measured.position;
    feedback.received_at = steadyTime(kReplayEpochNs + feedback_available);
    preprocess->pushDecoded("analytic", feedback);
    if (record_ik_repairs) ik_repairs.assign(target_count, {});
    for (std::size_t i = 0; i < target_count; ++i) {
      solveTarget(targets + 21 * i, ros_origin + target_times[i],
                  kReplayEpochNs + arrivals[i], ros_now, steady_now, ik_results[i],
                  diagnostic_ik ? diagnostic_ik + kRollHeldJoints*i : nullptr,
                  record_ik_repairs ? &ik_repairs[i] : nullptr);
    }

    auto result = diagnostic_grids
        ? trajectory->processDiagnostic(ros_now, steady_now, *diagnostic_grids)
        : trajectory->process(ros_now, steady_now);
    trajectory_sequence = result.reference.sequence;
    frame.sequence = ++last_sequence;
    frame.command_valid = applyFeedforward(result.command,
        {{result.acceleration.name, result.acceleration.value}, true, result.reference});
    if (frame.command_valid) {
      for (std::size_t i = 0; i < result.command.name.size(); ++i) {
        const auto axis = bodyIndex(result.command.name[i]);
        if (axis >= kBodyJoints) continue;
        frame.position[axis] = result.command.position[i];
        frame.velocity[axis] = result.command.velocity[i];
        frame.effort[axis] = result.command.effort[i];
      }
    }
    for (const auto& sample : trajectory->accelerationSamples()) {
      const auto axis = bodyIndex(sample.name);
      frame.acceleration[axis] = sample.acceleration;
      frame.position_start[axis] = sample.start.q;
      frame.velocity_start[axis] = sample.start.v;
      frame.playback[axis] = sample.reference_time_ns - ros_origin;
      frame.start[axis] = sample.start.time_ns - ros_origin;
      frame.period[axis] = sample.integration_period_ns;
      frame.feedback[axis] = stampNs(sample.feedback_stamp) - ros_origin;
      frame.status[axis] = static_cast<std::int32_t>(sample.status);
      frame.previous_acceleration[axis] = sample.previous_acceleration;
    }
    for (const auto& diagnostic:trajectory->diagnostics()) {
      const auto axis=bodyIndex(diagnostic.name);
      if (axis>=kMpcJoints) continue;
      frame.endpoint[axis]=diagnostic.state.time_ns-ros_origin;
      // SharedTrajectory can sample its constant startup curve for diagnostics.
      // A Hold does not submit those knots to the MPC solver.
      if (frame.status[axis] == static_cast<int>(fc::SharedTrajectory::AccelerationStatus::Hold))
        continue;
      const auto& grid=diagnostic.reference;
      if (grid.time_ns.size()>kReferenceNodes)
        throw std::runtime_error("Unexpected reference grid length");
      frame.reference_count[axis]=static_cast<std::int32_t>(grid.time_ns.size());
      for (std::size_t i=0;i<grid.time_ns.size();++i) {
        frame.reference_stamp[axis][i]=grid.time_ns[i]-ros_origin;
        frame.reference_position[axis][i]=grid.q[i];
        frame.reference_velocity[axis][i]=grid.v[i];
      }
    }
  }

  void commit(std::uint64_t sequence,const double* q,const double* v,
              const double* a,const TimeNs* endpoint,bool independent_execution=false) {
    if (!trajectory_sequence || sequence!=last_sequence || sequence==committed_sequence)
      throw std::invalid_argument("Stale or duplicate execution receipt");
    std::vector<fc::SharedTrajectory::ExecutedAcceleration> executed;
    for (std::size_t i=0;i<kMpcJoints;++i)
      executed.push_back({bodyNames()[i],{ros_origin+endpoint[i],q[i],v[i]},a[i]});
    trajectory->commitExecutedAcceleration(trajectory_sequence,executed,independent_execution);
    committed_sequence=sequence;
  }

  bool record_ik_repairs = false;
  std::vector<DiagnosticIkRepair> ik_repairs;
  std::uint64_t last_sequence{}, committed_sequence{}, trajectory_sequence{};
  YAML::Node ik_config;
  MQ02GeneralConfig general;
  fc::TrajectoryConfig trajectory_config;
  double delay;
  std::size_t workers;
  TimeNs ros_origin;
  std::array<fc::PositionBounds, kBodyJoints - kMpcJoints> head_bounds;
  ik::ExpressAnalyticSolver solver;
  std::shared_ptr<const ik::WaistIoDescription> waist;
  std::shared_ptr<const ik::SolverState> history;
  bool native_200hz{false};
  std::unique_ptr<ik::Preprocess> preprocess;
  std::unique_ptr<ik::postprocess::AnalyticPostprocess> output;
  std::unique_ptr<fc::SharedTrajectory> trajectory;
  fc::TargetFeedforward force;
};

struct DiagnosticMpc {
  explicit DiagnosticMpc(const YAML::Node& params, const double* limits)
      : axes(executionAxes(teleopConfig(params, limits))) {}
  std::vector<JointMpc> axes;
};

struct DiagnosticSolution {
  double acceleration, max_abs_a, max_abs_v;
  double endpoint_q, endpoint_v;
  std::int32_t status, active_constraints;
};

thread_local std::string last_error;
template <typename Operation>
int checked(const Operation& operation) {
  try {
    operation();
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
  } catch (...) {
    last_error = "Unknown native runtime error";
  }
  return -1;
}
}  // namespace

extern "C" {

const char* mz2603_error() { return last_error.c_str(); }
// The streaming ABI stays compatible. Identify the IK revision independently.
const char* mz2603_teacher_revision() { return "A2"; }
const char* mz2603_teacher_ik_source_commit() {
  return "6deb116bd8eb453c0e0ceeacb9c3212fd67687c8";
}
int mz2603_stream_abi_version() { return 2; }
const char* mz2603_joint_name(int index) { return bodyNames().at(index).c_str(); }

NativeRuntime* mz2603_create_stream_at(const char* ik_file, const char* mpc_file,
                                       const char* urdf, const double* limits,
                                       TimeNs clock_origin) {
  NativeRuntime* runtime = nullptr;
  checked([&] {
    const auto params = YAML::LoadFile(mpc_file)["/**"]["ros__parameters"];
    runtime = new NativeRuntime(YAML::LoadFile(ik_file), params, urdf, limits, clock_origin);
  });
  return runtime;
}

void mz2603_destroy(NativeRuntime* runtime) { delete runtime; }
int mz2603_reset(NativeRuntime* runtime) { return checked([&] { runtime->reset(); }); }
double mz2603_playback_delay(NativeRuntime* runtime) { return runtime->delay; }
std::int64_t mz2603_ik_offset(NativeRuntime* runtime) { return runtime->waist->pose_trajectory_offset_ns; }
int mz2603_solver_workers(NativeRuntime* runtime) { return static_cast<int>(runtime->workers); }
double mz2603_solver_statistics(NativeRuntime* runtime, std::uint64_t* counts) {
  const auto stats = runtime->trajectory->solverStatistics();
  counts[0] = stats.setups;
  counts[1] = stats.matrix_updates;
  counts[2] = stats.solves;
  counts[3] = stats.failed_batches;
  counts[4] = stats.rejected_axes;
  return stats.solve_time_sec;
}

int mz2603_teacher_step(NativeRuntime* runtime, TimeNs elapsed, const double* q,
                        const double* dq, TimeNs feedback_stamp, TimeNs feedback_available,
                        const double* targets, const TimeNs* target_times,
                        const TimeNs* arrivals, std::size_t target_count,
                        TeacherFrame* result, TeacherIkResult* ik_results) {
  return checked([&] {
    runtime->tick(elapsed, q, dq, feedback_stamp, feedback_available, targets,
                  target_times, arrivals, target_count, *result, ik_results);
  });
}

void mz2603_diagnostic_enable_ik_repairs(NativeRuntime* runtime) {
  runtime->record_ik_repairs = true;
}

int mz2603_diagnostic_ik_repairs(const NativeRuntime* runtime, DiagnosticIkRepair* out,
                                 std::size_t count) {
  return checked([&] {
    if (!runtime->record_ik_repairs || count != runtime->ik_repairs.size())
      throw std::runtime_error("IK repair diagnostics do not match the last tick");
    std::copy(runtime->ik_repairs.begin(), runtime->ik_repairs.end(), out);
  });
}

int mz2603_diagnostic_step(NativeRuntime* runtime, TimeNs elapsed, const double* q,
                        const double* v, TimeNs feedback_stamp, TimeNs feedback_available,
                        const double* poses, const TimeNs* stamps, const TimeNs* arrivals,
                        std::size_t size, TeacherFrame* frame, TeacherIkResult* ik_results,
                        const double* ik_q, const TimeNs* ref_stamp,
                        const double* ref_q, const double* ref_v) {
  return checked([&] {
    fc::SharedTrajectory::DiagnosticGrids grids;
    if (ref_q) {
      for (std::size_t j=0; j<kRollHeldJoints; ++j) {
        auto& grid=grids[bodyNames()[rollHeldAxis(j)]];
        for (std::size_t k=0; k<kReferenceNodes; ++k) {
          const auto i=k*kRollHeldJoints+j;
          if (!std::isfinite(ref_q[i]) || !std::isfinite(ref_v[i])) continue;
          if (!grid.time_ns.empty() && ref_stamp[k]+runtime->ros_origin<=grid.time_ns.back())
            throw std::invalid_argument("Diagnostic preview stamps must increase");
          grid.time_ns.push_back(ref_stamp[k]+runtime->ros_origin);
          grid.q.push_back(ref_q[i]);
          grid.v.push_back(ref_v[i]);
        }
      }
    }
    runtime->tick(elapsed,q,v,feedback_stamp,feedback_available,poses,stamps,arrivals,
                  size,*frame,ik_results,ik_q,ref_q ? &grids : nullptr);
  });
}

DiagnosticMpc* mz2603_diagnostic_mpc_create(const char* mpc_file, const double* limits) {
  DiagnosticMpc* result=nullptr;
  checked([&] {
    const auto params=YAML::LoadFile(mpc_file)["/**"]["ros__parameters"];
    result=new DiagnosticMpc(params,limits);
  });
  return result;
}

void mz2603_diagnostic_mpc_destroy(DiagnosticMpc* probe) { delete probe; }

int mz2603_diagnostic_mpc_solve(DiagnosticMpc* probe, const TimeNs* start,
    const TimeNs* period, const double* q, const double* v, const double* previous_a,
    const std::int32_t* count, const TimeNs* ref_stamp, const double* ref_q,
    const double* ref_v, DiagnosticSolution* output) {
  return checked([&] {
    for (auto& joint : probe->axes) {
      const auto axis=joint.axis < kWaistRollAxis ? joint.axis : joint.axis-1;
      auto& out=output[axis];
      out={kNaN,kNaN,kNaN,kNaN,kNaN,static_cast<int>(fc::AccelerationMpcStatus::kInvalidInput),0};
      if (count[axis]<2 || count[axis]>static_cast<int>(kReferenceNodes)) continue;
      const auto nodes=count[axis];
      const auto k=axis*kReferenceNodes;
      fc::ReferenceGrid grid{
          {ref_stamp+k,ref_stamp+k+nodes},{ref_q+k,ref_q+k+nodes},
          {ref_v+k,ref_v+k+nodes},joint.bounds,period[axis]};
      // No perturbation inherits the workspace of a preceding perturbation.
      joint.solver.reset();
      const auto result=joint.solver.solve({start[axis],q[axis],v[axis]},grid,previous_a[axis]);
      const auto& cfg=joint.solver.config();
      out.status=static_cast<int>(result.status);
      out.active_constraints=result.boundary_infeasible ? 4 : 0;
      if (result.status!=fc::AccelerationMpcStatus::kSolved) continue;
      out.acceleration=result.acceleration;
      out.endpoint_q=result.next.q;
      out.endpoint_v=result.next.v;
      out.max_abs_a=std::abs(result.acceleration);
      for (const auto a : result.acceleration_plan)
        out.max_abs_a=std::max(out.max_abs_a,std::abs(a));
      out.max_abs_v=std::abs(result.next.v);
      for (const auto& state : result.prediction)
        out.max_abs_v=std::max(out.max_abs_v,std::abs(state.v));
      if (out.max_abs_a>=cfg.max_acceleration-1e-4) out.active_constraints|=1;
      if (out.max_abs_v>=cfg.max_velocity-1e-5) out.active_constraints|=2;
    }
  });
}

int mz2603_commit_student_execution(NativeRuntime* runtime,std::uint64_t sequence,
    const double* q,const double* v,const double* a,const TimeNs* endpoint) {
  return checked([&] { runtime->commit(sequence,q,v,a,endpoint,true); });
}
int mz2603_commit_execution(NativeRuntime* runtime,std::uint64_t sequence,
    const double* q,const double* v,const double* a,const TimeNs* endpoint) {
  return checked([&] { runtime->commit(sequence,q,v,a,endpoint); });
}

}  // extern "C"
