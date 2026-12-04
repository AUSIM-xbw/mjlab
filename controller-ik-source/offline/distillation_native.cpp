#include "acceleration_execution.hpp"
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
constexpr TimeNs kOrigin = kNanosPerSecond;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Arrays at the C boundary use bodyNames() order, with MPC-only arrays ending
// before the two head joints. Python owns each output buffer for a full call.
struct TeacherFrame {
  double position[kBodyJoints], velocity[kBodyJoints], effort[kBodyJoints];
  double acceleration[kMpcJoints], position_start[kMpcJoints], velocity_start[kMpcJoints];
  std::int64_t playback[kMpcJoints], start[kMpcJoints], period[kMpcJoints];
  std::int64_t feedback[kMpcJoints];
  std::int32_t status[kMpcJoints];
  std::int64_t ik_stamp;
  std::int32_t ik_result, ik_admitted, command_valid;
  char ik_reason[160];
};

// A separate snapshot keeps the teacher tick ABI compatible with older callers.
struct TeacherIkDiagnostics {
  double position[kMpcJoints];
  double elbow_angle[2];
  double residual[2][2];  // Per arm: metres and radians.
};

struct NativeRuntime {
  NativeRuntime(YAML::Node ik_yaml, const YAML::Node& params, const char* urdf,
                const double* urdf_limits)
      : ik_config(std::move(ik_yaml)), general(loadGeneralConfig(ik_config["general_config"], true)),
        trajectory_config(teleopConfig(params, urdf_limits)),
        delay(params["trajectory_mpc"]["teleop"]["playback_delay_sec"].as<double>()),
        workers(params["shared_trajectory"]["parallelism"].as<std::size_t>()),
        force(forceConfig(params, urdf)) {
#if defined(OSQP_ENABLE_INTERRUPT) || !defined(OSQP_ENABLE_PROFILING)
    // Distro OSQP can use a process-global interrupt handler. In that build
    // the original SharedTrajectory only supports serialized solver calls.
    workers = 1;
#endif
    if (ns(trajectory_config.control_period_sec) != 5'000'000 ||
        ns(trajectory_config.input_period_sec) != 20'000'000)
      throw std::invalid_argument("MZ2603 dataset requires 200 Hz control and 50 Hz targets");
    auto options = std::make_shared<ik::AnalyticOptions>();
    options->config = ik_config;
    const auto result = solver.init({"analytic", options});
    if (result.status != ik::SolverStatus::Ready) throw std::runtime_error(result.message);
    waist = std::dynamic_pointer_cast<const ik::WaistIoDescription>(result.model_description);
    if (!waist) throw std::runtime_error("Missing Express waist descriptor");
    integrators = jointMpcAxes(trajectory_config);
    const auto limits = params["whole_body_mpc"]["joint_limits"];
    for (std::size_t i = kMpcJoints; i < kBodyJoints; ++i) {
      const auto joint = limits[bodyNames()[i]];
      head_bounds[i - kMpcJoints] = {joint["q_min"].as<double>(), joint["q_max"].as<double>()};
    }
    reset();
  }

  void reset() {
    clearIkDiagnostics();
    trajectory = std::make_unique<fc::SharedTrajectory>(trajectory_config, delay, workers);
    trajectory->setSource(Source::Ik, kOrigin, kOrigin);
    for (std::size_t i = kMpcJoints; i < kBodyJoints; ++i)
      trajectory->setTargetPositionBounds(bodyNames()[i], head_bounds[i - kMpcJoints]);
    preprocess = std::make_unique<ik::Preprocess>(ik::loadFifoOptions(ik_config));
    auto adapter = std::make_shared<ik::AnalyticPreprocess>(*waist, general.target_pose_z_offset, true);
    preprocess->attach("analytic", adapter);
    adapter->configureReturnGateEvents(ik_config["solver_params"]);
    adapter->loadTargetPoseTransforms(ik_config);
    adapter->configureTargetPoseResync(general.target_pose_resync_timeout_sec);
    output = std::make_unique<ik::postprocess::AnalyticPostprocess>(*waist);
    output->configure(general.enable_head_compensation, general.enable_head_follow_hand,
        loadHeadControlConfig(ik_config, general.enable_head_compensation || general.enable_head_follow_hand),
        loadHeadFollowHandConfig(ik_config, general.enable_head_follow_hand),
        general.target_pose_resync_timeout_sec, general.target_pose_arms_in_arm_base_link);
    solver.reset({"trajectory_reset"});
    history.reset();
    force.resetReference();
  }

  void clearIkDiagnostics() {
    std::fill_n(ik_diagnostics.position, kMpcJoints, kNaN);
    std::fill_n(ik_diagnostics.elbow_angle, 2, kNaN);
    for (auto& arm : ik_diagnostics.residual) std::fill_n(arm, 2, kNaN);
  }

  void solveTarget(const double* poses, TimeNs target_time, TimeNs now, TeacherFrame& frame) {
    frame.ik_result = 3;  // Failed until a valid output plan is built.
    auto fail = [&frame](const std::string& reason) {
      reason.copy(frame.ik_reason, sizeof(frame.ik_reason) - 1);
    };
    ik::AnalyticPoseEvent event;
    event.stamp = stamp(target_time);
    event.received_at = steadyTime(now);
    for (int i = 0; i < 3; ++i) {
      const auto* p = poses + 7 * i;
      event.poses.push_back({{p[0], p[1], p[2]}, {p[3], p[4], p[5], p[6]}});
    }
    preprocess->pushDecoded("analytic", event);
    const auto prepared = preprocess->takePrepared("analytic", now, now);
    const auto pub = std::dynamic_pointer_cast<const ik::AnalyticPublication>(prepared.publication);
    if (prepared.kind != ik::PreparedInput::Kind::Solve || !pub)
      return fail("ik_feedback_or_target_unavailable");
    const auto& target = pub->target;
    if (!target.arm_pose_valid[0] || !target.arm_pose_valid[1])
      return fail("invalid_dual_hand_target");
    const auto solved = solver.step(prepared.frame, {now, history});
    const auto result = std::dynamic_pointer_cast<const ik::ExpressOutput>(solved.output);
    if (solved.status != ik::SolverStatus::Ready || !result)
      return fail(solved.message.empty() ? "ik_solver_failed" : solved.message);
    for (int side = 0; side < 2; ++side) {
      if (!result->reported_success[side] || !result->publishable[side] ||
          !result->joints[side].allFinite()) return fail("ik_no_dual_hand_solution");
    }

    ik::postprocess::AnalyticCommand input;
    input.waist = result->waist_publish_input;
    input.left = result->joints[0];
    input.right = result->joints[1];
    input.gripper = {target.target_gripper[0], target.target_gripper[1]};
    input.pose_driven = true;
    input.stamp = *target.source_stamp;
    input.now = steadyTime(now);
    HeadFollowTarget head;
    head.received_at = target.received_at;
    head.resync_required = target.resync_required;
    for (int side = 0; side < 2; ++side) {
      head.y[side] = result->body_hand_positions[side].y();
      head.valid[side] = target.arm_pose_valid[side] && result->body_hand_positions[side].allFinite();
    }
    input.head_target = &head;
    const ik::postprocess::TargetValidity validity{target.waist_orientation_valid,
        target.waist_height_valid, target.arm_pose_valid, result->reported_success,
        result->waist_valid, result->held_target};
    const auto masked = output->mask(input, validity);
    const auto plan = masked ? output->prepare(*masked) : std::nullopt;
    if (!plan) return fail("ik_reference_rejected");

    const auto& waypoint = plan->trajectory.points.front();
    for (std::size_t i = 0; i < plan->trajectory.joint_names.size(); ++i) {
      const auto axis = bodyIndex(plan->trajectory.joint_names[i]);
      if (axis < kMpcJoints) ik_diagnostics.position[axis] = waypoint.positions[i];
    }
    const auto& selected = result->diagnostic.candidate;
    const auto& diagnostic = result->diagnostic.diagnostic;
    ik_diagnostics.elbow_angle[0] = selected.left_theta;
    ik_diagnostics.elbow_angle[1] = selected.right_theta;
    ik_diagnostics.residual[0][0] = diagnostic.left.error.ep;
    ik_diagnostics.residual[0][1] = diagnostic.left.error.eo;
    ik_diagnostics.residual[1][0] = diagnostic.right.error.ep;
    ik_diagnostics.residual[1][1] = diagnostic.right.error.eo;

    // Publication commits the IK history even when the downstream trajectory
    // executor cannot admit this point, just as in the ROS path.
    output->commit(*plan);
    ik::recordPublication(solved, true, history);
    frame.ik_result = result->diagnostic.candidate.exact() ? 1 : 2;
    frame.ik_stamp = stampNs(plan->trajectory.header.stamp) - kOrigin;
    std::string reason;
    frame.ik_admitted = trajectory->submit(plan->trajectory, Source::Ik, now, reason);
    if (!reason.empty()) fail(reason);
  }

  bool applyFeedforward(fc::transport::JointState& command, const fc::BodyCmdAux& aux) {
    return force.process({command.name, command.position, command.velocity, command.effort}, aux);
  }

  void tick(TimeNs elapsed, const double* q, const double* dq, const double* target,
            TimeNs target_elapsed, TeacherFrame& frame) {
    const auto now = kOrigin + elapsed;
    frame = {};
    clearIkDiagnostics();
    std::fill_n(frame.acceleration, kMpcJoints, kNaN);
    std::fill_n(frame.position_start, kMpcJoints, kNaN);
    std::fill_n(frame.velocity_start, kMpcJoints, kNaN);
    std::fill_n(frame.position, kBodyJoints, kNaN);
    std::fill_n(frame.velocity, kBodyJoints, kNaN);
    std::fill_n(frame.effort, kBodyJoints, kNaN);
    frame.ik_stamp = -1;

    fc::transport::JointState measured;
    measured.header.stamp = stamp(now);
    measured.name = bodyNames();
    measured.position.assign(q, q + kBodyJoints);
    measured.velocity.assign(dq, dq + kBodyJoints);
    trajectory->observe(measured, now);
    ik::AnalyticJointEvent feedback;
    feedback.name = measured.name;
    feedback.position = measured.position;
    feedback.received_at = steadyTime(now);
    preprocess->pushDecoded("analytic", feedback);
    if (target) solveTarget(target, kOrigin + target_elapsed, now, frame);

    auto result = trajectory->process(now, now);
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
      frame.playback[axis] = sample.reference_time_ns - kOrigin;
      frame.start[axis] = sample.start.time_ns - kOrigin;
      frame.period[axis] = sample.integration_period_ns;
      frame.feedback[axis] = stampNs(sample.feedback_stamp) - kOrigin;
      frame.status[axis] = static_cast<std::int32_t>(sample.status);
    }
  }

  YAML::Node ik_config;
  MQ02GeneralConfig general;
  fc::TrajectoryConfig trajectory_config;
  double delay;
  std::size_t workers;
  std::array<fc::PositionBounds, kBodyJoints - kMpcJoints> head_bounds;
  ik::ExpressAnalyticSolver solver;
  std::shared_ptr<const ik::WaistIoDescription> waist;
  std::shared_ptr<const ik::SolverState> history;
  std::unique_ptr<ik::Preprocess> preprocess;
  std::unique_ptr<ik::postprocess::AnalyticPostprocess> output;
  std::unique_ptr<fc::SharedTrajectory> trajectory;
  TeacherIkDiagnostics ik_diagnostics;
  fc::TargetFeedforward force;
  std::vector<JointMpc> integrators;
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
const char* mz2603_joint_name(int index) { return bodyNames().at(index).c_str(); }

NativeRuntime* mz2603_create_stream(const char* ik_file, const char* mpc_file, const char* urdf,
                                     const double* limits) {
  NativeRuntime* runtime = nullptr;
  checked([&] {
    const auto params = YAML::LoadFile(mpc_file)["/**"]["ros__parameters"];
    runtime = new NativeRuntime(YAML::LoadFile(ik_file), params, urdf, limits);
  });
  return runtime;
}

void mz2603_destroy(NativeRuntime* runtime) { delete runtime; }
int mz2603_reset(NativeRuntime* runtime) { return checked([&] { runtime->reset(); }); }
double mz2603_playback_delay(NativeRuntime* runtime) { return runtime->delay; }
std::int64_t mz2603_ik_offset(NativeRuntime* runtime) { return runtime->waist->pose_trajectory_offset_ns; }
int mz2603_solver_workers(NativeRuntime* runtime) { return static_cast<int>(runtime->workers); }

int mz2603_teacher_tick(NativeRuntime* runtime, TimeNs elapsed, const double* q,
                        const double* dq, const double* target, TimeNs target_elapsed,
                        TeacherFrame* result) {
  return checked([&] { runtime->tick(elapsed, q, dq, target, target_elapsed, *result); });
}

void mz2603_teacher_ik_diagnostics(const NativeRuntime* runtime, TeacherIkDiagnostics* result) {
  *result = runtime->ik_diagnostics;
}

int mz2603_body_cmd_from_acceleration(NativeRuntime* runtime, const double* q,
    const double* dq, const double* a, TimeNs start, TimeNs period,
    Mz2603AccelerationCommand* result) {
  return checked([&] {
    integrateAccelerationCommand(runtime->integrators, runtime->force, q, dq, a,
                                 start, period, *result);
  });
}

int mz2603_torque(NativeRuntime* runtime, const double* q, const double* dq, const double* a,
                  double* out) {
  return checked([&] {
    fc::transport::JointState cmd;
    cmd.name.assign(bodyNames().begin(), bodyNames().begin() + kMpcJoints);
    cmd.position.assign(q, q + kMpcJoints);
    cmd.velocity.assign(dq, dq + kMpcJoints);
    cmd.effort.resize(kMpcJoints);
    finishAccelerationCommand(runtime->force, cmd, a, out);
  });
}

}  // extern "C"
